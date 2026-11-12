//! One shared constructor for the process-global, count-bounded, single-flight caches of loaded models
//! (tokenizers and PDF stage models). They share the shape key `path`/`id` → `Arc<model>`, load
//! ONCE under a concurrent first-call storm, bounded so a session that loads many distinct models can't
//! grow without bound — so they share one `quick-cache` configuration.
//!
//! **Why `shards(1)`:** the caps are tiny (1–16) and must be a true GLOBAL count bound. quick-cache's
//! default shard count is `available_parallelism() * 4`; `Cache::new(N)` would split a cap of `N` across
//! those shards, so two distinct models whose keys hash to the SAME shard could evict each other far
//! below `N` (a silent reload of a 31 MB tokenizer / GB-scale model). One shard makes `weight_capacity`
//! the whole cap. Low-traffic (loaded once, then `Arc`-cloned per call), so a single lock is fine — and
//! `get_or_insert_with` runs the (slow) load OUTSIDE the shard lock anyway, so distinct models never
//! serialize. The `UnitWeighter` (default) weighs every entry 1, so `weight_capacity` IS the count cap.

use std::sync::Arc;

use quick_cache::sync::{Cache, DefaultLifecycle};
use quick_cache::{DefaultHashBuilder, OptionsBuilder, UnitWeighter};

/// A process-global model cache: `String` key → `Arc<V>`, count-bounded, single-flight (quick-cache).
pub(crate) type ModelCache<V> = Cache<String, Arc<V>>;

/// Build a [`ModelCache`] bounded to `max_models` entries on ONE shard (a global count bound). Call the
/// returned cache with a BORROWED key — `cache.get_or_insert_with(path, || …)` (where `path: &str`) —
/// so the owned `String` key is materialized only on a cold miss, never on a hit.
pub(crate) fn model_cache<V>(max_models: usize) -> ModelCache<V> {
    count_cache(max_models)
}

/// The same small, globally count-bounded single-flight policy for runtime
/// metadata whose keys/values are not model paths and Arc residents.
pub(crate) fn count_cache<K: Eq + std::hash::Hash, V: Clone>(max_items: usize) -> Cache<K, V> {
    let options = OptionsBuilder::new()
        .estimated_items_capacity(max_items)
        .weight_capacity(max_items as u64)
        .shards(1)
        .build()
        .expect("valid count cache options");
    Cache::with_options(
        options,
        UnitWeighter,
        DefaultHashBuilder::default(),
        DefaultLifecycle::default(),
    )
}

/// One lazily loaded session. The first caller loads it while holding the slot, so concurrent
/// callers of the same slot wait for that load instead of building a duplicate; different slots
/// never wait on each other.
type Resident<V> = Arc<std::sync::Mutex<Option<Arc<V>>>>;

fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Where one run's session lives in a [`SessionPool`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SessionSlot<K> {
    Pinned(K),
    Shared(usize),
}

/// Every session of one model configuration: up to `pins` sessions pinned to one input shape each,
/// plus a fixed set of identical shared sessions. Admission and residency are the same structure:
/// a shape pinned here keeps its session for as long as the pool lives, without capacity eviction. Failed sessions can be replaced through discard, and
/// clear drops sessions while retaining pins. A healthy steady state avoids rebuilds. Evict-and-rebuild is what this
/// replaces: with more recurring shapes than slots, every crop evicted one session and rebuilt
/// another (~100 ms of CPU plus cudaMalloc/cudaFree and module loads under the CUDA context's
/// process-wide lock), ~150 builds per 200-page run on an L4 with 47 s of threads waiting on that
/// lock. Shapes that miss a pin use the shared sessions.
///
/// A pool's footprint is bounded by `pins + shared` sessions. Callers keep one pool per
/// configuration in a count-bounded cache ([`model_cache`]), so the bound across configurations is
/// explicit and a configuration leaves residency whole: sessions and pins together.
pub(crate) struct SessionPool<K, V> {
    pins: usize,
    pinned: std::sync::Mutex<std::collections::HashMap<K, Resident<V>>>,
    shared: Vec<Resident<V>>,
    next_shared: std::sync::atomic::AtomicUsize,
}

impl<K: Eq + std::hash::Hash + Clone, V> SessionPool<K, V> {
    pub(crate) fn new(pins: usize, shared: usize) -> Self {
        Self {
            pins,
            pinned: std::sync::Mutex::new(std::collections::HashMap::new()),
            shared: (0..shared.max(1)).map(|_| Resident::default()).collect(),
            next_shared: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// The slot for one run: `key`'s pin when it holds one or one is free, otherwise one of the
    /// first `shared` shared sessions (at least one, at most the pool's), taken round-robin.
    pub(crate) fn slot(&self, key: Option<K>, shared: usize) -> SessionSlot<K> {
        if let Some(key) = key {
            let mut pinned = lock(&self.pinned);
            if pinned.contains_key(&key) || pinned.len() < self.pins {
                pinned.entry(key.clone()).or_default();
                return SessionSlot::Pinned(key);
            }
        }
        let count = shared.clamp(1, self.shared.len());
        let next = self
            .next_shared
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        SessionSlot::Shared(next % count)
    }

    fn resident(&self, slot: &SessionSlot<K>) -> Resident<V> {
        match slot {
            SessionSlot::Pinned(key) => lock(&self.pinned)
                .get(key)
                .cloned()
                .expect("a pinned slot stays in its pool"),
            SessionSlot::Shared(index) => self.shared[*index].clone(),
        }
    }

    /// The slot's session, loading it on first use.
    pub(crate) fn get(
        &self,
        slot: &SessionSlot<K>,
        load: impl FnOnce() -> Result<V, String>,
    ) -> Result<Arc<V>, String> {
        let resident = self.resident(slot);
        let mut session = lock(&resident);
        if let Some(session) = session.as_ref() {
            return Ok(session.clone());
        }
        let loaded = Arc::new(load()?);
        *session = Some(loaded.clone());
        Ok(loaded)
    }

    /// Drop the slot's session if it is still `failed` (a failed accelerator run), so its next use
    /// loads a fresh one. A session another caller already reloaded into the slot is kept. The
    /// shape keeps its pin.
    pub(crate) fn discard(&self, slot: &SessionSlot<K>, failed: &Arc<V>) {
        let resident = self.resident(slot);
        let mut session = lock(&resident);
        if session
            .as_ref()
            .is_some_and(|current| Arc::ptr_eq(current, failed))
        {
            session.take();
        }
    }

    /// Drop every session in the pool, releasing their arenas; pins are kept.
    pub(crate) fn clear(&self) {
        for resident in lock(&self.pinned).values() {
            lock(resident).take();
        }
        for resident in &self.shared {
            lock(resident).take();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn counting_load(loads: &AtomicUsize) -> impl FnOnce() -> Result<usize, String> + '_ {
        move || Ok(loads.fetch_add(1, Ordering::SeqCst))
    }

    #[test]
    fn pins_are_first_come_and_their_sessions_stay_resident() {
        let pool = SessionPool::<&str, usize>::new(2, 1);
        let loads = AtomicUsize::new(0);
        assert_eq!(pool.slot(Some("a"), 1), SessionSlot::Pinned("a"));
        assert_eq!(pool.slot(Some("b"), 1), SessionSlot::Pinned("b"));
        assert_eq!(
            pool.slot(Some("c"), 1),
            SessionSlot::Shared(0),
            "a full pool pins nothing new"
        );
        for _ in 0..10 {
            for key in ["a", "b", "c"] {
                let slot = pool.slot(Some(key), 1);
                pool.get(&slot, counting_load(&loads)).unwrap();
            }
        }
        assert_eq!(
            loads.load(Ordering::SeqCst),
            3,
            "two pins and one shared session, each loaded once"
        );
    }

    #[test]
    fn shared_sessions_rotate_within_the_requested_count() {
        let pool = SessionPool::<u8, usize>::new(0, 4);
        let slots: Vec<_> = (0..6).map(|_| pool.slot(None, 4)).collect();
        let indices: Vec<_> = slots
            .iter()
            .map(|slot| match slot {
                SessionSlot::Shared(index) => *index,
                SessionSlot::Pinned(_) => unreachable!(),
            })
            .collect();
        assert_eq!(indices, [0, 1, 2, 3, 0, 1]);
        assert!((0..8).all(|_| pool.slot(None, 1) == SessionSlot::Shared(0)));
        assert!((0..8).all(|_| matches!(pool.slot(None, 99), SessionSlot::Shared(i) if i < 4)));
    }

    #[test]
    fn discard_and_clear_reload_on_next_use_without_losing_pins() {
        let pool = SessionPool::<&str, usize>::new(1, 1);
        let loads = AtomicUsize::new(0);
        let pinned = pool.slot(Some("a"), 1);
        let first = pool.get(&pinned, counting_load(&loads)).unwrap();
        pool.discard(&pinned, &first);
        pool.get(&pinned, counting_load(&loads)).unwrap();
        pool.clear();
        assert_eq!(
            pool.slot(Some("a"), 1),
            SessionSlot::Pinned("a"),
            "the shape keeps its pin"
        );
        pool.get(&pinned, counting_load(&loads)).unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn discard_keeps_a_session_another_caller_already_reloaded() {
        let pool = SessionPool::<&str, usize>::new(1, 1);
        let loads = AtomicUsize::new(0);
        let slot = pool.slot(Some("a"), 1);
        let stale = pool.get(&slot, counting_load(&loads)).unwrap();
        // Two callers failed on `stale`; the first discards it and reloads.
        pool.discard(&slot, &stale);
        let fresh = pool.get(&slot, counting_load(&loads)).unwrap();
        // The second caller's discard of the same failed session must not evict the fresh one.
        pool.discard(&slot, &stale);
        let again = pool.get(&slot, counting_load(&loads)).unwrap();
        assert!(Arc::ptr_eq(&fresh, &again));
        assert_eq!(loads.load(Ordering::SeqCst), 2);
    }
}
