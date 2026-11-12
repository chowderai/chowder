//! Session-scoped, byte-budgeted usearch index cache.
//!
//! Keys use immutable source Arrow buffer identity, checked in O(batches), so registered
//! in-memory tables can reuse indexes across Relation executions. The index is independent
//! of k and minimum similarity. Admission requires pointer-stable source buffers.
//!
//! One quick-cache shard enforces a global byte bound and per-key single-flight builds.
//! Errors are not cached; eviction follows admission policy, not strict LRU. Indexes
//! hold no Python state and need no Python finalization.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, FixedSizeListArray, Float32Array};
use datafusion::common::Result as DFResult;
use quick_cache::sync::{Cache, DefaultLifecycle};
use quick_cache::{DefaultHashBuilder, OptionsBuilder, Weighter};
use usearch::Index;

/// The EXACT, order-sensitive identity of an embedding set: the per-batch `(data_ptr, len, dim, null_ptr, null_offset)` of
/// the SOURCE embedding column. Compared by `Eq` (it's the map key), so — unlike a hashed key — a hash
/// collision can never cause a wrong hit. Two evaluations of the same immutable Arrow column produce
/// the same key; any data change, or a batch reorder (which shifts row ordinals), changes it. Built in
/// the operator (`fingerprint_arrays`), which also hands over the source arrays to pin.
// Cache identity includes the data buffer, FSL dimension and null bitmap identity.
// Arrays can share data with different null masks; omitting the mask would reuse
// neighbors for rows that should have been excluded.
pub(crate) type IndexKey = Arc<[(u64, u64, u64, u64, u64)]>;

/// Buffer-identity fingerprint of a set of embedding batches — `(data_ptr, len, dim, null_ptr, null_offset)` per batch — plus
/// the arrays to PIN (holding them keeps each buffer alive so its `data_ptr` can't be freed and reused
/// at the same address by DIFFERENT data: the ABA / silently-wrong-neighbors hazard). Accounts for a
/// zero-copy slice via `fsl.offset()`. Returns `None` if any batch isn't a `FixedSizeList<Float32>`
/// (→ not cacheable; the caller builds fresh). The SINGLE source of the cache key for BOTH the self-kNN
/// operator and the cross-table join.
pub(crate) fn fingerprint_arrays(embs: &[ArrayRef]) -> Option<(IndexKey, Vec<ArrayRef>)> {
    let mut fp: Vec<(u64, u64, u64, u64, u64)> = Vec::with_capacity(embs.len());
    let mut pin: Vec<ArrayRef> = Vec::with_capacity(embs.len());
    for arr in embs {
        let fsl = arr.as_any().downcast_ref::<FixedSizeListArray>()?;
        let dim = fsl.value_length() as usize;
        let child = fsl.values().as_any().downcast_ref::<Float32Array>()?;
        let base = fsl.offset() * dim;
        let this = child.values().get(base..base + fsl.len() * dim)?;
        // A pinned array keeps its null buffer alive too, so its ptr is ABA-safe alongside the
        // data ptr. `(0, 0)` when the column has no null bitmap; an explicit all-valid bitmap still has identity.
        let (null_ptr, null_off) = fsl.nulls().map_or((0u64, 0u64), |n| {
            (n.buffer().as_ptr() as u64, n.offset() as u64)
        });
        fp.push((
            this.as_ptr() as u64,
            this.len() as u64,
            dim as u64,
            null_ptr,
            null_off,
        ));
        pin.push(arr.clone()); // pin the source array → keeps the buffer alive (ABA-safe)
    }
    Some((Arc::from(fp), pin))
}

/// Charge allocation capacity rather than logical array length, including retained slice parents.
/// Repeated shared buffers are deliberately charged conservatively, without ownership-count races.
fn retained_source_bytes(pin: &[ArrayRef]) -> u64 {
    pin.iter().fold(0u64, |total, array| {
        total.saturating_add(array.get_buffer_memory_size() as u64)
    })
}

/// The cached value behind a key: the built index, PLUS the source embedding arrays held ONLY to PIN
/// their buffers alive — with a buffer alive, its `data_ptr` (part of the key) can't be freed and
/// re-used at the same address by a DIFFERENT column, so a stale key can't alias new data (the ABA /
/// silently-wrong-neighbors hazard). While this value is cached the pin holds; on eviction it drops with
/// the value. PLUS the estimated footprint the weigher reads for the byte budget.
struct CachedIndex {
    index: Arc<Index>,
    _pin: Vec<ArrayRef>,
    bytes: u64,
}

/// Entry weight includes estimated index storage and reported source-buffer allocation capacity.
/// Charging starts at admission even while a table shares those buffers, so deregistration cannot
/// turn an uncharged pin into retained storage. Shared allocations may be charged repeatedly.
/// Native Arrow slices report their backing capacity; foreign owners can retain additional storage
/// that Arrow's allocation metadata does not expose, so this remains an estimated memory budget.
/// Weight is floored at one because quick-cache does not evict zero-weight entries.
#[derive(Clone)]
struct IndexWeighter;

impl Weighter<IndexKey, Arc<CachedIndex>> for IndexWeighter {
    fn weight(&self, _key: &IndexKey, val: &Arc<CachedIndex>) -> u64 {
        val.bytes.max(1)
    }
}

/// Session-scoped, byte-budgeted, single-flight cache of built usearch indexes (quick-cache backed).
pub(crate) struct KnnIndexCache {
    cache: Cache<IndexKey, Arc<CachedIndex>, IndexWeighter>,
    builds: AtomicU64,
}

// `KnnGraphPlanner`/`KnnGraphExec` (which hold an `Arc<KnnIndexCache>`) require `Debug`; the cache's contents
// (usearch `Index`) aren't `Debug`, so keep it opaque. The byte budget is `cache.capacity()`.
impl std::fmt::Debug for KnnIndexCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "KnnIndexCache {{ byte_budget: {} }}",
            self.cache.capacity()
        )
    }
}

impl KnnIndexCache {
    pub(crate) fn new(byte_budget: usize) -> Self {
        // Use one shard for a global byte budget and hot_allocation(1.0) so a single
        // index fitting the budget remains admissible. Oversized indexes are rebuilt
        // unless CHOWDER_KNN_INDEX_CACHE_MB is increased.
        let options = OptionsBuilder::new()
            .estimated_items_capacity(64)
            .weight_capacity(byte_budget as u64)
            .hot_allocation(1.0)
            .shards(1)
            .build()
            .expect("valid knn index cache options");
        Self {
            cache: Cache::with_options(
                options,
                IndexWeighter,
                DefaultHashBuilder::default(),
                DefaultLifecycle::default(),
            ),
            builds: AtomicU64::new(0),
        }
    }

    /// How many index builds (cache misses) actually ran — for the re-run-reuses-the-index test.
    pub(crate) fn builds(&self) -> u64 {
        self.builds.load(Ordering::Relaxed)
    }

    /// Return the cached index for `key`, or build it via `build` — called **at most once per key**
    /// across concurrent callers (single-flight). `build` returns `(index, estimated_bytes)`; the
    /// cache evicts down to the byte budget as new entries land.
    pub(crate) fn get_or_build<F>(
        &self,
        key: IndexKey,
        pin: Vec<ArrayRef>,
        build: F,
    ) -> DFResult<Arc<Index>>
    where
        F: FnOnce() -> DFResult<(Arc<Index>, usize)>,
    {
        // Build ONCE per key across concurrent callers (single-flight). On a HIT the closure never
        // runs, so its captured `pin` is dropped unused — the cached value already pins the buffers
        // behind this key (ABA-safe). A build ERROR is not cached (a later call retries). quick-cache
        // evicts down to `weight_capacity` (the byte budget) by its admission policy (established over
        // newcomer), not strict LRU — the contract is the byte bound, not the victim order.
        let cached = self
            .cache
            .get_or_insert_with(&key, || -> DFResult<Arc<CachedIndex>> {
                let (index, bytes) = build()?;
                self.builds.fetch_add(1, Ordering::Relaxed);
                let bytes = (bytes as u64).saturating_add(retained_source_bytes(&pin));
                Ok(Arc::new(CachedIndex {
                    index,
                    _pin: pin,
                    bytes,
                }))
            })?;
        Ok(cached.index.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use usearch::{IndexOptions, MetricKind, ScalarKind};

    /// A minimal built index (dim 2, one vector) tagged as `bytes` — a stand-in for the real build.
    fn build(bytes: usize) -> impl FnOnce() -> DFResult<(Arc<Index>, usize)> {
        move || {
            let idx = Index::new(&IndexOptions {
                dimensions: 2,
                metric: MetricKind::Cos,
                quantization: ScalarKind::BF16,
                ..Default::default()
            })
            .unwrap();
            idx.reserve(1).unwrap();
            idx.add(0, &[1.0, 0.0]).unwrap();
            Ok((Arc::new(idx), bytes))
        }
    }

    fn key(id: u64) -> IndexKey {
        Arc::from(vec![(id, 0u64, 0u64, 0u64, 0u64)])
    }

    #[test]
    fn same_key_builds_once_new_key_rebuilds() {
        let c = KnnIndexCache::new(1 << 30);
        c.get_or_build(key(42), vec![], build(1000)).unwrap();
        c.get_or_build(key(42), vec![], build(1000)).unwrap();
        assert_eq!(c.builds(), 1);
        c.get_or_build(key(7), vec![], build(1000)).unwrap();
        assert_eq!(c.builds(), 2);
    }

    #[test]
    fn byte_budget_is_enforced_and_same_key_reuses() {
        // Assert retention for repeated keys and the byte bound, not eviction order:
        // quick-cache admission is not strict LRU.
        let c = KnnIndexCache::new(1500);
        c.get_or_build(key(1), vec![], build(1000)).unwrap();
        c.get_or_build(key(1), vec![], build(1000)).unwrap();
        assert_eq!(c.builds(), 1, "same key must reuse the cached index");
        c.get_or_build(key(2), vec![], build(1000)).unwrap();
        assert_eq!(c.builds(), 2);
        c.get_or_build(key(1), vec![], build(1000)).unwrap();
        c.get_or_build(key(2), vec![], build(1000)).unwrap();
        assert!(
            c.builds() >= 3,
            "a 1500-byte budget cannot hold two 1000-byte indexes: re-getting both must rebuild at \
             least one (got builds={})",
            c.builds()
        );
    }

    #[test]
    fn a_lone_index_up_to_the_budget_is_cached_over_budget_rebuilds() {
        // An index in (0.97·budget, budget] must be retained; default hot allocation
        // would silently reject it despite fitting the declared budget.
        let c = KnnIndexCache::new(1000);
        c.get_or_build(key(1), vec![], build(1000)).unwrap();
        c.get_or_build(key(1), vec![], build(1000)).unwrap();
        assert_eq!(
            c.builds(),
            1,
            "a lone index up to the WHOLE budget must be cached + reused (not just <= 0.97·budget)"
        );
        // An index LARGER than the whole budget is not retained (quick-cache respects `weight_capacity`);
        // a re-run rebuilds it. This is the documented contract — raise the budget to cache one that big.
        let d = KnnIndexCache::new(1000);
        d.get_or_build(key(2), vec![], build(1500)).unwrap();
        d.get_or_build(key(2), vec![], build(1500)).unwrap();
        assert_eq!(
            d.builds(),
            2,
            "an index larger than the whole budget rebuilds (not retained)"
        );
    }
    fn source_slice() -> ArrayRef {
        let values = Float32Array::from(vec![1.0; 10_000]);
        let source = FixedSizeListArray::new(
            Arc::new(datafusion::arrow::datatypes::Field::new(
                "item",
                datafusion::arrow::datatypes::DataType::Float32,
                true,
            )),
            2,
            Arc::new(values),
            None,
        );
        Arc::new(source.slice(0, 1))
    }

    #[test]
    fn slice_pins_charge_the_backing_allocation_and_oversized_entries_release_it() {
        let source = source_slice();
        let reported = source.get_buffer_memory_size() as u64;
        assert!(reported >= 40_000);
        assert_eq!(
            retained_source_bytes(std::slice::from_ref(&source)),
            reported
        );
        let weak = Arc::downgrade(&source);
        let c = KnnIndexCache::new(1_000);
        let index = c.get_or_build(key(1), vec![source], build(64)).unwrap();
        assert!(
            weak.upgrade().is_none(),
            "oversized entry must release its source pin"
        );
        assert_eq!(
            index.size(),
            1,
            "the caller may still use its uncached index"
        );
        c.get_or_build(key(1), vec![source_slice()], build(64))
            .unwrap();
        assert_eq!(
            c.builds(),
            2,
            "source storage must participate in admission"
        );
    }

    #[test]
    fn cached_pin_survives_source_release_and_drops_on_eviction() {
        let source = source_slice();
        let weak = Arc::downgrade(&source);
        let c = KnnIndexCache::new(100_000);
        let index = c.get_or_build(key(1), vec![source], build(64)).unwrap();
        assert!(
            weak.upgrade().is_some(),
            "cached source identity remains pinned"
        );
        c.get_or_build(key(1), vec![], build(64)).unwrap();
        assert_eq!(
            c.builds(),
            1,
            "reuse survives removal of the caller's source handle"
        );
        drop(c.cache.remove(&key(1)));
        assert!(weak.upgrade().is_none(), "eviction must release the pin");
        assert_eq!(index.size(), 1);
    }
}
