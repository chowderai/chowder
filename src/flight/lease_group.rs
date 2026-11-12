//! One execution's lease group: the AI leases a query will need, opened together.
//!
//! A query that needs several remote units would otherwise lease them one after another, each
//! waiting for its own processing server to start: a document lane first, then (once the first
//! row reaches the AI operator) the AI route. The group overlaps those waits without leasing
//! anything a fully cached query does not use:
//!
//! - **Register, don't open.** Each AI operator registers its route's lease need when it starts
//!   executing. Registration does no I/O.
//! - **The first lease triggers all.** The execution's first real remote work (a document lane
//!   lease, a media exchange, or an AI stream opening its route) triggers the group once: every
//!   registered AI lease opens at once, concurrently, and a registration arriving later opens
//!   immediately. A query that sends no remote work (every row replays from the cache) never
//!   triggers it.
//! - **Taken exactly once.** An AI stream takes its route's early lease (waiting for it if it is
//!   still opening) or, when there is none, opens its own. One early lease per route;
//!   a second stream for the same route opens its own, as before.
//! - **Errors stay parked.** A nontransient early failure belongs to its taking stream.
//!   Transient capacity failures and expired/abandoned leases can retry fresh acquisition
//!   unless execution or its group has stopped.
//! - **Lifetime.** The group closes when its execution stops (exhaustion, `LIMIT`, consumer
//!   close, interrupt, failure): untaken leases are dropped, which releases them, and opens still
//!   in flight are abandoned, which ends their lease exchanges. Closing claims no cancellation
//!   cause: an exhausted query keeps its successful outcome.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use datafusion::common::Result as DFResult;
use futures::future::BoxFuture;
use tokio::runtime::Handle;
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

/// An execution's group of AI route leases, each with the config that reaches its server.
pub(crate) type AiLeaseGroup = LeaseGroup<(super::RemoteConfig, super::data_lease::AiLease)>;

/// An AI lease need: its route.
pub(crate) type LeaseKey = String;

/// Opens one lease. Called at most once, on the trigger (or at registration, after it).
pub(crate) type Open<T> = Box<dyn FnOnce() -> BoxFuture<'static, DFResult<T>> + Send>;

/// An early lease's outcome, for its one taker. A closed sender means the open was abandoned
/// (the execution stopped).
pub(crate) type Parked<T> = oneshot::Receiver<DFResult<T>>;

enum Slot<T> {
    /// Registered, not yet triggered.
    Registered { open: Open<T>, handle: Handle },
    /// Opening or opened, until a stream takes it.
    Opening(Parked<T>),
    /// Taken by a stream, or claimed by one that opens its own.
    Taken,
}

struct State<T> {
    triggered: bool,
    closed: bool,
    slots: HashMap<LeaseKey, Slot<T>>,
}

pub(crate) struct LeaseGroup<T> {
    /// Lock-free fast path for the repeated trigger calls of every later lease open.
    triggered: AtomicBool,
    /// Abandons the group's opens in flight: a child of the execution's stop signal, also
    /// cancelled by [`Self::close`].
    stop: CancellationToken,
    state: Mutex<State<T>>,
}

impl<T> LeaseGroup<T> {
    /// A group whose opens are abandoned when `stop` (the execution's stop signal) fires.
    pub(crate) fn new(stop: &CancellationToken) -> Self {
        Self {
            triggered: AtomicBool::new(false),
            stop: stop.child_token(),
            state: Mutex::new(State {
                triggered: false,
                closed: false,
                slots: HashMap::new(),
            }),
        }
    }
}

impl<T: Send + 'static> LeaseGroup<T> {
    fn state(&self) -> std::sync::MutexGuard<'_, State<T>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Register the need for `key`'s lease, opened by `open` on `handle` once the group is
    /// triggered (now, if it already was). The first registration of a key is the one kept.
    pub(crate) fn register(&self, key: LeaseKey, handle: Handle, open: Open<T>) {
        let mut state = self.state();
        if state.closed || state.slots.contains_key(&key) {
            return;
        }
        let slot = if state.triggered {
            Slot::Opening(spawn(open, &handle, self.stop.clone()))
        } else {
            Slot::Registered { open, handle }
        };
        state.slots.insert(key, slot);
    }

    /// Open every registered lease, once per execution. Cheap and idempotent.
    pub(crate) fn trigger(&self) {
        if self.triggered.swap(true, Ordering::AcqRel) {
            return;
        }
        let mut state = self.state();
        if state.closed {
            return;
        }
        state.triggered = true;
        for slot in state.slots.values_mut() {
            if let Slot::Registered { .. } = slot {
                let Slot::Registered { open, handle } = std::mem::replace(slot, Slot::Taken) else {
                    unreachable!("matched a registered slot");
                };
                *slot = Slot::Opening(spawn(open, &handle, self.stop.clone()));
            }
        }
    }

    /// Take `key`'s early lease, if one was opened and not yet taken. Either way the key is
    /// claimed: the trigger will not open it for a stream that opens its own.
    pub(crate) fn take(&self, key: &LeaseKey) -> Option<Parked<T>> {
        let mut state = self.state();
        if state.closed {
            return None;
        }
        match state.slots.insert(key.clone(), Slot::Taken) {
            Some(Slot::Opening(parked)) => Some(parked),
            _ => None,
        }
    }

    /// Whether the group has closed (its execution stopped or was exhausted).
    pub(crate) fn is_closed(&self) -> bool {
        self.stop.is_cancelled()
    }

    /// End the group: drop every untaken lease (releasing it) and abandon opens in flight.
    /// Idempotent; it changes no execution outcome.
    pub(crate) fn close(&self) {
        self.stop.cancel();
        let slots = {
            let mut state = self.state();
            state.closed = true;
            std::mem::take(&mut state.slots)
        };
        // Dropped outside the lock: releasing a lease cancels its token, nothing more.
        drop(slots);
    }
}

fn spawn<T: Send + 'static>(open: Open<T>, handle: &Handle, stop: CancellationToken) -> Parked<T> {
    let (sender, parked) = oneshot::channel();
    handle.spawn(async move {
        // Stopping drops the open in flight, which ends its lease exchange; a lease granted
        // after its group closed is dropped with the failed send, which releases it.
        tokio::select! {
            biased;
            _ = stop.cancelled() => {}
            result = open() => {
                let _ = sender.send(result);
            }
        }
    });
    parked
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::common::exec_datafusion_err;
    use futures::FutureExt;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    /// A lease stand-in that counts live instances, as the server counts active leases.
    struct Lease(Arc<AtomicUsize>);

    impl Drop for Lease {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }

    fn key(route: &str) -> LeaseKey {
        route.to_string()
    }

    fn opener(opened: &Arc<AtomicUsize>, live: &Arc<AtomicUsize>) -> Open<Lease> {
        let (opened, live) = (opened.clone(), live.clone());
        Box::new(move || {
            async move {
                opened.fetch_add(1, Ordering::SeqCst);
                live.fetch_add(1, Ordering::SeqCst);
                Ok(Lease(live))
            }
            .boxed()
        })
    }

    #[tokio::test]
    async fn registration_opens_nothing_until_the_trigger_then_every_need_opens() {
        let stop = CancellationToken::new();
        let group = LeaseGroup::new(&stop);
        let (opened, live) = (Arc::default(), Arc::default());
        group.register(key("infer"), Handle::current(), opener(&opened, &live));
        group.register(key("embed"), Handle::current(), opener(&opened, &live));
        tokio::task::yield_now().await;
        assert_eq!(
            opened.load(Ordering::SeqCst),
            0,
            "registration opened a lease"
        );
        group.trigger();
        group.trigger();
        let infer = group
            .take(&key("infer"))
            .expect("infer parked")
            .await
            .unwrap();
        let embed = group
            .take(&key("embed"))
            .expect("embed parked")
            .await
            .unwrap();
        assert_eq!(opened.load(Ordering::SeqCst), 2, "one open per need, once");
        assert!(infer.is_ok() && embed.is_ok());
        // Taken exactly once: a second stream for the same key opens its own.
        assert!(group.take(&key("infer")).is_none());
        // A late registration opens at once.
        group.register(key("late"), Handle::current(), opener(&opened, &live));
        assert!(group.take(&key("late")).unwrap().await.unwrap().is_ok());
        assert_eq!(opened.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn a_stream_that_opens_its_own_claims_its_key_before_the_trigger() {
        let stop = CancellationToken::new();
        let group = LeaseGroup::new(&stop);
        let (opened, live) = (Arc::default(), Arc::default());
        group.register(key("infer"), Handle::current(), opener(&opened, &live));
        assert!(group.take(&key("infer")).is_none(), "nothing opened yet");
        group.trigger();
        tokio::task::yield_now().await;
        assert_eq!(
            opened.load(Ordering::SeqCst),
            0,
            "a claimed need was opened twice"
        );
    }

    #[tokio::test]
    async fn closing_releases_untaken_leases_and_abandons_opens_in_flight() {
        let stop = CancellationToken::new();
        let group = LeaseGroup::new(&stop);
        let (opened, live) = (Arc::<AtomicUsize>::default(), Arc::<AtomicUsize>::default());
        group.register(key("infer"), Handle::current(), opener(&opened, &live));
        let pending = Arc::new(tokio::sync::Notify::new());
        let gate = pending.clone();
        let late_live = live.clone();
        group.register(
            key("embed"),
            Handle::current(),
            Box::new(move || {
                async move {
                    gate.notified().await;
                    late_live.fetch_add(1, Ordering::SeqCst);
                    Ok(Lease(late_live))
                }
                .boxed()
            }),
        );
        group.trigger();
        // Let the immediate lease park.
        while live.load(Ordering::SeqCst) == 0 {
            tokio::task::yield_now().await;
        }
        // Exhaustion closes the group without stopping (or claiming a cause on) the execution.
        group.close();
        assert!(group.is_closed() && !stop.is_cancelled());
        assert_eq!(
            live.load(Ordering::SeqCst),
            0,
            "an untaken lease outlived its group"
        );
        pending.notify_waiters();
        for _ in 0..10 {
            tokio::task::yield_now().await;
        }
        assert_eq!(
            live.load(Ordering::SeqCst),
            0,
            "an abandoned open granted a lease"
        );
        assert!(group.take(&key("infer")).is_none());
        // Closed: nothing registers or triggers again.
        group.register(key("after"), Handle::current(), opener(&opened, &live));
        group.trigger();
        assert!(group.take(&key("after")).is_none());
    }

    #[tokio::test]
    async fn the_executions_stop_abandons_an_open_in_flight() {
        let stop = CancellationToken::new();
        let group: LeaseGroup<Lease> = LeaseGroup::new(&stop);
        let live = Arc::<AtomicUsize>::default();
        let late_live = live.clone();
        group.register(
            key("infer"),
            Handle::current(),
            Box::new(move || {
                async move {
                    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
                    late_live.fetch_add(1, Ordering::SeqCst);
                    Ok(Lease(late_live))
                }
                .boxed()
            }),
        );
        group.trigger();
        let parked = group.take(&key("infer")).expect("opening");
        stop.cancel();
        assert!(
            parked.await.is_err(),
            "an abandoned open reported an outcome"
        );
        assert_eq!(live.load(Ordering::SeqCst), 0);
        assert!(group.is_closed());
    }

    #[tokio::test]
    async fn a_failed_early_lease_reaches_only_its_taker() {
        let stop = CancellationToken::new();
        let group: LeaseGroup<Lease> = LeaseGroup::new(&stop);
        group.register(
            key("infer"),
            Handle::current(),
            Box::new(|| async { Err(exec_datafusion_err!("route capacity is full")) }.boxed()),
        );
        group.trigger();
        let error = group
            .take(&key("infer"))
            .unwrap()
            .await
            .unwrap()
            .err()
            .expect("the refusal is parked");
        assert!(error.to_string().contains("route capacity is full"));
    }
}
