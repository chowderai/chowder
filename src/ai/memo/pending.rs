//! Execution-owned private journal retirement. A cancelled operator's metadata
//! may survive in a foreign callback, but its unvalidated disk staging must not.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

use super::PendingPublication;
use crate::query_cancel::ExecutionResource;

pub(super) struct PendingMemo {
    pub(super) state: Arc<Mutex<PendingPublication>>,
    pub(super) stopped: AtomicBool,
    retired: CancellationToken,
    handle: Option<tokio::runtime::Handle>,
}

impl PendingMemo {
    pub(super) fn new() -> Arc<Self> {
        let pending = Arc::new(Self {
            state: Arc::new(Mutex::new(PendingPublication::New)),
            stopped: AtomicBool::new(false),
            retired: CancellationToken::new(),
            handle: tokio::runtime::Handle::try_current().ok(),
        });
        if let Some(query) = crate::query_cancel::current() {
            query.register_resource(pending.clone());
        }
        pending
    }

    pub(super) fn begin_publication(
        &self,
    ) -> Option<(crate::result_cache::InlineStaging, CancellationToken)> {
        if self.stopped.swap(true, Ordering::AcqRel) {
            return None;
        }
        let publication = std::mem::replace(
            &mut *self.state.lock().unwrap_or_else(|e| e.into_inner()),
            PendingPublication::Closed,
        );
        if let PendingPublication::Writing(staging) = publication {
            Some((staging, self.retired.clone()))
        } else {
            self.retired.cancel();
            None
        }
    }
}

impl ExecutionResource for PendingMemo {
    fn stop(&self) {
        if self.stopped.swap(true, Ordering::AcqRel) {
            return;
        }
        let publication = self
            .state
            .try_lock()
            .ok()
            .map(|mut state| std::mem::replace(&mut *state, PendingPublication::Closed));
        if matches!(
            publication,
            Some(PendingPublication::New | PendingPublication::Closed)
        ) {
            self.retired.cancel();
            return;
        }
        // Neither an append holding the mutex nor journal flush/unlink may block
        // the query's stop signal. Retirement waits for this bounded cleanup.
        let state = self.state.clone();
        let retired = self.retired.clone().drop_guard();
        let cleanup = move || {
            let publication = publication.unwrap_or_else(|| {
                std::mem::replace(
                    &mut *state.lock().unwrap_or_else(|e| e.into_inner()),
                    PendingPublication::Closed,
                )
            });
            drop(publication);
            drop(retired);
        };
        match &self.handle {
            Some(handle) => {
                handle.spawn_blocking(cleanup);
            }
            // Standalone synchronous cache callers have no async executor to
            // protect, and retain the original synchronous cleanup semantics.
            None => cleanup(),
        }
    }

    fn retired(&self) -> CancellationToken {
        self.retired.clone()
    }
}

impl Drop for PendingMemo {
    fn drop(&mut self) {
        self.stop();
    }
}
