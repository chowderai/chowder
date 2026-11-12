//! Resource authority is not owned by a potentially blocked operator stack.
//! Runtime metadata can outlive cancellation; only admitted backend calls hold
//! a guard on the actual model lease and transport. The query closes admission
//! and waits for those guards, not for unrelated callback/Arrow processing.

use datafusion::common::{exec_datafusion_err, Result};
use std::sync::{Arc, Mutex};
use tokio_util::sync::CancellationToken;

use super::ComputeBackend;
use crate::model_manager::ModelLease;
use crate::query_cancel::{ExecutionResource, QueryCancellation};

pub(super) struct RuntimeResources {
    current: Mutex<Option<Arc<BackendUse>>>,
    retired: CancellationToken,
}

pub(crate) struct BackendUse {
    value: Option<(ComputeBackend, Option<ModelLease>)>,
    retired: CancellationToken,
}

impl BackendUse {
    pub(crate) fn backend(&self) -> &ComputeBackend {
        &self.value.as_ref().expect("live backend guard").0
    }
}

impl Drop for BackendUse {
    fn drop(&mut self) {
        // Drop the backend and lease BEFORE exposing retirement completion.
        self.value.take();
        self.retired.cancel();
    }
}

impl RuntimeResources {
    pub(super) fn new(backend: ComputeBackend, lease: Option<ModelLease>) -> Arc<Self> {
        let retired = CancellationToken::new();
        let resources = Arc::new(Self {
            current: Mutex::new(Some(Arc::new(BackendUse {
                value: Some((backend, lease)),
                retired: retired.clone(),
            }))),
            retired,
        });
        if let Some(query) = crate::query_cancel::current() {
            query.register_resource(resources.clone());
        }
        resources
    }

    pub(super) fn acquire(&self) -> Result<Arc<BackendUse>> {
        self.current
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| {
                crate::query_cancel::current().as_deref().map_or_else(
                    || exec_datafusion_err!("AI execution resources retired"),
                    QueryCancellation::execution_error,
                )
            })
    }
}

impl ExecutionResource for RuntimeResources {
    fn stop(&self) {
        let current = self
            .current
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        drop(current);
    }

    fn retired(&self) -> CancellationToken {
        self.retired.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn retirement_waits_for_actual_backend_uses_not_runtime_metadata() {
        let query = Arc::new(QueryCancellation::default());
        let resources = crate::query_cancel::with_current(&query, || {
            RuntimeResources::new(
                ComputeBackend::Local {
                    client: reqwest::Client::new(),
                    base_url: "http://localhost".into(),
                    classifier: None,
                    image_geometry: None,
                },
                None,
            )
        });
        let admitted = resources.acquire().unwrap();
        query.cancel();
        assert!(resources.acquire().is_err());
        let mut drain = Box::pin(query.quiesce());
        assert!(futures::poll!(&mut drain).is_pending());
        drop(admitted);
        drain.await;
        // Keeping the metadata handle alive cannot retain the backend anymore.
        assert!(resources.retired.is_cancelled());
        assert!(resources.acquire().is_err());
    }
}
