use super::*;

#[pyclass]
pub(crate) struct ResultCache {
    pub(crate) inner: Arc<ResultCacheCore>,
}

fn validate_external_namespace(namespace: Option<&str>) -> PyResult<()> {
    if ResultKind::from_external_namespace(namespace).is_some() {
        Ok(())
    } else {
        Err(PyValueError::new_err(format!(
            "unknown result-cache namespace {namespace:?}; expected None, 'document', 'transcript', or 'media'"
        )))
    }
}

#[pymethods]
impl ResultCache {
    #[new]
    #[pyo3(signature = (root, budget_bytes=None, *, budget_explicit=true))]
    fn new(
        py: Python<'_>,
        root: PathBuf,
        budget_bytes: Option<u64>,
        budget_explicit: bool,
    ) -> Self {
        Self {
            inner: py.detach(move || ResultCacheCore::open(root, budget_bytes, budget_explicit)),
        }
    }

    /// Attach a producer to the current root authority without reconfiguring a live Engine's
    /// budget. If no owner has initialized the root yet, the supplied policy establishes it.
    #[staticmethod]
    #[pyo3(signature = (root, budget_bytes=None))]
    fn attach(py: Python<'_>, root: PathBuf, budget_bytes: Option<u64>) -> Self {
        Self {
            inner: py.detach(move || ResultCacheCore::attach(root, budget_bytes)),
        }
    }

    fn lookup_external(
        &self,
        py: Python<'_>,
        namespace: Option<String>,
        version: u32,
        digest: String,
    ) -> PyResult<Option<(PathBuf, u64, String, String)>> {
        validate_external_namespace(namespace.as_deref())?;
        let inner = Arc::clone(&self.inner);
        Ok(py.detach(move || inner.lookup_external(namespace.as_deref(), version, &digest)))
    }

    fn new_staging_path(&self, py: Python<'_>) -> Option<PathBuf> {
        let inner = Arc::clone(&self.inner);
        py.detach(move || inner.new_staging_path())
    }

    fn register_external(
        &self,
        py: Python<'_>,
        namespace: Option<String>,
        version: u32,
        digest: String,
        path: PathBuf,
        payload: (u64, String),
    ) -> PyResult<bool> {
        validate_external_namespace(namespace.as_deref())?;
        let (payload_bytes, payload_checksum) = payload;
        let inner = Arc::clone(&self.inner);
        Ok(py.detach(move || {
            inner.register_external(
                namespace.as_deref(),
                version,
                &digest,
                &path,
                payload_bytes,
                &payload_checksum,
            )
        }))
    }

    fn retire_external_if_locator(
        &self,
        py: Python<'_>,
        namespace: Option<String>,
        version: u32,
        digest: String,
        expected_locator: String,
    ) -> PyResult<()> {
        validate_external_namespace(namespace.as_deref())?;
        let inner = Arc::clone(&self.inner);
        py.detach(move || {
            inner.retire_external_if_locator(
                namespace.as_deref(),
                version,
                &digest,
                &expected_locator,
            )
        });
        Ok(())
    }

    fn hint_get(&self, py: Python<'_>, namespace: String, identity: String) -> Option<String> {
        let inner = Arc::clone(&self.inner);
        py.detach(move || inner.get_hint(&namespace, &identity))
    }

    fn hint_put(&self, py: Python<'_>, namespace: String, identity: String, value: String) {
        let inner = Arc::clone(&self.inner);
        py.detach(move || inner.put_hint(&namespace, &identity, &value));
    }

    fn status_json(&self, py: Python<'_>) -> PyResult<String> {
        let inner = Arc::clone(&self.inner);
        py.detach(move || serde_json::to_string(&inner.snapshot()))
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))
    }

    fn flush_recency(&self, py: Python<'_>) {
        let inner = Arc::clone(&self.inner);
        py.detach(move || inner.flush_pending_touches());
    }

    fn clear_json(&self, py: Python<'_>) -> PyResult<String> {
        let inner = Arc::clone(&self.inner);
        py.detach(move || {
            inner
                .clear()
                .and_then(|snapshot| serde_json::to_string(&snapshot).map_err(|e| e.to_string()))
        })
        .map_err(PyRuntimeError::new_err)
    }
}
