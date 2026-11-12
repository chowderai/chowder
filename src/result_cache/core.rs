use super::*;

/// Shared cache state. Cache failures are recorded and degrade operations to misses.
pub(crate) struct ResultCacheCore {
    pub(super) root: PathBuf,
    pub(super) handle: Option<Arc<CatalogHandle>>,
    pub(super) requested_budget: Option<u64>,
    pub(super) budget_explicit: bool,
    pub(super) last_error: Arc<Mutex<Option<String>>>,
}

impl std::fmt::Debug for ResultCacheCore {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ResultCache")
            .field("root", &self.root)
            .finish_non_exhaustive()
    }
}

impl ResultCacheCore {
    #[cfg(test)]
    pub(crate) fn disabled_for_test() -> Arc<Self> {
        Arc::new(Self {
            root: PathBuf::new(),
            handle: None,
            requested_budget: None,
            budget_explicit: false,
            last_error: Arc::new(Mutex::new(None)),
        })
    }

    pub(super) fn attach(root: PathBuf, requested_budget: Option<u64>) -> Arc<Self> {
        Self::open(root, requested_budget, false)
    }

    pub(crate) fn open(
        root: PathBuf,
        requested_budget: Option<u64>,
        establish_budget: bool,
    ) -> Arc<Self> {
        // Normalize every owner to the same registry key and descriptor root. Failure degrades the
        // cache to unavailable without a second create/canonicalize pass.
        let normalized = fs::create_dir_all(&root)
            .map_err(|error| format!("create result-cache root {}: {error}", root.display()))
            .and_then(|()| {
                root.canonicalize().map_err(|error| {
                    format!("canonicalize result-cache root {}: {error}", root.display())
                })
            });
        let opened = normalized.as_deref().map_or_else(
            |error| Err(error.clone()),
            |root| open_catalog(root, requested_budget),
        );
        let root = normalized.unwrap_or(root);
        let (handle, last_error) = match opened {
            Ok(handle) => (Some(Arc::clone(&handle)), Arc::clone(&handle.last_error)),
            Err(error) => (None, Arc::new(Mutex::new(Some(error)))),
        };
        let cache = Arc::new(Self {
            root,
            handle,
            requested_budget,
            budget_explicit: establish_budget,
            last_error,
        });
        if establish_budget {
            if let Err(error) = cache.establish_budget() {
                cache.record_error(error);
            }
        }
        cache
    }

    fn establish_budget(&self) -> Result<(), String> {
        let Some(handle) = &self.handle else {
            return Ok(());
        };
        let encoded = self.requested_budget.unwrap_or(u64::MAX).to_le_bytes();
        let mut txn = handle.env.write_txn().map_err(|error| error.to_string())?;
        let mut unlinks = Vec::new();
        self.flush_pending_touches_in_txn(handle, &mut txn)?;
        handle
            .meta
            .put(&mut txn, META_BUDGET, &encoded)
            .map_err(|error| error.to_string())?;
        self.enforce_budget_in_txn(handle, &mut txn, &mut unlinks)?;
        txn.commit().map_err(|error| error.to_string())?;
        unlink_after_commit(unlinks);
        self.clear_error();
        Ok(())
    }

    pub(crate) fn record_error(&self, error: impl Into<String>) {
        *self
            .last_error
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = Some(error.into());
    }

    pub(super) fn clear_error(&self) {
        *self
            .last_error
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = None;
    }

    pub(crate) fn new_staging_path(&self) -> Option<PathBuf> {
        self.handle.as_ref()?;
        let staging = self.root.join("staging");
        if let Err(error) = fs::create_dir_all(&staging) {
            self.record_error(format!("create result-cache staging directory: {error}"));
            return None;
        }
        let counter = PUBLICATION_COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
            .to_le_bytes();
        let pid = std::process::id().to_le_bytes();
        let counter = counter.to_le_bytes();
        let id = framed_key(b"publication", &[&pid, &nanos, &counter]);
        Some(staging.join(format!(
            "{}.arrow",
            &crate::content_hash::lower_hex(&id)[..32]
        )))
    }
}
