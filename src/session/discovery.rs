//! Tabular discovery lives only for physical and logical planning of one execution.
//! A saved logical plan retains the selector. Each later execution gets new cells.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use datafusion::catalog::Session;
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use datafusion::datasource::listing::ListingTableUrl;
use datafusion::execution::context::QueryPlanner;
use datafusion::execution::session_state::SessionState;
use datafusion::logical_expr::LogicalPlan;
use datafusion::physical_plan::ExecutionPlan;
use futures::TryStreamExt;
use object_store::{Error as StoreError, ObjectMeta, ObjectStoreExt};
use tokio::sync::Mutex as AsyncMutex;

/// ListingTableUrl includes the origin, prefix and glob. Directory filters distinguish
/// formats, and a literal HEAD is distinct from listing a bare prefix at the same URL.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct TabularSource {
    pub(crate) url: ListingTableUrl,
    extensions: Option<&'static [&'static str]>,
    // Explicit paths and globs have no extension filter. Keep Parquet's
    // prepared identities separate from the native store's CSV/JSON metadata.
    parquet: bool,
    json: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Bind,
    Scan,
}

#[derive(Clone)]
struct Discovery {
    phase: Phase,
    // A zero-byte object or a directory with no matching files still exists.
    exists: bool,
    files: Arc<Vec<ObjectMeta>>,
}

type DiscoveryCell = Arc<AsyncMutex<Option<Discovery>>>;

#[derive(Default)]
pub(crate) struct TabularDiscovery(Mutex<HashMap<TabularSource, DiscoveryCell>>);

impl TabularDiscovery {
    fn cell(&self, source: &TabularSource) -> DiscoveryCell {
        let mut cells = self.0.lock().unwrap_or_else(|e| e.into_inner());
        cells.entry(source.clone()).or_default().clone()
    }

    pub(super) fn take(&self) -> Option<impl Send + 'static> {
        let mut cells = self.0.lock().unwrap_or_else(|e| e.into_inner());
        (!cells.is_empty()).then(|| std::mem::take(&mut *cells))
    }
}

/// DataFusion plans and collects CTAS in one call. Only the outer planner
/// can release discovery safely, since sibling scans may share a listing.
#[derive(Debug)]
pub(crate) struct CtasPlanner {
    inner: Arc<dyn QueryPlanner + Send + Sync>,
    started: AtomicBool,
}

impl CtasPlanner {
    pub(crate) fn new(state: &SessionState) -> Self {
        Self {
            inner: Arc::clone(state.query_planner()),
            started: AtomicBool::new(false),
        }
    }
}

#[async_trait]
impl QueryPlanner for CtasPlanner {
    async fn create_physical_plan(
        &self,
        plan: &LogicalPlan,
        state: &SessionState,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let outermost = !self.started.swap(true, Ordering::Relaxed);
        let result = self.inner.create_physical_plan(plan, state).await;
        if outermost {
            if let Some(query) = crate::query_cancel::from_config(state.config_options()) {
                drop(query.discovery.take());
            }
        }
        result
    }
}

impl TabularSource {
    pub(super) async fn bind(
        state: &dyn Session,
        kind: &str,
        url: ListingTableUrl,
    ) -> DFResult<(Self, Arc<Vec<ObjectMeta>>)> {
        let extensions = native_directory_extensions(kind)?;
        let mut source = Self {
            url,
            extensions: None,
            parquet: kind == "parquet",
            json: kind == "json",
        };
        let mut require_prefix = false;
        if source.url.get_glob().is_none() {
            let url = &source.url;
            if !url.is_collection() {
                let file = source.lookup(state, Phase::Bind).await?;
                if file.exists {
                    return Ok((source, file.files));
                }
                let not_found = || exec_datafusion_err!("file not found: {}", url.prefix());
                require_prefix = match url.scheme() {
                    "http" | "https" => return Err(not_found()),
                    "file" => {
                        // A file URI can name an empty directory without a trailing slash.
                        let path = url.get_url().to_file_path().map_err(|()| {
                            exec_datafusion_err!("invalid local file URL: {}", url.prefix())
                        })?;
                        match tokio::fs::metadata(path).await {
                            Ok(metadata) if metadata.is_dir() => false,
                            Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                                return Err(error.into());
                            }
                            _ => return Err(not_found()),
                        }
                    }
                    _ => true,
                };
            }
            source.extensions = Some(extensions);
        }
        let listing = source.lookup(state, Phase::Bind).await?;
        if require_prefix && !listing.exists {
            return Err(exec_datafusion_err!(
                "file not found: {}",
                source.url.prefix()
            ));
        }
        Ok((source, listing.files))
    }

    pub(crate) async fn discover(&self, state: &dyn Session) -> DFResult<Arc<Vec<ObjectMeta>>> {
        let result = self.lookup(state, Phase::Scan).await?;
        if self.is_literal() && !result.exists {
            return Err(exec_datafusion_err!(
                "file not found: {}",
                self.url.prefix()
            ));
        }
        Ok(result.files)
    }

    fn is_literal(&self) -> bool {
        self.extensions.is_none() && self.url.get_glob().is_none()
    }

    async fn lookup(&self, state: &dyn Session, phase: Phase) -> DFResult<Discovery> {
        let Some(query) = crate::query_cancel::from_config(state.config_options()) else {
            // Standalone DataFusion sessions have no Chowder execution boundary.
            return self.load(state, phase).await;
        };
        let cell = query.discovery.cell(self);
        // Serialize only this selector. A cancelled refresh can be retried.
        let mut cached = cell.lock().await;
        if let Some(snapshot) = cached.as_ref() {
            if phase == Phase::Bind || snapshot.phase == Phase::Scan {
                return Ok(snapshot.clone());
            }
        }
        // Even a pinned object needs a fresh scan identity. A cached footer can
        // answer count(*) without issuing a conditional read.
        *cached = None;
        let result = self.load(state, phase).await?;
        *cached = Some(result.clone());
        Ok(result)
    }

    async fn load(&self, state: &dyn Session, phase: Phase) -> DFResult<Discovery> {
        let (exists, mut files) = if self.is_literal() {
            let store = crate::source_stores::execution_store(state, &self.url.object_store())?;
            match store.head(self.url.prefix()).await {
                Ok(file) => (true, vec![file]),
                Err(StoreError::NotFound { .. }) => (false, Vec::new()),
                Err(error) => return Err(error.into()),
            }
        } else {
            list_native_tabular_files(state, &self.url, self.extensions).await?
        };
        // Validate only matched files, before dropping empty objects from the snapshot.
        if self.json {
            for file in &files {
                if file.size == 0 && file.location.as_ref().ends_with(".jsonl.gz") {
                    return Err(exec_datafusion_err!(
                        "invalid gzip header: zero-byte file {}",
                        file.location
                    ));
                }
            }
        }
        files.retain(|file| file.size > 0);
        // Compute cache identities once before publishing the immutable snapshot.
        let files = if self.parquet {
            crate::tabular_source::parquet_objects(&self.url.object_store(), files).await?
        } else {
            files
        };
        Ok(Discovery {
            phase,
            exists,
            files: Arc::new(files),
        })
    }
}

fn native_directory_extensions(kind: &str) -> DFResult<&'static [&'static str]> {
    // Keep directory extensions in sync with Python's _source_kinds.py.
    Ok(match kind {
        "csv" => &["csv"],
        "json" => &["json", "jsonl"],
        "parquet" => &["parquet"],
        other => {
            return Err(exec_datafusion_err!(
                "unsupported tabular source kind {other:?}"
            ))
        }
    })
}

async fn list_native_tabular_files(
    state: &dyn Session,
    url: &ListingTableUrl,
    directory_extensions: Option<&[&str]>,
) -> DFResult<(bool, Vec<ObjectMeta>)> {
    let store = crate::source_stores::execution_store(state, &url.object_store())?;
    // Never consult the session-wide listing cache.
    let glob_options = glob::MatchOptions {
        require_literal_separator: true,
        ..glob::MatchOptions::new()
    };
    let mut files = store.list(Some(url.prefix()));
    let mut metadata = Vec::new();
    let mut prefix_exists = false;
    while let Some(file) = files.try_next().await? {
        // A zero-byte directory marker or a file of another format still proves the prefix exists.
        prefix_exists = true;
        if file.size == 0 && !file.location.as_ref().ends_with(".jsonl.gz") {
            continue;
        }
        let Some(relative) = file.location.as_ref().strip_prefix(url.prefix().as_ref()) else {
            continue;
        };
        let relative = if url.prefix().is_root() || relative.is_empty() {
            relative
        } else {
            let Some(relative) = relative.strip_prefix('/') else {
                continue;
            };
            relative
        };
        // Visibility is relative to the selected directory or literal glob prefix.
        let (directories, filename) = relative.rsplit_once('/').unwrap_or(("", relative));
        if filename.starts_with('.')
            || directories
                .split('/')
                .any(|part| part.starts_with('.') || (part.starts_with('_') && !part.contains('=')))
        {
            continue;
        }
        if let Some(pattern) = url.get_glob() {
            if filename.is_empty() {
                continue;
            }
            if pattern.matches_with(relative, glob_options) {
                metadata.push(file);
                continue;
            }
            // Preserve implicit traversal when the pattern skips Hive partition folders.
            let mut segments = directories.split_terminator('/').collect::<Vec<_>>();
            let folder_count = segments.len();
            segments.retain(|segment| !segment.contains('='));
            if segments.len() == folder_count {
                continue;
            }
            segments.push(filename);
            if pattern.matches_with(&segments.join("/"), glob_options) {
                metadata.push(file);
            }
            continue;
        }
        let Some(extensions) = directory_extensions else {
            metadata.push(file);
            continue;
        };
        if !file.location.extension().is_some_and(|extension| {
            extensions
                .iter()
                .any(|allowed| extension.eq_ignore_ascii_case(allowed))
        }) {
            continue;
        }
        metadata.push(file);
    }
    Ok((prefix_exists, metadata))
}
