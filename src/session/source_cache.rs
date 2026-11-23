//! Execution namespaces over the engine's bounded, configurable caches.

use std::collections::HashMap;
use std::hash::Hash;
use std::marker::PhantomData;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, Mutex,
};
use std::time::Duration;

use datafusion::common::{Result, TableReference};
use datafusion::execution::cache::cache_manager::*;
use datafusion::execution::cache::{CacheAccessor, ListFilesEntry, TableScopedPath};
use datafusion::execution::runtime_env::RuntimeEnv;
use object_store::path::Path;

use crate::tabular_source::ExecutionSources;
use datafusion::execution::context::QueryPlanner;
use datafusion::execution::session_state::{SessionState, SessionStateBuilder};
use datafusion::logical_expr::LogicalPlan;
use datafusion::physical_plan::ExecutionPlan;

tokio::task_local! {
    /// Bridges synchronous TVF binding and DataFusion's eager statement planning.
    static PLANNING_SOURCES: Arc<ExecutionSources>;
}

pub(crate) async fn with_sources<T>(
    sources: Arc<ExecutionSources>,
    future: impl std::future::Future<Output = T>,
) -> T {
    PLANNING_SOURCES.scope(sources, future).await
}

pub(crate) fn current_sources() -> Option<Arc<ExecutionSources>> {
    PLANNING_SOURCES.try_with(Arc::clone).ok()
}

/// Only query-owned clones are rebuilt; the session retains prepared plans and SQL settings.
pub(crate) fn execution_state(state: SessionState, sources: Arc<ExecutionSources>) -> SessionState {
    let session_id = state.session_id().to_owned();
    let config = state.config().clone().with_extension(sources.clone());
    let mut next = SessionStateBuilder::new_from_existing(state)
        .with_session_id(session_id)
        .with_runtime_env(sources.runtime.clone())
        .build();
    *next.config_mut() = config;
    next
}

/// Eager CTAS planning starts from the persistent context, so inject its execution scope here
/// before DataFusion distributes physical planning across workers.
#[derive(Debug)]
pub(crate) struct SourceQueryPlanner(pub(crate) Arc<dyn QueryPlanner + Send + Sync>);

#[async_trait::async_trait]
impl QueryPlanner for SourceQueryPlanner {
    async fn create_physical_plan(
        &self,
        logical_plan: &LogicalPlan,
        state: &SessionState,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let scoped = if state.config().get_extension::<ExecutionSources>().is_none() {
            current_sources().map(|sources| execution_state(state.clone(), sources))
        } else {
            None
        };
        self.0
            .create_physical_plan(logical_plan, scoped.as_ref().unwrap_or(state))
            .await
    }
}

static NEXT_SCOPE: AtomicU64 = AtomicU64::new(1);

trait ScopedKey: Clone + Eq + Hash + Send + Sync {
    fn scoped(&self, id: u64) -> Self;
    fn original(&self, id: u64) -> Self;
}
impl ScopedKey for Path {
    fn original(&self, id: u64) -> Self {
        if self
            .parts()
            .next()
            .is_some_and(|part| part.as_ref() == format!("chowder-execution-{id}"))
        {
            self.parts().skip(1).collect()
        } else {
            self.clone()
        }
    }
    fn scoped(&self, id: u64) -> Self {
        // Reuse validated PathParts; converting the raw path string would encode '%' again.
        let mut key = Path::from(format!("chowder-execution-{id}"));
        key.extend(self.parts());
        key
    }
}
impl ScopedKey for TableScopedPath {
    fn original(&self, id: u64) -> Self {
        Self {
            table: self.table.clone(),
            path: self.path.original(id),
        }
    }
    fn scoped(&self, id: u64) -> Self {
        Self {
            table: self.table.clone(),
            path: self.path.scoped(id),
        }
    }
}

struct ScopedCache<K: ScopedKey, V, C: CacheAccessor<K, V> + ?Sized> {
    inner: Arc<C>,
    id: u64,
    keys: Mutex<HashMap<K, u64>>,
    value: PhantomData<fn() -> V>,
    writes: AtomicU64,
}
impl<K: ScopedKey, V, C: CacheAccessor<K, V> + ?Sized> ScopedCache<K, V, C> {
    fn new(inner: Arc<C>, id: u64) -> Self {
        Self {
            inner,
            id,
            keys: Mutex::default(),
            value: PhantomData,
            writes: AtomicU64::new(0),
        }
    }
    fn entries<E>(&self, entries: HashMap<K, E>) -> HashMap<K, E> {
        let keys = self.keys.lock().unwrap_or_else(|e| e.into_inner());
        entries
            .into_iter()
            .filter(|(k, _)| keys.contains_key(k))
            .map(|(key, value)| (key.original(self.id), value))
            .collect()
    }
}
impl<K: ScopedKey, V, C: CacheAccessor<K, V> + ?Sized> CacheAccessor<K, V>
    for ScopedCache<K, V, C>
{
    fn get(&self, key: &K) -> Option<V> {
        self.inner.get(&key.scoped(self.id))
    }
    fn put(&self, key: &K, value: V) -> Option<V> {
        let key = key.scoped(self.id);
        let previous = self.inner.put(&key, value);
        // Publish after insertion: an eviction sweep must not forget an unfinished write.
        self.keys
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key.clone(), self.writes.fetch_add(1, Ordering::Relaxed));
        let candidates = {
            let keys = self.keys.lock().unwrap_or_else(|e| e.into_inner());
            keys.len().is_multiple_of(128).then(|| {
                keys.iter()
                    .map(|(k, v)| (k.clone(), *v))
                    .collect::<Vec<_>>()
            })
        };
        if let Some(candidates) = candidates {
            let evicted: Vec<_> = candidates
                .into_iter()
                .filter(|(key, _)| !self.inner.contains_key(key))
                .collect();
            let mut keys = self.keys.lock().unwrap_or_else(|e| e.into_inner());
            for (key, version) in evicted {
                if keys.get(&key) == Some(&version) {
                    keys.remove(&key);
                }
            }
        }
        previous
    }
    fn remove(&self, key: &K) -> Option<V> {
        let key = key.scoped(self.id);
        self.keys
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&key);
        self.inner.remove(&key)
    }
    fn contains_key(&self, key: &K) -> bool {
        self.inner.contains_key(&key.scoped(self.id))
    }
    fn len(&self) -> usize {
        let keys: Vec<_> = self
            .keys
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .cloned()
            .collect();
        keys.iter()
            .filter(|key| self.inner.contains_key(key))
            .count()
    }
    fn clear(&self) {
        let keys = std::mem::take(&mut *self.keys.lock().unwrap_or_else(|e| e.into_inner()));
        for key in keys.into_keys() {
            self.inner.remove(&key);
        }
    }
    fn name(&self) -> String {
        format!("{} (execution {})", self.inner.name(), self.id)
    }
}
impl<K: ScopedKey, V, C: CacheAccessor<K, V> + ?Sized> Drop for ScopedCache<K, V, C> {
    fn drop(&mut self) {
        self.clear();
    }
}

type ScopedListing = ScopedCache<TableScopedPath, CachedFileList, dyn ListFilesCache>;
impl ListFilesCache for ScopedListing {
    fn cache_limit(&self) -> usize {
        self.inner.cache_limit()
    }
    fn cache_ttl(&self) -> Option<Duration> {
        self.inner.cache_ttl()
    }
    fn update_cache_limit(&self, limit: usize) {
        self.inner.update_cache_limit(limit);
    }
    fn update_cache_ttl(&self, ttl: Option<Duration>) {
        self.inner.update_cache_ttl(ttl);
    }
    fn list_entries(&self) -> HashMap<TableScopedPath, ListFilesEntry> {
        self.entries(self.inner.list_entries())
    }
    fn drop_table_entries(&self, table: &Option<TableReference>) -> Result<()> {
        let keys: Vec<_> = self
            .keys
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .filter(|k| &k.table == table)
            .cloned()
            .collect();
        for key in keys {
            self.inner.remove(&key);
        }
        Ok(())
    }
}
type ScopedStatistics = ScopedCache<TableScopedPath, CachedFileMetadata, dyn FileStatisticsCache>;
impl FileStatisticsCache for ScopedStatistics {
    fn cache_limit(&self) -> usize {
        self.inner.cache_limit()
    }
    fn update_cache_limit(&self, limit: usize) {
        self.inner.update_cache_limit(limit);
    }
    fn list_entries(&self) -> HashMap<TableScopedPath, FileStatisticsCacheEntry> {
        self.entries(self.inner.list_entries())
    }
    fn drop_table_entries(&self, table: &Option<TableReference>) -> Result<()> {
        let keys: Vec<_> = self
            .keys
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .filter(|k| &k.table == table)
            .cloned()
            .collect();
        for key in keys {
            self.inner.remove(&key);
        }
        Ok(())
    }
}
type ScopedMetadata = ScopedCache<Path, CachedFileMetadataEntry, dyn FileMetadataCache>;
impl FileMetadataCache for ScopedMetadata {
    fn cache_limit(&self) -> usize {
        self.inner.cache_limit()
    }
    fn update_cache_limit(&self, limit: usize) {
        self.inner.update_cache_limit(limit);
    }
    fn list_entries(&self) -> HashMap<Path, FileMetadataCacheEntry> {
        self.entries(self.inner.list_entries())
    }
}

pub(crate) fn scoped_runtime(parent: &RuntimeEnv) -> Result<Arc<RuntimeEnv>> {
    let id = NEXT_SCOPE.fetch_add(1, Ordering::Relaxed);
    let caches = &parent.cache_manager;
    // Namespaces isolate freshness; the underlying implementations and aggregate limits stay
    // engine-owned. Dropping a namespace removes only that execution's entries.
    let config = CacheManagerConfig {
        list_files_cache: caches
            .get_list_files_cache()
            .map(|c| Arc::new(ScopedListing::new(c, id)) as Arc<dyn ListFilesCache>),
        list_files_cache_limit: caches.get_list_files_cache_limit(),
        list_files_cache_ttl: caches.get_list_files_cache_ttl(),
        file_statistics_cache: caches
            .get_file_statistic_cache()
            .map(|c| Arc::new(ScopedStatistics::new(c, id)) as Arc<dyn FileStatisticsCache>),
        file_statistics_cache_limit: caches.get_file_statistic_cache_limit(),
        file_metadata_cache: Some(Arc::new(ScopedMetadata::new(
            caches.get_file_metadata_cache(),
            id,
        ))),
        metadata_cache_limit: caches.get_metadata_cache_limit(),
    };
    Ok(Arc::new(RuntimeEnv {
        memory_pool: Arc::clone(&parent.memory_pool),
        disk_manager: Arc::clone(&parent.disk_manager),
        object_store_registry: Arc::clone(&parent.object_store_registry),
        cache_manager: CacheManager::try_new(&config)?,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::execution::cache::{DefaultFilesMetadataCache, DefaultListFilesCache};
    use object_store::ObjectMeta;
    use std::any::Any;
    struct Footer;
    impl FileMetadata for Footer {
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn memory_size(&self) -> usize {
            256
        }
        fn extra_info(&self) -> HashMap<String, String> {
            HashMap::new()
        }
    }
    fn meta() -> ObjectMeta {
        ObjectMeta {
            location: Path::from("folder/a.parquet"),
            size: 1,
            e_tag: None,
            version: None,
            last_modified: std::time::SystemTime::UNIX_EPOCH.into(),
        }
    }
    #[test]
    fn namespace_keys_round_trip_root_and_encoded_paths() {
        for key in [
            Path::default(),
            Path::from("folder/% 日本"),
            Path::from("file"),
        ] {
            assert_eq!(key.scoped(42).original(42), key);
        }
    }

    #[test]
    fn delayed_writes_remain_owned_after_concurrent_eviction_sweeps() {
        use std::sync::Barrier;

        struct DelayedCache {
            entries: Mutex<HashMap<Path, usize>>,
            entered: Barrier,
            resume: Barrier,
        }
        impl CacheAccessor<Path, usize> for DelayedCache {
            fn get(&self, key: &Path) -> Option<usize> {
                self.entries.lock().unwrap().get(key).copied()
            }
            fn put(&self, key: &Path, value: usize) -> Option<usize> {
                if key.filename() == Some("delayed") {
                    self.entered.wait();
                    self.resume.wait();
                }
                self.entries.lock().unwrap().insert(key.clone(), value)
            }
            fn remove(&self, key: &Path) -> Option<usize> {
                self.entries.lock().unwrap().remove(key)
            }
            fn contains_key(&self, key: &Path) -> bool {
                self.entries.lock().unwrap().contains_key(key)
            }
            fn len(&self) -> usize {
                self.entries.lock().unwrap().len()
            }
            fn clear(&self) {
                self.entries.lock().unwrap().clear();
            }
            fn name(&self) -> String {
                "delayed test cache".into()
            }
        }

        let inner = Arc::new(DelayedCache {
            entries: Mutex::default(),
            entered: Barrier::new(2),
            resume: Barrier::new(2),
        });
        let cache = Arc::new(ScopedCache::new(inner.clone(), 1));
        for index in 0..127 {
            cache.put(&Path::from(format!("file-{index}")), index);
        }
        let writer = cache.clone();
        let thread = std::thread::spawn(move || writer.put(&Path::from("delayed"), 999));
        inner.entered.wait();
        // Exercise the 128-key sweep with either pre-insert or post-insert tracking.
        cache.put(&Path::from("file-0"), 1000);
        cache.put(&Path::from("new-file"), 1001);
        inner.resume.wait();
        thread.join().unwrap();
        assert_eq!(cache.get(&Path::from("delayed")), Some(999));
        assert_eq!(inner.len(), 129);
        drop(cache);
        assert_eq!(
            inner.len(),
            0,
            "scope cleanup must also remove the delayed write"
        );
    }
    #[test]
    fn namespaces_preserve_custom_caches_and_share_one_engine_budget() {
        let footer = Arc::new(ScopedMetadata::new(
            Arc::new(DefaultFilesMetadataCache::new(1024)),
            0,
        ));
        let listing = Arc::new(ScopedListing::new(
            Arc::new(DefaultListFilesCache::new(1024 * 1024, None)),
            0,
        ));
        let config = CacheManagerConfig {
            file_metadata_cache: Some(footer.clone()),
            metadata_cache_limit: 1024,
            list_files_cache: Some(listing.clone()),
            ..Default::default()
        };
        let parent = datafusion::execution::runtime_env::RuntimeEnvBuilder::new()
            .with_cache_manager(config)
            .build()
            .unwrap();
        let key = TableScopedPath {
            table: None,
            path: Path::from("folder"),
        };
        let mut scopes = Vec::new();
        for _ in 0..20 {
            let scope = scoped_runtime(&parent).unwrap();
            assert!(Arc::ptr_eq(&parent.memory_pool, &scope.memory_pool));
            assert!(Arc::ptr_eq(&parent.disk_manager, &scope.disk_manager));
            assert!(Arc::ptr_eq(
                &parent.object_store_registry,
                &scope.object_store_registry
            ));
            scope
                .cache_manager
                .get_list_files_cache()
                .unwrap()
                .put(&key, vec![meta()].into());
            let cache = scope.cache_manager.get_file_metadata_cache();
            assert!(cache.get(&meta().location).is_none());
            cache.put(
                &meta().location,
                CachedFileMetadataEntry::new(meta(), Arc::new(Footer)),
            );
            assert!(cache.get(&meta().location).is_some());
            assert!(cache.list_entries().contains_key(&meta().location));
            scopes.push(scope);
        }
        assert_eq!(listing.len(), 20, "provided cache must receive all writes");
        assert!(
            footer.len() <= 4,
            "20 concurrent namespaces must share the 1024-byte budget"
        );
        assert!(footer.len() > 0, "the provided footer cache must be used");
        drop(scopes.remove(0));
        assert_eq!(listing.len(), 19);
        assert!(scopes
            .last()
            .unwrap()
            .cache_manager
            .get_list_files_cache()
            .unwrap()
            .get(&key)
            .is_some());
        drop(scopes);
        assert_eq!(listing.len(), 0);
        assert_eq!(footer.len(), 0);
    }
}
