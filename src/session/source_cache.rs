//! File discovery and format metadata belong to an execution, not an Engine.

use std::sync::Arc;

use datafusion::common::Result;
use datafusion::execution::cache::cache_manager::{CacheManager, CacheManagerConfig};
use datafusion::execution::runtime_env::RuntimeEnv;

pub(super) fn fresh_source_runtime(parent: &RuntimeEnv) -> Result<Arc<RuntimeEnv>> {
    let caches = &parent.cache_manager;
    // Fresh listings must not be paired with cached Parquet footers or statistics from an
    // earlier execution. In DF54 their validation uses size/mtime, not S3 ETags or versions.
    let config = CacheManagerConfig {
        list_files_cache_limit: caches.get_list_files_cache_limit(),
        list_files_cache_ttl: caches.get_list_files_cache_ttl(),
        file_statistics_cache_limit: caches.get_file_statistic_cache_limit(),
        metadata_cache_limit: caches.get_metadata_cache_limit(),
        ..Default::default()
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
    use datafusion::execution::cache::TableScopedPath;
    use object_store::{path::Path, ObjectMeta};

    #[test]
    fn executions_share_resources_but_never_share_file_caches() {
        let parent = RuntimeEnv::default();
        let first = fresh_source_runtime(&parent).unwrap();
        let second = fresh_source_runtime(&parent).unwrap();
        for runtime in [&first, &second] {
            assert!(Arc::ptr_eq(&parent.memory_pool, &runtime.memory_pool));
            assert!(Arc::ptr_eq(&parent.disk_manager, &runtime.disk_manager));
            assert!(Arc::ptr_eq(
                &parent.object_store_registry,
                &runtime.object_store_registry
            ));
            assert_eq!(
                runtime.cache_manager.get_metadata_cache_limit(),
                parent.cache_manager.get_metadata_cache_limit()
            );
        }
        let first_listing = first.cache_manager.get_list_files_cache().unwrap();
        let second_listing = second.cache_manager.get_list_files_cache().unwrap();
        assert!(!Arc::ptr_eq(&first_listing, &second_listing));
        assert!(!Arc::ptr_eq(
            &first.cache_manager.get_file_metadata_cache(),
            &second.cache_manager.get_file_metadata_cache()
        ));
        assert!(!Arc::ptr_eq(
            &first.cache_manager.get_file_statistic_cache().unwrap(),
            &second.cache_manager.get_file_statistic_cache().unwrap()
        ));
        let key = TableScopedPath {
            table: None,
            path: Path::from("folder"),
        };
        first_listing.put(
            &key,
            vec![ObjectMeta {
                location: Path::from("folder/data.parquet"),
                size: 1,
                last_modified: std::time::SystemTime::UNIX_EPOCH.into(),
                e_tag: None,
                version: None,
            }]
            .into(),
        );
        assert!(first_listing.get(&key).is_some());
        assert!(second_listing.get(&key).is_none());
        assert!(parent
            .cache_manager
            .get_list_files_cache()
            .unwrap()
            .get(&key)
            .is_none());
    }
}
