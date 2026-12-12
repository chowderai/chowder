//! A validator is meaningful only within the store that supplied it.
//! Bind clients per execution, never on a reusable logical plan. Derive cache
//! identities from the actual client, before applying per-read adapters.
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, Weak};

use datafusion::catalog::Session;
use datafusion::common::Result;
use datafusion::execution::object_store::{ObjectStoreRegistry, ObjectStoreUrl};
use datafusion::execution::runtime_env::RuntimeEnv;
use datafusion::execution::TaskContext;
use object_store::ObjectStore;
use url::{Position, Url};

type StoreMap = HashMap<String, Arc<dyn ObjectStore>>;

/// Share one set of bindings between planning and physical reads. Eager DDL
/// creates its task before physical planning can discover sources in views.
#[derive(Clone, Default)]
pub(crate) struct ExecutionStores(Arc<Mutex<StoreMap>>);

impl ExecutionStores {
    fn bindings(&self) -> std::sync::MutexGuard<'_, StoreMap> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn resolve(
        &self,
        runtime: &RuntimeEnv,
        origin: &ObjectStoreUrl,
    ) -> Result<Arc<dyn ObjectStore>> {
        let url: &Url = origin.as_ref();
        // Include the username: ABFS uses it for the container.
        let key = &url[..Position::BeforePath];
        if let Some(store) = self.bindings().get(key) {
            return Ok(Arc::clone(store));
        }
        // An eager runtime can itself consult these bindings. Never call the
        // registry under the lock. Concurrent resolvers keep the first client.
        let store = runtime.object_store(origin)?;
        Ok(Arc::clone(
            self.bindings().entry(key.to_owned()).or_insert(store),
        ))
    }

    pub(crate) fn bind_task(&self, task: TaskContext) -> TaskContext {
        if self.bindings().is_empty() {
            return task;
        }
        let runtime = self.bind_runtime(&task.runtime_env());
        task.with_runtime(runtime)
    }

    pub(crate) fn bind_runtime(&self, runtime: &RuntimeEnv) -> Arc<RuntimeEnv> {
        Arc::new(RuntimeEnv {
            memory_pool: Arc::clone(&runtime.memory_pool),
            disk_manager: Arc::clone(&runtime.disk_manager),
            cache_manager: Arc::clone(&runtime.cache_manager),
            object_store_registry: Arc::new(TaskStores {
                bound: self.clone(),
                session: Arc::clone(&runtime.object_store_registry),
            }),
        })
    }
}

struct TaskStores {
    bound: ExecutionStores,
    session: Arc<dyn ObjectStoreRegistry>,
}

impl std::fmt::Debug for TaskStores {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TaskStores").finish_non_exhaustive()
    }
}

impl ObjectStoreRegistry for TaskStores {
    fn get_store(&self, url: &Url) -> Result<Arc<dyn ObjectStore>> {
        if let Some(store) = self.bound.bindings().get(&url[..Position::BeforePath]) {
            return Ok(Arc::clone(store));
        }
        self.session.get_store(url)
    }

    fn register_store(
        &self,
        url: &Url,
        store: Arc<dyn ObjectStore>,
    ) -> Option<Arc<dyn ObjectStore>> {
        self.session.register_store(url, store)
    }

    fn deregister_store(&self, url: &Url) -> Result<Arc<dyn ObjectStore>> {
        self.session.deregister_store(url)
    }
}

pub(crate) fn execution_store(
    state: &dyn Session,
    origin: &ObjectStoreUrl,
) -> Result<Arc<dyn ObjectStore>> {
    let runtime = state.runtime_env();
    match crate::query_cancel::from_config(state.config_options()) {
        Some(query) => query.stores.resolve(runtime, origin),
        None => runtime.object_store(origin),
    }
}

#[derive(Default)]
struct StoreIdentityRegistry {
    next: u64,
    stores: HashMap<usize, (Weak<dyn ObjectStore>, u64)>,
}

static STORE_IDENTITIES: LazyLock<Mutex<StoreIdentityRegistry>> =
    LazyLock::new(|| Mutex::new(StoreIdentityRegistry::default()));

pub(crate) fn store_id(store: &Arc<dyn ObjectStore>) -> u64 {
    let address = Arc::as_ptr(store) as *const () as usize;
    let mut registry = STORE_IDENTITIES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((registered, id)) = registry.stores.get(&address) {
        if registered
            .upgrade()
            .is_some_and(|registered| Arc::ptr_eq(&registered, store))
        {
            return *id;
        }
    }
    // Pointer addresses are reusable after an Arc is dropped. Assign a monotonic generation and
    // retain only Weak references so a newly allocated store at the same address cannot inherit
    // another store's cached bytes or credentials.
    registry.next = registry.next.wrapping_add(1).max(1);
    let id = registry.next;
    registry.stores.insert(address, (Arc::downgrade(store), id));
    if registry.stores.len() > 1_024 {
        registry
            .stores
            .retain(|_, (store, _)| store.strong_count() > 0);
    }
    id
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::memory::InMemory;

    #[test]
    fn object_store_cache_identity_is_stable_and_generation_scoped() {
        let first: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let first_id = store_id(&first);
        assert_eq!(store_id(&first), first_id);
        assert_eq!(store_id(&Arc::clone(&first)), first_id);

        let second: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        assert_ne!(store_id(&second), first_id);
        let weak = Arc::downgrade(&first);
        drop(first);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn task_reads_keep_bound_containers_and_share_unbound_session_resources() {
        let task = TaskContext::default();
        let runtime = task.runtime_env();
        let stores = ExecutionStores::default();
        let first = ObjectStoreUrl::parse("abfss://one@account.dfs.core.windows.net").unwrap();
        let second = ObjectStoreUrl::parse("abfss://two@account.dfs.core.windows.net").unwrap();
        let a: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let b: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        runtime.register_object_store(first.as_ref(), a.clone());
        stores.resolve(&runtime, &first).unwrap();
        // The default registry ignores userinfo. The task must preserve both bindings.
        runtime.register_object_store(second.as_ref(), b.clone());
        stores.resolve(&runtime, &second).unwrap();
        let scoped = stores.bind_task(task).runtime_env();
        let path = Url::parse("abfss://one@account.dfs.core.windows.net/x.csv").unwrap();
        assert!(Arc::ptr_eq(
            &scoped.object_store_registry.get_store(&path).unwrap(),
            &a
        ));
        assert!(Arc::ptr_eq(&scoped.object_store(&second).unwrap(), &b));
        let other = Url::parse("memory://other/").unwrap();
        runtime.register_object_store(&other, b.clone());
        assert!(Arc::ptr_eq(
            &scoped.object_store_registry.get_store(&other).unwrap(),
            &b
        ));
        assert!(Arc::ptr_eq(&runtime.cache_manager, &scoped.cache_manager));
        assert!(Arc::ptr_eq(&runtime.memory_pool, &scoped.memory_pool));
    }

    #[test]
    fn eager_runtime_sees_bindings_discovered_during_physical_planning() {
        let session = RuntimeEnv::default();
        let origin = ObjectStoreUrl::parse("memory://bucket").unwrap();
        let stores = ExecutionStores::default();
        let eager = stores.bind_runtime(&session);
        let a: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let b: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        session.register_object_store(origin.as_ref(), a.clone());
        stores.resolve(&eager, &origin).unwrap();
        session.register_object_store(origin.as_ref(), b.clone());
        assert!(Arc::ptr_eq(&eager.object_store(&origin).unwrap(), &a));
        assert!(Arc::ptr_eq(&session.object_store(&origin).unwrap(), &b));
    }

    #[test]
    fn replacing_a_store_only_affects_later_executions() {
        let runtime = RuntimeEnv::default();
        let origin = ObjectStoreUrl::parse("memory://bucket").unwrap();
        let a: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let b: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let first = ExecutionStores::default();
        runtime.register_object_store(origin.as_ref(), a.clone());
        let bound = first.resolve(&runtime, &origin).unwrap();
        runtime.register_object_store(origin.as_ref(), b.clone());
        assert!(Arc::ptr_eq(&first.resolve(&runtime, &origin).unwrap(), &a));
        let second = ExecutionStores::default();
        assert!(Arc::ptr_eq(&second.resolve(&runtime, &origin).unwrap(), &b));
        let weak = Arc::downgrade(&a);
        drop(a);
        drop(first);
        assert!(weak.upgrade().is_some());
        drop(bound);
        assert!(weak.upgrade().is_none());
    }
}
