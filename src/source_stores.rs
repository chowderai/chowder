//! A validator is meaningful only within the store that supplied it.
//! Bind clients per execution, never on a reusable logical plan. Derive cache
//! identities from the actual client, before applying per-read adapters.
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, Weak};

use datafusion::catalog::Session;
use datafusion::common::Result;
use datafusion::execution::object_store::ObjectStoreUrl;
use datafusion::execution::runtime_env::RuntimeEnv;
use object_store::ObjectStore;

#[derive(Default)]
pub(crate) struct ExecutionStores(Mutex<HashMap<ObjectStoreUrl, Arc<dyn ObjectStore>>>);

impl ExecutionStores {
    /// The registry lookup only clones a registered client. No lock spans a storage request.
    pub(crate) fn resolve(
        &self,
        runtime: &RuntimeEnv,
        origin: &ObjectStoreUrl,
    ) -> Result<Arc<dyn ObjectStore>> {
        let mut stores = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(store) = stores.get(origin) {
            return Ok(Arc::clone(store));
        }
        let store = runtime.object_store(origin)?;
        stores.insert(origin.clone(), Arc::clone(&store));
        Ok(store)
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
