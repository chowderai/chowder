use super::*;

pub(super) struct CatalogHandle {
    pub(super) env: Env<heed::WithoutTls>,
    pub(super) entries: Database<Bytes, Bytes>,
    pub(super) inline: Database<Bytes, Bytes>,
    pub(super) recency: Database<Bytes, Bytes>,
    pub(super) meta: Database<Bytes, Bytes>,
    pub(super) last_error: Arc<Mutex<Option<String>>>,
    pub(super) pending_touches: Mutex<HashMap<EntryKey, u64>>,
}

static CATALOGS: LazyLock<Mutex<HashMap<PathBuf, Weak<CatalogHandle>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

fn map_size() -> usize {
    if usize::BITS >= 64 {
        MAP_SIZE_64
    } else {
        MAP_SIZE_32
    }
}

pub(super) fn open_catalog(
    root: &Path,
    initial_budget: Option<u64>,
) -> Result<Arc<CatalogHandle>, String> {
    let root = root.to_path_buf();
    let catalog_dir = root.join("catalog");
    fs::create_dir_all(&catalog_dir).map_err(|error| {
        format!(
            "create catalog directory {}: {error}",
            catalog_dir.display()
        )
    })?;
    let canonical_catalog_dir = catalog_dir.canonicalize().map_err(|error| {
        format!(
            "canonicalize LMDB catalog {}: {error}",
            catalog_dir.display()
        )
    })?;
    // heed rejects a reopen while the last Env is between Arc strong-count zero and EnvInner::drop.
    // Serialize our opens per root and wait for that exact closing event instead of permanently
    // disabling the newly constructed Engine.
    let mut catalogs = loop {
        let mut catalogs = CATALOGS.lock().unwrap_or_else(|error| error.into_inner());
        catalogs.retain(|_, handle| handle.strong_count() > 0);
        if let Some(handle) = catalogs.get(&root).and_then(Weak::upgrade) {
            return Ok(handle);
        }
        if let Some(closing) = env_closing_event(&canonical_catalog_dir) {
            drop(catalogs);
            closing.wait();
            continue;
        }
        break catalogs;
    };
    // SAFETY: the LMDB files live in a Chowder-owned directory and are never mutated except through
    // this shared heed environment. External payload deletion never touches the catalog mapping.
    // Reader slots belong to transactions, not OS threads. Workers may exit concurrently with the
    // last catalog owner: LMDB's default pthread destructor can otherwise touch an unmapped reader
    // table after environment close. Transaction borrows keep the environment alive until release.
    let env = unsafe {
        EnvOpenOptions::new()
            .read_txn_without_tls()
            .map_size(map_size())
            .max_dbs(4)
            .open(&catalog_dir)
            .map_err(|error| format!("open LMDB catalog {}: {error}", catalog_dir.display()))?
    };
    let mut txn = env
        .write_txn()
        .map_err(|error| format!("begin catalog initialization: {error}"))?;
    let entries = env
        .create_database(&mut txn, Some("entries"))
        .map_err(|error| format!("open entries database: {error}"))?;
    let inline = env
        .create_database(&mut txn, Some("inline"))
        .map_err(|error| format!("open inline database: {error}"))?;
    let recency = env
        .create_database(&mut txn, Some("recency"))
        .map_err(|error| format!("open recency database: {error}"))?;
    let meta = env
        .create_database(&mut txn, Some("meta"))
        .map_err(|error| format!("open metadata database: {error}"))?;
    let layout_version = get_u64(meta, &txn, META_CATALOG_LAYOUT)
        .map_err(|error| format!("read catalog layout version: {error}"))?;
    let key_version = get_u64(meta, &txn, META_KEY_FORMAT)
        .map_err(|error| format!("read key format version: {error}"))?;
    let has_entries = {
        let mut iterator = entries
            .iter(&txn)
            .map_err(|error| format!("inspect catalog entries: {error}"))?;
        iterator
            .next()
            .transpose()
            .map_err(|error| format!("inspect catalog entry: {error}"))?
            .is_some()
    };
    let incompatible = layout_version.is_some_and(|version| version != CATALOG_LAYOUT_VERSION)
        || key_version.is_some_and(|version| version != KEY_FORMAT_VERSION as u64)
        // An unversioned non-empty catalog predates the explicit key/layout contract. Refuse it
        // non-destructively: a brand-new empty catalog is the only safe in-place initialization.
        || (has_entries && (layout_version.is_none() || key_version.is_none()));
    if incompatible {
        return Err(format!(
            "incompatible result-cache catalog at {}; clear or migrate it explicitly",
            root.display()
        ));
    }
    put_u64(meta, &mut txn, META_CATALOG_LAYOUT, CATALOG_LAYOUT_VERSION)
        .map_err(|error| format!("write catalog layout version: {error}"))?;
    put_u64(meta, &mut txn, META_KEY_FORMAT, KEY_FORMAT_VERSION as u64)
        .map_err(|error| format!("write key format version: {error}"))?;
    match meta
        .get(&txn, META_ACCOUNTING)
        .map_err(|error| error.to_string())?
    {
        Some(encoded) => {
            let _: CatalogCounters = serde_json::from_slice(encoded)
                .map_err(|error| format!("decode result-cache accounting: {error}"))?;
        }
        None => {
            let counters = compute_accounting(entries, &txn)?;
            put_accounting(meta, &mut txn, &counters)?;
        }
    }
    if meta
        .get(&txn, META_BUDGET)
        .map_err(|error| error.to_string())?
        .is_none()
    {
        let encoded = initial_budget.unwrap_or(u64::MAX).to_le_bytes();
        meta.put(&mut txn, META_BUDGET, encoded.as_slice())
            .map_err(|error| error.to_string())?;
    }
    txn.commit().map_err(|error| error.to_string())?;
    let handle = Arc::new(CatalogHandle {
        env,
        entries,
        inline,
        recency,
        meta,
        last_error: Arc::new(Mutex::new(None)),
        pending_touches: Mutex::new(HashMap::new()),
    });
    catalogs.insert(root.clone(), Arc::downgrade(&handle));
    drop(catalogs);
    cleanup_stale_files(&root, &handle, ORPHAN_GRACE);
    Ok(handle)
}
