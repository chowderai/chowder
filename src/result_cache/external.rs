use super::*;

impl ResultCacheCore {
    pub(super) fn external_identity(
        namespace: Option<&str>,
        version: u32,
        digest: &str,
    ) -> Option<(ResultKind, EntryKey)> {
        let kind = ResultKind::from_external_namespace(namespace)?;
        let namespace = namespace.unwrap_or("document");
        let key = framed_key(
            b"arrow-ipc",
            &[
                namespace.as_bytes(),
                &version.to_le_bytes(),
                digest.as_bytes(),
            ],
        );
        Some((kind, key))
    }

    #[cfg(test)]
    pub(super) fn staging_path(
        &self,
        namespace: Option<&str>,
        version: u32,
        digest: &str,
    ) -> PathBuf {
        let (_, key) = Self::external_identity(namespace, version, digest).unwrap();
        let hex = crate::content_hash::lower_hex(&key);
        self.root
            .join("staging")
            .join(format!("{}.arrow", &hex[..32]))
    }

    pub(crate) fn lookup_external(
        &self,
        namespace: Option<&str>,
        version: u32,
        digest: &str,
    ) -> Option<(PathBuf, u64, String, String)> {
        let handle = self.handle.as_ref()?;
        let Some((kind, key)) = Self::external_identity(namespace, version, digest) else {
            self.record_error("unknown external result-cache namespace");
            return None;
        };
        let outcome = (|| -> Result<Option<ExternalDescriptor>, String> {
            let txn = handle.env.read_txn().map_err(|error| error.to_string())?;
            let Some(encoded) = handle
                .entries
                .get(&txn, &key)
                .map_err(|error| error.to_string())?
            else {
                return Ok(None);
            };
            let entry =
                match classify_entry(encoded, kind, ARROW_IPC_STREAM_CODEC, Placement::External) {
                    EntryVerdict::Compatible(entry) => entry,
                    EntryVerdict::Stale => return Ok(None),
                    EntryVerdict::Corrupt(error) => return Err(error),
                };
            let Storage::External { relative_path } = &entry.storage else {
                unreachable!("external classification already checked placement")
            };
            let path = entry
                .external_path(&self.root)
                .ok_or_else(|| "invalid external result-cache locator".to_string())?;
            Ok(Some((
                path,
                entry.payload_bytes,
                entry.payload_checksum.clone(),
                relative_path.clone(),
            )))
        })();
        match outcome {
            Ok(Some((path, expected_bytes, checksum, locator))) => {
                match fs::symlink_metadata(&path) {
                    Ok(metadata) if metadata.is_file() && metadata.len() == expected_bytes => {
                        self.record_touches(&[key]);
                        Some((path, expected_bytes, checksum, locator))
                    }
                    Ok(_) => {
                        self.retire_external_if_locator(namespace, version, digest, &locator);
                        None
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                        self.retire_external_if_locator(namespace, version, digest, &locator);
                        None
                    }
                    Err(error) => {
                        self.record_error(format!("inspect external result payload: {error}"));
                        None
                    }
                }
            }
            Ok(None) => None,
            Err(error) => {
                self.record_error(error);
                None
            }
        }
    }

    pub(crate) fn retire_external_if_locator(
        &self,
        namespace: Option<&str>,
        version: u32,
        digest: &str,
        expected_locator: &str,
    ) {
        let Some((_, key)) = Self::external_identity(namespace, version, digest) else {
            self.record_error("unknown external result-cache namespace");
            return;
        };
        let Some(handle) = &self.handle else { return };
        let observed = (|| -> Result<Option<ObservedEntry>, String> {
            let txn = handle.env.read_txn().map_err(|error| error.to_string())?;
            let Some(encoded) = handle
                .entries
                .get(&txn, &key)
                .map_err(|error| error.to_string())?
            else {
                return Ok(None);
            };
            let EntryVerdict::Compatible(entry) = decode_entry(encoded) else {
                return Ok(None);
            };
            let Storage::External { relative_path } = entry.storage else {
                return Ok(None);
            };
            Ok((relative_path == expected_locator).then(|| ObservedEntry {
                key,
                descriptor: encoded.to_vec(),
            }))
        })();
        match observed {
            Ok(Some(observed)) => self.retire_observed(&[observed]),
            Ok(None) => {}
            Err(error) => self.record_error(error),
        }
    }

    pub(crate) fn register_external(
        &self,
        namespace: Option<&str>,
        version: u32,
        digest: &str,
        path: &Path,
        payload_bytes: u64,
        payload_checksum: &str,
    ) -> bool {
        let Some(handle) = &self.handle else {
            return false;
        };
        let Some((kind, key)) = Self::external_identity(namespace, version, digest) else {
            self.record_error("unknown external result-cache namespace");
            return false;
        };
        let staging_dir = self.root.join("staging");
        let owned_parent = path.parent().and_then(|parent| parent.canonicalize().ok());
        let canonical_staging = staging_dir.canonicalize().ok();
        if owned_parent != canonical_staging {
            self.record_error("external result staging path is not cache-owned");
            return false;
        }
        let Some(publication_id) = staging_publication_id(path) else {
            self.record_error("external result staging name is invalid");
            return false;
        };
        if !crate::content_hash::is_sha256_hex(payload_checksum) {
            self.record_error("external result payload checksum is invalid");
            return false;
        }
        match fs::symlink_metadata(path) {
            Ok(metadata) if metadata.is_file() && metadata.len() == payload_bytes => {}
            Ok(_) => return false,
            Err(error) => {
                self.record_error(error.to_string());
                return false;
            }
        }
        let oversized = (|| -> Result<bool, String> {
            let txn = handle.env.read_txn().map_err(|error| error.to_string())?;
            Ok(budget_in_txn(handle, &txn)?.is_some_and(|budget| payload_bytes > budget))
        })();
        match oversized {
            Ok(true) => {
                let _ = fs::remove_file(path);
                return false;
            }
            Ok(false) => {}
            Err(error) => {
                self.record_error(error);
                return false;
            }
        }
        let key_hex = crate::content_hash::lower_hex(&key);
        let published = self
            .root
            .join("blobs")
            .join("v1")
            .join(&key_hex[..2])
            .join(format!(
                "{key_hex}-{payload_checksum}-{publication_id}.arrow"
            ));
        if let Some(parent) = published.parent() {
            if let Err(error) = fs::create_dir_all(parent) {
                self.record_error(error.to_string());
                return false;
            }
            if parent.canonicalize().ok().as_deref() != Some(parent) {
                self.record_error("external result blob directory is not cache-owned");
                return false;
            }
        }
        let publication_created = match publish_immutable(path, &published) {
            Ok(created) => created,
            Err(error) => {
                self.record_error(error.to_string());
                return false;
            }
        };
        let relative_path = match published.strip_prefix(&self.root) {
            Ok(relative) => relative.to_string_lossy().into_owned(),
            Err(_) => return false,
        };
        let outcome = (|| -> Result<(bool, Vec<PathBuf>), String> {
            let mut txn = handle.env.write_txn().map_err(|error| error.to_string())?;
            self.flush_pending_touches_in_txn(handle, &mut txn)?;
            let budget = budget_in_txn(handle, &txn)?;
            if budget.is_some_and(|budget| payload_bytes > budget) {
                return Ok((false, Vec::new()));
            }
            let mut unlinks = Vec::new();
            self.remove_entry_in_txn(handle, &mut txn, &key, &mut unlinks)?;
            if !self.make_room_for_incoming_in_txn(
                handle,
                &mut txn,
                payload_bytes,
                &HashMap::new(),
                &mut unlinks,
            )? {
                return Err(
                    "result-cache budget could not retain an individually fitting external value"
                        .to_string(),
                );
            }
            // An idempotent retry can select the exact same immutable locator. Replacing its
            // descriptor must not unlink the replacement's payload after commit.
            unlinks.retain(|candidate| candidate != &published);
            let now = now_ms();
            let entry = Entry {
                entry_format_version: ENTRY_FORMAT_VERSION,
                kind,
                codec: ARROW_IPC_STREAM_CODEC.to_string(),
                storage: Storage::External { relative_path },
                payload_bytes,
                payload_checksum: payload_checksum.to_string(),
                created_ms: now,
                accessed_ms: now,
            };
            self.put_descriptor_in_txn(handle, &mut txn, &key, &entry)?;
            let retained = handle
                .entries
                .get(&txn, &key)
                .map_err(|error| error.to_string())?
                .is_some();
            txn.commit().map_err(|error| error.to_string())?;
            Ok((retained, unlinks))
        })();
        match outcome {
            Ok((retained, unlinks)) => {
                unlink_after_commit(unlinks);
                if !retained && publication_created {
                    let _ = fs::remove_file(&published);
                }
                retained
            }
            Err(error) => {
                if publication_created {
                    let _ = fs::remove_file(&published);
                }
                self.record_error(error);
                false
            }
        }
    }
}

pub(super) fn safe_relative_path(value: &str) -> Option<PathBuf> {
    let path = Path::new(value);
    if path.is_absolute()
        || path
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
    {
        return None;
    }
    Some(path.to_path_buf())
}

fn external_path_from_any_descriptor(encoded: &[u8], root: &Path) -> Option<PathBuf> {
    let value = serde_json::from_slice::<serde_json::Value>(encoded).ok()?;
    let storage = value.get("storage")?.as_object()?;
    if storage.get("type")?.as_str()? != "external" {
        return None;
    }
    let relative = storage.get("relative_path")?.as_str()?;
    safe_relative_path(relative).map(|relative| root.join(relative))
}

pub(super) fn unlink_after_commit(paths: Vec<PathBuf>) {
    for path in paths {
        let _ = fs::remove_file(path);
    }
}

pub(super) fn unlink_with_failures(paths: Vec<PathBuf>) -> Vec<String> {
    let mut failures = Vec::new();
    for path in paths {
        if let Err(error) = fs::remove_file(&path) {
            if error.kind() != std::io::ErrorKind::NotFound {
                failures.push(format!("{}: {error}", path.display()));
            }
        }
    }
    failures
}

pub(super) fn staging_publication_id(path: &Path) -> Option<&str> {
    if path.extension()?.to_str()? != "arrow" {
        return None;
    }
    let stem = path.file_stem()?.to_str()?;
    (stem.len() == 32 && stem.bytes().all(|byte| byte.is_ascii_hexdigit())).then_some(stem)
}

/// Returns `true` when this call created the locator and `false` for an identical retry.
pub(super) fn publish_immutable(staging: &Path, published: &Path) -> std::io::Result<bool> {
    publish_immutable_with(staging, published, |source, destination| {
        fs::hard_link(source, destination)
    })
}

pub(super) fn publish_immutable_with(
    staging: &Path,
    published: &Path,
    hard_link: impl FnOnce(&Path, &Path) -> std::io::Result<()>,
) -> std::io::Result<bool> {
    // Publication IDs are unique per producer, so an existing destination is only possible if a
    // caller retries the same completed staging object. Never overwrite an immutable locator: a
    // live reader may still hold it after the catalog has advanced to another generation.
    // A hard link is an atomic create-if-absent operation on the cache's one filesystem. Unlike a
    // preflight existence check followed by rename, it cannot race into replacing a live immutable
    // generation. The staging name is removed only after the published name exists.
    match hard_link(staging, published) {
        Ok(()) => {
            fs::remove_file(staging)?;
            Ok(true)
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            if identical_regular_files(staging, published)? {
                fs::remove_file(staging)?;
                Ok(false)
            } else {
                Err(std::io::Error::new(
                    std::io::ErrorKind::AlreadyExists,
                    "result-cache publication locator collision",
                ))
            }
        }
        Err(_) => {
            // Some otherwise-valid local cache filesystems do not implement hard links. The
            // catalog is still the visibility gate, so a create-new copy may be incomplete only as
            // an unreferenced orphan after a crash; it can never become a partial cache hit.
            let mut source = fs::File::open(staging)?;
            let mut destination = match fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(published)
            {
                Ok(destination) => destination,
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                    if identical_regular_files(staging, published)? {
                        fs::remove_file(staging)?;
                        return Ok(false);
                    }
                    return Err(error);
                }
                Err(error) => return Err(error),
            };
            if let Err(error) =
                io::copy(&mut source, &mut destination).and_then(|_| destination.sync_all())
            {
                drop(destination);
                let _ = fs::remove_file(published);
                return Err(error);
            }
            drop(destination);
            fs::remove_file(staging)?;
            Ok(true)
        }
    }
}

fn identical_regular_files(left: &Path, right: &Path) -> io::Result<bool> {
    let left_metadata = fs::symlink_metadata(left)?;
    let right_metadata = fs::symlink_metadata(right)?;
    Ok(left_metadata.is_file()
        && right_metadata.is_file()
        && left_metadata.len() == right_metadata.len()
        && crate::content_hash::sha256_file(left)? == crate::content_hash::sha256_file(right)?)
}

fn live_external_paths(root: &Path, handle: &CatalogHandle) -> Result<HashSet<PathBuf>, String> {
    let txn = handle.env.read_txn().map_err(|error| error.to_string())?;
    let mut paths = HashSet::new();
    for result in handle
        .entries
        .iter(&txn)
        .map_err(|error| error.to_string())?
    {
        let (_, encoded) = result.map_err(|error| error.to_string())?;
        if let Some(path) = external_path_from_any_descriptor(encoded, root) {
            paths.insert(path);
        }
    }
    Ok(paths)
}

pub(super) fn cleanup_stale_files(root: &Path, handle: &CatalogHandle, grace: Duration) {
    let live_paths = match live_external_paths(root, handle) {
        Ok(paths) => paths,
        Err(error) => {
            // Failure to inspect membership is not proof that any payload is an orphan.
            // Leave both published and staging files untouched and expose the diagnostic
            // through the same catalog status used by ordinary cache operations.
            *handle
                .last_error
                .lock()
                .unwrap_or_else(|poison| poison.into_inner()) =
                Some(format!("skip result-cache orphan cleanup: {error}"));
            return;
        }
    };
    let cutoff = SystemTime::now().checked_sub(grace).unwrap_or(UNIX_EPOCH);
    for directory in [root.join("blobs"), root.join("staging")] {
        visit_files(&directory, |path, metadata| {
            if live_paths.contains(&path) {
                return;
            }
            if metadata.modified().unwrap_or(SystemTime::now()) <= cutoff {
                let _ = fs::remove_file(path);
            }
        });
    }
}

fn visit_files(root: &Path, mut visitor: impl FnMut(PathBuf, fs::Metadata)) {
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        let Ok(entries) = fs::read_dir(directory) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(metadata) = fs::symlink_metadata(&path) else {
                continue;
            };
            if metadata.file_type().is_symlink() {
                continue;
            }
            if metadata.is_dir() {
                pending.push(path);
            } else if metadata.is_file() {
                visitor(path, metadata);
            }
        }
    }
}
