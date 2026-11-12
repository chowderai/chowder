use super::*;

impl ResultCacheCore {
    /// Retire lookup results only if the descriptor observed by that reader is still current.
    /// A concurrent writer may have repaired/replaced the same deterministic key after the read
    /// transaction closed; unconditional deletion would destroy that fresh generation.
    pub(super) fn retire_observed(&self, observed: &[ObservedEntry]) {
        if observed.is_empty() {
            return;
        }
        let Some(handle) = &self.handle else { return };
        let result = (|| -> Result<Vec<PathBuf>, String> {
            let mut txn = handle.env.write_txn().map_err(|error| error.to_string())?;
            let mut unlinks = Vec::new();
            for candidate in observed {
                let current = handle
                    .entries
                    .get(&txn, &candidate.key)
                    .map_err(|error| error.to_string())?;
                if current == Some(candidate.descriptor.as_slice()) {
                    self.remove_entry_in_txn(handle, &mut txn, &candidate.key, &mut unlinks)?;
                }
            }
            txn.commit().map_err(|error| error.to_string())?;
            Ok(unlinks)
        })();
        match result {
            Ok(unlinks) => unlink_after_commit(unlinks),
            Err(error) => self.record_error(error),
        }
    }

    /// Record recency in process memory. Most hits remain read-only and piggyback on a later cache
    /// write. A read-heavy workload flushes one coarse batch when the bounded map fills, so hot AI
    /// values cannot remain permanently indistinguishable from never-read entries.
    pub(super) fn record_touches(&self, keys: &[EntryKey]) {
        let Some(handle) = &self.handle else { return };
        let mut touches = handle
            .pending_touches
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let now = now_ms();
        for key in keys {
            if let Some(touched) = touches.get_mut(key) {
                *touched = now;
            } else if touches.len() < MAX_PENDING_TOUCHES {
                touches.insert(*key, now);
            }
        }
        let should_flush = touches.len() >= MAX_PENDING_TOUCHES;
        drop(touches);
        if should_flush {
            self.flush_pending_touches();
        }
    }

    pub(super) fn flush_pending_touches(&self) {
        let Some(handle) = &self.handle else { return };
        let result = (|| -> Result<(), String> {
            let mut txn = handle.env.write_txn().map_err(|error| error.to_string())?;
            self.flush_pending_touches_in_txn(handle, &mut txn)?;
            txn.commit().map_err(|error| error.to_string())
        })();
        if let Err(error) = result {
            self.record_error(error);
        }
    }

    pub(super) fn flush_pending_touches_in_txn(
        &self,
        handle: &CatalogHandle,
        txn: &mut heed::RwTxn<'_>,
    ) -> Result<(), String> {
        let touches = std::mem::take(
            &mut *handle
                .pending_touches
                .lock()
                .unwrap_or_else(|poison| poison.into_inner()),
        );
        for (key, touched_ms) in touches {
            let Some(encoded) = handle
                .entries
                .get(txn, &key)
                .map_err(|error| error.to_string())?
                .map(ToOwned::to_owned)
            else {
                continue;
            };
            let EntryVerdict::Compatible(mut entry) = decode_entry(&encoded) else {
                continue;
            };
            handle
                .recency
                .delete(txn, &recency_key(entry.accessed_ms, &key))
                .map_err(|error| error.to_string())?;
            entry.accessed_ms = entry.accessed_ms.max(touched_ms);
            let encoded = serde_json::to_vec(&entry).map_err(|error| error.to_string())?;
            handle
                .entries
                .put(txn, &key, &encoded)
                .map_err(|error| error.to_string())?;
            handle
                .recency
                .put(txn, &recency_key(entry.accessed_ms, &key), &[])
                .map_err(|error| error.to_string())?;
        }
        Ok(())
    }

    pub(super) fn put_descriptor_in_txn(
        &self,
        handle: &CatalogHandle,
        txn: &mut heed::RwTxn<'_>,
        key: &[u8; 32],
        entry: &Entry,
    ) -> Result<(), String> {
        let encoded = serde_json::to_vec(entry).map_err(|error| error.to_string())?;
        handle
            .entries
            .put(txn, key, &encoded)
            .map_err(|error| error.to_string())?;
        handle
            .recency
            .put(txn, &recency_key(entry.accessed_ms, key), &[])
            .map_err(|error| error.to_string())?;
        let mut counters = accounting_in_txn(handle, txn)?;
        counters.add(entry);
        put_accounting(handle.meta, txn, &counters)
    }

    pub(super) fn remove_entry_in_txn(
        &self,
        handle: &CatalogHandle,
        txn: &mut heed::RwTxn<'_>,
        key: &[u8; 32],
        unlinks: &mut Vec<PathBuf>,
    ) -> Result<(), String> {
        let Some(encoded) = handle
            .entries
            .get(txn, key)
            .map_err(|error| error.to_string())?
            .map(ToOwned::to_owned)
        else {
            return Ok(());
        };
        let Ok(entry) = serde_json::from_slice::<Entry>(&encoded) else {
            // Recovery path for an undecodable descriptor: no typed metadata is trustworthy, so
            // remove every same-key record and repair aggregate accounting from valid entries.
            handle
                .entries
                .delete(txn, key)
                .map_err(|error| error.to_string())?;
            handle
                .inline
                .delete(txn, key)
                .map_err(|error| error.to_string())?;
            let recency_keys: Vec<Vec<u8>> = handle
                .recency
                .iter(txn)
                .map_err(|error| error.to_string())?
                .filter_map(|result| {
                    let (recency, _) = result.ok()?;
                    (recency.len() == 40 && &recency[8..] == key).then(|| recency.to_vec())
                })
                .collect();
            for recency in recency_keys {
                handle
                    .recency
                    .delete(txn, &recency)
                    .map_err(|error| error.to_string())?;
            }
            return recompute_accounting(handle, txn);
        };
        handle
            .entries
            .delete(txn, key)
            .map_err(|error| error.to_string())?;
        handle
            .recency
            .delete(txn, &recency_key(entry.accessed_ms, key))
            .map_err(|error| error.to_string())?;
        if matches!(entry.storage, Storage::Inline) {
            handle
                .inline
                .delete(txn, key)
                .map_err(|error| error.to_string())?;
        } else if let Some(path) = entry.external_path(&self.root) {
            unlinks.push(path);
        }
        let mut counters = accounting_in_txn(handle, txn)?;
        counters.remove(&entry);
        put_accounting(handle.meta, txn, &counters)
    }

    pub(super) fn enforce_budget_in_txn(
        &self,
        handle: &CatalogHandle,
        txn: &mut heed::RwTxn<'_>,
        unlinks: &mut Vec<PathBuf>,
    ) -> Result<(), String> {
        let Some(budget) = budget_in_txn(handle, txn)? else {
            return Ok(());
        };
        let live = live_bytes_in_txn(handle, txn)?;
        if live <= budget {
            return Ok(());
        }
        let target = budget.saturating_mul(LOW_WATER_NUM) / LOW_WATER_DEN;
        self.evict_to_target_in_txn(handle, txn, target, &HashMap::new(), unlinks)?;
        Ok(())
    }

    pub(super) fn make_room_for_incoming_in_txn(
        &self,
        handle: &CatalogHandle,
        txn: &mut heed::RwTxn<'_>,
        incoming_bytes: u64,
        protected: &HashMap<EntryKey, u64>,
        unlinks: &mut Vec<PathBuf>,
    ) -> Result<bool, String> {
        let Some(budget) = budget_in_txn(handle, txn)? else {
            return Ok(true);
        };
        if incoming_bytes > budget {
            return Ok(false);
        }
        let live = live_bytes_in_txn(handle, txn)?;
        if live.saturating_add(incoming_bytes) <= budget {
            return Ok(true);
        }
        let low_water = budget.saturating_mul(LOW_WATER_NUM) / LOW_WATER_DEN;
        // Headroom is desirable, but never at the cost of rejecting an entry that individually
        // fits. A 95-byte value under a 100-byte budget therefore targets 95, not 90.
        let target_after_admission = low_water.max(incoming_bytes);
        let target_before_admission = target_after_admission.saturating_sub(incoming_bytes);
        let remaining =
            self.evict_to_target_in_txn(handle, txn, target_before_admission, protected, unlinks)?;
        Ok(remaining.saturating_add(incoming_bytes) <= budget)
    }

    fn evict_to_target_in_txn(
        &self,
        handle: &CatalogHandle,
        txn: &mut heed::RwTxn<'_>,
        target: u64,
        protected: &HashMap<EntryKey, u64>,
        unlinks: &mut Vec<PathBuf>,
    ) -> Result<u64, String> {
        let mut live = live_bytes_in_txn(handle, txn)?;
        if live <= target {
            return Ok(live);
        }
        let required = live.saturating_sub(target);
        let mut selected_bytes = 0u64;
        let mut victims = Vec::new();
        for result in handle
            .recency
            .iter(txn)
            .map_err(|error| error.to_string())?
        {
            let (recency, _) = result.map_err(|error| error.to_string())?;
            if recency.len() == 40 {
                let mut key = [0u8; 32];
                key.copy_from_slice(&recency[8..]);
                if protected.contains_key(&key) {
                    continue;
                }
                let payload_bytes = handle
                    .entries
                    .get(txn, &key)
                    .map_err(|error| error.to_string())?
                    .and_then(|encoded| match decode_entry(encoded) {
                        EntryVerdict::Compatible(entry) => Some(entry.payload_bytes),
                        // A process must not evict a descriptor it cannot interpret; it may belong
                        // to a newer Chowder sharing this root. Explicit clear remains the escape
                        // hatch for an operator who intends to remove every generation.
                        EntryVerdict::Stale | EntryVerdict::Corrupt(_) => None,
                    });
                let Some(payload_bytes) = payload_bytes else {
                    continue;
                };
                victims.push(key);
                selected_bytes = selected_bytes.saturating_add(payload_bytes);
                if selected_bytes >= required {
                    break;
                }
            }
        }
        for key in victims {
            self.remove_entry_in_txn(handle, txn, &key, unlinks)?;
        }
        live = live_bytes_in_txn(handle, txn)?;
        Ok(live)
    }

    pub(super) fn snapshot(&self) -> CacheSnapshot {
        let mut snapshot = CacheSnapshot {
            root: self.root.to_string_lossy().into_owned(),
            available: self.handle.is_some(),
            admission: if self.handle.is_some() {
                "enabled"
            } else {
                "disabled"
            },
            requested_budget_bytes: self.requested_budget,
            budget_explicit: self.budget_explicit,
            effective_budget_bytes: None,
            budget_mismatch: false,
            unbounded: self.requested_budget.is_none(),
            live_bytes: 0,
            physical_bytes: None,
            orphan_bytes: None,
            staging_bytes: None,
            inline_bytes: 0,
            external_bytes: 0,
            entries: 0,
            kinds: HashMap::new(),
            last_error: self
                .last_error
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .clone(),
        };
        let Some(handle) = &self.handle else {
            return snapshot;
        };
        let result = (|| -> Result<(), String> {
            let txn = handle.env.read_txn().map_err(|error| error.to_string())?;
            snapshot.effective_budget_bytes = budget_in_txn(handle, &txn)?;
            snapshot.budget_mismatch =
                self.budget_explicit && snapshot.effective_budget_bytes != self.requested_budget;
            snapshot.unbounded = snapshot.effective_budget_bytes.is_none();
            let counters = accounting_in_txn(handle, &txn)?;
            snapshot.live_bytes = counters.live_bytes;
            snapshot.inline_bytes = counters.inline_bytes;
            snapshot.external_bytes = counters.external_bytes;
            snapshot.entries = counters.entries;
            snapshot.kinds = counters.kinds;
            Ok(())
        })();
        if let Err(error) = result {
            snapshot.last_error = Some(error);
        }
        if snapshot.last_error.is_none() {
            snapshot.last_error = self
                .last_error
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .clone();
        }
        snapshot
    }

    pub(crate) fn clear(&self) -> Result<ClearSnapshot, String> {
        let Some(handle) = &self.handle else {
            let error = self
                .last_error
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .clone()
                .unwrap_or_else(|| "result cache is unavailable".to_string());
            return Err(error);
        };
        let result = (|| -> Result<(ClearSnapshot, Vec<PathBuf>), String> {
            let mut txn = handle.env.write_txn().map_err(|error| error.to_string())?;
            let mut cleared = ClearSnapshot::default();
            let mut unlinks = Vec::new();
            for result in handle
                .entries
                .iter(&txn)
                .map_err(|error| error.to_string())?
            {
                let (_, encoded) = result.map_err(|error| error.to_string())?;
                let Ok(entry) = serde_json::from_slice::<Entry>(encoded) else {
                    continue;
                };
                *cleared
                    .bytes_by_kind
                    .entry(entry.kind.label().to_string())
                    .or_default() += entry.payload_bytes;
                cleared.entries += 1;
                if let Some(path) = entry.external_path(&self.root) {
                    unlinks.push(path);
                }
            }
            handle
                .entries
                .clear(&mut txn)
                .map_err(|error| error.to_string())?;
            handle
                .inline
                .clear(&mut txn)
                .map_err(|error| error.to_string())?;
            handle
                .recency
                .clear(&mut txn)
                .map_err(|error| error.to_string())?;
            put_accounting(handle.meta, &mut txn, &CatalogCounters::default())?;
            txn.commit().map_err(|error| error.to_string())?;
            Ok((cleared, unlinks))
        })();
        match result {
            Ok((cleared, unlinks)) => {
                handle
                    .pending_touches
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .clear();
                let unlink_failures = unlink_with_failures(unlinks);
                if unlink_failures.is_empty() {
                    self.clear_error();
                } else {
                    self.record_error(format!(
                        "result-cache membership cleared, but {} payload file(s) could not be unlinked",
                        unlink_failures.len()
                    ));
                }
                Ok(ClearSnapshot {
                    unlink_failures,
                    ..cleared
                })
            }
            Err(error) => {
                self.record_error(error.clone());
                Err(error)
            }
        }
    }
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub(super) struct KindSnapshot {
    pub(super) entries: u64,
    pub(super) bytes: u64,
}

#[derive(Debug, Serialize)]
pub(super) struct CacheSnapshot {
    pub(super) root: String,
    pub(super) available: bool,
    pub(super) admission: &'static str,
    pub(super) requested_budget_bytes: Option<u64>,
    pub(super) budget_explicit: bool,
    pub(super) effective_budget_bytes: Option<u64>,
    pub(super) budget_mismatch: bool,
    pub(super) unbounded: bool,
    pub(super) live_bytes: u64,
    pub(super) physical_bytes: Option<u64>,
    pub(super) orphan_bytes: Option<u64>,
    pub(super) staging_bytes: Option<u64>,
    pub(super) inline_bytes: u64,
    pub(super) external_bytes: u64,
    pub(super) entries: u64,
    pub(super) kinds: HashMap<String, KindSnapshot>,
    pub(super) last_error: Option<String>,
}

#[derive(Debug, Default, Serialize)]
pub(crate) struct ClearSnapshot {
    entries: u64,
    bytes_by_kind: HashMap<String, u64>,
    unlink_failures: Vec<String>,
}
