use super::*;

impl ResultCacheCore {
    #[cfg(test)]
    pub(crate) fn get_inline(&self, codec: &str, raw_key: &EntryKey) -> Option<Vec<u8>> {
        self.get_many_inline(codec, &[raw_key]).pop().flatten()
    }

    #[cfg(test)]
    pub(crate) fn get_many_inline(
        &self,
        codec: &str,
        raw_keys: &[&EntryKey],
    ) -> Vec<Option<Vec<u8>>> {
        self.get_many_inline_observed(codec, raw_keys)
            .into_iter()
            .map(|hit| hit.map(|hit| hit.value))
            .collect()
    }

    pub(crate) fn get_many_inline_observed(
        &self,
        codec: &str,
        raw_keys: &[&EntryKey],
    ) -> Vec<Option<InlineHit>> {
        self.get_many_for_kind(ResultKind::Ai, codec, raw_keys)
    }

    fn get_many_for_kind(
        &self,
        kind: ResultKind,
        codec: &str,
        raw_keys: &[&EntryKey],
    ) -> Vec<Option<InlineHit>> {
        let Some(handle) = &self.handle else {
            return vec![None; raw_keys.len()];
        };
        let outcome = (|| -> Result<InlineReadProbe, String> {
            let txn = handle.env.read_txn().map_err(|error| error.to_string())?;
            let mut diagnostic = None;
            let mut candidates = Vec::with_capacity(raw_keys.len());
            for raw_key in raw_keys {
                let key = **raw_key;
                let Some(encoded) = handle
                    .entries
                    .get(&txn, &key)
                    .map_err(|error| error.to_string())?
                else {
                    candidates.push(None);
                    continue;
                };
                let observed_descriptor = encoded.to_vec();
                let entry = match classify_entry(encoded, kind, codec, Placement::Inline) {
                    EntryVerdict::Compatible(entry) => entry,
                    EntryVerdict::Stale => {
                        candidates.push(None);
                        continue;
                    }
                    EntryVerdict::Corrupt(error) => {
                        diagnostic.get_or_insert(error);
                        candidates.push(None);
                        continue;
                    }
                };
                let value = handle
                    .inline
                    .get(&txn, &key)
                    .map_err(|error| error.to_string())?
                    .map(ToOwned::to_owned);
                candidates.push(Some(InlineCandidate {
                    key,
                    value,
                    payload_bytes: entry.payload_bytes,
                    payload_checksum: entry.payload_checksum,
                    observed_descriptor,
                }));
            }
            Ok((candidates, diagnostic))
        })();
        match outcome {
            Ok((candidates, mut diagnostic)) => {
                // Hash after closing the LMDB read transaction. Integrity remains mandatory, but
                // a large batch of embedding hits cannot pin old LMDB pages while hashing bytes
                // already copied into process-owned buffers.
                let mut invalid = Vec::new();
                let mut touched = Vec::new();
                let values = candidates
                    .into_iter()
                    .map(|candidate| {
                        let candidate = candidate?;
                        let valid = candidate.value.as_ref().is_some_and(|value| {
                            value.len() as u64 == candidate.payload_bytes
                                && crate::content_hash::sha256_hex(value)
                                    == candidate.payload_checksum
                        });
                        if !valid {
                            diagnostic.get_or_insert_with(|| {
                                "inline result-cache payload does not match its descriptor"
                                    .to_string()
                            });
                            invalid.push(ObservedEntry {
                                key: candidate.key,
                                descriptor: candidate.observed_descriptor,
                            });
                            return None;
                        }
                        touched.push(candidate.key);
                        Some(InlineHit {
                            value: candidate.value.expect("validated present inline payload"),
                            observed_descriptor: candidate.observed_descriptor,
                        })
                    })
                    .collect();
                self.retire_observed(&invalid);
                self.record_touches(&touched);
                if let Some(error) = diagnostic {
                    self.record_error(error);
                }
                values
            }
            Err(error) => {
                self.record_error(error);
                vec![None; raw_keys.len()]
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn put_inline(&self, codec: &str, raw_key: &EntryKey, value: &[u8]) {
        self.put_many_inline(codec, &[(raw_key, value)]);
    }

    pub(crate) fn put_many_inline(&self, codec: &str, values: &[(&EntryKey, &[u8])]) {
        self.put_many_for_kind(ResultKind::Ai, codec, values);
    }

    pub(crate) fn retire_inline_many(&self, hits: &[(EntryKey, Vec<u8>)]) {
        let observed: Vec<_> = hits
            .iter()
            .map(|(key, descriptor)| ObservedEntry {
                key: *key,
                descriptor: descriptor.clone(),
            })
            .collect();
        self.retire_observed(&observed);
    }

    fn put_many_for_kind(&self, kind: ResultKind, codec: &str, values: &[(&EntryKey, &[u8])]) {
        if values.is_empty() {
            return;
        }
        let Some(handle) = &self.handle else { return };
        let result = (|| -> Result<Vec<PathBuf>, String> {
            let mut txn = handle.env.write_txn().map_err(|error| error.to_string())?;
            let mut unlinks = Vec::new();
            self.flush_pending_touches_in_txn(handle, &mut txn)?;
            let budget = budget_in_txn(handle, &txn)?;
            let mut protected = HashMap::<EntryKey, u64>::new();
            let mut protected_bytes = 0u64;
            for (raw_key, value) in values {
                let key = **raw_key;
                let payload_bytes = value.len() as u64;
                let previous = protected.get(&key).copied().unwrap_or(0);
                let retained_without_key = protected_bytes.saturating_sub(previous);
                if budget.is_some_and(|budget| {
                    payload_bytes > budget
                        || retained_without_key.saturating_add(payload_bytes) > budget
                }) {
                    continue;
                }
                self.remove_entry_in_txn(handle, &mut txn, &key, &mut unlinks)?;
                protected.remove(&key);
                protected_bytes = retained_without_key;
                if !self.make_room_for_incoming_in_txn(
                    handle,
                    &mut txn,
                    payload_bytes,
                    &protected,
                    &mut unlinks,
                )? {
                    return Err(
                        "result-cache budget could not retain an individually fitting inline value"
                            .to_string(),
                    );
                }
                let now = now_ms();
                let entry = Entry {
                    entry_format_version: ENTRY_FORMAT_VERSION,
                    kind,
                    codec: codec.to_string(),
                    storage: Storage::Inline,
                    payload_bytes,
                    payload_checksum: crate::content_hash::sha256_hex(value),
                    created_ms: now,
                    accessed_ms: now,
                };
                handle
                    .inline
                    .put(&mut txn, &key, value)
                    .map_err(|error| error.to_string())?;
                self.put_descriptor_in_txn(handle, &mut txn, &key, &entry)?;
                protected.insert(key, payload_bytes);
                protected_bytes = protected_bytes.saturating_add(payload_bytes);
            }
            txn.commit().map_err(|error| error.to_string())?;
            Ok(unlinks)
        })();
        match result {
            Ok(unlinks) => unlink_after_commit(unlinks),
            Err(error) => self.record_error(error),
        }
    }

    fn hint_key(namespace: &str, identity: &str) -> [u8; 32] {
        framed_key(
            b"locator-hint",
            &[namespace.as_bytes(), identity.as_bytes()],
        )
    }

    pub(super) fn get_hint(&self, namespace: &str, identity: &str) -> Option<String> {
        let key = Self::hint_key(namespace, identity);
        let hit = self
            .get_many_for_kind(ResultKind::Metadata, METADATA_UTF8_CODEC, &[&key])
            .pop()
            .flatten()?;
        match String::from_utf8(hit.value) {
            Ok(value) => Some(value),
            Err(_) => {
                self.retire_observed(&[ObservedEntry {
                    key,
                    descriptor: hit.observed_descriptor,
                }]);
                None
            }
        }
    }

    pub(super) fn put_hint(&self, namespace: &str, identity: &str, value: &str) {
        let key = Self::hint_key(namespace, identity);
        self.put_many_for_kind(
            ResultKind::Metadata,
            METADATA_UTF8_CODEC,
            &[(&key, value.as_bytes())],
        );
    }
}
