use super::*;

const TEST_CODEC: &str = "test-bytes-v1";

#[test]
fn catalog_readers_are_transaction_owned() {
    let cache = cache("transaction-owned-readers", None);
    let handle = cache.handle.as_ref().unwrap();
    // Assert the actual LMDB flag, not just a type annotation or a probabilistic crash test.
    #[allow(deprecated)] // Inspection only; production sets the mode through the typed builder.
    let transaction_owned = heed::EnvFlags::NO_TLS;
    assert!(handle
        .env
        .flags()
        .unwrap()
        .unwrap()
        .contains(transaction_owned));
    let first = handle.env.read_txn().unwrap();
    let second = handle.env.read_txn().unwrap();
    assert_eq!(
        get_u64(handle.meta, &first, META_KEY_FORMAT).unwrap(),
        Some(KEY_FORMAT_VERSION as u64)
    );
    assert_eq!(
        get_u64(handle.meta, &second, META_KEY_FORMAT).unwrap(),
        Some(KEY_FORMAT_VERSION as u64)
    );
}

#[test]
fn reader_slots_release_before_worker_exit_and_catalog_reopen() {
    let cache = cache("reader-exit-reopen", None);
    let root = cache.root.clone();
    let hit = key(b"persisted");
    cache.put_inline(TEST_CODEC, &hit, b"value");
    let mut workers = Vec::new();
    for _ in 0..16 {
        let reader = Arc::clone(&cache);
        let (read_done, wait_read) = std::sync::mpsc::channel();
        let (exit, wait_exit) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            assert_eq!(reader.get_inline(TEST_CODEC, &hit), Some(b"value".to_vec()));
            drop(reader);
            read_done.send(()).unwrap();
            // The worker remains alive without keeping a catalog owner or transaction alive.
            let _ = wait_exit.recv();
        });
        workers.push((exit, worker));
        wait_read.recv_timeout(Duration::from_secs(5)).unwrap();
    }
    // Sequential transactions on sixteen still-live threads reuse one slot. Thread-owned slots
    // would remain reserved until thread exit, even after the transactions have been dropped.
    assert_eq!(
        cache.handle.as_ref().unwrap().env.info().number_of_readers,
        1
    );
    let closed = env_closing_event(root.join("catalog")).unwrap();
    drop(cache);
    assert!(closed.wait_timeout(Duration::from_secs(5)));
    let reopened = ResultCacheCore::open(root.clone(), None, false);
    assert_eq!(
        reopened.get_inline(TEST_CODEC, &hit),
        Some(b"value".to_vec())
    );
    drop(reopened);
    for (exit, worker) in workers {
        exit.send(()).unwrap();
        worker.join().unwrap();
    }
    fs::remove_dir_all(root).unwrap();
}

fn key(value: &[u8]) -> EntryKey {
    framed_key(b"result-cache-test", &[value])
}

pub(super) fn cache(tag: &str, budget: Option<u64>) -> Arc<ResultCacheCore> {
    let root = std::env::temp_dir().join(format!(
        "chowder-result-cache-{tag}-{}-{}",
        std::process::id(),
        now_ms()
    ));
    let _ = fs::remove_dir_all(&root);
    let cache = ResultCacheCore::open(root, budget, true);
    assert!(
        cache.handle.is_some(),
        "test cache must open: {:?}",
        cache
            .last_error
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    );
    cache
}

#[test]
fn staged_inline_is_private_and_drop_cannot_remove_a_valid_value() {
    let cache = cache("private-inline-staging", None);
    let key = key(b"same-key");
    let mut first = cache.stage_inline().unwrap();
    assert!(first.append(TEST_CODEC, vec![(key, b"validated".to_vec())]));
    assert!(cache.get_inline(TEST_CODEC, &key).is_none());
    let observer = ResultCacheCore::open(cache.root.clone(), None, false);
    assert!(observer.get_inline(TEST_CODEC, &key).is_none());
    first.publish(&tokio_util::sync::CancellationToken::new());
    let mut failed = cache.stage_inline().unwrap();
    assert!(failed.append(TEST_CODEC, vec![(key, b"unvalidated".to_vec())]));
    drop(failed);
    assert_eq!(
        observer.get_inline(TEST_CODEC, &key),
        Some(b"validated".to_vec())
    );
    assert_eq!(fs::read_dir(cache.root.join("staging")).unwrap().count(), 0);
}

#[test]
fn staged_inline_spills_and_replays_more_than_one_io_buffer() {
    let cache = cache("large-inline-staging", Some(4 * 1024 * 1024));
    let mut staging = cache.stage_inline().unwrap();
    for n in 0u64..1024 {
        assert!(staging.append(TEST_CODEC, vec![(key(&n.to_le_bytes()), vec![42; 1024])]));
    }
    assert!(cache
        .get_inline(TEST_CODEC, &key(&0u64.to_le_bytes()))
        .is_none());
    staging.publish(&tokio_util::sync::CancellationToken::new());
    for n in 0u64..1024 {
        assert_eq!(
            cache.get_inline(TEST_CODEC, &key(&n.to_le_bytes())),
            Some(vec![42; 1024])
        );
    }
    assert_eq!(fs::read_dir(cache.root.join("staging")).unwrap().count(), 0);
}

#[test]
fn staged_inline_obeys_budget_and_cancelled_publication_is_discarded() {
    let cache = cache("bounded-inline-staging", Some(400));
    let mut staging = cache.stage_inline().unwrap();
    for n in 0u64..20 {
        assert!(staging.append(TEST_CODEC, vec![(key(&n.to_le_bytes()), vec![42; 100])]));
    }
    staging.publish(&tokio_util::sync::CancellationToken::new());
    let hits = (0u64..20)
        .filter(|n| {
            cache
                .get_inline(TEST_CODEC, &key(&n.to_le_bytes()))
                .is_some()
        })
        .count();
    assert_eq!(hits, 2); // Budget includes framing, not just the 100-byte payload.
    let mut cancelled = cache.stage_inline().unwrap();
    let cancelled_key = key(b"cancelled");
    assert!(cancelled.append(TEST_CODEC, vec![(cancelled_key, vec![1; 100])]));
    let stopped = tokio_util::sync::CancellationToken::new();
    stopped.cancel();
    cancelled.publish(&stopped);
    assert!(cache.get_inline(TEST_CODEC, &cancelled_key).is_none());
    assert_eq!(fs::read_dir(cache.root.join("staging")).unwrap().count(), 0);
}

fn register_staged(
    cache: &ResultCacheCore,
    namespace: Option<&str>,
    version: u32,
    digest: &str,
    path: &Path,
) -> bool {
    let payload_bytes = fs::metadata(path).unwrap().len();
    let payload_checksum = crate::content_hash::sha256_file(path).unwrap();
    cache.register_external(
        namespace,
        version,
        digest,
        path,
        payload_bytes,
        &payload_checksum,
    )
}

#[test]
fn inline_round_trip_and_budget_eviction() {
    let cache = cache("inline", Some(10));
    let one = key(b"one");
    let two = key(b"two");
    cache.put_inline(TEST_CODEC, &one, b"123456");
    assert_eq!(
        cache.get_inline(TEST_CODEC, &one).as_deref(),
        Some(&b"123456"[..])
    );
    cache.put_inline(TEST_CODEC, &two, b"abcdef");
    assert!(cache.get_inline(TEST_CODEC, &one).is_none());
    assert_eq!(
        cache.get_inline(TEST_CODEC, &two).as_deref(),
        Some(&b"abcdef"[..])
    );
}

#[test]
fn oversized_inline_result_does_not_displace_retained_entries() {
    let cache = cache("oversized-inline", Some(6));
    let small = key(b"small");
    let large = key(b"large");
    cache.put_inline(TEST_CODEC, &small, b"123456");
    cache.put_inline(TEST_CODEC, &large, b"1234567");
    assert_eq!(
        cache.get_inline(TEST_CODEC, &small).as_deref(),
        Some(&b"123456"[..])
    );
    assert!(cache.get_inline(TEST_CODEC, &large).is_none());
}

#[test]
fn low_water_never_evicts_a_new_value_that_individually_fits() {
    let cache = cache("low-water-admission", Some(100));
    let old = key(b"old");
    let incoming = key(b"incoming");
    cache.put_inline(TEST_CODEC, &old, &[1; 10]);
    cache.put_inline(TEST_CODEC, &incoming, &[2; 95]);

    assert!(cache.get_inline(TEST_CODEC, &old).is_none());
    assert_eq!(
        cache.get_inline(TEST_CODEC, &incoming).as_deref(),
        Some(&[2; 95][..])
    );
    assert_eq!(cache.snapshot().live_bytes, 95);
}

#[test]
fn batch_admission_retains_a_deterministic_greedy_subset() {
    let cache = cache("batch-admission", Some(100));
    let first = key(b"first");
    let second = key(b"second");
    let third = key(b"third");
    cache.put_many_inline(
        TEST_CODEC,
        &[
            (&first, &[1; 60][..]),
            (&second, &[2; 50][..]),
            (&third, &[3; 40][..]),
        ],
    );

    assert!(cache.get_inline(TEST_CODEC, &first).is_some());
    assert!(cache.get_inline(TEST_CODEC, &second).is_none());
    assert!(cache.get_inline(TEST_CODEC, &third).is_some());
    assert_eq!(cache.snapshot().live_bytes, 100);
}

#[test]
fn hits_are_read_only_until_recency_piggybacks_on_a_write() {
    let cache = cache("read-only-hit", None);
    let hit = key(b"hit");
    let trigger = key(b"trigger");
    cache.put_inline(TEST_CODEC, &hit, b"value");
    let handle = cache.handle.as_ref().unwrap();
    let accessed = |key: &EntryKey| {
        let txn = handle.env.read_txn().unwrap();
        let encoded = handle.entries.get(&txn, key).unwrap().unwrap();
        match decode_entry(encoded) {
            EntryVerdict::Compatible(entry) => entry.accessed_ms,
            EntryVerdict::Stale | EntryVerdict::Corrupt(_) => panic!("valid descriptor"),
        }
    };
    let inserted_at = accessed(&hit);
    std::thread::sleep(Duration::from_millis(2));
    assert!(cache.get_inline(TEST_CODEC, &hit).is_some());
    assert_eq!(
        accessed(&hit),
        inserted_at,
        "a hit must not commit LMDB state"
    );

    cache.put_inline(TEST_CODEC, &trigger, b"other");
    assert!(
        accessed(&hit) > inserted_at,
        "the next cache write should fold in pending recency"
    );
}

#[test]
fn read_heavy_hits_periodically_persist_recency_without_an_admission() {
    let cache = cache("read-heavy-recency", None);
    let keys: Vec<_> = (0..MAX_PENDING_TOUCHES)
        .map(|index| key(&index.to_le_bytes()))
        .collect();
    for key in &keys {
        cache.put_inline(TEST_CODEC, key, b"value");
    }
    let handle = cache.handle.as_ref().unwrap();
    let accessed = |key: &EntryKey| {
        let txn = handle.env.read_txn().unwrap();
        let encoded = handle.entries.get(&txn, key).unwrap().unwrap();
        match decode_entry(encoded) {
            EntryVerdict::Compatible(entry) => entry.accessed_ms,
            EntryVerdict::Stale | EntryVerdict::Corrupt(_) => panic!("valid descriptor"),
        }
    };
    let before: Vec<_> = keys.iter().map(&accessed).collect();
    std::thread::sleep(Duration::from_millis(2));
    for key in &keys {
        assert!(cache.get_inline(TEST_CODEC, key).is_some());
    }
    let after: Vec<_> = keys.iter().map(accessed).collect();
    assert!(
        before
            .iter()
            .zip(after)
            .all(|(before, after)| after > *before),
        "a full touch batch should persist without waiting for another admission"
    );
}

#[test]
fn full_width_inline_key_round_trips() {
    let cache = cache("wide-key", None);
    let key = [7u8; 32];
    cache.put_inline(TEST_CODEC, &key, b"value");
    assert_eq!(
        cache.get_inline(TEST_CODEC, &key).as_deref(),
        Some(&b"value"[..])
    );
}

#[test]
fn inline_codec_revision_mismatch_is_a_clean_miss() {
    let cache = cache("codec-revision", None);
    let key = key(b"key");
    cache.put_inline("codec-v1", &key, b"value");
    assert!(cache.get_inline("codec-v2", &key).is_none());
    assert_eq!(
        cache.get_inline("codec-v1", &key).as_deref(),
        Some(&b"value"[..])
    );
}

#[test]
fn external_codec_revision_mismatch_is_a_clean_miss() {
    let cache = cache("external-codec-revision", None);
    let digest = "f".repeat(64);
    let path = cache.staging_path(None, 7, &digest);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, b"arrow").unwrap();
    assert!(register_staged(&cache, None, 7, &digest, &path));
    let (_, key) = ResultCacheCore::external_identity(None, 7, &digest).unwrap();
    let handle = cache.handle.as_ref().unwrap();
    let mut txn = handle.env.write_txn().unwrap();
    let encoded = handle.entries.get(&txn, &key).unwrap().unwrap();
    let mut entry = match decode_entry(encoded) {
        EntryVerdict::Compatible(entry) => entry,
        EntryVerdict::Stale | EntryVerdict::Corrupt(_) => panic!("valid descriptor"),
    };
    entry.codec = "arrow-ipc-stream-v2".to_string();
    handle
        .entries
        .put(&mut txn, &key, &serde_json::to_vec(&entry).unwrap())
        .unwrap();
    txn.commit().unwrap();

    assert!(cache.lookup_external(None, 7, &digest).is_none());
    assert_eq!(cache.snapshot().entries, 1);
    assert!(cache
        .last_error
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .is_none());
}

#[test]
fn orphan_cleanup_preserves_payloads_referenced_by_newer_descriptors() {
    let cache = cache("future-external-descriptor", None);
    let digest = "2".repeat(64);
    let path = cache.new_staging_path().unwrap();
    fs::write(&path, b"future").unwrap();
    assert!(register_staged(&cache, None, 7, &digest, &path));
    let published = cache.lookup_external(None, 7, &digest).unwrap().0;
    let (_, key) = ResultCacheCore::external_identity(None, 7, &digest).unwrap();
    let handle = cache.handle.as_ref().unwrap();
    let mut txn = handle.env.write_txn().unwrap();
    let encoded = handle.entries.get(&txn, &key).unwrap().unwrap();
    let mut value: serde_json::Value = serde_json::from_slice(encoded).unwrap();
    value["format_version"] = serde_json::json!(ENTRY_FORMAT_VERSION + 1);
    handle
        .entries
        .put(&mut txn, &key, &serde_json::to_vec(&value).unwrap())
        .unwrap();
    txn.commit().unwrap();

    cleanup_stale_files(&cache.root, handle, Duration::ZERO);
    assert!(published.is_file());
}

#[test]
fn same_size_inline_corruption_retires_the_entry() {
    let cache = cache("inline-corruption", None);
    let key = key(b"key");
    cache.put_inline(TEST_CODEC, &key, b"value");
    let handle = cache.handle.as_ref().unwrap();
    let mut txn = handle.env.write_txn().unwrap();
    handle.inline.put(&mut txn, &key, b"VALUE").unwrap();
    txn.commit().unwrap();

    assert!(cache.get_inline(TEST_CODEC, &key).is_none());
    assert_eq!(cache.snapshot().entries, 0);
}

#[test]
fn orphan_cleanup_preserves_files_when_catalog_membership_cannot_be_read() {
    let cache = cache("orphan-reader-exhaustion", None);
    let digest = "6".repeat(64);
    let staging = cache.new_staging_path().unwrap();
    fs::write(&staging, b"validated payload").unwrap();
    assert!(register_staged(&cache, Some("media"), 1, &digest, &staging));
    let published = cache.lookup_external(Some("media"), 1, &digest).unwrap().0;
    let orphan = cache.new_staging_path().unwrap();
    fs::write(&orphan, b"unpublished payload").unwrap();
    let handle = cache.handle.as_ref().unwrap();
    // Exhaust this isolated environment's transaction-owned reader slots so
    // cleanup cannot obtain an authoritative catalog snapshot.
    let mut readers = Vec::new();
    for _ in 0..1024 {
        match handle.env.read_txn() {
            Ok(txn) => readers.push(txn),
            Err(_) => break,
        }
    }
    assert!(
        handle.env.read_txn().is_err(),
        "reader exhaustion must be established"
    );
    cleanup_stale_files(&cache.root, handle, Duration::ZERO);
    assert!(
        published.is_file(),
        "failed membership lookup must not authorize deletion"
    );
    assert!(
        orphan.is_file(),
        "failed cleanup must not traverse staging either"
    );
    assert!(handle
        .last_error
        .lock()
        .unwrap()
        .as_deref()
        .is_some_and(|error| { error.contains("orphan cleanup") }));
    drop(readers);
    cleanup_stale_files(&cache.root, handle, Duration::ZERO);
    assert!(
        !orphan.exists(),
        "cleanup resumes after reader capacity returns"
    );
    assert!(cache.lookup_external(Some("media"), 1, &digest).is_some());
}

#[test]
fn stale_decoder_cannot_retire_a_concurrent_inline_replacement() {
    let cache = cache("inline-generation-cas", None);
    let key = key(b"key");
    cache.put_inline(TEST_CODEC, &key, b"old");
    let observed = cache
        .get_many_inline_observed(TEST_CODEC, &[&key])
        .pop()
        .flatten()
        .unwrap();

    cache.put_inline(TEST_CODEC, &key, b"new");
    cache.retire_inline_many(&[(key, observed.observed_descriptor)]);
    assert_eq!(
        cache.get_inline(TEST_CODEC, &key).as_deref(),
        Some(&b"new"[..])
    );
}

#[test]
fn external_file_is_not_live_until_registered() {
    let cache = cache("external", None);
    let digest = "a".repeat(64);
    let path = cache.staging_path(None, 7, &digest);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, b"arrow").unwrap();
    assert!(cache.lookup_external(None, 7, &digest).is_none());
    assert!(register_staged(&cache, None, 7, &digest, &path));
    let (found, bytes, checksum, _) = cache.lookup_external(None, 7, &digest).unwrap();
    assert_ne!(found, path);
    assert!(found.is_file());
    assert_eq!(bytes, 5);
    assert_eq!(checksum, crate::content_hash::sha256_hex(b"arrow"));
}

#[test]
fn identical_publication_retry_keeps_the_selected_immutable_payload() {
    let cache = cache("external-retry", None);
    let digest = "e".repeat(64);
    let path = cache.staging_path(None, 7, &digest);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, b"arrow").unwrap();
    assert!(register_staged(&cache, None, 7, &digest, &path));
    let published = cache.lookup_external(None, 7, &digest).unwrap().0;

    fs::write(&path, b"arrow").unwrap();
    assert!(register_staged(&cache, None, 7, &digest, &path));
    assert_eq!(
        cache.lookup_external(None, 7, &digest).unwrap().0,
        published
    );
    assert_eq!(fs::read(published).unwrap(), b"arrow");
}

#[test]
fn stale_reader_cannot_retire_a_concurrent_external_replacement() {
    let cache = cache("external-generation-cas", None);
    let digest = "1".repeat(64);
    let first = cache.new_staging_path().unwrap();
    fs::write(&first, b"first").unwrap();
    assert!(register_staged(&cache, None, 7, &digest, &first));
    let (_, _, _, old_locator) = cache.lookup_external(None, 7, &digest).unwrap();

    let second = cache.new_staging_path().unwrap();
    fs::write(&second, b"second").unwrap();
    assert!(register_staged(&cache, None, 7, &digest, &second));

    cache.retire_external_if_locator(None, 7, &digest, &old_locator);
    let (path, _, _, new_locator) = cache.lookup_external(None, 7, &digest).unwrap();
    assert_ne!(new_locator, old_locator);
    assert_eq!(fs::read(path).unwrap(), b"second");
}

#[test]
fn immutable_publication_falls_back_when_hard_links_are_unsupported() {
    let cache = cache("publication-copy-fallback", None);
    let staging = cache.new_staging_path().unwrap();
    let published = cache.root.join("blobs/fallback.arrow");
    fs::create_dir_all(published.parent().unwrap()).unwrap();
    fs::write(&staging, b"payload").unwrap();

    let created = publish_immutable_with(&staging, &published, |_, _| {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "hard links unavailable",
        ))
    })
    .unwrap();
    assert!(created);
    assert!(!staging.exists());
    assert_eq!(fs::read(published).unwrap(), b"payload");
}

#[test]
fn missing_external_payload_retires_descriptor() {
    let cache = cache("missing", None);
    let digest = "b".repeat(64);
    let path = cache.staging_path(Some("transcript"), 2, &digest);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, b"arrow").unwrap();
    assert!(register_staged(
        &cache,
        Some("transcript"),
        2,
        &digest,
        &path
    ));
    let published = cache
        .lookup_external(Some("transcript"), 2, &digest)
        .unwrap()
        .0;
    fs::remove_file(published).unwrap();
    assert!(cache
        .lookup_external(Some("transcript"), 2, &digest)
        .is_none());
    assert_eq!(cache.snapshot().entries, 0);
}

#[test]
fn media_results_share_catalog_accounting_and_namespace_isolation() {
    let cache = cache("media-results", None);
    let digest = "d".repeat(64);
    let path = cache.new_staging_path().unwrap();
    fs::write(&path, b"media-result").unwrap();
    assert!(register_staged(&cache, Some("media"), 1, &digest, &path));
    assert!(cache.lookup_external(Some("media"), 1, &digest).is_some());
    assert!(cache
        .lookup_external(Some("transcript"), 1, &digest)
        .is_none());
    assert!(cache.lookup_external(None, 1, &digest).is_none());
    let snapshot = cache.snapshot();
    assert_eq!(snapshot.live_bytes, 12);
    assert_eq!(snapshot.kinds["media"].entries, 1);
}

#[test]
fn one_budget_evicts_across_inline_and_external_results() {
    let cache = cache("mixed-budget", Some(10));
    let ai = key(b"ai");
    cache.put_inline(TEST_CODEC, &ai, b"123456");
    std::thread::sleep(Duration::from_millis(2));
    let digest = "c".repeat(64);
    let path = cache.staging_path(None, 7, &digest);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, b"abcdef").unwrap();
    assert!(register_staged(&cache, None, 7, &digest, &path));

    assert!(cache.get_inline(TEST_CODEC, &ai).is_none());
    assert!(cache.lookup_external(None, 7, &digest).is_some());
    let snapshot = cache.snapshot();
    assert_eq!(snapshot.live_bytes, 6);
    assert_eq!(snapshot.kinds["document"].entries, 1);
}

#[test]
fn external_low_water_never_discards_an_individually_fitting_value() {
    let cache = cache("external-low-water", Some(100));
    let old = key(b"old-inline");
    cache.put_inline(TEST_CODEC, &old, &[1; 10]);
    let digest = "9".repeat(64);
    let path = cache.staging_path(None, 7, &digest);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, [2; 95]).unwrap();

    assert!(register_staged(&cache, None, 7, &digest, &path));
    assert!(cache.get_inline(TEST_CODEC, &old).is_none());
    assert!(cache.lookup_external(None, 7, &digest).is_some());
    assert_eq!(cache.snapshot().live_bytes, 95);
}

#[test]
fn owners_reconfigure_but_producer_attachments_only_adopt() {
    let cache = cache("budget-authority", Some(12));
    let one = key(b"one");
    let two = key(b"two");
    cache.put_inline(TEST_CODEC, &one, b"123456");
    cache.put_inline(TEST_CODEC, &two, b"abcdef");

    let attached = ResultCacheCore::attach(cache.root.clone(), None);
    assert_eq!(attached.snapshot().effective_budget_bytes, Some(12));
    assert_eq!(attached.snapshot().live_bytes, 12);

    let owner = ResultCacheCore::open(cache.root.clone(), Some(6), true);
    assert_eq!(owner.snapshot().effective_budget_bytes, Some(6));
    assert!(owner.snapshot().live_bytes <= 6);
}

#[test]
fn implicit_default_adopts_persisted_budget_without_eviction() {
    let owner = cache("implicit-budget-adoption", Some(12));
    let one = key(b"one");
    let two = key(b"two");
    owner.put_inline(TEST_CODEC, &one, b"123456");
    owner.put_inline(TEST_CODEC, &two, b"abcdef");

    let default_engine = ResultCacheCore::open(owner.root.clone(), Some(8), false);
    let snapshot = default_engine.snapshot();
    assert_eq!(snapshot.requested_budget_bytes, Some(8));
    assert!(!snapshot.budget_explicit);
    assert_eq!(snapshot.effective_budget_bytes, Some(12));
    assert!(!snapshot.budget_mismatch);
    assert_eq!(snapshot.live_bytes, 12);
}

#[test]
fn producer_failures_are_visible_through_the_engine_owner() {
    let owner = cache("shared-diagnostics", None);
    let attached = ResultCacheCore::attach(owner.root.clone(), None);
    let outside = owner.root.join("not-staging.arrow");
    fs::write(&outside, b"arrow").unwrap();
    assert!(!register_staged(
        &attached,
        None,
        1,
        &"f".repeat(64),
        &outside
    ));
    assert!(owner
        .snapshot()
        .last_error
        .as_deref()
        .is_some_and(|error| error.contains("not cache-owned")));
}

#[test]
fn oversized_external_result_is_returned_to_caller_but_not_registered() {
    let cache = cache("oversized", Some(4));
    let digest = "d".repeat(64);
    let path = cache.staging_path(None, 7, &digest);
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, b"oversized").unwrap();
    assert!(!register_staged(&cache, None, 7, &digest, &path));
    assert!(!path.exists());
    assert_eq!(cache.snapshot().entries, 0);
}

#[test]
fn stale_orphan_cleanup_never_treats_blob_presence_as_membership() {
    let cache = cache("orphan", None);
    let path = cache.root.join("blobs/v1/aa/orphan.arrow");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, b"orphan").unwrap();
    let handle = cache.handle.as_ref().unwrap();
    cleanup_stale_files(&cache.root, handle, Duration::ZERO);
    assert!(!path.exists());
}

#[test]
fn clear_reports_an_unavailable_catalog() {
    let cache = ResultCacheCore::disabled_for_test();
    assert_eq!(cache.clear().unwrap_err(), "result cache is unavailable");
}

#[test]
fn length_framing_disambiguates_parts() {
    assert_ne!(
        framed_key(b"x", &[b"ab", b"c"]),
        framed_key(b"x", &[b"a", b"bc"])
    );
}

#[test]
fn key_format_has_a_backend_neutral_golden_vector() {
    let key = framed_key(b"embed", &[b"model-sha256", b"text", b"hello"]);
    assert_eq!(
        crate::content_hash::lower_hex(&key),
        "e0e5180108d076450fc1865240e5efe6f91aa155f23a36ac598e20ba1d01d238"
    );
}

#[test]
fn nonempty_unversioned_catalog_is_preserved_but_not_opened() {
    let cache = cache("unversioned-catalog", None);
    let root = cache.root.clone();
    let key = key(b"old-key-contract");
    cache.put_inline(TEST_CODEC, &key, b"old-value");
    let handle = cache.handle.as_ref().unwrap();
    let mut txn = handle.env.write_txn().unwrap();
    handle.meta.delete(&mut txn, META_CATALOG_LAYOUT).unwrap();
    handle.meta.delete(&mut txn, META_KEY_FORMAT).unwrap();
    txn.commit().unwrap();
    drop(cache);

    let reopened = ResultCacheCore::attach(root.clone(), None);
    assert!(reopened.handle.is_none());
    assert!(reopened.get_inline(TEST_CODEC, &key).is_none());
    assert!(root.join("catalog/data.mdb").is_file());
    assert!(reopened
        .snapshot()
        .last_error
        .as_deref()
        .is_some_and(|error| error.contains("incompatible result-cache catalog")));
}

#[test]
fn immediate_reopen_waits_for_the_previous_environment_to_close() {
    let root = cache("reopen-race", None).root.clone();
    for _ in 0..32 {
        let opened = ResultCacheCore::attach(root.clone(), None);
        assert!(
            opened.handle.is_some(),
            "reopen must not become permanently disabled"
        );
        drop(opened);
    }
}
