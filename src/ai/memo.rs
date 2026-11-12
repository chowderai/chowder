//! AI result identity and codecs over the shared result-cache catalog.
//!
//! This module owns what makes each AI operation distinct. Storage, accounting, eviction, status,
//! and lifecycle belong to `result_cache`; AI is one result kind rather than an independent LMDB.

use crate::query_cancel::ExecutionResource;
use std::sync::atomic::Ordering;
use std::sync::Arc;

mod pending;
use pending::PendingMemo;

#[cfg(test)]
use std::path::Path;

#[cfg(test)]
use super::parse::BooleanParsed;
use super::parse::BOOLEAN_CONFIDENCE_METHOD;

/// A handle to the shared result-cache catalog; one is built per session in
/// `session/python.rs` and shared into every AI operator.
pub(crate) struct InferMemo {
    cache: Arc<crate::result_cache::ResultCacheCore>,
    pending: Option<Arc<PendingMemo>>,
}

enum PendingPublication {
    New,
    Writing(crate::result_cache::InlineStaging),
    Closed,
}

pub(crate) type MemoKey = crate::result_cache::EntryKey;
pub(crate) const BOOLEAN_CODEC: &str = "infer-boolean-json-v1";
pub(crate) const INFER_CODEC: &str = "infer-structured-json-v1";
pub(crate) const EMBEDDING_CODEC: &str = "embedding-f32le-v1";
#[cfg(test)]
const TEST_CODEC: &str = "test-bytes-v1";

impl std::fmt::Debug for InferMemo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "InferMemo(result-cache)")
    }
}

impl InferMemo {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self {
            cache: crate::result_cache::ResultCacheCore::disabled_for_test(),
            pending: None,
        }
    }

    pub(crate) fn with_cache(cache: Arc<crate::result_cache::ResultCacheCore>) -> Self {
        Self {
            cache,
            pending: None,
        }
    }

    /// An execution-local admission boundary over the SAME authoritative cache.
    /// Reads see only validated durable entries; in-run dedup remains RowWork's job.
    pub(crate) fn deferred(&self) -> Arc<Self> {
        Arc::new(Self {
            cache: Arc::clone(&self.cache),
            pending: Some(PendingMemo::new()),
        })
    }

    pub(crate) fn discard_pending(&self) {
        if let Some(pending) = &self.pending {
            pending.stop();
        }
    }

    pub(crate) async fn publish_pending(&self) {
        if let Some((staging, retired)) = self
            .pending
            .as_ref()
            .and_then(|pending| pending.begin_publication())
        {
            let retirement = retired.drop_guard();
            let stopped = tokio_util::sync::CancellationToken::new();
            let _cancel_on_drop = stopped.clone().drop_guard();
            // Replay disk/cache writes off the async executor. Abandonment stops
            // publication at the next record and drops the execution-owned file.
            if let Err(error) = tokio::task::spawn_blocking(move || {
                staging.publish(&stopped);
                drop(retirement);
            })
            .await
            {
                self.cache
                    .record_error(format!("inline cache publication task: {error}"));
            }
        }
    }

    /// An explicit result root (primarily a test seam).
    #[cfg(test)]
    pub(crate) fn open(dir: &Path) -> Self {
        Self {
            cache: crate::result_cache::ResultCacheCore::open(dir.to_path_buf(), None, true),
            pending: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn get_raw(&self, key: &MemoKey) -> Option<Vec<u8>> {
        self.cache.get_inline(TEST_CODEC, key)
    }

    pub(crate) fn get_many_decoded<T>(
        &self,
        codec: &str,
        keys: &[Option<MemoKey>],
        mut decode: impl FnMut(&[u8]) -> Option<T>,
    ) -> Vec<Option<T>> {
        let present: Vec<_> = keys.iter().filter_map(Option::as_ref).collect();
        let mut present_hits = self
            .cache
            .get_many_inline_observed(codec, &present)
            .into_iter();
        let mut invalid = Vec::new();
        let decoded = keys
            .iter()
            .map(|key| {
                let hit = key.as_ref().and_then(|_| present_hits.next().flatten());
                match hit {
                    Some(hit) => match decode(&hit.value) {
                        Some(value) => Some(value),
                        None => {
                            if let Some(key) = key {
                                invalid.push((*key, hit.observed_descriptor));
                            }
                            None
                        }
                    },
                    None => None,
                }
            })
            .collect();
        self.cache.retire_inline_many(&invalid);
        decoded
    }

    #[cfg(test)]
    pub(crate) fn put_raw(&self, key: &MemoKey, value: &[u8]) {
        self.cache.put_inline(TEST_CODEC, key, value);
    }

    pub(crate) fn put_many(&self, codec: &str, entries: Vec<(MemoKey, Vec<u8>)>) {
        if entries.is_empty() {
            return;
        }
        if let Some(pending) = &self.pending {
            let mut state = pending.state.lock().expect("pending memo lock");
            if pending.stopped.load(Ordering::Acquire) {
                return;
            }
            if matches!(*state, PendingPublication::New) {
                *state = self
                    .cache
                    .stage_inline()
                    .map_or(PendingPublication::Closed, PendingPublication::Writing);
            }
            if let PendingPublication::Writing(staging) = &mut *state {
                if !staging.append(codec, entries) {
                    *state = PendingPublication::Closed;
                }
            }
            return;
        }
        let refs: Vec<_> = entries
            .iter()
            .map(|(key, value)| (key, value.as_slice()))
            .collect();
        self.cache.put_many_inline(codec, &refs);
    }

    /// A cached embedding vector, decoded from its raw little-endian `f32` bytes (the value length ⇒ the
    /// dim). Shared by text and image embeddings, so the vector↔bytes codec lives in one place.
    /// `None` on a miss or a corrupt (non-4-aligned) value.
    #[cfg(test)]
    pub(crate) fn get_embedding(&self, key: &MemoKey) -> Option<Vec<f32>> {
        decode_embedding(&self.cache.get_inline(EMBEDDING_CODEC, key)?)
    }

    /// Store an embedding vector as its raw little-endian `f32` bytes (the peer of [`get_embedding`]).
    #[cfg(test)]
    pub(crate) fn put_embedding(&self, key: &MemoKey, vec: &[f32]) {
        self.cache
            .put_inline(EMBEDDING_CODEC, key, &encode_embedding(vec));
    }

    /// Typed `infer` helpers over the raw store (`serde_json` value in the `NS_BOOLEAN` keyspace).
    /// Keyed, like every other face, by a [`boolean_key`] the caller computed ONCE — probing and
    /// persisting the same row must never re-hash the (page-sized) document.
    #[cfg(test)]
    pub(crate) fn get_boolean(&self, key: &MemoKey) -> Option<BooleanParsed> {
        serde_json::from_slice(&self.cache.get_inline(BOOLEAN_CODEC, key)?).ok()
    }

    #[cfg(test)]
    pub(crate) fn put_boolean(&self, key: &MemoKey, value: &BooleanParsed) {
        if let Ok(bytes) = serde_json::to_vec(value) {
            self.cache.put_inline(BOOLEAN_CODEC, key, &bytes);
        }
    }
}

pub(crate) fn encode_embedding(vector: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vector.len() * 4);
    for value in vector {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

pub(crate) fn decode_embedding(bytes: &[u8]) -> Option<Vec<f32>> {
    let (chunks, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() {
        return None;
    }
    Some(
        chunks
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect(),
    )
}

// Build cache keys centrally beside their namespaces so callers cannot omit
// model identity or use inconsistent key components.

/// `infer`: the model identity, the question, and the document.
pub(crate) fn boolean_key(model: &str, question: &str, document: &str) -> MemoKey {
    results_key(
        NS_BOOLEAN,
        &[
            model.as_bytes(),
            BOOLEAN_CONFIDENCE_METHOD.as_bytes(),
            question.as_bytes(),
            document.as_bytes(),
        ],
    )
}

fn embed_contract_key(
    model: &str,
    normalize: bool,
    prompt_contract: &str,
    modality: &[u8],
    input: &[u8],
) -> MemoKey {
    results_key(
        NS_EMBED,
        &[
            model.as_bytes(),
            &[normalize as u8],
            b"prompt-contract",
            prompt_contract.as_bytes(),
            // v3 makes the exact effective contract part of every embedding key. Earlier alias
            // execution could adopt a server contract while still keying from the client's raw/
            // managed assumption; those entries must never be replayed under this corrected shape.
            // v4: the managed embedder turned flash attention on, which moves its vectors slightly
            // (cosine >= 0.9966); vectors computed before must not mix with new ones.
            b"transport-v4",
            modality,
            input,
        ],
    )
}

/// Text embedding keyed by the exact prompt contract that produced its vector space.
pub(crate) fn embed_text_key(
    model: &str,
    normalize: bool,
    prompt_contract: &str,
    text: &str,
) -> MemoKey {
    embed_contract_key(model, normalize, prompt_contract, b"text", text.as_bytes())
}

/// Image embedding under an exact prompt contract. The modality tag prevents text/image collisions.
pub(crate) fn embed_image_key(
    model: &str,
    normalize: bool,
    prompt_contract: &str,
    image: &[u8],
) -> MemoKey {
    embed_contract_key(model, normalize, prompt_contract, b"image", image)
}

/// `infer`: identity + question + a MODALITY tag with the raw content (so a text doc and an image doc
/// can't collide) + the schema hash (two schemas over one input are distinct entries) + the token
/// budget (a parse minted under a smaller budget must not shadow a roomier re-run) + an optional
/// field-level confidence algorithm. Free-form calls pass `None`, so changing the scorer does not
/// invalidate results that never request confidence; constrained calls pass `Some(method)` so old
/// confidence semantics are never replayed after an algorithm change.
pub(crate) fn infer_key(
    model: &str,
    question: &str,
    modality: u8,
    content: &[u8],
    schema_hash: &[u8],
    budget: i64,
    confidence_method: Option<&str>,
) -> MemoKey {
    let confidence_tag = [u8::from(confidence_method.is_some())];
    let confidence_method = confidence_method.unwrap_or("");
    results_key(
        NS_INFER,
        &[
            model.as_bytes(),
            question.as_bytes(),
            &[modality],
            content,
            schema_hash,
            &budget.to_le_bytes(),
            &confidence_tag,
            confidence_method.as_bytes(),
        ],
    )
}

#[cfg(test)]
fn clear_dir(dir: &Path) -> Result<(), String> {
    crate::result_cache::ResultCacheCore::open(dir.to_path_buf(), None, true)
        .clear()
        .map(|_| ())
}

/// Cache keyspaces — a leading namespace byte so `infer` / `infer` / `embed` entries never collide
/// even if their input bytes coincide.
pub(crate) const NS_BOOLEAN: u8 = 1;
pub(crate) const NS_INFER: u8 = 2;
pub(crate) const NS_EMBED: u8 = 3;
// Namespace 4 is reserved; assigning new meanings to existing cache keys is unsafe.

/// The versioned, length-framed BLAKE3-256 identity for one AI result.
pub(crate) fn results_key(namespace: u8, parts: &[&[u8]]) -> MemoKey {
    crate::result_cache::framed_key(&[b'a', b'i', namespace], parts)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;

    static COUNTER: AtomicU32 = AtomicU32::new(0);

    fn unique_dir(tag: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("chowder-lmdb-{}-{}-{}", tag, std::process::id(), n));
        std::fs::remove_dir_all(&dir).ok();
        dir
    }

    fn open_test_memo(dir: &Path) -> InferMemo {
        InferMemo::open(dir)
    }

    fn parsed(answer: bool) -> BooleanParsed {
        BooleanParsed {
            answer: Some(answer),
            confidence: crate::ai::parse::BooleanConfidence::scored(0.9),
            ..BooleanParsed::null()
        }
    }

    #[test]
    fn unavailable_root_degrades_to_a_miss() {
        let blocker = unique_dir("open-error");
        std::fs::write(&blocker, b"not a directory").expect("create path blocker");
        let dir = blocker.join("cache");

        let best_effort = InferMemo::open(&dir);
        let key = results_key(NS_INFER, &[b"unavailable"]);
        best_effort.put_raw(&key, b"ignored");
        assert!(
            best_effort.get_raw(&key).is_none(),
            "production cache failure must remain a harmless miss"
        );
        std::fs::remove_file(blocker).ok();
    }

    /// The `infer` face as its callers see it: key ONCE from (model, question, document), then
    /// probe/persist by that key. These tests are about what makes two entries distinct, so they
    /// still speak in those three parts.
    fn get(memo: &InferMemo, model: &str, q: &str, doc: &str) -> Option<BooleanParsed> {
        memo.get_boolean(&boolean_key(model, q, doc))
    }

    fn put(memo: &InferMemo, model: &str, q: &str, doc: &str, value: &BooleanParsed) {
        memo.put_boolean(&boolean_key(model, q, doc), value);
    }

    #[test]
    fn put_then_get_round_trips() {
        let dir = unique_dir("rt");
        let memo = open_test_memo(&dir);
        assert!(
            get(&memo, "m", "q", "doc").is_none(),
            "a cold lookup misses"
        );
        put(&memo, "m", "q", "doc", &parsed(true));
        assert_eq!(get(&memo, "m", "q", "doc"), Some(parsed(true)));
        clear_dir(&dir).ok();
    }

    #[test]
    fn incomplete_infer_record_is_retired_and_current_record_replays() {
        use crate::ai::parse::InferParsed;

        let dir = unique_dir("infer-contract");
        let memo = open_test_memo(&dir);
        let key = results_key(NS_INFER, &[b"explicit-confidence"]);
        let current = InferParsed::null();
        let mut incomplete = serde_json::to_value(&current).unwrap();
        incomplete.as_object_mut().unwrap().remove("confidence");
        memo.put_many(
            INFER_CODEC,
            vec![(key, serde_json::to_vec(&incomplete).unwrap())],
        );
        assert!(memo.cache.get_inline(INFER_CODEC, &key).is_some());
        assert_eq!(
            memo.get_many_decoded(INFER_CODEC, &[Some(key)], |bytes| {
                serde_json::from_slice::<InferParsed>(bytes).ok()
            }),
            vec![None]
        );
        assert!(memo.cache.get_inline(INFER_CODEC, &key).is_none());
        memo.put_many(
            INFER_CODEC,
            vec![(key, serde_json::to_vec(&current).unwrap())],
        );
        assert_eq!(
            memo.get_many_decoded(INFER_CODEC, &[Some(key)], |bytes| {
                serde_json::from_slice::<InferParsed>(bytes).ok()
            }),
            vec![Some(current)]
        );
        clear_dir(&dir).ok();
    }

    #[test]
    fn persists_across_reopen() {
        let dir = unique_dir("persist");
        {
            let memo = open_test_memo(&dir);
            put(&memo, "m", "q", "doc", &parsed(true));
        }
        let memo2 = open_test_memo(&dir);
        assert_eq!(
            get(&memo2, "m", "q", "doc"),
            Some(parsed(true)),
            "a persisted result survives a reopen (the point of an on-disk cache)"
        );
        clear_dir(&dir).ok();
    }

    #[test]
    fn model_is_part_of_the_key() {
        let dir = unique_dir("model");
        let memo = open_test_memo(&dir);
        put(&memo, "model-a", "q", "doc", &parsed(true));
        assert_eq!(get(&memo, "model-a", "q", "doc"), Some(parsed(true)));
        assert!(
            get(&memo, "model-b", "q", "doc").is_none(),
            "a different model is a different key — never serve a wrong-model answer"
        );
        clear_dir(&dir).ok();
    }

    #[test]
    fn distinct_pairs_and_length_framing_disambiguation() {
        let dir = unique_dir("delim");
        let memo = open_test_memo(&dir);
        put(&memo, "m", "q", "a", &parsed(true));
        put(&memo, "m", "q", "b", &parsed(false));
        assert_eq!(get(&memo, "m", "q", "a"), Some(parsed(true)));
        assert_eq!(get(&memo, "m", "q", "b"), Some(parsed(false)));
        // ("ab","c") vs ("a","bc") must NOT collide — length framing keeps the split unambiguous.
        put(&memo, "m", "ab", "c", &parsed(true));
        put(&memo, "m", "a", "bc", &parsed(false));
        assert_eq!(get(&memo, "m", "ab", "c"), Some(parsed(true)));
        assert_eq!(get(&memo, "m", "a", "bc"), Some(parsed(false)));
        clear_dir(&dir).ok();
    }

    #[test]
    fn raw_store_and_namespace_isolation() {
        let dir = unique_dir("raw");
        let memo = open_test_memo(&dir);
        let k_boolean = results_key(NS_BOOLEAN, &[b"m", b"same-input"]);
        let k_infer = results_key(NS_INFER, &[b"m", b"same-input"]);
        let k_embed = results_key(NS_EMBED, &[b"m", b"same-input"]);
        assert_ne!(
            k_boolean, k_infer,
            "same inputs, different namespace ⇒ different key"
        );
        assert_ne!(k_infer, k_embed);
        assert!(memo.get_raw(&k_infer).is_none());
        memo.put_raw(&k_infer, b"\x01\x02\x03");
        assert_eq!(
            memo.get_raw(&k_infer).as_deref(),
            Some(&b"\x01\x02\x03"[..])
        );
        assert!(
            memo.get_raw(&k_boolean).is_none(),
            "a sibling namespace is a separate entry"
        );
        clear_dir(&dir).ok();
    }

    #[test]
    fn operation_key_builders_have_backend_neutral_golden_vectors() {
        let actual = [
            boolean_key("model-sha256", "is it relevant?", "document text"),
            embed_text_key("model-sha256", true, "query", "hello"),
            embed_image_key("model-sha256", false, "document", &[0, 1, 2, 255]),
            infer_key(
                "model-sha256",
                "extract entities",
                1,
                b"document text",
                &[7; 32],
                512,
                Some("field-logprob-v1"),
            ),
        ]
        .map(|key| crate::content_hash::lower_hex(&key));
        assert_eq!(
            actual,
            [
                "a68b24afbb7954d094aa2117eeb31194bae5340c2f8753875f7871421f73138b",
                "bea6cb62e2e3f3999af80622f35eeec5fa961817bddab511569cee657c11bed5",
                "f0a1cf9c26aeca9d7abab5197a1442daecd048a4e3070594fc2aea7e9d96b1ef",
                "622839f84a9ce022eccc1f07a835946f9bc49c98cda5be315b48fb8e9294987b",
            ]
        );
    }

    #[test]
    fn infer_key_only_versions_calls_that_request_confidence() {
        let key = |method| infer_key("model", "question", 0, b"document", b"schema", 64, method);
        assert_eq!(key(None), key(None));
        assert_ne!(key(None), key(Some("field-confidence:geometric-mean:v1")));
        assert_ne!(
            key(Some("field-confidence:geometric-mean:v1")),
            key(Some("field-confidence:geometric-mean:v2"))
        );
    }

    #[test]
    fn different_confidence_namespaces_do_not_share_scoring_cache_entries() {
        let key = |method| {
            infer_key(
                "model",
                "question",
                0,
                b"document",
                b"schema",
                64,
                Some(method),
            )
        };
        assert_ne!(
            key("other-confidence:geometric-mean:v1"),
            key(crate::ai::confidence::confidence_method()),
        );
    }

    #[test]
    fn embedding_keys_retire_vectors_from_before_flash_attention() {
        // The v3 shape, rebuilt by hand: entries computed before the managed embedder turned
        // flash attention on must never be served under the current keys.
        let v3 = |modality: &[u8], input: &[u8]| {
            results_key(
                NS_EMBED,
                &[
                    b"model",
                    &[1u8],
                    b"prompt-contract",
                    b"qwen3-vl-chat-v1",
                    b"transport-v3",
                    modality,
                    input,
                ],
            )
        };
        assert_ne!(
            embed_text_key("model", true, "qwen3-vl-chat-v1", "same"),
            v3(b"text", b"same")
        );
        assert_ne!(
            embed_image_key("model", true, "qwen3-vl-chat-v1", b"same"),
            v3(b"image", b"same")
        );
    }

    #[test]
    fn prompt_contract_and_modality_have_distinct_embedding_cache_keys() {
        let raw = embed_text_key("model", true, "raw", "same");
        let qwen_text = embed_text_key("model", true, "qwen3-vl-chat-v1", "same");
        let qwen_image = embed_image_key("model", true, "qwen3-vl-chat-v1", b"same");
        assert_ne!(raw, qwen_text);
        assert_ne!(qwen_text, qwen_image);
        assert_eq!(
            qwen_text,
            embed_text_key("model", true, "qwen3-vl-chat-v1", "same")
        );
    }

    #[test]
    fn embedding_codec_round_trips() {
        let dir = unique_dir("emb");
        let memo = open_test_memo(&dir);
        let key = results_key(NS_EMBED, &[b"model", &[1u8], b"content"]);
        assert!(
            memo.get_embedding(&key).is_none(),
            "a cold embedding lookup misses"
        );
        let vec = vec![0.5_f32, -1.25, 0.0, 3.5];
        memo.put_embedding(&key, &vec);
        assert_eq!(
            memo.get_embedding(&key),
            Some(vec),
            "exact f32 round-trip (LE bytes, len ⇒ dim)"
        );
        clear_dir(&dir).ok();
    }

    #[test]
    fn clear_is_logical_and_live_memos_remain_usable() {
        let dir = unique_dir("clear-reopen");
        let memo = open_test_memo(&dir);
        let key = results_key(NS_INFER, &[b"before"]);
        memo.put_raw(&key, b"old");
        assert_eq!(memo.get_raw(&key).as_deref(), Some(&b"old"[..]));

        clear_dir(&dir).expect("clear live catalog");
        assert!(
            dir.exists(),
            "logical clear preserves the live LMDB mapping"
        );
        assert!(memo.get_raw(&key).is_none(), "cleared entry must be gone");

        let new_key = results_key(NS_INFER, &[b"after"]);
        memo.put_raw(&new_key, b"new");
        assert_eq!(memo.get_raw(&new_key).as_deref(), Some(&b"new"[..]));

        // A separately-created memo shares the catalog and sees the durable post-clear value.
        let reopened = open_test_memo(&dir);
        assert_eq!(reopened.get_raw(&new_key).as_deref(), Some(&b"new"[..]));
        clear_dir(&dir).ok();
    }
}
