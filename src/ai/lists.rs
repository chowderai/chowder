//! Row lists: the one batcher behind the `vllm` dialect's text rows.
//!
//! One HTTP request per row bounds a serving gateway at its per-request overhead, not at the GPU
//! (`src/ai/lists.rs`, section 2). Each row submits itself and awaits its own reply future.
//! Replies from one list become available after that list's HTTP JSON response and
//! batch decoding complete; a slower row can therefore delay other replies in its list. A batcher is shared by every concurrent row on one upstream route,
//! across streams, and coalesces whatever is waiting:
//!
//! - a list leaves whenever one of `requests` list slots is free, carrying every waiting row up to
//!   `rows`. There is no timer: lists fill only while the slots are busy, so an idle route sends a
//!   lone row at once;
//! - only rows whose requests agree on their shared parameters ride one list (a query's schema and
//!   sampling settings); others wait for the next;
//! - a provider rejection of a list is resent row by row, so only the offending row errors. The
//!   single-row resends take the runtime's one-row request budget (the upstream's concurrency,
//!   shared with image rows), so a rejected list never multiplies the requests in flight.
//!
//! What a list carries is its [`ListKind`]: `embed` input lists ([`EmbedList`]) and `infer` prompt
//! lists (`super::prompt_lists`).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use reqwest::Client;
use serde_json::{json, Value};
use tokenizers::Tokenizer;
use tokio::sync::oneshot;

use super::transport::{
    embedding_vector, provider_row_error, response_json, send_when_available, transport_failure,
    InferenceCallError,
};

/// How one route sends lists. Query-independent; the batchers are keyed by it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ListSettings {
    pub(crate) base_url: String,
    pub(crate) model: String,
    pub(crate) rows: usize,
    pub(crate) requests: usize,
    /// The SHA-256 of the tokenizer's bytes (read once at startup), if the list uses one.
    pub(crate) tokenizer_key: Option<String>,
}

/// What one kind of list sends and how its response becomes per-row results.
pub(crate) trait ListKind: Send + Sync + Sized + 'static {
    type Row: Send + Sync + 'static;
    type Out: Send + 'static;
    /// Names the list in diagnostics.
    const FACE: &'static str;
    /// The OpenAI-compatible endpoint path.
    const PATH: &'static str;

    fn new(settings: &ListSettings, tokenizer: Option<Arc<Tokenizer>>) -> Result<Self, String>;

    /// Whether two rows' requests agree, so they may share one list.
    fn same_list(_first: &Self::Row, _row: &Self::Row) -> bool {
        true
    }

    fn payload(&self, rows: &[Self::Row]) -> Value;

    /// Each row's result from a successful response, in row order, or the call is untrusted. Runs
    /// on a blocking thread after the list's slot is released: tokenizer work must never sit
    /// between the GPU and its queue.
    fn outputs(
        &self,
        body: Value,
        rows: Vec<Self::Row>,
    ) -> Result<Vec<Self::Out>, InferenceCallError>;
}

type Reply<K> = oneshot::Sender<Result<<K as ListKind>::Out, InferenceCallError>>;

struct State<K: ListKind> {
    waiting: VecDeque<(K::Row, Reply<K>)>,
    active: usize,
}

pub(crate) struct ListBatcher<K: ListKind> {
    settings: ListSettings,
    kind: Arc<K>,
    client: Client,
    handle: tokio::runtime::Handle,
    /// The runtime's one-row request budget; `None` only for an unbounded test runtime.
    single_rows: Option<Arc<tokio::sync::Semaphore>>,
    state: Mutex<State<K>>,
}

impl<K: ListKind> ListBatcher<K> {
    pub(crate) fn new(
        settings: ListSettings,
        tokenizer: Option<Arc<Tokenizer>>,
        client: Client,
        handle: tokio::runtime::Handle,
        single_rows: Option<Arc<tokio::sync::Semaphore>>,
    ) -> Result<Self, String> {
        if settings.rows == 0 || settings.requests == 0 {
            return Err("lists need positive rows and requests".to_string());
        }
        Ok(Self {
            kind: Arc::new(K::new(&settings, tokenizer)?),
            settings,
            client,
            handle,
            single_rows,
            state: Mutex::new(State {
                waiting: VecDeque::new(),
                active: 0,
            }),
        })
    }

    /// Queue one row; its reply arrives when its list does. Dropping the receiver (a cancelled
    /// stream) drops the row from any list not yet sent.
    pub(crate) fn submit(
        self: &Arc<Self>,
        row: K::Row,
    ) -> oneshot::Receiver<Result<K::Out, InferenceCallError>> {
        let (reply, receiver) = oneshot::channel();
        self.state
            .lock()
            .expect("list batcher lock")
            .waiting
            .push_back((row, reply));
        self.pump();
        receiver
    }

    fn pump(self: &Arc<Self>) {
        loop {
            let batch = {
                let mut state = self.state.lock().expect("list batcher lock");
                if state.active >= self.settings.requests {
                    return;
                }
                let mut batch: Vec<(K::Row, Reply<K>)> = Vec::new();
                let mut later = VecDeque::new();
                while let Some((row, reply)) = state.waiting.pop_front() {
                    // A cancelled row's stream no longer waits for it.
                    if reply.is_closed() {
                        continue;
                    }
                    let fits = batch.len() < self.settings.rows
                        && batch
                            .first()
                            .is_none_or(|(first, _)| K::same_list(first, &row));
                    if fits {
                        batch.push((row, reply));
                    } else {
                        later.push_back((row, reply));
                    }
                }
                state.waiting = later;
                if batch.is_empty() {
                    return;
                }
                state.active += 1;
                batch
            };
            let batcher = Arc::clone(self);
            self.handle.spawn(batcher.send(batch));
        }
    }

    /// Free one list slot and send whatever is waiting.
    fn release(self: &Arc<Self>) {
        self.state.lock().expect("list batcher lock").active -= 1;
        self.pump();
    }

    async fn send(self: Arc<Self>, batch: Vec<(K::Row, Reply<K>)>) {
        let (rows, mut replies): (Vec<K::Row>, Vec<Reply<K>>) = batch.into_iter().unzip();
        // A list runs while any of its rows is still wanted. Once every caller has stopped waiting
        // (its stream was cancelled), dropping the request cancels it upstream and frees the slot.
        let outcome = {
            let call = std::pin::pin!(self.call(&rows));
            let abandoned = std::pin::pin!(all_closed(&mut replies));
            match futures::future::select(call, abandoned).await {
                futures::future::Either::Left((outcome, _)) => outcome,
                futures::future::Either::Right(_) => {
                    self.release();
                    return;
                }
            }
        };
        match outcome {
            Ok(body) => {
                // The model is done with this list: the next one leaves now.
                self.release();
                match self.outputs(body, rows).await {
                    Ok(outputs) => {
                        for (reply, output) in replies.into_iter().zip(outputs) {
                            let _ = reply.send(Ok(output));
                        }
                    }
                    Err(error) => {
                        for reply in replies {
                            let _ = reply.send(Err(error.clone()));
                        }
                    }
                }
            }
            // One rejected row rejects its list: resend each alone, so only it errors.
            Err(InferenceCallError::Row(_)) if rows.len() > 1 => {
                let singles = rows
                    .into_iter()
                    .zip(replies)
                    .map(|(row, reply)| Arc::clone(&self).resend(row, reply));
                futures::future::join_all(singles).await;
                self.release();
            }
            Err(error) => {
                for reply in replies {
                    let _ = reply.send(Err(error.clone()));
                }
                self.release();
            }
        }
    }

    /// Resend one row of a rejected list under the runtime's one-row request budget. A row whose
    /// caller has stopped waiting takes no permit and sends nothing; one that stops while waiting
    /// or in flight is dropped, which cancels its request.
    async fn resend(self: Arc<Self>, row: K::Row, mut reply: Reply<K>) {
        if reply.is_closed() {
            return;
        }
        let work = async {
            let _permit = match &self.single_rows {
                Some(budget) => Some(
                    budget
                        .acquire()
                        .await
                        .expect("serving capacity is never closed"),
                ),
                None => None,
            };
            let rows = vec![row];
            let body = self.call(&rows).await?;
            let mut outputs = self.outputs(body, rows).await?;
            Ok(outputs.remove(0))
        };
        let result = {
            let work = std::pin::pin!(work);
            let closed = std::pin::pin!(reply.closed());
            match futures::future::select(work, closed).await {
                futures::future::Either::Left((result, _)) => result,
                futures::future::Either::Right(_) => return,
            }
        };
        let _ = reply.send(result);
    }

    /// One list request: the provider's JSON response, or why it can't be trusted.
    async fn call(&self, rows: &[K::Row]) -> Result<Value, InferenceCallError> {
        let url = format!(
            "{}{}",
            self.settings.base_url.trim_end_matches('/'),
            K::PATH
        );
        let payload = self.kind.payload(rows);
        let response = send_when_available(|| self.client.post(&url).json(&payload))
            .await
            .map_err(|e| {
                let message = format!(
                    "{} request failed: {e} (timeout={}, connect={}, request={})",
                    K::FACE,
                    e.is_timeout(),
                    e.is_connect(),
                    e.is_request()
                );
                transport_failure(&e, message)
            })?;
        let (status, body) = response_json(K::FACE, response).await?;
        if !status.is_success() {
            return Err(provider_row_error(status, &body));
        }
        Ok(body)
    }

    async fn outputs(
        &self,
        body: Value,
        rows: Vec<K::Row>,
    ) -> Result<Vec<K::Out>, InferenceCallError> {
        let kind = Arc::clone(&self.kind);
        tokio::task::spawn_blocking(move || kind.outputs(body, rows))
            .await
            .map_err(|e| {
                InferenceCallError::Query(format!("{} result processing failed: {e}", K::FACE))
            })?
    }
}

/// Resolves once every reply's receiver is gone: no caller waits for this list any more.
async fn all_closed<T>(replies: &mut [oneshot::Sender<T>]) {
    futures::future::join_all(replies.iter_mut().map(|reply| reply.closed())).await;
}

/// Per-row token counts from the model's own tokenizer, kept only when they sum to the provider's
/// own total (otherwise unavailable, never guessed).
pub(crate) fn verified_token_counts(
    tokenizer: Option<&Tokenizer>,
    texts: Vec<String>,
    add_special_tokens: bool,
    total: Option<u64>,
) -> Option<Vec<u64>> {
    let encodings = tokenizer?.encode_batch(texts, add_special_tokens).ok()?;
    let counts: Vec<u64> = encodings.iter().map(|e| e.len() as u64).collect();
    (counts.iter().sum::<u64>() == total?).then_some(counts)
}

/// One row's raw (unnormalized) vector and its prompt tokens, when known.
pub(crate) type ListedVector = (Vec<f32>, Option<u64>);

/// Text embeddings as `input` lists. Rows arrive rendered (the Qwen3-VL chat form). A list
/// response reports one token total, so per-row counts come from the model's own tokenizer.
/// Token counts are telemetry; vectors never depend on them.
pub(crate) struct EmbedList {
    model: String,
    tokenizer: Option<Arc<Tokenizer>>,
}

impl ListKind for EmbedList {
    type Row = String;
    type Out = ListedVector;
    const FACE: &'static str = "embed list";
    const PATH: &'static str = "/v1/embeddings";

    fn new(settings: &ListSettings, tokenizer: Option<Arc<Tokenizer>>) -> Result<Self, String> {
        Ok(Self {
            model: settings.model.clone(),
            tokenizer,
        })
    }

    fn payload(&self, rows: &[String]) -> Value {
        list_payload(&self.model, rows)
    }

    fn outputs(
        &self,
        body: Value,
        rows: Vec<String>,
    ) -> Result<Vec<ListedVector>, InferenceCallError> {
        let vectors = list_vectors(&body, rows.len())?;
        let total = body
            .get("usage")
            .and_then(|usage| usage.get("prompt_tokens"))
            .and_then(Value::as_u64);
        let counts = verified_token_counts(self.tokenizer.as_deref(), rows, true, total);
        Ok(vectors
            .into_iter()
            .enumerate()
            .map(|(i, vector)| (vector, counts.as_ref().map(|c| c[i])))
            .collect())
    }
}

/// The OpenAI `/v1/embeddings` list request. Prompts arrive rendered (the Qwen3-VL chat form), so
/// the server adds only the special tokens the template's tokenization would; pooling activation
/// stays off, as for the chat payload. Vectors come back as base64 float32: the same values,
/// without their decimal text.
pub(crate) fn list_payload(model: &str, prompts: &[String]) -> Value {
    json!({
        "model": model,
        "input": prompts,
        "encoding_format": "base64",
        "add_special_tokens": true,
        "use_activation": false,
    })
}

/// The vectors in input order: one per prompt, each finite and numeric, or the call is untrusted.
pub(crate) fn list_vectors(
    body: &Value,
    expected: usize,
) -> Result<Vec<Vec<f32>>, InferenceCallError> {
    let data = body.get("data").and_then(Value::as_array).ok_or_else(|| {
        InferenceCallError::Query(format!("embed list response has no data: {body}"))
    })?;
    let mut vectors: Vec<Option<Vec<f32>>> = vec![None; expected];
    for item in data {
        let index = item
            .get("index")
            .and_then(Value::as_u64)
            .and_then(|i| usize::try_from(i).ok())
            .filter(|i| *i < expected)
            .ok_or_else(|| {
                InferenceCallError::Query(format!("embed list item has an invalid index: {item}"))
            })?;
        let raw = item.get("embedding").ok_or_else(|| {
            InferenceCallError::Query(format!("embed list item has no embedding: {item}"))
        })?;
        let vector = embedding_vector(raw)?;
        if vectors[index].replace(vector).is_some() {
            return Err(InferenceCallError::Query(format!(
                "embed list response repeats index {index}"
            )));
        }
    }
    vectors
        .into_iter()
        .enumerate()
        .map(|(index, vector)| {
            vector.ok_or_else(|| {
                InferenceCallError::Query(format!("embed list response is missing index {index}"))
            })
        })
        .collect()
}
