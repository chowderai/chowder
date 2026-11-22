//! The Rust-native inference transport — GIL-free request construction, HTTP, and parsing for
//! llama-server (`infer` → `/v1/chat/completions`, `embed` → `/v1/embeddings`), parse
//! responses. Async (`reqwest` on tokio), so operators run `W` rows concurrently. The Flight
//! coordinator calls the column adapters with single-row inputs and a shared serving runtime;
//! Arrow input batch boundaries do not delimit model admission or the HTTP pool's lifetime.
//!
//! Generative infer uses chat requests with the route's prompt/schema contract. Boolean
//! classifiers use their GGUF contract through local `/completion` label sampling or a served
//! `/classify` route; generative Boolean fallback uses its one-token chat prompt/readout.
//!
//! One transport serves every upstream; the endpoint declares its wire [`Dialect`]. `llama.cpp` is
//! Chowder's own resident and the default; `vllm` (Cloud) sends image embeddings as chat `messages`
//! and, when configured, sends text rows as lists through the serving runtime's shared
//! [`super::lists`] batchers: `embed` input lists, and `infer`/Boolean prompt lists
//! ([`super::prompt_lists`]). Rows retain individual reply futures; list replies wait for the whole HTTP response
//! and batch output decoding.

use std::collections::HashMap;
use std::fmt;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use futures::{Stream, StreamExt};
use pyo3::prelude::*;

pyo3::create_exception!(
    chowder._native,
    UpstreamUnreachableError,
    pyo3::exceptions::PyRuntimeError,
    "The connection to a model server failed before a row result was available."
);
use pyo3::types::{PyAny, PyDict};
use reqwest::Client;
use serde_json::{json, Value};
use tokenizers::Tokenizer;

use super::classifier::ClassifyList;
use super::lists::{EmbedList, ListBatcher, ListKind, ListSettings};
use super::parse::{parse_boolean, parse_infer, BooleanParsed, InferParsed};
use super::prompt_lists::{ChatTemplate, PromptList, PromptRow};
use super::served_files::ServedModelFiles;

/// One exchange's lossy progress snapshot. No Python callback on the inference hot path.
#[pyclass(from_py_object)]
#[derive(Clone, Default)]
pub(crate) struct BatchProgress {
    completed: Arc<AtomicU64>,
}

#[pymethods]
impl BatchProgress {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn snapshot(&self) -> u64 {
        self.completed.load(Ordering::Relaxed)
    }
}

/// Whether a failed inference call produced a provider rejection for this row or prevented Chowder
/// from executing/trusting the call at all. Provider-specific status codes and prose do not affect
/// this boundary: any protocol-decodable non-success response is row data; transport, protocol,
/// and local contract failures abort the query.
#[derive(Clone, Debug)]
pub(crate) enum InferenceCallError {
    Row(String),
    Query(String),
    /// The connection to the model server failed (refused, reset, or cut off mid-response). It
    /// aborts the query like `Query`, but tells a serving layer that this upstream, not the
    /// request, failed, so the call may be sent again to another one.
    Unreachable(String),
}

impl InferenceCallError {
    pub(crate) fn is_query(&self) -> bool {
        matches!(self, Self::Query(_) | Self::Unreachable(_))
    }
}

impl fmt::Display for InferenceCallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Row(message) | Self::Query(message) | Self::Unreachable(message) => {
                f.write_str(message)
            }
        }
    }
}

/// Classify a failed exchange with the model server: a failed connection is `Unreachable`; a
/// deadline, or anything that is not the connection, stays a query failure. Callers read bodies as
/// bytes or text (never `Response::json`), so a decode error here is the body being cut off, not
/// invalid JSON.
pub(crate) fn transport_failure(e: &reqwest::Error, message: String) -> InferenceCallError {
    if !e.is_timeout() && (e.is_connect() || e.is_request() || e.is_body() || e.is_decode()) {
        InferenceCallError::Unreachable(message)
    } else {
        InferenceCallError::Query(message)
    }
}

/// A model server's JSON response: reading the body is the connection's job (`transport_failure`),
/// and parsing it is the content's (a query failure).
pub(crate) async fn response_json(
    face: &str,
    response: reqwest::Response,
) -> Result<(reqwest::StatusCode, Value), InferenceCallError> {
    let status = response.status();
    let bytes = response.bytes().await.map_err(|e| {
        transport_failure(
            &e,
            format!("{face} response body unreadable ({status}): {e}"),
        )
    })?;
    let body = serde_json::from_slice(&bytes).map_err(|e| {
        InferenceCallError::Query(format!("{face} response not JSON ({status}): {e}"))
    })?;
    Ok((status, body))
}

/// The longest single wait between attempts on an unavailable server, whatever it asks for.
const MAX_UNAVAILABLE_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// Send a model-server request, waiting out the server's temporary unavailability. HTTP 503 means
/// "unavailable, try again later" (a server still starting, or briefly over capacity), so the
/// request is sent again after the server's `Retry-After` or a backoff from 0.5 s to 5 s, for as
/// long as the per-request ceiling (`CHOWDER_AI_TIMEOUT_S`) allows. `request` builds a fresh request
/// per attempt. Any other answer, or the last 503 once the ceiling is reached, is returned for the
/// caller to classify; dropping the future cancels the wait. Each attempt may take only what is
/// left of the ceiling, response body included, so retries never extend it.
pub(crate) async fn send_when_available(
    request: impl Fn() -> reqwest::RequestBuilder,
) -> Result<reqwest::Response, reqwest::Error> {
    send_within(
        request,
        crate::config::env_secs("CHOWDER_AI_TIMEOUT_S", 600),
    )
    .await
}

async fn send_within(
    request: impl Fn() -> reqwest::RequestBuilder,
    budget: std::time::Duration,
) -> Result<reqwest::Response, reqwest::Error> {
    let deadline = tokio::time::Instant::now() + budget;
    let mut backoff = std::time::Duration::from_millis(500);
    loop {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        let response = request().timeout(remaining).send().await?;
        if response.status() != reqwest::StatusCode::SERVICE_UNAVAILABLE {
            return Ok(response);
        }
        let wait = retry_after(&response)
            .unwrap_or(backoff)
            .min(MAX_UNAVAILABLE_WAIT);
        if tokio::time::Instant::now() + wait >= deadline {
            return Ok(response);
        }
        drop(response);
        tokio::time::sleep(wait).await;
        backoff = (backoff * 2).min(std::time::Duration::from_secs(5));
    }
}

/// A `Retry-After` given in seconds (the HTTP-date form is not used by model servers).
fn retry_after(response: &reqwest::Response) -> Option<std::time::Duration> {
    response
        .headers()
        .get(reqwest::header::RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
        .map(std::time::Duration::from_secs)
}

/// Extract the provider's diagnostic without making Chowder's row semantics depend on its wording.
/// llama-server normally uses OpenAI's `error.message` shape; the other string forms keep the
/// envelope useful for protocol-valid provider error bodies that omit that nesting. Chowder adds
/// source and HTTP status context while preserving the provider message verbatim. Only a body with
/// no usable message falls back to its serialized JSON.
pub(crate) fn provider_row_error(status: reqwest::StatusCode, body: &Value) -> InferenceCallError {
    let diagnostic = body
        .pointer("/error/message")
        .and_then(Value::as_str)
        .or_else(|| body.get("error").and_then(Value::as_str))
        .or_else(|| body.get("message").and_then(Value::as_str))
        .filter(|message| !message.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| body.to_string());
    InferenceCallError::Row(format!(
        "llama-server HTTP {}: {diagnostic}",
        status.as_u16()
    ))
}

/// Build the generative Boolean fallback user-message CONTENT — the user-turn body only, NOT a chat wrapper: a fixed
/// instruction, the `question`, and the `document`. `llama-server` wraps this in the MODEL'S OWN chat
/// template (from the GGUF) via `/v1/chat/completions` under `--jinja`, so there is NO hardcoded
/// ChatML — correct for the SFT model and any future base. The trailing `\n` after `{document}` is
/// LOAD-BEARING: it reproduces, token-for-token, the prompt the model was fine-tuned on (the SFT
/// prompt ended the document with `\n` before `<|im_end|>`; Qwen3's template appends `<|im_end|>` with
/// no separator, so that newline must live in the content). Verified token-identical to the old
/// hand-built `/completion` prompt, so the first-token logprob confidence stays calibrated. `format!`
/// substitutes in one pass; the template carries no other braces.
fn build_boolean_content(question: &str, document: &str) -> String {
    format!(
        "Answer the question about the document.\n\n\
         ## Question:\n{question}\n\n\
         ## Document:\n{document}\n"
    )
}

/// One `infer` inference over HTTP. `base_url` is a resident loopback or authenticated hosted upstream URL; the call is GIL-free start to finish. A valid provider rejection stays on the
/// current row; failure to execute or trust the call aborts the query.
pub(crate) async fn call_boolean(
    client: &Client,
    base_url: &str,
    question: &str,
    document: &str,
) -> Result<BooleanParsed, InferenceCallError> {
    let payload = json!({
        "messages": [
            {"role": "user", "content": build_boolean_content(question, document)}
        ],
        // Thinking off (Qwen3 reads this template kwarg) — infer emits ONE label token, no CoT.
        "chat_template_kwargs": {"enable_thinking": false},
        "max_tokens": 1,
        "temperature": 0.0,
        "cache_prompt": false,
        // First-token logprobs supply calibrated confidence; top_logprobs includes
        // the true/false/unknown runner-up mass.
        "logprobs": true,
        "top_logprobs": 2,
    });
    let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
    let resp = send_when_available(|| client.post(&url).json(&payload))
        .await
        .map_err(|e| transport_failure(&e, format!("infer request failed: {e}")))?;
    let (status, body) = response_json("infer", resp).await?;
    if !status.is_success() {
        // Surface llama-server's error body instead of reducing it to an HTTP status.
        return Err(provider_row_error(status, &body));
    }
    Ok(parse_boolean(&body))
}

/// One Boolean inference against a three-way classifier GGUF: the prompt is rendered and
/// tokenized here (see [`super::classifier`]) and sent to llama-server's `/completion` as token
/// ids. Provider rejections stay on the row, as for [`call_boolean`].
pub(crate) async fn call_boolean_classifier(
    client: &Client,
    base_url: &str,
    classifier: &super::classifier::BooleanClassifier,
    question: &str,
    document: &str,
) -> Result<BooleanParsed, InferenceCallError> {
    let ids = classifier
        .prompt_ids(question, document)
        .map_err(InferenceCallError::Row)?;
    let payload = classifier.request(&ids);
    let url = format!("{}/completion", base_url.trim_end_matches('/'));
    let resp = send_when_available(|| client.post(&url).json(&payload))
        .await
        .map_err(|e| transport_failure(&e, format!("infer request failed: {e}")))?;
    let (status, body) = response_json("infer", resp).await?;
    if !status.is_success() {
        return Err(provider_row_error(status, &body));
    }
    Ok(classifier.parse(&body))
}

/// One Boolean row against a served classifier's `/classify` (a vLLM pooling model): the prompt
/// is rendered and tokenized here from the classifier contract and sent as token ids, so the
/// server never re-tokenizes or truncates it. Provider rejections stay on the row.
pub(crate) async fn call_boolean_classify(
    client: &Client,
    base_url: &str,
    model: &str,
    classifier: &super::classifier::BooleanClassifier,
    question: &str,
    document: &str,
) -> Result<BooleanParsed, InferenceCallError> {
    let ids = classifier
        .prompt_ids(question, document)
        .map_err(InferenceCallError::Row)?;
    let tokens = ids.len();
    let payload = super::classifier::BooleanClassifier::classify_request(model, &[ids]);
    let url = format!("{}/classify", base_url.trim_end_matches('/'));
    let resp = send_when_available(|| client.post(&url).json(&payload))
        .await
        .map_err(|e| transport_failure(&e, format!("classify request failed: {e}")))?;
    let (status, body) = response_json("infer:bool classify", resp).await?;
    if !status.is_success() {
        return Err(provider_row_error(status, &body));
    }
    let item = super::classifier::classified_items(&body, 1)?.remove(0);
    Ok(classifier.parse_classified(&item, tokens))
}

/// One Boolean row through a `/classify` list: rendered and tokenized here, answered with the
/// list's other rows, read with the classifier contract's label order.
async fn listed_classification(
    batcher: &Arc<ListBatcher<ClassifyList>>,
    classifier: &super::classifier::BooleanClassifier,
    question: &str,
    document: &str,
) -> Result<BooleanParsed, InferenceCallError> {
    let ids = classifier
        .prompt_ids(question, document)
        .map_err(InferenceCallError::Row)?;
    let (item, tokens) = batcher.submit(ids).await.unwrap_or_else(|_| {
        Err(InferenceCallError::Query(
            "classify list batcher stopped before replying".to_string(),
        ))
    })?;
    Ok(classifier.parse_classified(&item, tokens))
}

/// Server-owned HTTP pool, reactor and model-work budget. Reused across replenished
/// rows and expressions at one credential scope; never stores inference results.
/// Frozen shared borrows permit concurrent native calls.
#[pyclass(frozen)]
pub(crate) struct AiServingRuntime {
    runtime: Option<tokio::runtime::Runtime>,
    client: Client,
    /// One-row request budget (the upstream's concurrency), shared with list-rejection retries.
    capacity: Option<Arc<tokio::sync::Semaphore>>,
    /// List batchers, one per route's list settings, shared by every stream on this runtime.
    embed_lists: Mutex<HashMap<ListSettings, Arc<ListBatcher<EmbedList>>>>,
    prompt_lists: Mutex<HashMap<ListSettings, Arc<ListBatcher<PromptList>>>>,
    /// Boolean classifier lists (`/classify`), by list settings.
    classify_lists: Mutex<HashMap<ListSettings, Arc<ListBatcher<ClassifyList>>>>,
}

impl AiServingRuntime {
    fn build(api_key: Option<&str>, max_inflight: Option<usize>) -> PyResult<Self> {
        if max_inflight == Some(0) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "max_inflight must be positive",
            ));
        }
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("runtime: {e}")))?;
        let client = crate::ai::runtime::build_http_client(api_key)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self {
            runtime: Some(runtime),
            client,
            capacity: max_inflight.map(|n| Arc::new(tokio::sync::Semaphore::new(n))),
            embed_lists: Mutex::new(HashMap::new()),
            prompt_lists: Mutex::new(HashMap::new()),
            classify_lists: Mutex::new(HashMap::new()),
        })
    }

    /// The shared batcher for `settings`, created on first use with `tokenizer` (the one
    /// `settings.tokenizer_key` names).
    fn list_batcher<K: ListKind>(
        &self,
        batchers: &Mutex<HashMap<ListSettings, Arc<ListBatcher<K>>>>,
        settings: ListSettings,
        tokenizer: Option<Arc<Tokenizer>>,
    ) -> PyResult<Arc<ListBatcher<K>>> {
        let mut batchers = batchers.lock().expect("list batchers lock");
        if let Some(batcher) = batchers.get(&settings) {
            return Ok(Arc::clone(batcher));
        }
        let batcher = Arc::new(
            ListBatcher::new(
                settings.clone(),
                tokenizer,
                self.client.clone(),
                self.reactor().handle().clone(),
                self.capacity.clone(),
            )
            .map_err(pyo3::exceptions::PyValueError::new_err)?,
        );
        batchers.insert(settings, Arc::clone(&batcher));
        Ok(batcher)
    }

    /// The prompt-list batcher and chat template for a `vllm` text route configured with lists,
    /// or `None` (one chat request per row). Lists need the served model, the model's tokenizer
    /// (each token's bytes and each row's prompt tokens) and its chat template, both from the
    /// route's startup snapshot of its files.
    fn prompt_lists(
        &self,
        base_url: &str,
        lists: &PromptListArgs,
    ) -> PyResult<Option<PromptLists>> {
        if Dialect::parse(&lists.dialect)? != Dialect::Vllm || lists.batch_rows <= 1 {
            return Ok(None);
        }
        let missing = |what: &str| {
            pyo3::exceptions::PyValueError::new_err(format!("vllm prompt lists require {what}"))
        };
        let model = lists
            .served_model
            .clone()
            .ok_or_else(|| missing("the served model name"))?;
        let template = lists
            .template
            .clone()
            .ok_or_else(|| missing("the model's chat template"))?;
        let (tokenizer, key) = lists
            .tokenizer
            .clone()
            .ok_or_else(|| missing("the model's tokenizer"))?;
        let batcher = self.list_batcher(
            &self.prompt_lists,
            ListSettings {
                base_url: base_url.to_string(),
                model,
                rows: lists.batch_rows,
                requests: lists.batch_requests,
                tokenizer_key: Some(key),
            },
            Some(tokenizer),
        )?;
        Ok(Some((batcher, template)))
    }

    /// The `/classify` list batcher for a classifier route sending lists, or `None` (one
    /// `/classify` request per row).
    fn classify_lists(
        &self,
        base_url: &str,
        model: &str,
        batch_rows: usize,
        batch_requests: usize,
    ) -> PyResult<Option<Arc<ListBatcher<ClassifyList>>>> {
        if batch_rows <= 1 {
            return Ok(None);
        }
        self.list_batcher(
            &self.classify_lists,
            ListSettings {
                base_url: base_url.to_string(),
                model: model.to_string(),
                rows: batch_rows,
                requests: batch_requests,
                tokenizer_key: None,
            },
            None,
        )
        .map(Some)
    }

    pub(crate) fn reactor(&self) -> &tokio::runtime::Runtime {
        self.runtime
            .as_ref()
            .expect("serving runtime present until drop")
    }

    /// The pooled HTTP client every serving call on this runtime shares.
    pub(crate) fn client(&self) -> &Client {
        &self.client
    }

    async fn permit(&self) -> Option<tokio::sync::SemaphorePermit<'_>> {
        match &self.capacity {
            Some(capacity) => Some(
                capacity
                    .acquire()
                    .await
                    .expect("serving capacity is never closed"),
            ),
            None => None,
        }
    }
}

#[pymethods]
impl AiServingRuntime {
    #[new]
    #[pyo3(signature = (api_key=None, *, max_inflight=None))]
    fn new(api_key: Option<&str>, max_inflight: Option<usize>) -> PyResult<Self> {
        Self::build(api_key, max_inflight)
    }
}

impl Drop for AiServingRuntime {
    fn drop(&mut self) {
        // Like the engine's SafeRuntime, this owner can be released off-GIL or
        // from an async worker. Explicit serving teardown joins callers first.
        if let Some(runtime) = self.runtime.take() {
            runtime.shutdown_background();
        }
    }
}

fn batch_concurrency(concurrency: usize) -> PyResult<usize> {
    if concurrency == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "concurrency must be at least 1",
        ));
    }
    Ok(concurrency)
}

fn check_batch_cancel(py: Python<'_>, cancel_check: Option<&Py<PyAny>>) -> PyResult<()> {
    py.check_signals()?;
    if let Some(check) = cancel_check {
        if check.call0(py)?.is_truthy(py)? {
            return Err(pyo3::exceptions::PyInterruptedError::new_err(
                "inference batch cancelled",
            ));
        }
    }
    Ok(())
}

/// Await one item from a Flight-serving batch stream while continuing to observe the owning RPC's
/// cancellation callback and Python signals. Timing out drops only the temporary `next()` future,
/// not the buffered stream; returning on cancellation drops the stream and therefore every
/// in-flight reqwest future, propagating ordinary HTTP cancellation to llama-server.
pub(crate) fn next_batch_interruptible<S>(
    py: Python<'_>,
    rt: &tokio::runtime::Runtime,
    mut stream: Pin<&mut S>,
    cancel_check: Option<&Py<PyAny>>,
) -> PyResult<Option<S::Item>>
where
    S: Stream + Send + ?Sized,
    S::Item: Send,
{
    loop {
        check_batch_cancel(py, cancel_check)?;
        match py.detach(|| {
            rt.block_on(async {
                tokio::time::timeout(crate::query_cancel::POLL_INTERVAL, stream.as_mut().next())
                    .await
            })
        }) {
            Ok(item) => return Ok(item),
            Err(_) => continue,
        }
    }
}

fn equal_batch_lengths(left: usize, right: usize, names: &str) -> PyResult<()> {
    if left != right {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{names} must have equal lengths, got {left} and {right}"
        )));
    }
    Ok(())
}

/// Normalize one provider call for the Flight-serving batch adapters. A provider rejection becomes
/// the row's error string; a failure that prevented a trustworthy provider result aborts the Python
/// call, which the serving layer propagates as a failed Flight exchange. Calling this while the
/// buffered stream is live also drops/cancels the remaining in-flight HTTP futures on query failure.
fn serving_row<T>(
    face: &str,
    result: Result<T, InferenceCallError>,
) -> PyResult<Result<T, String>> {
    match result {
        Ok(value) => Ok(Ok(value)),
        Err(InferenceCallError::Row(message)) => Ok(Err(message)),
        Err(InferenceCallError::Query(message)) => Err(pyo3::exceptions::PyRuntimeError::new_err(
            format!("{face} failed before a trustworthy row result was available: {message}"),
        )),
        Err(InferenceCallError::Unreachable(message)) => Err(UpstreamUnreachableError::new_err(
            format!("{face} lost its model server before a trustworthy row result was available: {message}"),
        )),
    }
}

/// Column adapters return input-ordered columns, but output order
/// must not hold completed model slots hostage. Collect indexed completions in the
/// batch's existing result allocation while the caller replenishes unordered work.
fn collect_serving_rows<S, T>(
    py: Python<'_>,
    rt: &tokio::runtime::Runtime,
    stream: S,
    count: usize,
    face: &str,
    cancel_check: Option<&Py<PyAny>>,
) -> PyResult<Vec<Result<T, String>>>
where
    S: Stream<Item = (usize, Result<T, InferenceCallError>)> + Send,
    T: Send,
{
    futures::pin_mut!(stream);
    let mut rows: Vec<_> = std::iter::repeat_with(|| None).take(count).collect();
    while let Some((index, row)) = next_batch_interruptible(py, rt, stream.as_mut(), cancel_check)?
    {
        rows[index] = Some(serving_row(face, row)?);
    }
    Ok(rows
        .into_iter()
        .map(|row| row.expect("one completion per enumerated serving input"))
        .collect())
}

/// Column entry used by the Flight serving adapter. Production streaming calls share the
/// caller-owned runtime and HTTP client. Calls admit up to `concurrency`
/// replenishing requests in flight within that owner's capacity. Provider
/// rejections stay row-local in the returned `error` column; transport, protocol, and malformed
/// batch/configuration state are outer Python exceptions. The local SQL path calls [`call_boolean`]
/// directly on its long-lived runtime.
#[pyfunction]
#[pyo3(signature = (
    base_url, questions, documents, concurrency=1, cancel_check=None, progress=None, *, runtime,
    dialect="llama.cpp", served_model=None, batch_rows=1, batch_requests=1, files=None
))]
#[allow(clippy::too_many_arguments)] // Flat Python FFI boundary; preserve named optional arguments.
pub(crate) fn boolean_batch(
    py: Python<'_>,
    base_url: &str,
    questions: Vec<Option<String>>,
    documents: Vec<Option<String>>,
    concurrency: usize,
    cancel_check: Option<Py<PyAny>>,
    progress: Option<BatchProgress>,
    runtime: PyRef<'_, AiServingRuntime>,
    dialect: &str,
    served_model: Option<String>,
    batch_rows: usize,
    batch_requests: usize,
    files: Option<PyRef<'_, ServedModelFiles>>,
) -> PyResult<Py<PyDict>> {
    equal_batch_lengths(questions.len(), documents.len(), "questions and documents")?;
    let count = questions.len();
    let concurrency = batch_concurrency(concurrency)?;
    let context = &*runtime;
    // A classifier route (its startup snapshot carries a classifier contract) renders and
    // tokenizes each row here and asks the server's `/classify`; otherwise one generated token.
    let classifier = files.as_deref().and_then(|f| f.classifier.clone());
    let (lists, classify) = match &classifier {
        Some(classifier) => {
            if Dialect::parse(dialect)? != Dialect::Vllm {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "a Boolean classifier route needs a vllm endpoint (it serves /classify)",
                ));
            }
            let model = served_model.clone().ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err(
                    "a Boolean classifier route requires its served model name",
                )
            })?;
            let batcher = context.classify_lists(base_url, &model, batch_rows, batch_requests)?;
            (None, Some((Arc::clone(classifier), model, batcher)))
        }
        None => (
            context.prompt_lists(
                base_url,
                &PromptListArgs::new(
                    dialect,
                    served_model,
                    batch_rows,
                    batch_requests,
                    files.as_deref(),
                ),
            )?,
            None,
        ),
    };
    let listed = lists.is_some() || classify.as_ref().is_some_and(|(_, _, b)| b.is_some());
    let params = Arc::new(boolean_list_params());
    let rt = context.reactor();
    let client = &context.client;
    let stream = futures::stream::iter(questions.into_iter().zip(documents))
        .enumerate()
        .map(|(index, (question, document))| {
            let client = &client;
            let progress = progress.as_ref();
            let context = &context;
            let lists = lists.as_ref();
            let classify = classify.as_ref();
            let params = &params;
            async move {
                let result = match (question, document, lists) {
                    (Some(question), Some(document), _) if classify.is_some() => {
                        let (classifier, model, batcher) = classify.expect("checked above");
                        match batcher {
                            Some(batcher) => {
                                listed_classification(batcher, classifier, &question, &document)
                                    .await
                            }
                            None => {
                                let _permit = context.permit().await;
                                call_boolean_classify(
                                    client, base_url, model, classifier, &question, &document,
                                )
                                .await
                            }
                        }
                    }
                    (Some(question), Some(document), Some((batcher, template))) => {
                        let content = build_boolean_content(&question, &document);
                        listed_completion(batcher, template, &content, params)
                            .await
                            .map(|completion| parse_boolean(&completion))
                    }
                    (Some(question), Some(document), None) => {
                        let _permit = context.permit().await;
                        call_boolean(client, base_url, &question, &document).await
                    }
                    _ => Ok(BooleanParsed::null()),
                };
                if let Some(progress) = progress {
                    if !matches!(&result, Err(InferenceCallError::Query(_))) {
                        progress.completed.fetch_add(1, Ordering::Relaxed);
                    }
                }
                (index, result)
            }
        })
        // List rows wait in the batcher, not here: admit them all, so they can share a list.
        .buffer_unordered(if listed { count.max(1) } else { concurrency });
    let rows = collect_serving_rows(py, rt, stream, count, "infer:bool", cancel_check.as_ref())?;

    let mut output = Vec::with_capacity(rows.len());
    let mut confidence = Vec::with_capacity(rows.len());
    let mut confidence_error = Vec::with_capacity(rows.len());
    let mut confidence_method = Vec::with_capacity(rows.len());
    let mut raw_token = Vec::with_capacity(rows.len());
    let mut error = Vec::with_capacity(rows.len());
    let mut prompt_n = Vec::with_capacity(rows.len());
    let mut prompt_ms = Vec::with_capacity(rows.len());
    let mut predicted_n = Vec::with_capacity(rows.len());
    let mut predicted_ms = Vec::with_capacity(rows.len());
    let mut probabilities = Vec::with_capacity(rows.len());
    for row in rows {
        match row {
            Ok(parsed) => {
                probabilities.push(parsed.probabilities.map(|p| p.to_vec()));
                let (score, score_error, method) = parsed.confidence.wire_parts();
                output.push(parsed.answer);
                confidence.push(score);
                confidence_error.push(score_error.map(str::to_string));
                confidence_method.push(method.map(str::to_string));
                raw_token.push(parsed.raw_token);
                error.push(None);
                prompt_n.push(parsed.prompt_n);
                prompt_ms.push(parsed.prompt_ms);
                predicted_n.push(parsed.predicted_n);
                predicted_ms.push(parsed.predicted_ms);
            }
            Err(row_error) => {
                probabilities.push(None);
                output.push(None);
                confidence.push(None);
                confidence_error.push(None);
                confidence_method.push(None);
                raw_token.push(None);
                error.push(Some(row_error));
                prompt_n.push(None);
                prompt_ms.push(None);
                predicted_n.push(None);
                predicted_ms.push(None);
            }
        }
    }
    let result = PyDict::new(py);
    result.set_item("output", output)?;
    result.set_item("confidence", confidence)?;
    result.set_item("raw_token", raw_token)?;
    result.set_item("confidence_method", confidence_method)?;
    result.set_item("confidence_error", confidence_error)?;
    result.set_item("error", error)?;
    result.set_item("prompt_n", prompt_n)?;
    result.set_item("prompt_ms", prompt_ms)?;
    result.set_item("predicted_n", predicted_n)?;
    result.set_item("predicted_ms", predicted_ms)?;
    // `[true, false, unknown]` per classifier row, else None.
    result.set_item("probabilities", probabilities)?;
    Ok(result.unbind())
}

/// Token budget for general constrained or free-form `infer` generation. It bounds runaway
/// generation. Length termination is not proof of invalid constrained JSON: complete constrained
/// output may be accepted; incomplete constrained or truncated free-form output gets a targeted
/// row error. Length-terminated responses are excluded from cache publication.
pub(crate) const INFER_N_PREDICT: i64 = 1024;

/// Build model-template-independent instructions followed by the input document.
fn build_infer_content(question: &str, document: &str, instruction: Option<&str>) -> String {
    format!(
        "{question}{}\n\n## Document:\n{document}",
        instruction.unwrap_or("")
    )
}

fn build_infer_image_content(question: &str, instruction: Option<&str>) -> String {
    format!(
        "{question}\n\nBase your answer on the attached image.{}",
        instruction.unwrap_or("")
    )
}

/// Render once per schema. Scalar instructions describe the answer rather than the schema object;
/// the unchanged response_format grammar still enforces types, enum membership and numeric bounds.
pub(crate) fn json_instruction(schema: &Value, pretty: &str) -> String {
    let instruction = match schema.get("type").and_then(Value::as_str) {
        Some("boolean") => "Respond with only true or false".to_string(),
        Some("integer") => "Respond with only an integer".to_string(),
        Some("number") => "Respond with only a number".to_string(),
        Some("string") if schema.get("enum").and_then(Value::as_array).is_some() => {
            let labels = schema["enum"]
                .as_array()
                .unwrap()
                .iter()
                .map(Value::to_string)
                .collect::<Vec<_>>()
                .join(", ");
            format!("Respond with exactly one of these JSON strings: {labels}")
        }
        _ => {
            return format!(
                "\n\nRespond with ONLY a JSON value conforming to this JSON Schema \
             (no prose, no markdown fences):\n{pretty}"
            )
        }
    };
    format!("\n\n{instruction} (no prose, no markdown fences).")
}

/// The `document` arg of an `infer` call for ONE row: text (the classic path) OR an encoded image
/// (the `read_images` `image` column, `large_binary` — VLM inference). The array type at plan time
/// picks the branch; this owns the per-row value so it can cross the async boundary. `Eq`/`Hash`/`Clone`
/// so it is a within-batch dedup key above the compute port (`call.rs::dedup_inputs`) — identical
/// documents/images infer once (image bytes hash, cheap next to a VLM call).
#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) enum InferInput {
    Text(String),
    Image(Vec<u8>),
}

/// The embedding face accepts the same owned text/image cell shape as generative inference. The
/// alias is intentional: input ownership, dedup semantics, image sniffing, and async safety are
/// identical; only the HTTP payload and response parser differ.
pub(crate) type EmbedInput = InferInput;

pub(crate) const QWEN3_VL_MEDIA_MARKER: &str = "<__media__>";
/// The Qwen3-VL-Embedding default system instruction, inside [`QWEN3_VL_PROMPT_PREFIX`].
const QWEN3_VL_INSTRUCTION: &str = "Represent the user's input.";
const QWEN3_VL_PROMPT_PREFIX: &str =
    "<|im_start|>system\nRepresent the user's input.<|im_end|>\n<|im_start|>user\n";
const QWEN3_VL_PROMPT_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n";

/// Render the pinned Qwen3-VL-Embedding chat template with its default system instruction.
///
/// llama-server's embeddings endpoint tokenizes strings as-is; unlike `/chat/completions`, it does
/// not apply the GGUF chat template. Qwen pools the final assistant-prefix token, so both text and
/// image inputs must arrive in the exact training-time conversation shape. For an image, libmtmd
/// replaces the media marker and adds Qwen's vision boundary tokens itself.
fn qwen3_vl_embedding_prompt(content: &str) -> String {
    format!("{QWEN3_VL_PROMPT_PREFIX}{content}{QWEN3_VL_PROMPT_SUFFIX}")
}

/// Base64 `data:` URI for an encoded image — the `image_url` payload the OpenAI multimodal content
/// shape wants. The mime is sniffed from the magic bytes (reusing the `image` crate we already probe
/// with); llama-server decodes by content, so the label is belt-and-suspenders, defaulting to png.
fn image_data_uri(bytes: &[u8]) -> String {
    use base64::Engine as _;
    let mime = image::guess_format(bytes)
        .map(|f| f.to_mime_type())
        .unwrap_or("image/png");
    let b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
    format!("data:{mime};base64,{b64}")
}

/// The chat `content` for one `infer` row: a plain string for text (unchanged — the proven path), or
/// the OpenAI multimodal parts array `[{text}, {image_url}]` for an image. `content` accepting either
/// a string or a parts array is the OpenAI API's own shape, so the `response_format` json_schema
/// constraint below is orthogonal and composes for free.
/// `prompt_instruction` is `None` for the FREE-FORM decoding mode (`infer(..., TEXT)`) — no schema is
/// rendered into the prompt because no grammar constrains the reply.
fn build_infer_message_content(
    question: &str,
    input: &InferInput,
    prompt_instruction: Option<&str>,
) -> Value {
    match input {
        InferInput::Text(document) => {
            Value::String(build_infer_content(question, document, prompt_instruction))
        }
        InferInput::Image(bytes) => json!([
            {"type": "text", "text": build_infer_image_content(question, prompt_instruction)},
            {"type": "image_url", "image_url": {"url": image_data_uri(bytes)}},
        ]),
    }
}

/// The grammar half of an `infer` request — the provider-neutral JSON Schema, its semantically
/// equivalent local llama.cpp adaptation, and the canonical prompt rendering. `Copy` and borrowed:
/// all are plan-time constants (`parse_infer_schema`), threaded down rather than rebuilt per row.
///
/// `Option<InferConstraint>` is the decoding mode ON THE WIRE: `Some` = constrained, `None` =
/// free-form. Making it one optional value rather than two independently-optional arguments is what
/// stops a caller from rendering a schema into the prompt while imposing no grammar (or the reverse).
#[derive(Clone, Copy)]
pub(crate) struct InferConstraint<'a> {
    /// Provider-neutral contract used for remote transport and cache/prompt identity.
    pub(crate) canonical_json_schema: &'a Value,
    /// Semantically equivalent schema adapted only for the local llama.cpp grammar compiler.
    pub(crate) llama_cpp_json_schema: &'a Value,
    pub(crate) prompt_instruction: &'a str,
}

/// One `infer` inference over HTTP: POST `messages` to the OpenAI-compatible
/// `/v1/chat/completions`, so `llama-server` applies the MODEL'S OWN chat template (from the GGUF) —
/// correct for any model, no hardcoded wrapper. With a `constraint`, a `json_schema`
/// `response_format` rides along and llama.cpp compiles it to a GBNF grammar; without one the model
/// generates freely and the content is the answer verbatim. Thinking is disabled engine-wide via
/// `chat_template_kwargs: {enable_thinking: false}` (harmless on models whose template ignores it).
/// Valid provider rejections become row errors; failures to execute or trust the call abort the
/// query.
pub(crate) async fn call_infer(
    client: &Client,
    base_url: &str,
    question: &str,
    input: &InferInput,
    constraint: Option<InferConstraint<'_>>,
) -> Result<InferParsed, InferenceCallError> {
    let mut payload = json!({
        "messages": [
            {"role": "user", "content": build_infer_message_content(
                question, input, constraint.map(|constraint| constraint.prompt_instruction))}
        ],
        // Disable chain-of-thought engine-wide (Qwen3 etc. read this template kwarg; models whose
        // template ignores it are unaffected). A constrained call forces JSON from the first token
        // regardless; a FREE-FORM call needs this to be honored or the reply is reasoning, not the
        // answer (measured: thinking on, the content comes back empty at this budget).
        "chat_template_kwargs": {"enable_thinking": false},
        "max_tokens": INFER_N_PREDICT,
        "temperature": 0.0,
    });
    let confidence_mode =
        super::confidence::ConfidenceMode::for_schema(constraint.map(|c| c.canonical_json_schema));
    payload["logprobs"] = json!(true);
    // Free-form decoding omits `response_format` ENTIRELY — not an empty or permissive schema. A
    // root `{"type":"string"}` grammar would still force a JSON-escaped, quote-wrapped string, which
    // is the shape this mode exists to avoid.
    if let Some(c) = constraint {
        payload["response_format"] = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "output",
                "strict": true,
                "schema": c.llama_cpp_json_schema
            }
        });
    }
    let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
    let resp = send_when_available(|| client.post(&url).json(&payload))
        .await
        .map_err(|e| transport_failure(&e, format!("infer request failed: {e}")))?;
    let status = resp.status();
    // Read the body once, then share the parsed tree between output/timing extraction and the
    // in-process Rust confidence adapter below. Keeping the text until status validation also makes a
    // non-2xx provider response diagnostic rather than discarding its JSON body.
    let response_json = resp.text().await.map_err(|e| {
        transport_failure(
            &e,
            format!("infer response body unreadable ({status}): {e}"),
        )
    })?;
    let body: Value = serde_json::from_str(&response_json).map_err(|e| {
        InferenceCallError::Query(format!("infer response not JSON ({status}): {e}"))
    })?;
    if !status.is_success() {
        return Err(provider_row_error(status, &body));
    }
    Ok(scored_infer(&body, confidence_mode))
}

/// Parse one chat-shaped `infer` response and score confidence when its root type requests it.
/// Scoring happens here, while the completion is in hand and this thread owns it: `parse_infer` has
/// already taken the content and timings off the same `Value`, and scoring is one more walk of it.
/// A response that lands exactly on the token limit may still contain complete JSON, so truncation
/// does not suppress scoring; it only prevents cache admission. Empty responses have nothing to
/// align and remain `NotRequested`.
fn scored_infer(body: &Value, mode: super::confidence::ConfidenceMode) -> InferParsed {
    let mut parsed = parse_infer(body);
    if parsed.should_score_confidence() {
        parsed.confidence = super::confidence::score_completion_mode(body, mode);
    }
    parsed
}

/// A route's prompt-list batcher and the chat template its rows are rendered with.
type PromptLists = (Arc<ListBatcher<PromptList>>, Arc<ChatTemplate>);

/// How a route sends text rows: the endpoint's list settings, as the serving layer passes them.
pub(crate) struct PromptListArgs {
    pub(crate) dialect: String,
    pub(crate) served_model: Option<String>,
    pub(crate) batch_rows: usize,
    pub(crate) batch_requests: usize,
    /// The route's tokenizer and its bytes' SHA-256, from its startup snapshot.
    pub(crate) tokenizer: Option<(Arc<Tokenizer>, String)>,
    pub(crate) template: Option<Arc<ChatTemplate>>,
}

impl PromptListArgs {
    fn new(
        dialect: &str,
        served_model: Option<String>,
        batch_rows: usize,
        batch_requests: usize,
        files: Option<&ServedModelFiles>,
    ) -> Self {
        Self {
            dialect: dialect.to_string(),
            served_model,
            batch_rows,
            batch_requests,
            tokenizer: files.and_then(|f| f.tokenizer.clone()),
            template: files.and_then(|f| f.template.clone()),
        }
    }
}

/// One text row through a prompt list: rendered with the model's chat template, answered in the
/// chat-completion shape. A template that cannot render is configuration, so the query fails.
async fn listed_completion(
    batcher: &Arc<ListBatcher<PromptList>>,
    template: &ChatTemplate,
    content: &str,
    params: &Arc<serde_json::Map<String, Value>>,
) -> Result<Value, InferenceCallError> {
    let prompt = template
        .render(content)
        .map_err(InferenceCallError::Query)?;
    batcher
        .submit(PromptRow {
            prompt,
            params: Arc::clone(params),
        })
        .await
        .unwrap_or_else(|_| {
            Err(InferenceCallError::Query(
                "prompt list batcher stopped before replying".to_string(),
            ))
        })
}

/// Request parameters a list shares, as the chat request sets them. Boolean: one token with its
/// runner-up; `infer`: the generation budget, emitted-token logprobs (per-row output tokens and
/// confidence) and, when constrained, the same schema the chat request enforces.
fn boolean_list_params() -> serde_json::Map<String, Value> {
    json!({"max_tokens": 1, "temperature": 0.0, "logprobs": 2})
        .as_object()
        .expect("object")
        .clone()
}

fn infer_list_params(constraint: Option<InferConstraint<'_>>) -> serde_json::Map<String, Value> {
    let mut params = json!({"max_tokens": INFER_N_PREDICT, "temperature": 0.0, "logprobs": 0})
        .as_object()
        .expect("object")
        .clone();
    if let Some(c) = constraint {
        params.insert(
            "structured_outputs".to_string(),
            json!({"json": c.llama_cpp_json_schema}),
        );
    }
    params
}

/// Structured/free-form Flight serving batch. The optional JSON schema is compiled once per batch,
/// and scoring happens in Rust while each response still owns its token/logprob payload.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    base_url, questions, documents, json_schema=None, concurrency=1, cancel_check=None,
    image_documents=None, progress=None, *, runtime, dialect="llama.cpp", served_model=None,
    batch_rows=1, batch_requests=1, files=None
))]
pub(crate) fn infer_batch(
    py: Python<'_>,
    base_url: &str,
    questions: Vec<Option<String>>,
    documents: Vec<Option<String>>,
    json_schema: Option<&str>,
    concurrency: usize,
    cancel_check: Option<Py<PyAny>>,
    image_documents: Option<Vec<Option<Vec<u8>>>>,
    progress: Option<BatchProgress>,
    runtime: PyRef<'_, AiServingRuntime>,
    dialect: &str,
    served_model: Option<String>,
    batch_rows: usize,
    batch_requests: usize,
    files: Option<PyRef<'_, ServedModelFiles>>,
) -> PyResult<Py<PyDict>> {
    equal_batch_lengths(questions.len(), documents.len(), "questions and documents")?;
    let count = questions.len();
    if let Some(images) = &image_documents {
        equal_batch_lengths(questions.len(), images.len(), "questions and images")?;
        if documents.iter().any(Option::is_some) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "image batches cannot include text documents",
            ));
        }
    }
    let inputs: Vec<Option<InferInput>> = match image_documents {
        Some(images) => images
            .into_iter()
            .map(|image| image.map(InferInput::Image))
            .collect(),
        None => documents
            .into_iter()
            .map(|text| text.map(InferInput::Text))
            .collect(),
    };
    let concurrency = batch_concurrency(concurrency)?;
    let compiled: Option<(Value, Value, String)> = match json_schema {
        Some(s) => {
            let canonical: Value = serde_json::from_str(s).map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!("json_schema: {e}"))
            })?;
            let llama_cpp = super::schema::llama_cpp_schema_for_transport(&canonical);
            let pretty =
                serde_json::to_string_pretty(&canonical).unwrap_or_else(|_| canonical.to_string());
            let instruction = json_instruction(&canonical, &pretty);
            Some((canonical, llama_cpp, instruction))
        }
        None => None,
    };
    let context = &*runtime;
    let rt = context.reactor();
    let client = &context.client;
    let constraint = compiled
        .as_ref()
        .map(|(canonical, llama_cpp, instruction)| InferConstraint {
            canonical_json_schema: canonical,
            llama_cpp_json_schema: llama_cpp,
            prompt_instruction: instruction,
        });
    // Text rows only: an image row's content is not a rendered string.
    let lists = if inputs
        .iter()
        .flatten()
        .any(|i| matches!(i, InferInput::Image(_)))
    {
        None
    } else {
        context.prompt_lists(
            base_url,
            &PromptListArgs::new(
                dialect,
                served_model,
                batch_rows,
                batch_requests,
                files.as_deref(),
            ),
        )?
    };
    let params = Arc::new(infer_list_params(constraint));
    let stream = futures::stream::iter(questions.into_iter().zip(inputs))
        .enumerate()
        .map(|(index, (question, document))| {
            let client = &client;
            let progress = progress.as_ref();
            let context = &context;
            let lists = lists.as_ref();
            let params = &params;
            async move {
                let result = match (question, document, lists) {
                    (Some(question), Some(InferInput::Text(text)), Some((batcher, template))) => {
                        let content = build_infer_content(
                            &question,
                            &text,
                            constraint.map(|c| c.prompt_instruction),
                        );
                        listed_completion(batcher, template, &content, params)
                            .await
                            .map(|completion| {
                                scored_infer(
                                    &completion,
                                    super::confidence::ConfidenceMode::for_schema(
                                        constraint.map(|c| c.canonical_json_schema),
                                    ),
                                )
                            })
                    }
                    (Some(question), Some(document), _) => {
                        let _permit = context.permit().await;
                        call_infer(client, base_url, &question, &document, constraint).await
                    }
                    _ => Ok(InferParsed::null()),
                };
                if let Some(progress) = progress {
                    if !matches!(&result, Err(InferenceCallError::Query(_))) {
                        progress.completed.fetch_add(1, Ordering::Relaxed);
                    }
                }
                (index, result)
            }
        })
        // List rows wait in the batcher, not here: admit them all, so they can share a list.
        .buffer_unordered(if lists.is_some() {
            count.max(1)
        } else {
            concurrency
        });
    let rows = collect_serving_rows(py, rt, stream, count, "infer", cancel_check.as_ref())?;

    let mut output_json = Vec::with_capacity(rows.len());
    let mut confidence_json = Vec::with_capacity(rows.len());
    let mut confidence_error = Vec::with_capacity(rows.len());
    let mut confidence_method = Vec::with_capacity(rows.len());
    let mut truncated = Vec::with_capacity(rows.len());
    let mut error = Vec::with_capacity(rows.len());
    let mut prompt_n = Vec::with_capacity(rows.len());
    let mut prompt_ms = Vec::with_capacity(rows.len());
    let mut predicted_n = Vec::with_capacity(rows.len());
    let mut predicted_ms = Vec::with_capacity(rows.len());
    for row in rows {
        match row {
            Ok(parsed) => {
                let (score, score_error, method) = parsed.confidence.wire_parts();
                output_json.push(parsed.output_json);
                confidence_json.push(score.map(str::to_string));
                confidence_error.push(score_error.map(str::to_string));
                confidence_method.push(method.map(str::to_string));
                truncated.push(parsed.truncated);
                error.push(None);
                prompt_n.push(parsed.prompt_n);
                prompt_ms.push(parsed.prompt_ms);
                predicted_n.push(parsed.predicted_n);
                predicted_ms.push(parsed.predicted_ms);
            }
            Err(row_error) => {
                output_json.push(None);
                confidence_json.push(None);
                confidence_error.push(None);
                confidence_method.push(None);
                truncated.push(false);
                error.push(Some(row_error));
                prompt_n.push(None);
                prompt_ms.push(None);
                predicted_n.push(None);
                predicted_ms.push(None);
            }
        }
    }
    let result = PyDict::new(py);
    result.set_item("output_json", output_json)?;
    result.set_item("confidence_json", confidence_json)?;
    result.set_item("confidence_error", confidence_error)?;
    result.set_item("confidence_method", confidence_method)?;
    result.set_item("truncated", truncated)?;
    result.set_item("error", error)?;
    result.set_item("prompt_n", prompt_n)?;
    result.set_item("prompt_ms", prompt_ms)?;
    result.set_item("predicted_n", predicted_n)?;
    result.set_item("predicted_ms", predicted_ms)?;
    Ok(result.unbind())
}

/// Optionally L2-normalize the raw embedding (divide by the f32 L2 norm; a 0 norm is left as-is, no
/// divide). The norm accumulates in f32 to match numpy's single-precision `linalg.norm`; ULP
/// differences vs BLAS are immaterial (the upstream GPU vector isn't bit-deterministic). The vector
/// is returned at the model's **native width** (no MRL slice; the width is whatever the pinned
/// model emits).
pub(crate) fn normalize_vector(mut v: Vec<f32>, normalize: bool) -> Vec<f32> {
    if normalize {
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm != 0.0 {
            for x in &mut v {
                *x /= norm;
            }
        }
    }
    v
}

/// One successful embedding response. Token usage stays internal progress telemetry: the public
/// Arrow envelope remains the vector, while an endpoint that supplies authoritative OpenAI-style
/// usage can opt this row into the cumulative input-token count. `None` means unavailable, never
/// an inferred token count.
#[derive(Debug)]
pub(crate) struct EmbedParsed {
    pub(crate) vector: Vec<f32>,
    pub(crate) processed_tokens: Option<u64>,
}

/// One `embed` inference over HTTP: send text or supported image input through the route dialect, parse the pooled vector
/// (`data[0].embedding`), then optionally normalize. `base_url` may be a resident loopback or authenticated hosted upstream URL. Valid provider rejections stay on their row; failures to execute or trust the call abort
/// the query.
pub(crate) async fn call_embed(
    client: &Client,
    target: EmbedTarget<'_>,
    input: &EmbedInput,
    normalize: bool,
) -> Result<EmbedParsed, InferenceCallError> {
    let url = format!("{}/v1/embeddings", target.base_url.trim_end_matches('/'));
    let payload = embed_payload(input, target).map_err(InferenceCallError::Query)?;
    let resp = send_when_available(|| client.post(&url).json(&payload))
        .await
        .map_err(|e| {
            let message = format!(
                "embed request failed: {e} (timeout={}, connect={}, request={})",
                e.is_timeout(),
                e.is_connect(),
                e.is_request()
            );
            transport_failure(&e, message)
        })?;
    let (status, body) = response_json("embed", resp).await?;
    if !status.is_success() {
        return Err(provider_row_error(status, &body));
    }
    let raw = body
        .get("data")
        .and_then(|d| d.get(0))
        .and_then(|e| e.get("embedding"))
        .ok_or_else(|| {
            InferenceCallError::Query(format!("embed response missing data[0].embedding: {body}"))
        })?;
    let vector = embedding_vector(raw)?;
    let processed_tokens = body.get("usage").and_then(|usage| {
        usage
            .get("total_tokens")
            .and_then(Value::as_u64)
            .or_else(|| usage.get("prompt_tokens").and_then(Value::as_u64))
    });
    Ok(EmbedParsed {
        vector: normalize_vector(vector, normalize),
        processed_tokens,
    })
}

/// One response vector, in either encoding a server returns: a JSON array of numbers
/// (`encoding_format: float`, llama.cpp's) or base64 of little-endian float32 (`encoding_format:
/// base64`, which the `vllm` dialect requests: the same float32 values without their decimal text,
/// measured +30% for short rows). A non-numeric or non-finite element, or bytes that are not whole
/// float32s, is a MALFORMED response, not a legitimate 0.0 — silently coercing it would ship a
/// corrupt vector that poisons every downstream cosine. Surface it.
pub(crate) fn embedding_vector(raw: &Value) -> Result<Vec<f32>, InferenceCallError> {
    let malformed = |why: String| InferenceCallError::Query(format!("embed response {why}"));
    let vector: Vec<f32> = match raw {
        Value::Array(items) => items
            .iter()
            .map(|x| {
                x.as_f64()
                    .map(|f| f as f32)
                    .ok_or_else(|| malformed(format!("has a non-numeric element: {x}")))
            })
            .collect::<Result<_, _>>()?,
        Value::String(encoded) => {
            use base64::Engine as _;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(encoded)
                .map_err(|e| malformed(format!("has an invalid base64 embedding: {e}")))?;
            let (floats, rest) = bytes.as_chunks::<4>();
            if !rest.is_empty() {
                return Err(malformed(format!(
                    "has a base64 embedding of {} bytes, not whole float32s",
                    bytes.len()
                )));
            }
            floats.iter().map(|b| f32::from_le_bytes(*b)).collect()
        }
        other => {
            return Err(malformed(format!(
                "has an embedding that is neither numbers nor base64: {other}"
            )))
        }
    };
    if let Some(bad) = vector.iter().find(|x| !x.is_finite()) {
        return Err(malformed(format!("has a non-finite element: {bad}")));
    }
    Ok(vector)
}

/// The `/v1/embeddings` request for one row in the target's dialect.
///
/// Text is the same in both: the managed Qwen3-VL contract renders its pinned chat template (the
/// endpoint applies none to `input`), a raw-contract endpoint receives the caller's text. Only the
/// managed contract embeds images, in each dialect's own multimodal shape:
///
/// - **llama.cpp:** a fully formatted prompt plus parallel bitmap data. llama.cpp's multimodal API
///   defines `<__media__>` as its canonical marker, but the server now randomizes that marker
///   unless `LLAMA_MEDIA_MARKER` is set, so both managed process launchers pin it to this
///   transport constant's value. The managed route also pins a minimum llama.cpp build validated
///   against this contract.
/// - **vLLM:** the same conversation as chat `messages` (system instruction, the image, an empty
///   assistant turn continued in place), the form vLLM's multimodal processor accepts. Its rendered
///   text is the llama.cpp prompt's.
///
/// A raw-contract image call is rejected instead of claiming one prompt contract while
/// sending another.
fn embed_payload(input: &EmbedInput, target: EmbedTarget<'_>) -> Result<Value, String> {
    let mut payload = match input {
        EmbedInput::Text(text) => json!({
            "input": if target.qwen3_vl {
                qwen3_vl_embedding_prompt(text)
            } else {
                text.clone()
            }
        }),
        EmbedInput::Image(_) if !target.qwen3_vl => {
            return Err(
                "image embeddings require the managed qwen3-vl-chat-v1 prompt contract".to_string(),
            )
        }
        EmbedInput::Image(bytes) => match target.dialect {
            Dialect::LlamaCpp => {
                use base64::Engine as _;
                let image = base64::engine::general_purpose::STANDARD.encode(bytes);
                json!({
                    "input": [{
                        "prompt_string": qwen3_vl_embedding_prompt(QWEN3_VL_MEDIA_MARKER),
                        "multimodal_data": [image]
                    }]
                })
            }
            Dialect::Vllm => json!({
                "messages": [
                    {"role": "system", "content": [{"type": "text", "text": QWEN3_VL_INSTRUCTION}]},
                    {"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": image_data_uri(bytes)}},
                        {"type": "text", "text": ""},
                    ]},
                    {"role": "assistant", "content": [{"type": "text", "text": ""}]},
                ],
                "continue_final_message": true,
            }),
        },
    };
    if target.dialect == Dialect::Vllm {
        let model = target.model.ok_or_else(|| {
            "a vllm embedding endpoint requires its served model name".to_string()
        })?;
        payload["model"] = json!(model);
        payload["encoding_format"] = json!("base64");
        payload["add_special_tokens"] = json!(true);
        payload["use_activation"] = json!(false);
    }
    Ok(payload)
}

pub(crate) const EMBED_PROMPT_RAW: &str = "raw";
pub(crate) const EMBED_PROMPT_QWEN3_VL_V1: &str = "qwen3-vl-chat-v1";

/// The upstream server's wire dialect, declared by its endpoint and never guessed. Prompts,
/// envelopes, errors and cancellation are shared; only request payloads differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dialect {
    /// llama-server: Chowder's local resident, and the default for a configured endpoint.
    LlamaCpp,
    /// vLLM's OpenAI-compatible server: chat-form image embeddings and `input` lists.
    Vllm,
}

impl Dialect {
    pub(crate) fn parse(name: &str) -> PyResult<Self> {
        match name {
            "llama.cpp" => Ok(Self::LlamaCpp),
            "vllm" => Ok(Self::Vllm),
            other => Err(pyo3::exceptions::PyValueError::new_err(format!(
                "unknown upstream dialect {other:?}; expected \"llama.cpp\" or \"vllm\""
            ))),
        }
    }
}

/// Where one embedding request goes and in which dialect. `model` is the served model name vLLM
/// routes by; llama-server serves one model and ignores it.
#[derive(Clone, Copy)]
pub(crate) struct EmbedTarget<'a> {
    pub(crate) base_url: &'a str,
    pub(crate) dialect: Dialect,
    pub(crate) model: Option<&'a str>,
    pub(crate) qwen3_vl: bool,
}

impl<'a> EmbedTarget<'a> {
    /// Chowder's own llama-server resident.
    pub(crate) fn llama_cpp(base_url: &'a str, qwen3_vl: bool) -> Self {
        Self {
            base_url,
            dialect: Dialect::LlamaCpp,
            model: None,
            qwen3_vl,
        }
    }
}

fn qwen3_vl_prompt_contract(contract: &str) -> PyResult<bool> {
    match contract {
        EMBED_PROMPT_RAW => Ok(false),
        EMBED_PROMPT_QWEN3_VL_V1 => Ok(true),
        other => Err(pyo3::exceptions::PyValueError::new_err(format!(
            "unknown embedding prompt contract {other:?}; expected {EMBED_PROMPT_RAW:?} or \
             {EMBED_PROMPT_QWEN3_VL_V1:?}"
        ))),
    }
}

/// Embedding Flight serving batch. The prompt contract is explicit because `/v1/embeddings` does
/// not apply a GGUF chat template: managed Qwen3-VL inputs need the v1 wrapper, while raw-contract
/// OpenAI embedders must receive the caller text unchanged.
///
/// Rows are text, or encoded images (`images`, managed contract only). On a `vllm` endpoint with
/// `batch_rows > 1`, text rows go through the runtime's shared list batcher; every other row is
/// one request under the runtime's capacity. Either way each row completes on its own reply.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    base_url, texts, normalize, prompt_contract, concurrency=1, cancel_check=None, images=None,
    *, runtime, dialect="llama.cpp", served_model=None, batch_rows=1, batch_requests=1,
    files=None
))]
pub(crate) fn embed_batch(
    py: Python<'_>,
    base_url: &str,
    texts: Vec<Option<String>>,
    normalize: bool,
    prompt_contract: &str,
    concurrency: usize,
    cancel_check: Option<Py<PyAny>>,
    images: Option<Vec<Option<Vec<u8>>>>,
    runtime: PyRef<'_, AiServingRuntime>,
    dialect: &str,
    served_model: Option<String>,
    batch_rows: usize,
    batch_requests: usize,
    files: Option<PyRef<'_, ServedModelFiles>>,
) -> PyResult<Py<PyDict>> {
    let concurrency = batch_concurrency(concurrency)?;
    let tokenizer = files.as_deref().and_then(|f| f.tokenizer.clone());
    let target = EmbedTarget {
        base_url,
        dialect: Dialect::parse(dialect)?,
        model: served_model.as_deref(),
        qwen3_vl: qwen3_vl_prompt_contract(prompt_contract)?,
    };
    if target.dialect == Dialect::Vllm && target.model.is_none() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "a vllm embedding endpoint requires its served model name",
        ));
    }
    let inputs: Vec<Option<EmbedInput>> = match images {
        Some(images) => {
            if texts.iter().any(Option::is_some) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "image batches cannot include text inputs",
                ));
            }
            equal_batch_lengths(texts.len(), images.len(), "texts and images")?;
            images
                .into_iter()
                .map(|i| i.map(EmbedInput::Image))
                .collect()
        }
        None => texts.into_iter().map(|t| t.map(EmbedInput::Text)).collect(),
    };
    let context = &*runtime;
    // Text lists are the vllm dialect's (llama-server parallelizes one-row requests in slots).
    let lists = match (target.dialect, target.model) {
        (Dialect::Vllm, Some(model)) if batch_rows > 1 => Some(context.list_batcher(
            &context.embed_lists,
            ListSettings {
                base_url: base_url.to_string(),
                model: model.to_string(),
                rows: batch_rows,
                requests: batch_requests,
                tokenizer_key: tokenizer.as_ref().map(|(_, key)| key.clone()),
            },
            tokenizer.map(|(tokenizer, _)| tokenizer),
        )?),
        _ => None,
    };
    let count = inputs.len();
    let rt = context.reactor();
    let client = &context.client;
    let stream = futures::stream::iter(inputs)
        .enumerate()
        .map(|(index, input)| {
            let lists = lists.as_ref();
            async move {
                let result = match input {
                    None => Ok(None),
                    Some(EmbedInput::Text(text)) if lists.is_some() => {
                        let prompt = if target.qwen3_vl {
                            qwen3_vl_embedding_prompt(&text)
                        } else {
                            text
                        };
                        let reply = lists.expect("checked above").submit(prompt).await;
                        reply
                            .unwrap_or_else(|_| {
                                Err(InferenceCallError::Query(
                                    "embed list batcher stopped before replying".to_string(),
                                ))
                            })
                            .map(|(vector, processed_tokens)| {
                                Some(EmbedParsed {
                                    vector: normalize_vector(vector, normalize),
                                    processed_tokens,
                                })
                            })
                    }
                    Some(input) => {
                        let _permit = context.permit().await;
                        call_embed(client, target, &input, normalize)
                            .await
                            .map(Some)
                    }
                };
                (index, result)
            }
        })
        // List rows wait in the batcher, not here: admit them all, so they can share a list.
        .buffer_unordered(if lists.is_some() {
            count.max(1)
        } else {
            concurrency
        });
    let rows = collect_serving_rows(py, rt, stream, count, "embed", cancel_check.as_ref())?;
    let mut vectors = Vec::with_capacity(rows.len());
    let mut errors = Vec::with_capacity(rows.len());
    let mut processed_tokens = Vec::with_capacity(rows.len());
    for row in rows {
        match row {
            Ok(Some(parsed)) => {
                processed_tokens.push(parsed.processed_tokens);
                vectors.push(Some(parsed.vector));
                errors.push(None);
            }
            Ok(None) => {
                processed_tokens.push(None);
                vectors.push(None);
                errors.push(None);
            }
            Err(error) => {
                processed_tokens.push(None);
                vectors.push(None);
                errors.push(Some(error));
            }
        }
    }
    let result = PyDict::new(py);
    result.set_item("vector", vectors)?;
    result.set_item("processed_tokens", processed_tokens)?;
    result.set_item("error", errors)?;
    Ok(result.unbind())
}

/// Whether a `vllm` route may send text rows as prompt lists: `None` when its chat template and
/// tokenizer load, the tokenizer yields exact token bytes and encodes rendered prompts to the
/// server's own token ids, and the server tokenizes rendered prompts exactly as its own chat
/// rendering; otherwise `(retryable, reason)`. `retryable` means the server could not be asked
/// yet. Each request is bounded, and `cancel_check` (the asking query's) stops the check.
#[pyfunction]
#[pyo3(signature = (base_url, served_model, files, cancel_check=None, *, runtime))]
pub(crate) fn prompt_list_conformance(
    py: Python<'_>,
    base_url: &str,
    served_model: &str,
    files: PyRef<'_, ServedModelFiles>,
    cancel_check: Option<Py<PyAny>>,
    runtime: PyRef<'_, AiServingRuntime>,
) -> PyResult<Option<(bool, String)>> {
    use super::prompt_lists::{byte_level, conformance, Nonconformance};

    let context = &*runtime;
    let template = files.template.clone();
    let tokenizer = files.tokenizer.clone().map(|(tokenizer, _)| tokenizer);
    let loaded = py.detach(|| {
        let template = template
            .ok_or_else(|| Nonconformance::fixed("the route has no chat template".to_string()))?;
        let tokenizer = tokenizer
            .ok_or_else(|| Nonconformance::fixed("the route has no tokenizer".to_string()))?;
        byte_level(&tokenizer).map_err(Nonconformance::fixed)?;
        Ok::<_, Nonconformance>((template, tokenizer))
    });
    let (template, tokenizer) = match loaded {
        Ok(loaded) => loaded,
        Err(n) => return Ok(Some((n.retryable, n.reason))),
    };
    let client = context.client.clone();
    let check = conformance(&client, base_url, served_model, &template, &tokenizer);
    futures::pin_mut!(check);
    let checked = loop {
        check_batch_cancel(py, cancel_check.as_ref())?;
        // The timer is created inside the runtime, as `block_on` enters it.
        let step = py.detach(|| {
            context.reactor().block_on(async {
                tokio::time::timeout(crate::query_cancel::POLL_INTERVAL, check.as_mut()).await
            })
        });
        if let Ok(result) = step {
            break result;
        }
    };
    Ok(checked.err().map(|n| (n.retryable, n.reason)))
}

#[cfg(test)]
mod embedding_vector_tests {
    use base64::Engine as _;
    use serde_json::json;

    use super::embedding_vector;

    fn b64(values: &[f32]) -> String {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        base64::engine::general_purpose::STANDARD.encode(bytes)
    }

    #[test]
    fn base64_carries_the_exact_float32_bits() {
        let values = [0.1_f32, -2.5e-7, 3.4e38, -0.0, f32::MIN_POSITIVE, 1.0 / 3.0];
        let decoded = embedding_vector(&json!(b64(&values))).unwrap();
        assert_eq!(
            decoded.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_number_array_still_decodes() {
        assert_eq!(
            embedding_vector(&json!([0.5, -1, 2.25])).unwrap(),
            [0.5, -1.0, 2.25]
        );
    }

    #[test]
    fn malformed_vectors_are_rejected() {
        let partial = base64::engine::general_purpose::STANDARD.encode([0u8, 0, 128]);
        for (raw, why) in [
            (json!(partial), "not whole float32s"),
            (json!("not base64!"), "invalid base64"),
            (json!(b64(&[1.0, f32::NAN])), "non-finite"),
            (json!(b64(&[f32::INFINITY])), "non-finite"),
            (json!([1.0, "x"]), "non-numeric"),
            (json!({"values": [1.0]}), "neither numbers nor base64"),
        ] {
            let error = embedding_vector(&raw).unwrap_err().to_string();
            assert!(error.contains(why), "{raw}: {error}");
        }
    }
}

#[cfg(test)]
mod transport_failure_tests {
    use std::time::Duration;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::{response_json, transport_failure, InferenceCallError};

    /// A server that reads one request and answers `reply` (if any) on every connection, then
    /// keeps the socket open for `hold` before closing it.
    async fn server(reply: Option<&'static str>, hold: Duration) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1/embeddings", listener.local_addr().unwrap());
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                tokio::spawn(async move {
                    let mut buffer = [0u8; 4096];
                    let _ = socket.read(&mut buffer).await;
                    if let Some(reply) = reply {
                        let _ = socket.write_all(reply.as_bytes()).await;
                    }
                    tokio::time::sleep(hold).await;
                });
            }
        });
        url
    }

    async fn failure(client: &reqwest::Client, url: &str) -> InferenceCallError {
        match client.post(url).send().await {
            Err(e) => transport_failure(&e, e.to_string()),
            Ok(response) => response_json("embed", response).await.unwrap_err(),
        }
    }

    #[tokio::test]
    async fn a_refused_connection_is_unreachable() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1/embeddings", listener.local_addr().unwrap());
        drop(listener);
        let error = failure(&reqwest::Client::new(), &url).await;
        assert!(
            matches!(error, InferenceCallError::Unreachable(_)),
            "{error}"
        );
    }

    #[tokio::test]
    async fn a_response_cut_off_mid_body_is_unreachable() {
        let url = server(
            Some("HTTP/1.1 200 OK\r\ncontent-length: 100\r\n\r\n{\"data\": ["),
            Duration::ZERO,
        )
        .await;
        let error = failure(&reqwest::Client::new(), &url).await;
        assert!(
            matches!(error, InferenceCallError::Unreachable(_)),
            "{error}"
        );
    }

    #[tokio::test]
    async fn a_complete_body_that_is_not_json_stays_a_query_failure() {
        let url = server(
            Some("HTTP/1.1 200 OK\r\ncontent-length: 5\r\nconnection: close\r\n\r\nhello"),
            Duration::ZERO,
        )
        .await;
        let error = failure(&reqwest::Client::new(), &url).await;
        assert!(matches!(error, InferenceCallError::Query(_)), "{error}");
    }

    #[tokio::test]
    async fn a_deadline_stays_a_query_failure() {
        let url = server(None, Duration::from_secs(5)).await;
        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(100))
            .build()
            .unwrap();
        let error = failure(&client, &url).await;
        assert!(matches!(error, InferenceCallError::Query(_)), "{error}");
    }
}

#[cfg(test)]
mod unavailable_tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::send_within;

    /// Answers 503 (with `retry_after`, when given) to the first `unavailable` requests, then 200.
    async fn server(
        unavailable: usize,
        retry_after: Option<&'static str>,
    ) -> (String, Arc<AtomicUsize>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!(
            "http://{}/v1/chat/completions",
            listener.local_addr().unwrap()
        );
        let seen = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&seen);
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let n = count.fetch_add(1, Ordering::SeqCst);
                let mut buffer = [0u8; 4096];
                let _ = socket.read(&mut buffer).await;
                let reply = if n < unavailable {
                    let header = retry_after
                        .map(|s| format!("retry-after: {s}\r\n"))
                        .unwrap_or_default();
                    format!("HTTP/1.1 503 Service Unavailable\r\n{header}content-length: 0\r\nconnection: close\r\n\r\n")
                } else {
                    "HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"
                        .to_string()
                };
                let _ = socket.write_all(reply.as_bytes()).await;
            }
        });
        (url, seen)
    }

    #[tokio::test]
    async fn a_starting_server_is_waited_for() {
        let (url, seen) = server(2, None).await;
        let client = reqwest::Client::new();
        let started = tokio::time::Instant::now();
        let response = send_within(|| client.post(&url), Duration::from_secs(30))
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(seen.load(Ordering::SeqCst), 3);
        // Backoff 0.5 s then 1 s.
        assert!(
            started.elapsed() >= Duration::from_millis(1400),
            "{:?}",
            started.elapsed()
        );
    }

    #[tokio::test]
    async fn retry_after_is_honored() {
        let (url, seen) = server(1, Some("1")).await;
        let client = reqwest::Client::new();
        let started = tokio::time::Instant::now();
        let response = send_within(|| client.post(&url), Duration::from_secs(30))
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(seen.load(Ordering::SeqCst), 2);
        assert!(
            started.elapsed() >= Duration::from_millis(950),
            "{:?}",
            started.elapsed()
        );
    }

    #[tokio::test]
    async fn a_retry_never_runs_past_the_budget() {
        // An immediate 503, then an answer that would take 3 s: the retry gets only what is left
        // of a 1.2 s budget, so the request fails by then instead of succeeding at ~3.5 s.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!(
            "http://{}/v1/chat/completions",
            listener.local_addr().unwrap()
        );
        tokio::spawn(async move {
            let mut n = 0;
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                n += 1;
                tokio::spawn(async move {
                    let mut buffer = [0u8; 4096];
                    let _ = socket.read(&mut buffer).await;
                    let reply = if n == 1 {
                        "HTTP/1.1 503 Service Unavailable\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                    } else {
                        tokio::time::sleep(Duration::from_secs(3)).await;
                        "HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\n{}"
                    };
                    let _ = socket.write_all(reply.as_bytes()).await;
                });
            }
        });
        let client = reqwest::Client::new();
        let started = tokio::time::Instant::now();
        let result = send_within(|| client.post(&url), Duration::from_millis(1200)).await;
        assert!(result.is_err_and(|e| e.is_timeout()));
        assert!(
            started.elapsed() < Duration::from_millis(1500),
            "{:?}",
            started.elapsed()
        );
    }

    #[tokio::test]
    async fn the_last_503_is_returned_once_the_budget_is_spent() {
        let (url, seen) = server(usize::MAX, None).await;
        let client = reqwest::Client::new();
        let response = send_within(|| client.post(&url), Duration::from_millis(1200))
            .await
            .unwrap();
        assert_eq!(response.status(), 503);
        assert!(
            seen.load(Ordering::SeqCst) >= 2,
            "it waited and asked again before giving up"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{
        call_embed, embed_payload, normalize_vector, provider_row_error, EmbedInput, EmbedTarget,
        InferenceCallError, QWEN3_VL_MEDIA_MARKER, QWEN3_VL_PROMPT_PREFIX, QWEN3_VL_PROMPT_SUFFIX,
    };

    #[test]
    fn normalizes_to_unit_norm_at_native_width() {
        assert_eq!(
            normalize_vector(vec![1.0, 2.0, 3.0], false),
            [1.0, 2.0, 3.0]
        );
        let u = normalize_vector(vec![3.0, 4.0], true);
        assert!(
            (u[0] - 0.6).abs() < 1e-6 && (u[1] - 0.8).abs() < 1e-6,
            "{u:?}"
        );
        assert_eq!(normalize_vector(vec![0.0, 0.0], true), [0.0, 0.0]);
    }

    #[test]
    fn multimodal_embed_payload_pairs_fixed_marker_with_base64_image() {
        let managed = EmbedTarget::llama_cpp("http://unused", true);
        let raw = EmbedTarget::llama_cpp("http://unused", false);
        let payload =
            embed_payload(&EmbedInput::Image(vec![0x89, b'P', b'N', b'G']), managed).unwrap();
        let row = &payload["input"][0];
        assert_eq!(
            row["prompt_string"],
            format!("{QWEN3_VL_PROMPT_PREFIX}{QWEN3_VL_MEDIA_MARKER}{QWEN3_VL_PROMPT_SUFFIX}")
        );
        assert_eq!(row["multimodal_data"][0], "iVBORw==");
        assert_eq!(
            embed_payload(&EmbedInput::Text("hello".into()), raw).unwrap(),
            serde_json::json!({"input": "hello"})
        );
        assert_eq!(
            embed_payload(&EmbedInput::Text("hello".into()), managed).unwrap(),
            serde_json::json!({
                "input": format!("{QWEN3_VL_PROMPT_PREFIX}hello{QWEN3_VL_PROMPT_SUFFIX}")
            })
        );
    }

    #[tokio::test]
    async fn raw_prompt_contract_is_a_query_invariant() {
        let error = call_embed(
            &reqwest::Client::new(),
            EmbedTarget::llama_cpp("http://127.0.0.1:1", false),
            &EmbedInput::Image(vec![1, 2, 3]),
            true,
        )
        .await
        .unwrap_err();
        match error {
            InferenceCallError::Query(message) => {
                assert!(message.contains("qwen3-vl-chat-v1"));
            }
            InferenceCallError::Row(message) | InferenceCallError::Unreachable(message) => {
                panic!("query-constant prompt-contract failure became a row error: {message}");
            }
        }
    }

    #[test]
    fn scalar_instructions_describe_values_and_container_instructions_are_unchanged() {
        use serde_json::{json, Value};
        for (schema, expected) in [
            (json!({"type":"boolean"}), "Respond with only true or false"),
            (
                json!({"type":"integer","minimum":-100,"maximum":100}),
                "Respond with only an integer",
            ),
            (json!({"type":"number"}), "Respond with only a number"),
        ] {
            let pretty = serde_json::to_string_pretty(&schema).unwrap();
            let instruction = super::json_instruction(&schema, &pretty);
            assert_eq!(
                instruction,
                format!("\n\n{expected} (no prose, no markdown fences).")
            );
            assert!(
                !super::build_infer_image_content("Q", Some(&instruction)).contains("JSON Schema")
            );
        }
        let schema = json!({"type":"string","enum":["a\"b","line\nnext","é"]});
        let instruction = super::json_instruction(&schema, "unused");
        let expected = schema["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(Value::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        assert_eq!(instruction, format!("\n\nRespond with exactly one of these JSON strings: {expected} (no prose, no markdown fences)."));
        for schema in [
            json!({"type":"object","properties":{"a":{"type":"integer"}}}),
            json!({"type":"array","items":{"type":"string"}}),
        ] {
            let pretty = serde_json::to_string_pretty(&schema).unwrap();
            assert_eq!(super::json_instruction(&schema, &pretty), format!("\n\nRespond with ONLY a JSON value conforming to this JSON Schema (no prose, no markdown fences):\n{pretty}"));
        }
    }

    #[test]
    fn infer_content_sews_question_document_and_schema_without_chat_wrapper() {
        use serde_json::json;
        let schema = json!({
            "type": "object",
            "properties": {"sentiment": {"type": "string", "enum": ["positive", "negative"]}},
            "required": ["sentiment"],
        });
        let pretty = serde_json::to_string_pretty(&schema).unwrap();
        let c = super::build_infer_content(
            "Classify the sentiment",
            "the document text",
            Some(&super::json_instruction(&schema, &pretty)),
        );
        assert!(
            c.contains("Classify the sentiment"),
            "question/instruction present"
        );
        assert!(
            c.contains("## Document:\nthe document text"),
            "document sewn under the header"
        );
        assert!(
            c.contains("\"sentiment\""),
            "schema field rendered into the content"
        );
        assert!(
            c.contains("positive") && c.contains("negative"),
            "enum variants explained (the grammar alone can't convey their meaning)"
        );
        assert!(
            c.contains("JSON Schema"),
            "the soft output-format instruction"
        );
        // NO chat wrapper: the model's own template (applied by /v1/chat/completions) supplies the
        // special tokens + assistant turn — we build only the content.
        assert!(
            !c.contains("<|im_start|>") && !c.contains("<think>"),
            "no hardcoded chat wrapper"
        );
    }

    #[test]
    fn infer_message_content_text_is_a_plain_string() {
        use super::InferInput;
        use serde_json::Value;
        let c =
            super::build_infer_message_content("Q", &InferInput::Text("doc".into()), Some("{}"));
        match c {
            Value::String(s) => {
                assert!(s.contains("## Document:\ndoc") && s.contains('Q'), "{s}");
            }
            other => panic!("expected a string content for text infer, got {other:?}"),
        }
    }

    #[test]
    fn infer_message_content_image_is_a_multimodal_parts_array() {
        use super::InferInput;
        use serde_json::Value;
        // full 8-byte PNG signature so guess_format labels it image/png
        let png = vec![0x89u8, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
        let c =
            super::build_infer_message_content("Describe it", &InferInput::Image(png), Some("{}"));
        let arr = match &c {
            Value::Array(a) => a,
            other => panic!("expected a parts array for image infer, got {other:?}"),
        };
        assert_eq!(arr.len(), 2, "text part + image part");
        assert_eq!(arr[0]["type"], "text");
        let text = arr[0]["text"].as_str().unwrap();
        assert!(
            text.contains("Describe it") && text.contains("attached image"),
            "{text}"
        );
        assert_eq!(arr[1]["type"], "image_url");
        let url = arr[1]["image_url"]["url"].as_str().unwrap();
        assert!(
            url.starts_with("data:image/png;base64,"),
            "png data uri: {url}"
        );
    }

    #[test]
    fn image_data_uri_sniffs_mime_and_base64_encodes() {
        let jpeg = vec![0xFFu8, 0xD8, 0xFF, 0xE0, 0x00, 0x10];
        let uri = super::image_data_uri(&jpeg);
        assert!(uri.starts_with("data:image/jpeg;base64,"), "{uri}");
        // unknown bytes → the png default (llama-server sniffs content regardless of the label).
        assert!(super::image_data_uri(&[0, 1, 2, 3]).starts_with("data:image/png;base64,"));
    }

    #[test]
    fn provider_rejections_are_rows_without_classifying_their_content() {
        for (status, body, expected) in [
            (
                reqwest::StatusCode::BAD_REQUEST,
                serde_json::json!({
                    "error": {"code": 400, "type": "unknown_future_type", "message": "bad row"}
                }),
                "llama-server HTTP 400: bad row",
            ),
            (
                reqwest::StatusCode::INTERNAL_SERVER_ERROR,
                serde_json::json!({"error": "provider broke"}),
                "llama-server HTTP 500: provider broke",
            ),
            (
                reqwest::StatusCode::UNPROCESSABLE_ENTITY,
                serde_json::json!({"message": "invalid input"}),
                "llama-server HTTP 422: invalid input",
            ),
        ] {
            match provider_row_error(status, &body) {
                InferenceCallError::Row(message) => assert_eq!(message, expected),
                InferenceCallError::Query(message) | InferenceCallError::Unreachable(message) => {
                    panic!("valid provider rejection became a query error: {message}")
                }
            }
        }
    }

    #[test]
    fn provider_rejection_without_a_message_gets_a_diagnostic_fallback() {
        let body = serde_json::json!({"unexpected": "shape"});
        match provider_row_error(reqwest::StatusCode::BAD_GATEWAY, &body) {
            InferenceCallError::Row(message) => {
                assert!(message.contains("llama-server HTTP 502"));
                assert!(message.contains("unexpected"));
            }
            InferenceCallError::Query(message) | InferenceCallError::Unreachable(message) => {
                panic!("valid provider rejection became a query error: {message}")
            }
        }
    }

    #[test]
    fn boolean_content_ends_with_document_then_a_trailing_newline() {
        // The trailing "\n" after the document is LOAD-BEARING: it reproduces, token-for-token, the
        // SFT prompt (whose document ended with "\n<|im_end|>"; Qwen3's template appends <|im_end|>
        // with no separator, so the newline must live in the content). Pin the EXACT string so a
        // dropped newline fails the build instead of silently de-calibrating the confidence.
        let c = super::build_boolean_content("Is it about cats?", "A dog barked.");
        assert_eq!(
            c,
            "Answer the question about the document.\n\n\
             ## Question:\nIs it about cats?\n\n\
             ## Document:\nA dog barked.\n"
        );
        assert!(
            !c.contains("<|im_start|>") && !c.contains("<think>"),
            "no hardcoded chat wrapper"
        );
    }
}
