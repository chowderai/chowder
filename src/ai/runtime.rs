//! The live Rust-transport **runtime** shared by the AI operators (the filter conveyor + the
//! projection map). Pinning the model, the `reqwest` client, the dedup memo, the lease, and the
//! model provenance are the same regardless of operator shape — only *what* gets asked (which
//! column, which question, how many) differs. So this owns the connection; the operators own the
//! per-call shape.

use std::sync::Arc;

use datafusion::common::{exec_datafusion_err, Result as DFResult};
use pyo3::prelude::*;

use super::backend::ComputeBackend;
use super::call::{AiColumn, ComputeTarget};
use super::classifier::{BooleanClassifier, ClassifierContract};
use super::image_prep::{ImageGeometry, IMAGE_PREPARATION};
use super::memo::InferMemo;
use crate::model_manager::{ModelLease, PyModelLease};
use crate::udf_progress::UdfProgress;

mod resources;

/// Work that owns a backend-use guard must stop without being polled by its
/// parent operator. The existing query signal carries both cancellation and
/// the original terminal failure; no periodic polling or worker is introduced.
pub(crate) async fn execution_work<T>(
    work: impl std::future::Future<Output = DFResult<T>>,
) -> DFResult<T> {
    let Some(query) = crate::query_cancel::current() else {
        return work.await;
    };
    if query.is_cancelled() {
        return Err(query.execution_error());
    }
    let work = futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(work));
    let result = tokio::select! {
        biased;
        // A ready native/cache-hit call needs no cancellation-wait registration.
        result = work => result.unwrap_or_else(|_| Err(exec_datafusion_err!("AI execution task panicked"))),
        _ = query.cancelled() => Err(query.execution_error()),
    };
    if let Err(error) = &result {
        query.fail(error.to_string());
    }
    if query.is_cancelled() {
        Err(query.execution_error())
    } else {
        result
    }
}

pub(crate) type RuntimeFinish = futures::future::BoxFuture<'static, DFResult<()>>;
pub(crate) type RuntimeInit = futures::future::BoxFuture<'static, DFResult<Vec<Arc<RustRuntime>>>>;

/// Isolate model acquisition or lazy negotiation once, not every subsequent
/// stream poll. An already-negotiated remote runtime needs only native metadata.
pub(crate) fn initialize_runtimes(
    specs: Arc<[AiColumn]>,
    memo: Arc<InferMemo>,
    progress: Arc<UdfProgress>,
    expected_rows: Option<usize>,
) -> RuntimeInit {
    Box::pin(async move {
        let nonblocking = specs
            .iter()
            .all(|spec| spec.target.nonblocking_runtime_init());
        let build = move || build_runtimes(&specs, &memo, &progress, expected_rows);
        if nonblocking {
            build()
        } else {
            crate::execution_boundary::run(build).await
        }
    })
}

/// Listen independently of source/row readiness. Transport can fail after the
/// last submitted row returns, before the source supplies another batch or EOF.
pub(crate) fn check_execution(
    runtimes: &[Arc<RustRuntime>],
    cx: &std::task::Context<'_>,
) -> DFResult<()> {
    for runtime in runtimes {
        if let ComputeBackend::Remote(remote) = runtime.resources.acquire()?.backend() {
            remote.check_failure(cx)?;
        }
    }
    Ok(())
}

/// Preserve terminal transport failures before exposing SQL EOF. Owning the
/// runtimes here also makes abandonment cancel their exchanges on future drop.
pub(crate) fn finish_execution(runtimes: Vec<Arc<RustRuntime>>) -> RuntimeFinish {
    Box::pin(async move {
        futures::future::try_join_all(runtimes.iter().map(|runtime| runtime.finish())).await?;
        Ok(())
    })
}

/// The shared connection to a pinned model: the compute backend (the location-agnostic port —
/// `Local` HTTP transport to a pinned llama-server, or `Remote` Flight `DoExchange`), the dedup memo,
/// the model provenance (for the projection envelope), and the lease that keeps the model resident.
/// Built once per execution. The resource authority releases the pin on normal
/// drop or query stop, after admitted backend calls relinquish their guards.
pub(crate) struct RustRuntime {
    /// Where inference runs — the port the operators call through, agnostic to local vs remote.
    resources: Arc<resources::RuntimeResources>,
    pub(crate) memo: Arc<InferMemo>,
    pub(crate) row_work: Option<super::row_work::RowWork>,
    /// Session-scoped row counters (bumped in `call.rs`'s envelope builders) the progress bar polls.
    pub(crate) progress: Arc<UdfProgress>,
    /// Exact input cardinality already known by DataFusion, or `None`. Progress consumes metadata
    /// only: it never scans or counts rows to populate this value.
    pub(crate) expected_rows: Option<usize>,
    /// Full provenance used to broadcast `model` and derive the envelope's compact `model_id`;
    /// `None` if the pin didn't supply it. The filter path ignores these (it only needs the bool).
    pub(crate) model: Option<String>,
    pub(crate) model_hash: Option<String>,
    /// Output equivalence is distinct from truthful weight provenance. A remote
    /// server may include tokenizer/processor/runtime policy in this identity.
    cache_identity: Option<String>,
    /// The structured-confidence semantics known BEFORE cache lookup. Local reads the authoritative
    /// compiled scorer identity; Remote uses the server-advertised capability. `None`
    /// disables constrained caching rather than guessing.
    pub(crate) confidence_method: Option<String>,
    /// Exact embedding prompt contract used by both transport and memoization: the managed
    /// contract, which a remote server must advertise.
    embed_prompt_contract: Option<String>,
    /// Local scheduler authority or the negotiated remote duplex work window.
    pub(crate) concurrency: usize,
    /// A remote expression's live window: its stage's, once its rows run on a GPU reservation's
    /// units (see [`Self::current_concurrency`]).
    live_window: Option<Arc<crate::flight::LiveWindow>>,
}

impl RustRuntime {
    /// The in-flight window right now: the local resident's capacity, the negotiated remote
    /// window, or, for rows on a GPU reservation's stage, the sum of its granted units' windows
    /// (rising as units are granted). Operators re-read it as they feed.
    pub(crate) fn current_concurrency(&self) -> usize {
        self.live_window
            .as_ref()
            .map_or(self.concurrency, |window| {
                window.get().max(self.concurrency)
            })
    }

    /// Validate the execution-owned transport before publishing final success.
    /// Local compute completes within its calls; remote streams validate terminal receipts here.
    pub(crate) async fn finish(&self) -> DFResult<()> {
        execution_work(self.finish_inner()).await
    }

    pub(crate) fn backend(&self) -> DFResult<Arc<resources::BackendUse>> {
        self.resources.acquire()
    }

    async fn finish_inner(&self) -> DFResult<()> {
        let resources = self.resources.acquire()?;
        if let ComputeBackend::Remote(remote) = resources.backend() {
            if let Err(error) = remote.finish().await {
                self.memo.discard_pending();
                return Err(error);
            }
            self.memo.publish_pending().await;
        }
        Ok(())
    }

    /// Local models use weight content identity. Remote peers can
    /// supply output equivalence including serving policy, separately from weight
    /// provenance. Missing identity disables caching; display names are never keys.
    pub(crate) fn memo_identity(&self) -> Option<String> {
        self.cache_identity.clone()
    }

    pub(crate) fn embed_prompt_contract(&self) -> DFResult<&str> {
        self.embed_prompt_contract.as_deref().ok_or_else(|| {
            exec_datafusion_err!(
                "embed runtime has no effective prompt contract; planning/runtime construction drifted"
            )
        })
    }

    /// The full `(model, model_hash)` used to stamp an envelope: whatever the PORT reported, else
    /// this runtime's own identity. The builder shortens the hash to public `model_id`. Only the
    /// `Remote` arm ever reports anything — its provenance comes from the server that actually ran
    /// the model and stays authoritative. `Local` uses this runtime's own pinned provenance.
    pub(crate) fn provenance(
        &self,
        model: Option<String>,
        model_hash: Option<String>,
    ) -> (Option<String>, Option<String>) {
        (
            model.or_else(|| self.model.clone()),
            model_hash.or_else(|| self.model_hash.clone()),
        )
    }
}

/// What a `pin_*()` callable returns: `(server url, lease, model, model_hash, api_key,
/// concurrency)`. `api_key` is
/// `None` for a local loopback server (no auth); `Some(token)` for a protected model server —
/// sent as a `Bearer` header on every inference request. This upstream bearer is separate from the
/// account credential a Flight client presents to a server's control endpoint.
type PinResult = (
    String,
    Py<PyModelLease>,
    Option<String>,
    Option<String>,
    Option<String>,
    usize,
);
type NativePinResult = (
    String,
    ModelLease,
    Option<String>,
    Option<String>,
    Option<String>,
    usize,
);

/// The pin-kind-specific seventh element of a pin's result: the Boolean pin's classifier contract,
/// or a vision pin's image geometry. Every other pin returns six elements.
#[derive(Default)]
struct PinExtra {
    classifier: Option<Arc<BooleanClassifier>>,
    image_geometry: Option<ImageGeometry>,
}

/// A vision pin's image geometry, `(factor, min_pixels, max_pixels)` from its model contract
/// (`src/ai/image_prep.rs`), or `None` for a model that declares none, whose images
/// are sent as their original bytes.
fn image_geometry_from_py(value: &Bound<'_, PyAny>) -> PyResult<Option<ImageGeometry>> {
    let Some((factor, min_pixels, max_pixels)) = value.extract::<Option<(u32, u64, u64)>>()? else {
        return Ok(None);
    };
    if factor == 0 || max_pixels == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "invalid image geometry: factor {factor}, min_pixels {min_pixels}, \
             max_pixels {max_pixels}"
        )));
    }
    Ok(Some(ImageGeometry {
        factor,
        min_pixels,
        max_pixels,
    }))
}

/// The geometry a remote runtime prepares its images to: the selected model's advertised
/// `image_geometry`, for image `infer` and image `embed` (src/ai/image_prep.rs). Text
/// calls, the Boolean route and a server that advertises none send the original bytes.
fn remote_image_geometry(
    vision: bool,
    model_key: &str,
    capability: &crate::flight::ModelCapability,
) -> Option<ImageGeometry> {
    (vision && matches!(model_key, "infer" | "embed"))
        .then_some(capability.image_geometry)
        .flatten()
}

/// A remote runtime's cache identity, from the server's advertised `output_identity` (`None`
/// disables caching). Earlier remote clients could persist unvalidated duplex rows, so validated
/// publication keeps its own namespace. When the client prepares this runtime's images,
/// `image_preparation` is its policy version ([`IMAGE_PREPARATION`]) and the advertised geometry
/// it prepares to: both decide the pixels the server sees, so both join the identity in a
/// namespace of its own, and a change of either is a clean miss even under an unchanged server
/// identity. Text and unprepared-image identities are unchanged.
fn remote_cache_identity(
    output_identity: Option<&str>,
    image_preparation: Option<(&str, ImageGeometry)>,
) -> Option<String> {
    output_identity.map(|value| match image_preparation {
        Some((preparation, geometry)) => format!(
            "validated-remote-v1:image-output-v1:{preparation}:{},{},{}:{value}",
            geometry.factor, geometry.min_pixels, geometry.max_pixels
        ),
        None => format!("validated-remote-v1:output-v1:{value}"),
    })
}

/// The Boolean pin's classifier contract (a dict of the GGUF's `chowder.classifier.*` keys plus a
/// `key` identity), loaded once per contract; `None` for a generative Boolean model.
pub(crate) fn classifier_from_py(
    value: &Bound<'_, PyAny>,
) -> PyResult<Option<Arc<BooleanClassifier>>> {
    if value.is_none() {
        return Ok(None);
    }
    let get = |name: &str| -> PyResult<Bound<'_, PyAny>> {
        value.get_item(name).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "classifier contract lacks {name}: {e}"
            ))
        })
    };
    let contract = ClassifierContract {
        key: get("key")?.extract()?,
        contract: get("contract")?.extract()?,
        labels: get("labels")?.extract()?,
        label_token_ids: get("label_token_ids")?.extract()?,
        user_template: get("user_template")?.extract()?,
        chat_template: get("chat_template")?.extract()?,
        hf_tokenizer: get("hf_tokenizer")?.extract()?,
        hf_tokenizer_config: get("hf_tokenizer_config")?.extract()?,
        max_prompt_tokens: get("max_prompt_tokens")?.extract()?,
        truncation: get("truncation")?.extract()?,
    };
    BooleanClassifier::shared(&contract)
        .map(Some)
        .map_err(pyo3::exceptions::PyValueError::new_err)
}

/// How long a model-server connection may sit idle in the pool and still be reused.
///
/// A server closes an idle keep-alive connection on its own timer: 5 s for uvicorn (and so vLLM)
/// and for llama-server's cpp-httplib, 2 s for uvicorn under gunicorn. A request sent on a connection the server is closing at
/// that moment is lost on the wire (reset, or closed before any response) and fails its query,
/// and on a loaded host that window is milliseconds wide. Retrying it is not safe, since the
/// server may have run it. The client's own idle limit must therefore expire first, with a margin
/// for a busy host's scheduling; reqwest's default (90 s) is far above every such server's timer.
/// The cost is one new connection after an idle gap above this limit.
pub(crate) const HTTP_POOL_IDLE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(1);

/// Build the reqwest client for an inference server: a `Bearer <api_key>` default header when the
/// server requires auth (remote), and a private CA (`CHOWDER_FLIGHT_TLS_ROOT`, a PEM path) added to
/// the trust roots so a hosted server's self-signed TLS validates. Local loopback needs neither.
pub(crate) fn build_http_client(api_key: Option<&str>) -> DFResult<reqwest::Client> {
    // Bound connection and request waits because blocked native I/O cannot service
    // Python Ctrl-C. Keep the request ceiling generous for CPU generation; both are tunable.
    let mut builder = reqwest::Client::builder()
        .connect_timeout(crate::config::env_secs("CHOWDER_AI_CONNECT_TIMEOUT_S", 10))
        .timeout(crate::config::env_secs("CHOWDER_AI_TIMEOUT_S", 600))
        .pool_idle_timeout(HTTP_POOL_IDLE_TIMEOUT);
    if let Some(key) = api_key {
        let mut headers = reqwest::header::HeaderMap::new();
        let mut value = reqwest::header::HeaderValue::from_str(&format!("Bearer {key}"))
            .map_err(|e| exec_datafusion_err!("invalid api key header: {e}"))?;
        value.set_sensitive(true);
        headers.insert(reqwest::header::AUTHORIZATION, value);
        builder = builder.default_headers(headers);
    }
    // Read the private CA only for authenticated remote inference. Local loopback
    // must not depend on an unrelated or stale remote certificate path.
    if api_key.is_some() {
        // Treat a blank TLS root as unset, matching the Flight channel.
        if let Some(ca_path) = crate::config::env_nonblank("CHOWDER_FLIGHT_TLS_ROOT") {
            let pem = std::fs::read(&ca_path)
                .map_err(|e| exec_datafusion_err!("read CHOWDER_FLIGHT_TLS_ROOT {ca_path}: {e}"))?;
            let cert = reqwest::Certificate::from_pem(&pem)
                .map_err(|e| exec_datafusion_err!("parse CA cert: {e}"))?;
            builder = builder.add_root_certificate(cert);
        }
    }
    builder
        .build()
        .map_err(|e| exec_datafusion_err!("build inference http client: {e}"))
}

/// Build a local pinned HTTP runtime or an execution-owned remote Flight runtime.
/// The shared `memo` enables best-effort reuse of validated results across operators
/// and queries. Duplex writes are staged privately until completion. This cache
/// does not preserve SQL aliases: the physical operators carry evaluated alias
/// envelopes with their rows, regardless of cache admission or eviction.
///
/// `vision` (served `infer` or `embed` over an image) requests a multimodal projector: it is passed
/// to that route's pin as `vision=True`, upgrading the resident server in place. It is only sent
/// when true, so ordinary text calls keep the plain `call0` shape.
///
/// `confidence_required` is the decoding-mode signal, deliberately separate from `model_key`:
/// constrained and free-form infer share one model route, but only constrained decoding uses
/// field-level confidence scoring.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_runtime(
    target: &ComputeTarget,
    model_key: &str,
    embed_prompt_contract: Option<&str>,
    vision: bool,
    confidence_required: bool,
    memo: Arc<InferMemo>,
    progress: Arc<UdfProgress>,
    expected_rows: Option<usize>,
) -> DFResult<RustRuntime> {
    // The location-agnostic compute switch (src/flight/mod.rs), resolved once into
    // `target`: Remote → AI inference offloads to a Flight server (no local pin/lease;
    // the server owns residency); Local → a pinned llama-server.
    match target {
        ComputeTarget::Remote(remote) => {
            let window = remote.ai_stream_window(model_key)?;
            // Binary input is additive and must be negotiated with the peer.
            if vision
                && !remote
                    .capabilities()
                    .features
                    .iter()
                    .any(|f| f == &format!("{model_key}_image_input"))
            {
                return Err(exec_datafusion_err!(
                    "remote image AI is unsupported by this peer: required image input capability was not negotiated"
                ));
            }
            // Use plan-time server identity to probe the remote cache before any response.
            // Without advertised identity, leave caching disabled. Response provenance still
            // supplies the envelope.
            let capabilities = remote.capabilities();
            if let Some(faces) = &capabilities.ai_faces {
                if !faces.iter().any(|face| face == model_key) {
                    let reference_setting = match model_key {
                        "infer:bool" => "CHOWDER_INFER_BOOLEAN_INFERENCE_URL",
                        "infer" => "CHOWDER_INFER_INFERENCE_URL",
                        "embed" => "CHOWDER_EMBED_INFERENCE_URL",
                        _ => "the corresponding server-side route",
                    };
                    return Err(exec_datafusion_err!(
                        "remote server has no advertised inference support for AI route \
                         {model_key:?}; supported routes: {}. Configure that route on the remote \
                         service (reference chowder.serve setting: {reference_setting})",
                        if faces.is_empty() {
                            "none".to_string()
                        } else {
                            faces.join(", ")
                        }
                    ));
                }
            }
            let capability = capabilities
                .models
                .get(model_key)
                .cloned()
                .unwrap_or_default();
            let effective_embed_prompt_contract = match embed_prompt_contract {
                Some(expected) => match capability.prompt_contract.as_deref() {
                    Some(actual) if actual == expected => Some(actual.to_string()),
                    Some(actual) => {
                        return Err(exec_datafusion_err!(
                            "remote embed prompt-contract mismatch: query requires {expected:?}, \
                             server advertises {actual:?}"
                        ));
                    }
                    None => {
                        return Err(exec_datafusion_err!(
                            "remote embed server did not advertise a prompt contract; upgrade the \
                             server so the client can verify the embedding vector space"
                        ));
                    }
                },
                None => None,
            };
            let output_identity = capability.output_identity.clone();
            let image_geometry = remote_image_geometry(vision, model_key, &capability);
            let cache_identity = remote_cache_identity(
                output_identity.as_deref(),
                image_geometry.map(|geometry| (IMAGE_PREPARATION, geometry)),
            );
            let backend = crate::flight::RemoteBackend::new(
                remote.clone(),
                output_identity,
                window,
                vision,
                image_geometry,
            );
            backend.adopt_granted_stage(model_key);
            let live_window = Some(backend.live_window());
            Ok(RustRuntime {
                resources: resources::RuntimeResources::new(
                    ComputeBackend::Remote(Box::new(backend)),
                    None,
                ),
                live_window,
                memo: memo.deferred(),
                row_work: Some(super::row_work::RowWork::new(window)),
                progress,
                expected_rows,
                // Provenance belongs to the route's model, independently
                // of its explicit output-equivalence policy above.
                model: capability.model,
                model_hash: capability.model_hash,
                cache_identity,
                confidence_method: if confidence_required {
                    capability.confidence_method
                } else {
                    None
                },
                embed_prompt_contract: effective_embed_prompt_contract,
                concurrency: window,
            })
        }
        ComputeTarget::Local(pin) => {
            let ((base_url, lease, model, model_hash, api_key, concurrency), extra) =
                Python::attach(|py| -> PyResult<(NativePinResult, PinExtra)> {
                    let bound = pin.bind(py);
                    let result = if vision {
                        // A served vision pin: vision=True.
                        let kwargs = pyo3::types::PyDict::new(py);
                        kwargs.set_item("vision", true)?;
                        bound.call((), Some(&kwargs))?
                    } else {
                        bound.call0()?
                    };
                    // A seventh element is pin-kind specific: a vision pin appends its model's
                    // image geometry, the Boolean pin its classifier contract (either may be None).
                    let tuple = result.cast::<pyo3::types::PyTuple>()?;
                    let extra = if tuple.len() == 7 {
                        let item = tuple.get_item(6)?;
                        if vision {
                            PinExtra {
                                image_geometry: image_geometry_from_py(&item)?,
                                ..PinExtra::default()
                            }
                        } else {
                            PinExtra {
                                classifier: classifier_from_py(&item)?,
                                ..PinExtra::default()
                            }
                        }
                    } else {
                        PinExtra::default()
                    };
                    let (base_url, lease, model, model_hash, api_key, concurrency): PinResult =
                        tuple.get_slice(0, 6).extract()?;
                    let native_lease = lease.borrow_mut(py).take_native()?;
                    Ok((
                        (
                            base_url,
                            native_lease,
                            model,
                            model_hash,
                            api_key,
                            concurrency,
                        ),
                        extra,
                    ))
                })
                .map_err(|e| exec_datafusion_err!("pin_*() failed: {e}"))?;
            let confidence_method =
                confidence_required.then(|| super::confidence::confidence_method().to_string());
            Ok(RustRuntime {
                resources: resources::RuntimeResources::new(
                    ComputeBackend::Local {
                        client: build_http_client(api_key.as_deref())?,
                        base_url,
                        classifier: extra.classifier,
                        image_geometry: extra.image_geometry,
                    },
                    Some(lease),
                ),
                memo,
                row_work: None,
                progress,
                expected_rows,
                model,
                cache_identity: model_hash.clone(),
                model_hash,
                confidence_method,
                embed_prompt_contract: embed_prompt_contract.map(str::to_owned),
                concurrency,
                live_window: None,
            })
        }
    }
}

/// Build one [`RustRuntime`] per [`AiColumn`] (each pins its model + holds its lease), sharing the
/// session `memo` + `progress`. The lazy-init step BOTH AI operators run on their first poll — the
/// conveyor over its filter specs, the projection over its appended columns — so an unconsumed stream
/// pins nothing. Errors out on the first pin that fails (the partial set drops cleanly on unwind).
///
/// Vision-first construction: build actual vision calls before text calls, then restore the original
/// runtime order. Residency is name-keyed and a vision server also serves text, so this avoids the
/// text-lease/vision-upgrade self-wait without falsely marking text calls as vision. The distinction
/// matters for provenance and memo identity: a text vector depends only on the main GGUF, while an
/// image vector also depends on the projector. The cross-OPERATOR case (a text conveyor + a vision
/// projection in one plan) cannot be seen here; the manager's bounded upgrade wait remains its
/// backstop.
pub(crate) fn build_runtimes(
    specs: &[AiColumn],
    memo: &Arc<InferMemo>,
    progress: &Arc<UdfProgress>,
    expected_rows: Option<usize>,
) -> DFResult<Vec<Arc<RustRuntime>>> {
    let mut order: Vec<usize> = (0..specs.len()).collect();
    order.sort_by_key(|&index| !specs[index].call.is_vision());
    let mut runtimes: Vec<Option<Arc<RustRuntime>>> =
        std::iter::repeat_with(|| None).take(specs.len()).collect();
    for index in order {
        let c = &specs[index];
        let result = {
            let label = c.call.progress_label();
            let preparation = progress.prepare(&label);
            let built = build_runtime(
                &c.target,
                c.call.model_key(),
                c.call.embed_prompt_contract(),
                c.call.is_vision(),
                c.call.requires_confidence(),
                memo.clone(),
                progress.clone(),
                if c.is_const { Some(1) } else { expected_rows },
            );
            match built {
                Ok(runtime) => {
                    preparation.preparation_completed();
                    Ok(Arc::new(runtime))
                }
                Err(error) => {
                    preparation.preparation_failed();
                    Err(error)
                }
            }
        };
        runtimes[index] = Some(result?);
    }
    Ok(runtimes
        .into_iter()
        .map(|runtime| runtime.expect("every runtime index is built exactly once"))
        .collect())
}

#[cfg(test)]
mod pool_idle_tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    use super::{build_http_client, HTTP_POOL_IDLE_TIMEOUT};

    /// The shortest common idle-connection timer: uvicorn under gunicorn (2 s). Standalone uvicorn
    /// (vLLM) and llama-server's cpp-httplib use 5 s.
    const SERVER_KEEP_ALIVE: Duration = Duration::from_secs(2);

    /// A keep-alive server whose idle close crosses any request arriving on a connection idle for
    /// longer than `closes_after`: it drops that connection without answering, as a loaded server
    /// does when its keep-alive timer fires as the request arrives. It answers everything else.
    async fn crossing_server(closes_after: Duration) -> (String, &'static AtomicUsize) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!(
            "http://{}/v1/audio/speech-regions",
            listener.local_addr().unwrap()
        );
        let connections: &'static AtomicUsize = Box::leak(Box::new(AtomicUsize::new(0)));
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                connections.fetch_add(1, Ordering::SeqCst);
                tokio::spawn(async move {
                    let mut answered: Option<Instant> = None;
                    loop {
                        let mut request = Vec::new();
                        let mut buffer = [0u8; 4096];
                        while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                            match socket.read(&mut buffer).await {
                                Ok(0) | Err(_) => return,
                                Ok(n) => request.extend_from_slice(&buffer[..n]),
                            }
                        }
                        if answered.is_some_and(|at| at.elapsed() > closes_after) {
                            return; // The keep-alive close crossed this request.
                        }
                        let reply = "HTTP/1.1 200 OK\r\ncontent-length: 14\r\n\r\n{\"regions\":[]}";
                        if socket.write_all(reply.as_bytes()).await.is_err() {
                            return;
                        }
                        answered = Some(Instant::now());
                    }
                });
            }
        });
        (url, connections)
    }

    #[test]
    fn the_pool_expires_idle_connections_before_common_server_keep_alives() {
        assert!(HTTP_POOL_IDLE_TIMEOUT * 2 <= SERVER_KEEP_ALIVE);
    }

    /// A request after an idle gap longer than the pool's limit dials a new connection instead of
    /// riding one the server may be closing; a shorter gap still reuses its connection.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_idle_pooled_connection_is_not_reused_past_the_pool_limit() {
        let (url, connections) =
            crossing_server(HTTP_POOL_IDLE_TIMEOUT + Duration::from_millis(200)).await;
        let client = build_http_client(None).unwrap();
        let send = || async {
            let response = client.post(&url).body(vec![0u8; 64]).send().await;
            let response = response.map_err(|e| format!("{e} (request={})", e.is_request()))?;
            response.bytes().await.map_err(|e| e.to_string())?;
            Ok::<_, String>(())
        };
        send().await.unwrap();
        tokio::time::sleep(HTTP_POOL_IDLE_TIMEOUT / 4).await;
        send().await.unwrap();
        assert_eq!(connections.load(Ordering::SeqCst), 1, "a short gap reuses");
        tokio::time::sleep(HTTP_POOL_IDLE_TIMEOUT + Duration::from_millis(500)).await;
        send()
            .await
            .expect("an idle connection past the pool limit must not be reused");
        assert_eq!(connections.load(Ordering::SeqCst), 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::memo::infer_key;

    fn image_key(identity: &str) -> crate::ai::memo::MemoKey {
        infer_key(identity, "q", 1, b"image bytes", b"schema", 64, None)
    }

    /// Only image `infer` and image `embed` against a geometry-advertising server are prepared.
    #[test]
    fn only_image_calls_against_an_advertised_geometry_are_prepared() {
        let geometry = ImageGeometry {
            factor: 32,
            min_pixels: 65_536,
            max_pixels: 1_048_576,
        };
        let advertised = crate::flight::ModelCapability {
            image_geometry: Some(geometry),
            ..Default::default()
        };
        let none = crate::flight::ModelCapability::default();
        assert_eq!(
            remote_image_geometry(true, "infer", &advertised),
            Some(geometry)
        );
        assert_eq!(remote_image_geometry(true, "infer", &none), None);
        assert_eq!(remote_image_geometry(false, "infer", &advertised), None);
        assert_eq!(
            remote_image_geometry(true, "embed", &advertised),
            Some(geometry)
        );
        assert_eq!(remote_image_geometry(true, "embed", &none), None);
        assert_eq!(remote_image_geometry(false, "embed", &advertised), None);
        assert_eq!(
            remote_image_geometry(false, "infer:bool", &advertised),
            None
        );
    }

    /// Text and unprepared-image identities keep the exact pre-preparation spelling, so their
    /// cached results stay warm.
    #[test]
    fn unprepared_remote_identity_is_unchanged() {
        assert_eq!(
            remote_cache_identity(Some("policy"), None).as_deref(),
            Some("validated-remote-v1:output-v1:policy")
        );
        assert_eq!(remote_cache_identity(None, None), None);
        assert_eq!(
            remote_cache_identity(None, Some((IMAGE_PREPARATION, GEOMETRY))),
            None
        );
    }

    const GEOMETRY: ImageGeometry = ImageGeometry {
        factor: 32,
        min_pixels: 65_536,
        max_pixels: 1_048_576,
    };

    /// Prepared image keys carry the client's preparation version beside the server's identity:
    /// a new version is a new key at an unchanged `output_identity`, and never equals the
    /// unprepared key.
    #[test]
    fn prepared_remote_image_keys_follow_the_preparation_version() {
        let unprepared = remote_cache_identity(Some("policy"), None).unwrap();
        let prepared =
            remote_cache_identity(Some("policy"), Some((IMAGE_PREPARATION, GEOMETRY))).unwrap();
        let next =
            remote_cache_identity(Some("policy"), Some(("image-prep-v999", GEOMETRY))).unwrap();
        assert!(prepared.contains(IMAGE_PREPARATION) && prepared.ends_with(":policy"));
        assert_ne!(image_key(&prepared), image_key(&unprepared));
        assert_ne!(image_key(&prepared), image_key(&next));
        assert_eq!(
            image_key(&prepared),
            image_key(
                &remote_cache_identity(Some("policy"), Some((IMAGE_PREPARATION, GEOMETRY)))
                    .unwrap()
            )
        );
    }

    /// A remote image `embed` key uses the prepared namespace only when the selected model
    /// advertises a geometry; a text `embed` key is unchanged either way, because text runtimes
    /// never prepare.
    #[test]
    fn remote_embed_keys_use_the_prepared_namespace_only_with_a_geometry() {
        use crate::ai::memo::{embed_image_key, embed_text_key};

        let advertised = crate::flight::ModelCapability {
            image_geometry: Some(GEOMETRY),
            ..Default::default()
        };
        let none = crate::flight::ModelCapability::default();
        let identity = |vision, capability| {
            remote_cache_identity(
                Some("policy"),
                remote_image_geometry(vision, "embed", capability)
                    .map(|geometry| (IMAGE_PREPARATION, geometry)),
            )
            .unwrap()
        };
        let image = |id: &str| embed_image_key(id, true, "qwen3-vl-chat-v1", b"image bytes");
        let text = |id: &str| embed_text_key(id, true, "qwen3-vl-chat-v1", "a photo");

        let prepared = identity(true, &advertised);
        assert!(prepared.starts_with("validated-remote-v1:image-output-v1:"));
        assert_eq!(
            identity(true, &none),
            "validated-remote-v1:output-v1:policy"
        );
        assert_ne!(image(&prepared), image(&identity(true, &none)));
        assert_eq!(
            text(&identity(false, &advertised)),
            text("validated-remote-v1:output-v1:policy")
        );
    }

    /// Every geometry value decides the prepared pixels, so each changes the key at an unchanged
    /// server identity and preparation version.
    #[test]
    fn prepared_remote_image_keys_follow_every_geometry_value() {
        let key = |geometry| {
            image_key(
                &remote_cache_identity(Some("policy"), Some((IMAGE_PREPARATION, geometry)))
                    .unwrap(),
            )
        };
        let keys = [
            key(GEOMETRY),
            key(ImageGeometry {
                factor: 28,
                ..GEOMETRY
            }),
            key(ImageGeometry {
                min_pixels: 3136,
                ..GEOMETRY
            }),
            key(ImageGeometry {
                max_pixels: 2_097_152,
                ..GEOMETRY
            }),
        ];
        for (i, a) in keys.iter().enumerate() {
            for b in &keys[i + 1..] {
                assert_ne!(a, b);
            }
        }
    }
}
