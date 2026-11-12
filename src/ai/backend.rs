//! Location-independent AI inference transport.
//!
//! One `ComputeBackend` belongs to each operator's [`super::runtime::RustRuntime`].
//! Deduplication, caching, empty envelopes and result scatter live in [`super::call`],
//! so both backends receive the same distinct inputs.
//!
//! - `Local` uses GIL-free HTTP to a pinned llama-server through [`super::transport`].
//! - `Remote` uses Arrow Flight `DoExchange`; the server owns concurrency. Operators
//!   share the session's HTTP/2 channel through [`crate::flight::RemoteConfig::channel`].

use std::sync::Arc;

use datafusion::common::{exec_datafusion_err, Result as DFResult};
use futures::StreamExt;
use reqwest::Client;

use super::classifier::BooleanClassifier;
use super::image_prep::{self, ImageGeometry};
use super::parse::{BooleanParsed, InferParsed};
use super::transport::{
    call_boolean, call_boolean_classifier, call_embed, call_infer, EmbedInput, EmbedParsed,
    EmbedTarget, InferConstraint, InferInput, InferenceCallError,
};
use crate::flight::RemoteBackend;
use crate::udf_progress::CallCounter;

fn is_query_failure<T>(result: &Result<T, InferenceCallError>) -> bool {
    result.as_ref().is_err_and(InferenceCallError::is_query)
}

/// Where AI inference runs. `runtime::build_runtime` picks the arm from the remote switch
/// ([`crate::flight::RemoteConfig`]); the operators call the methods below and stay agnostic to it.
pub(crate) enum ComputeBackend {
    /// Local: POST to the pinned llama-server over HTTP. `client` carries auth/TLS; `base_url` is
    /// the resident server's URL (loopback locally). `classifier` is the pinned Boolean model's
    /// three-way classifier contract, when its GGUF declares one (see [`super::classifier`]); a
    /// generative Boolean model, and every other route, leaves it `None`. `image_geometry` is the
    /// pinned vision model's input geometry (`infer` or `embed`), when its contract declares one:
    /// each image is prepared to it before it is sent (`src/ai/image_prep.rs`); `None` sends the
    /// original bytes.
    Local {
        client: Client,
        base_url: String,
        classifier: Option<Arc<BooleanClassifier>>,
        image_geometry: Option<ImageGeometry>,
    },
    /// Remote: Arrow Flight `DoExchange` to a configured endpoint.
    Remote(Box<RemoteBackend>),
}

impl ComputeBackend {
    /// `infer` over the DISTINCT, memo-MISSING `(question, document)` pairs → the raw per-row
    /// parses plus the model provenance. Everything else — within-batch dedup, the results-cache
    /// split/merge, the envelope build and the scatter-back — lives ABOVE this port in
    /// [`super::call`], so the two arms differ ONLY in where the model ran. The query-vs-row
    /// classification is the one thing that does NOT live above it: see [`query_checked`].
    ///
    /// Returning ROWS rather than a built envelope is what makes that possible: both arms already
    /// produced exactly this intermediate internally (the `Local` loop's `results`, the `Remote`
    /// arm's `decode_boolean_wire`), and hoisting it turns three duplicated build-and-check blocks
    /// into one. A NULL input is a distinct key that yields a null parse (no model call). An `Err`
    /// ROW is a provider rejection ([`RowError`]) bound for the envelope; a failure that prevents
    /// execution or makes the provider response untrustworthy is the outer `DFError` — on either
    /// arm.
    pub(crate) async fn boolean_rows(
        &self,
        inputs: Vec<(Option<String>, Option<String>)>,
        counter: &Arc<CallCounter>,
        window: usize,
    ) -> DFResult<PortRows<BooleanRow>> {
        if inputs.is_empty() {
            return Ok(PortRows::local(Vec::new()));
        }
        match self {
            ComputeBackend::Local {
                client,
                base_url,
                classifier,
                ..
            } => {
                let classifier = classifier.as_deref();
                let results: Vec<Result<BooleanParsed, InferenceCallError>> = buffered_each(
                    inputs,
                    window,
                    counter,
                    is_query_failure,
                    |(q, doc)| async move {
                        match (q, doc, classifier) {
                            (Some(q), Some(d), Some(c)) => {
                                call_boolean_classifier(client, base_url, c, &q, &d).await
                            }
                            (Some(q), Some(d), None) => {
                                call_boolean(client, base_url, &q, &d).await
                            }
                            _ => Ok(BooleanParsed::null()),
                        }
                    },
                )
                .await;
                Ok(PortRows::local(query_checked("infer:bool", results)?))
            }
            ComputeBackend::Remote(remote) => remote.boolean_rows(&inputs, counter).await,
        }
    }

    /// `embed` over the DISTINCT, memo-MISSING texts → the raw per-row vectors plus provenance. See
    /// [`Self::boolean_rows`] for why the port returns rows. A `None` entry is a null INPUT (not
    /// inferred, not a failure); `normalize` is query-constant.
    pub(crate) async fn embed_rows(
        &self,
        inputs: Vec<Option<EmbedInput>>,
        normalize: bool,
        prompt_contract: &str,
        counter: &Arc<CallCounter>,
        window: usize,
    ) -> DFResult<PortRows<EmbedRow>> {
        if inputs.is_empty() {
            return Ok(PortRows::local(Vec::new()));
        }
        match self {
            ComputeBackend::Local {
                client,
                base_url,
                image_geometry,
                ..
            } => {
                let image_geometry = *image_geometry;
                let qwen3_vl = match prompt_contract {
                    crate::ai::transport::EMBED_PROMPT_QWEN3_VL_V1 => true,
                    crate::ai::transport::EMBED_PROMPT_RAW => false,
                    contract => {
                        return Err(exec_datafusion_err!(
                            "unsupported local embed prompt contract {contract:?}"
                        ));
                    }
                };
                // `Ok(None)` is a null INPUT (not inferred, not a failure). A query failure stops the
                // remaining rows; a valid provider rejection stays on its row. An image is prepared
                // inside its row's future, exactly as for `infer`, so at most `window` prepared
                // copies exist at once; the caller's dedup and cache keys stay on the original bytes.
                let results: Vec<Result<Option<EmbedParsed>, InferenceCallError>> =
                    buffered_each(inputs, window, counter, is_query_failure, |t| async move {
                        match t {
                            Some(input) => {
                                let input = prepared_input(input, image_geometry).await?;
                                call_embed(
                                    client,
                                    EmbedTarget::llama_cpp(base_url, qwen3_vl),
                                    &input,
                                    normalize,
                                )
                                .await
                                .map(Some)
                            }
                            None => Ok(None), // null input → null output, null error
                        }
                    })
                    .await;
                Ok(PortRows::local(query_checked("embed", results)?))
            }
            ComputeBackend::Remote(remote) => {
                remote
                    .embed_rows(&inputs, normalize, prompt_contract, counter)
                    .await
            }
        }
    }

    /// `infer` over the DISTINCT, memo-MISSING `(question, document)` pairs → the raw per-row parses
    /// plus provenance. See [`Self::boolean_rows`] for why the port returns rows. `document` is text
    /// OR an encoded image (VLM); remote image support is checked against the selected server's
    /// negotiated capabilities by `build_runtime`. The constraint is query-constant.
    pub(crate) async fn infer_rows(
        &self,
        inputs: Vec<(Option<String>, Option<InferInput>)>,
        // `None` = the FREE-FORM decoding mode: no grammar, no schema in the prompt. Both arms carry
        // it identically, so an offloaded free-form call is the same call the local arm would make.
        constraint: Option<InferConstraint<'_>>,
        counter: &Arc<CallCounter>,
        window: usize,
    ) -> DFResult<PortRows<InferRow>> {
        if inputs.is_empty() {
            return Ok(PortRows::local(Vec::new()));
        }
        match self {
            ComputeBackend::Local {
                client,
                base_url,
                image_geometry,
                ..
            } => {
                let image_geometry = *image_geometry;
                // Score confidence on each row’s future inside call_infer; the full generated completion is not retained beyond scoring. Parsed
                // row outcomes remain available for envelope construction.
                // An image is prepared inside its row's future, so at most `window` prepared copies
                // exist at once; the caller's dedup and cache keys stay on the original bytes.
                let results: Vec<Result<InferParsed, InferenceCallError>> = buffered_each(
                    inputs,
                    window,
                    counter,
                    is_query_failure,
                    |(q, doc)| async move {
                        match (q, doc) {
                            (Some(q), Some(d)) => {
                                let d = prepared_input(d, image_geometry).await?;
                                call_infer(client, base_url, &q, &d, constraint).await
                            }
                            _ => Ok(InferParsed::null()),
                        }
                    },
                )
                .await;
                Ok(PortRows::local(query_checked("infer", results)?))
            }
            ComputeBackend::Remote(remote) => remote.infer_rows(&inputs, constraint, counter).await,
        }
    }
}

/// Raw results for cache-miss rows, with provenance learned during execution.
///
/// `Remote` returns the identity reported by the server that ran the model.
/// `Local` returns no identity override; the caller uses its pinned model provenance.
pub(crate) struct PortRows<T> {
    pub(crate) rows: Vec<T>,
    pub(crate) model: Option<String>,
    pub(crate) model_hash: Option<String>,
}

/// A provider rejection carried in one row's envelope `error` field.
///
/// Query failures use the outer `DFResult::Err`; a separate type prevents a row-level
/// rejection from accidentally aborting the query. Remote execution reads these errors
/// from the wire; local execution decodes them from non-success provider responses.
#[derive(Debug)]
pub(crate) struct RowError(pub(crate) String);

impl RowError {
    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }
}

impl AsRef<str> for RowError {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

/// One row from each face — the SAME shape for all three, so the query-failure conversion is one
/// function. `embed`'s `Ok(None)` is a null INPUT (not inferred, not a failure); its two other states
/// line up with the other faces' `Ok`/`Err`.
pub(crate) type BooleanRow = Result<BooleanParsed, RowError>;
pub(crate) type InferRow = Result<InferParsed, RowError>;
pub(crate) type EmbedRow = Result<Option<EmbedParsed>, RowError>;

impl<T> PortRows<T> {
    /// The `Local` shape: rows only, no provenance to add.
    pub(super) fn local(rows: Vec<T>) -> Self {
        Self {
            rows,
            model: None,
            model_hash: None,
        }
    }
}

/// The input to send for one `infer` or `embed` row (the same input type): an image prepared to
/// `geometry` (off the async reactor — decoding and resizing take milliseconds per image), anything
/// else unchanged.
async fn prepared_input(
    input: InferInput,
    geometry: Option<ImageGeometry>,
) -> Result<InferInput, InferenceCallError> {
    match (input, geometry) {
        (InferInput::Image(bytes), Some(geometry)) => {
            tokio::task::spawn_blocking(move || prepared_or_original(bytes, &geometry))
                .await
                .map(InferInput::Image)
                .map_err(|e| InferenceCallError::Query(format!("image preparation failed: {e}")))
        }
        (input, _) => Ok(input),
    }
}

/// `bytes` prepared to `geometry`, or the original bytes when preparation leaves them unchanged or
/// cannot handle them: the receiver then applies its own handling, and reports its own error, as it
/// did before preparation existed.
fn prepared_or_original(bytes: Vec<u8>, geometry: &ImageGeometry) -> Vec<u8> {
    prepared_bytes(&bytes, geometry).unwrap_or(bytes)
}

/// `bytes` prepared to `geometry`, or `None` when the original bytes should be sent instead
/// (preparation leaves them unchanged or cannot handle them).
fn prepared_bytes(bytes: &[u8], geometry: &ImageGeometry) -> Option<Vec<u8>> {
    match image_prep::prepare(bytes, geometry) {
        Ok(std::borrow::Cow::Owned(prepared)) => Some(prepared),
        Ok(std::borrow::Cow::Borrowed(_)) | Err(_) => None,
    }
}

/// The remote arm's preparation of one batch of distinct images (`src/ai/image_prep.rs`):
/// each image prepared to `geometry` on the async runtime's blocking pool, at most `parallelism`
/// at once, in input order. An entry is `Some` only when preparation changed the bytes; `None`
/// (also for a null row) means the original bytes are sent. The whole batch travels in one
/// exchange, so its prepared copies are held together, beside the originals the caller holds.
pub(crate) async fn prepared_images(
    images: &[Option<&[u8]>],
    geometry: ImageGeometry,
    parallelism: usize,
) -> DFResult<Vec<Option<Vec<u8>>>> {
    // Each task owns a copy of its image (the blocking pool cannot borrow the caller's batch),
    // taken only as the window admits it, so at most `parallelism` copies exist at once.
    futures::stream::iter(0..images.len())
        .map(|index| {
            let image = images[index].map(<[u8]>::to_vec);
            async move {
                match image {
                    Some(bytes) => {
                        tokio::task::spawn_blocking(move || prepared_bytes(&bytes, &geometry))
                            .await
                            .map_err(|e| exec_datafusion_err!("image preparation failed: {e}"))
                    }
                    None => Ok(None),
                }
            }
        })
        .buffered(parallelism.max(1))
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect()
}

/// Convert local typed call failures into either row errors or one outer query failure.
///
/// (`buffered_each` already stops at the first systemic failure and returns the prefix INCLUDING it,
/// so returning on the first `Err` sees it.) `Remote` needs none of this: its query failures come
/// out of `exchange()` as a `DFError` already, and its error COLUMN is per-row by definition.
fn query_checked<T>(
    face: &str,
    results: Vec<Result<T, InferenceCallError>>,
) -> DFResult<Vec<Result<T, RowError>>> {
    let mut rows = Vec::with_capacity(results.len());
    for result in results {
        match result {
            Ok(v) => rows.push(Ok(v)),
            Err(InferenceCallError::Row(error)) => rows.push(Err(RowError(error))),
            Err(InferenceCallError::Query(error) | InferenceCallError::Unreachable(error)) => {
                return Err(exec_datafusion_err!(
                    "{face} inference failed before a trustworthy row result was available: {error}"
                ))
            }
        }
    }
    Ok(rows)
}

/// Run at most `window` row futures concurrently, preserving input order and
/// incrementing `counter` for each completed row.
///
/// Stop at the first systemic failure and include that failure in the returned prefix.
/// The caller supplies the classification: provider rejections stay on their rows,
/// while connection, timeout and protocol failures must not incur another timeout
/// for every remaining window. Successful execution returns all rows.
async fn buffered_each<In, Out, Fut>(
    inputs: Vec<In>,
    window: usize,
    counter: &Arc<CallCounter>,
    is_systemic: impl Fn(&Out) -> bool,
    f: impl Fn(In) -> Fut,
) -> Vec<Out>
where
    Fut: std::future::Future<Output = Out>,
{
    futures::stream::iter(inputs)
        .map(|x| {
            let counter = counter.clone();
            let fut = f(x);
            async move {
                let r = fut.await;
                counter.add_rows(1);
                r
            }
        })
        .buffered(window)
        // Emit through the first systemic failure, then end the stream — which drops `Buffered`,
        // cancelling the ≤ W in-flight requests and never constructing the rest.
        .scan(false, |stop, out| {
            if *stop {
                return futures::future::ready(None);
            }
            *stop = is_systemic(&out);
            futures::future::ready(Some(out))
        })
        .collect()
        .await
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// `buffered_each` must stop asking once a SYSTEMIC failure is seen. This is invisible from the
    /// query RESULT (the caller raises the same error either way) — the only observable is how many
    /// per-row bodies ran, which is exactly what a wedged endpoint charges a full timeout for.
    #[tokio::test]
    async fn stops_at_the_first_systemic_failure() {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::new(CallCounter::default());
        let seen = calls.clone();
        let window = 4;
        let n = 200;
        // Row 0 fails at the endpoint level; every later row would fail the same way.
        let out: Vec<Result<usize, String>> = buffered_each(
            (0..n).collect::<Vec<usize>>(),
            window,
            &counter,
            Result::is_err,
            move |i| {
                let seen = seen.clone();
                async move {
                    seen.fetch_add(1, Ordering::SeqCst);
                    if i == 0 {
                        Err("endpoint down".to_string())
                    } else {
                        Ok(i)
                    }
                }
            },
        )
        .await;

        assert!(
            out.last().is_some_and(|r| r.is_err()),
            "the failure must be the LAST element, so the caller's error scan still finds it"
        );
        // Bounded by the in-flight window, NOT by n: the ≤ W already-launched rows may complete,
        // but the remaining ~196 are never constructed.
        let ran = calls.load(Ordering::SeqCst);
        assert!(
            ran <= window,
            "expected at most one window of rows to run, {ran} ran out of {n}"
        );
    }

    /// The success path is untouched: no systemic failure ⇒ full-length output, in input order.
    #[tokio::test]
    async fn success_path_returns_every_row_in_order() {
        let counter = Arc::new(CallCounter::default());
        let out: Vec<Result<usize, String>> = buffered_each(
            (0..50).collect::<Vec<usize>>(),
            8,
            &counter,
            Result::is_err,
            |i| async move { Ok(i * 2) },
        )
        .await;
        assert_eq!(out.len(), 50);
        assert_eq!(
            out[7],
            Ok(14),
            "results stay in INPUT order (buffered, not unordered)"
        );
    }

    /// A per-row value that is NOT systemic must not stop the batch. For embed, `None` is a null
    /// INPUT (skipped, not failed) — conflating the two would truncate a batch containing nulls.
    #[tokio::test]
    async fn a_non_systemic_value_does_not_stop_the_batch() {
        let counter = Arc::new(CallCounter::default());
        let out: Vec<Option<Result<usize, String>>> = buffered_each(
            (0..20).collect::<Vec<usize>>(),
            4,
            &counter,
            |r| matches!(r, Some(Err(_))),
            |i| async move {
                if i % 2 == 0 {
                    None // a null input, not a failure
                } else {
                    Some(Ok(i))
                }
            },
        )
        .await;
        assert_eq!(out.len(), 20, "nulls must not truncate the batch");
    }

    /// The query-vs-row split, stated as a test rather than only as prose on [`RowError`].
    #[test]
    fn a_query_error_fails_the_call_and_never_becomes_a_row() {
        let ok: Vec<Result<i32, InferenceCallError>> = vec![Ok(1), Ok(2)];
        let rows = query_checked("face", ok).expect("no query error → rows");
        assert!(
            rows.iter().all(|r| r.is_ok()),
            "a checked row carries no error"
        );

        // `buffered_each` stops at the first systemic failure and returns the prefix INCLUDING it,
        // so the error is the last element — it must still be seen.
        let wedged = vec![
            Ok(1),
            Err(InferenceCallError::Query("connection refused".to_string())),
        ];
        let err = query_checked("face", wedged).expect_err("a transport error fails the call");
        let msg = err.to_string();
        assert!(
            msg.contains("before a trustworthy row result") && msg.contains("connection refused"),
            "the message must say which kind of failure it is: {msg}"
        );
    }

    fn png(width: u32, height: u32) -> Vec<u8> {
        let image = image::RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([(x % 251) as u8, (y % 251) as u8, ((x + y) % 251) as u8])
        });
        let mut bytes = Vec::new();
        image::DynamicImage::ImageRgb8(image)
            .write_to(
                &mut std::io::Cursor::new(&mut bytes),
                image::ImageFormat::Png,
            )
            .unwrap();
        bytes
    }

    const GEOMETRY: ImageGeometry = ImageGeometry {
        factor: 32,
        min_pixels: 65_536,
        max_pixels: 1024 * 32 * 32,
    };

    /// With a geometry, an image row is sent prepared: a JPEG at the model's target size.
    #[tokio::test]
    async fn an_image_is_prepared_when_the_model_declares_a_geometry() {
        let original = png(2000, 1500);
        let sent = prepared_input(InferInput::Image(original.clone()), Some(GEOMETRY))
            .await
            .unwrap();
        let InferInput::Image(sent) = sent else {
            panic!("an image row stays an image row");
        };
        assert_ne!(sent, original);
        let decoded = image::load_from_memory(&sent).unwrap();
        assert_eq!(
            image::guess_format(&sent).unwrap(),
            image::ImageFormat::Jpeg
        );
        let (height, width) = GEOMETRY.target_size(1500, 2000).unwrap();
        assert_eq!((decoded.height(), decoded.width()), (height, width));
    }

    /// Without a geometry (a model that declares none), the original bytes go out unchanged.
    #[tokio::test]
    async fn an_image_is_sent_unchanged_without_a_geometry() {
        let original = png(2000, 1500);
        let sent = prepared_input(InferInput::Image(original.clone()), None)
            .await
            .unwrap();
        assert!(matches!(sent, InferInput::Image(bytes) if bytes == original));
    }

    /// Bytes preparation cannot handle are sent unchanged, so the receiver reports its own error.
    #[tokio::test]
    async fn an_image_that_cannot_be_prepared_is_sent_unchanged() {
        let original = b"not an image".to_vec();
        let sent = prepared_input(InferInput::Image(original.clone()), Some(GEOMETRY))
            .await
            .unwrap();
        assert!(matches!(sent, InferInput::Image(bytes) if bytes == original));
    }

    /// Text rows never pass through preparation.
    #[tokio::test]
    async fn text_is_never_prepared() {
        let sent = prepared_input(InferInput::Text("a photo".into()), Some(GEOMETRY))
            .await
            .unwrap();
        assert!(matches!(sent, InferInput::Text(text) if text == "a photo"));
    }

    /// The remote arm's batch preparation: a large image is prepared, an image that cannot be
    /// prepared and a null row send their originals (`None`), and the order is the input's.
    #[tokio::test]
    async fn a_remote_batch_prepares_only_what_preparation_changes() {
        let large = png(2000, 1500);
        let garbage = b"not an image".to_vec();
        let images = [Some(large.as_slice()), None, Some(garbage.as_slice())];
        let prepared = prepared_images(&images, GEOMETRY, 2).await.unwrap();
        assert_eq!(prepared.len(), 3);
        let sent = prepared[0].as_deref().expect("a large image is prepared");
        assert_eq!(image::guess_format(sent).unwrap(), image::ImageFormat::Jpeg);
        let decoded = image::load_from_memory(sent).unwrap();
        let (height, width) = GEOMETRY.target_size(1500, 2000).unwrap();
        assert_eq!((decoded.height(), decoded.width()), (height, width));
        assert!(prepared[1].is_none(), "a null row has nothing to prepare");
        assert!(
            prepared[2].is_none(),
            "unpreparable bytes are sent as they are"
        );
    }

    /// A loopback `/v1/embeddings` endpoint that records each request's image (llama.cpp's
    /// `multimodal_data`, base64) and answers a fixed vector.
    async fn embed_server() -> (String, Arc<std::sync::Mutex<Vec<Vec<u8>>>>) {
        use base64::Engine as _;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let received = Arc::new(std::sync::Mutex::new(Vec::new()));
        let images = received.clone();
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let images = images.clone();
                tokio::spawn(async move {
                    let mut request = Vec::new();
                    let mut buffer = [0u8; 65_536];
                    let body = loop {
                        let read = socket.read(&mut buffer).await.unwrap();
                        assert!(read > 0, "the request ended early");
                        request.extend_from_slice(&buffer[..read]);
                        let Some(end) = request.windows(4).position(|w| w == b"\r\n\r\n") else {
                            continue;
                        };
                        let head = String::from_utf8_lossy(&request[..end]).to_ascii_lowercase();
                        let length: usize = head
                            .lines()
                            .find_map(|line| line.strip_prefix("content-length:"))
                            .map(|value| value.trim().parse().unwrap())
                            .unwrap_or(0);
                        if request.len() >= end + 4 + length {
                            break request[end + 4..end + 4 + length].to_vec();
                        }
                    };
                    let payload: serde_json::Value = serde_json::from_slice(&body).unwrap();
                    let image = payload["input"][0]["multimodal_data"][0].as_str().unwrap();
                    images.lock().unwrap().push(
                        base64::engine::general_purpose::STANDARD
                            .decode(image)
                            .unwrap(),
                    );
                    let reply = r#"{"data":[{"embedding":[3.0,4.0]}]}"#;
                    let response = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\n\
                         content-length: {}\r\nconnection: close\r\n\r\n{reply}",
                        reply.len()
                    );
                    socket.write_all(response.as_bytes()).await.unwrap();
                });
            }
        });
        (base_url, received)
    }

    /// The managed embed pair's geometry: 32-pixel tokens, an 8-token minimum, 2,048 tokens.
    const EMBED_GEOMETRY: ImageGeometry = ImageGeometry {
        factor: 32,
        min_pixels: 8 * 32 * 32,
        max_pixels: 2048 * 32 * 32,
    };

    /// The images the local `embed` arm sends to a loopback llama-server for one large image and a
    /// null row, under `geometry`.
    async fn local_embed_sends(geometry: Option<ImageGeometry>, original: &[u8]) -> Vec<Vec<u8>> {
        let (base_url, received) = embed_server().await;
        let backend = ComputeBackend::Local {
            client: Client::new(),
            base_url,
            classifier: None,
            image_geometry: geometry,
        };
        let rows = backend
            .embed_rows(
                vec![Some(EmbedInput::Image(original.to_vec())), None],
                true,
                crate::ai::transport::EMBED_PROMPT_QWEN3_VL_V1,
                &Arc::new(CallCounter::default()),
                2,
            )
            .await
            .unwrap()
            .rows;
        assert_eq!(rows.len(), 2);
        let vector = rows[0].as_ref().unwrap().as_ref().unwrap().vector.clone();
        assert_eq!(vector, [0.6, 0.8]);
        assert!(matches!(rows[1], Ok(None)), "a null row is not sent");
        let sent = received.lock().unwrap().clone();
        sent
    }

    /// With the embed model's geometry, the local `embed` arm sends each image prepared: a JPEG at
    /// the model's target size.
    #[tokio::test]
    async fn local_embed_prepares_images_when_the_model_declares_a_geometry() {
        let original = png(2000, 1500);
        let sent = local_embed_sends(Some(EMBED_GEOMETRY), &original).await;
        assert_eq!(sent.len(), 1);
        assert_eq!(
            image::guess_format(&sent[0]).unwrap(),
            image::ImageFormat::Jpeg
        );
        let decoded = image::load_from_memory(&sent[0]).unwrap();
        let (height, width) = EMBED_GEOMETRY.target_size(1500, 2000).unwrap();
        assert_eq!((decoded.height(), decoded.width()), (height, width));
    }

    /// Without a geometry (a caller-chosen embed pair), the local `embed` arm sends the original.
    #[tokio::test]
    async fn local_embed_sends_originals_without_a_geometry() {
        let original = png(2000, 1500);
        assert_eq!(local_embed_sends(None, &original).await, [original]);
    }

    #[test]
    fn a_request_rejection_stays_on_its_row() {
        let results = vec![
            Err(InferenceCallError::Row("invalid image".to_string())),
            Ok(2),
        ];

        let rows = query_checked("infer", results).expect("row error must not fail query");

        assert_eq!(rows[0].as_ref().unwrap_err().as_str(), "invalid image");
        assert_eq!(*rows[1].as_ref().unwrap(), 2);
    }
}
