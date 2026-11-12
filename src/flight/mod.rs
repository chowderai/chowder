//! Arrow Flight transport for remote AI inference.
//!
//! [`RemoteBackend::boolean_rows`], [`RemoteBackend::infer_rows`] and
//! [`RemoteBackend::embed_rows`] submit bounded work over one persistent duplex
//! exchange per operator. Replies replenish its window; validated completion permits
//! cache publication. The function identity is carried in the `FlightDescriptor`.
//!
//! [`RemoteConfig`] shares its TLS channel and sensitive [`Credential`] metadata
//! with the native parse and media clients, so one `location` and `token` authenticate
//! all three services. Without a configured remote endpoint, inference stays local.

use arrow::array::LargeBinaryArray;
use arrow::array::{
    Array, ArrayRef, BooleanArray, Float32Array, Float64Array, Int64Array, ListArray, RecordBatch,
    StringArray, UInt64Array,
};
use arrow::compute::concat_batches;
use arrow::datatypes::{DataType, Field, Fields, Schema};
use arrow_flight::error::FlightError;
use arrow_flight::Action;
use datafusion::common::{exec_datafusion_err, DataFusionError, Result as DFResult};
use futures::TryStreamExt;
use serde_json::{json, Value};
use std::fmt;
use std::sync::Arc;
use tokio::sync::OnceCell;
use tonic::metadata::MetadataValue;
use tonic::transport::{Certificate, Channel, ClientTlsConfig};

use crate::ai::backend::{prepared_images, BooleanRow, EmbedRow, InferRow, PortRows, RowError};
use crate::ai::image_prep::ImageGeometry;
use crate::ai::parse::{BooleanConfidence, BooleanParsed, InferConfidence, InferParsed};
use crate::ai::router::InferenceRoute;
use crate::ai::transport::{EmbedInput, InferConstraint, InferInput};
use crate::udf_progress::CallCounter;

mod ai_stream;
mod batch_exchange;
pub(crate) mod data_lease;
pub(crate) mod document_stage;
pub(crate) mod http_status;
pub(crate) mod lease_group;
pub(crate) mod media_client;
mod media_exchange;
pub(crate) mod media_protocol;
pub(crate) mod remote_status;
pub(crate) mod reservation;
mod server;
pub(crate) mod server_python;
pub(crate) mod stage_dispatch;
pub(crate) mod stages;

/// Semantic Python boundary shared by native client and server adapters. Range
/// payloads stay native; only result batches and control metadata cross here.
pub(crate) type PythonFlightChunk<'py> = (
    Option<pyo3::Bound<'py, pyo3::PyAny>>,
    Option<pyo3::Bound<'py, pyo3::types::PyBytes>>,
);

/// The one current Flight data-plane contract version emitted by every Rust client face.
// v10 adds the media `range` directive: a v9 client would pass negotiation and then reject it
// mid-exchange, so the version moves and the mismatch fails at the handshake instead.
const WIRE_VERSION: u8 = 10;

/// Media request field a client sets when its source is local
/// (`ByteSource::is_local`): ranges then cost a positioned read, so the server
/// may advise and pull only the ranges its decoder needs. A remote source
/// (HTTP, object store, Python file-like, network mount) keeps the sequential
/// push, which reads each byte once and needs no second pass to complete the
/// source digest.
pub(crate) const SOURCE_RANGES: &str = "source_ranges";

/// Server: whether the client's source serves ranges locally.
pub(crate) fn requests_source_ranges(command: &[u8]) -> bool {
    serde_json::from_slice::<Value>(command)
        .ok()
        .and_then(|request| request.get(SOURCE_RANGES).and_then(Value::as_u64))
        == Some(1)
}

// Fixed HTTP/2 credit bounds, independent of application work/result credits.
// A 5-MiB source grant plus IPC framing must fit without a network round trip
// inside the grant. Four active sources share the connection credit. Do not
// enable adaptive windows: their growth would escape this memory inventory.
const HTTP2_STREAM_WINDOW: u32 = 8 * 1024 * 1024;
const HTTP2_CONNECTION_WINDOW: u32 = 4 * HTTP2_STREAM_WINDOW;

/// Cross-language parity authority for Python's Flight wire version. Exported even in a
/// no-audio build so protocol drift is caught by an ungated test rather than the model-gated
/// transcription integration suite.
#[pyo3::pyfunction]
pub(crate) fn flight_wire_version() -> u8 {
    WIRE_VERSION
}

mod parse;
pub(crate) use parse::{open_sources_exchange, ParseEvent, ParseSources, SharedSources};

/// Normalize a Flight endpoint to the tonic/hyper scheme. chowder's config surface — `Engine(location=…)`
/// speaks `grpc://` / `grpc+tls://`; the tonic [`Channel`] speaks `http://` / `https://`.
/// All native Flight clients normalize the configured location here.
/// A bare `host:port` (no scheme) defaults to plaintext `http://`.
fn normalize_endpoint(raw: &str) -> String {
    let raw = raw.trim();
    if let Some(rest) = raw
        .strip_prefix("grpc+tls://")
        .or_else(|| raw.strip_prefix("grpcs://"))
    {
        format!("https://{rest}")
    } else if let Some(rest) = raw.strip_prefix("grpc://") {
        format!("http://{rest}")
    } else if raw.starts_with("http://") || raw.starts_with("https://") {
        raw.to_string()
    } else {
        format!("http://{raw}")
    }
}

use crate::config::{env_nonblank, env_secs};

/// A server that grants AI routes on data leases advertises this feature.
const AI_LEASES_FEATURE: &str = "ai_leases";

/// True if the normalized endpoint's host is loopback (`localhost` / `127.0.0.0/8` / `::1`). A
/// credential over PLAINTEXT is safe there (a local anonymous/dev server); to any other host it would
/// traverse the network in cleartext. The IP test goes through `IpAddr::is_loopback` — a
/// `starts_with("127.")` STRING test is fail-OPEN (it matches attacker DNS names like
/// `127.0.0.1.evil.com`, leaking the token), whereas parsing rejects any non-IP host.
fn endpoint_is_loopback(endpoint: &str) -> bool {
    let authority = endpoint
        .strip_prefix("http://")
        .or_else(|| endpoint.strip_prefix("https://"))
        .unwrap_or(endpoint);
    let host = authority.split('/').next().unwrap_or(authority);
    let host = if let Some(rest) = host.strip_prefix('[') {
        rest.split(']').next().unwrap_or(rest)
    } else {
        host.rsplit_once(':').map_or(host, |(h, _)| h)
    };
    // `localhost` is DNS (case-insensitive); everything else must PARSE as a loopback IP — a bare
    // hostname (even one shaped like `127.0.0.1.evil.com`) does not parse, so it is NOT loopback.
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Dial one HTTP/2 channel with the shared flow-control, keepalive and connect bounds.
/// `tls` must be present for an `https://` endpoint; callers own trust selection.
pub(crate) async fn dial(endpoint: &str, tls: Option<ClientTlsConfig>) -> DFResult<Channel> {
    let mut builder = Channel::from_shared(endpoint.to_string())
        .map_err(|e| exec_datafusion_err!("invalid Flight endpoint '{endpoint}': {e}"))?
        // Bound the connect handshake so a black-hole endpoint (TCP accepts, never completes the
        // HTTP/2 handshake) can't wedge a caller — notably capability discovery, which joins
        // a blocking thread and would otherwise hang planning forever.
        .connect_timeout(env_secs("CHOWDER_FLIGHT_CONNECT_TIMEOUT_S", 10))
        // An active call can stay silent for minutes (a remote model cold-starting), and a proxy
        // may drop a silent stream without telling either side: Modal's ingress cut one between
        // 330 and 400 s, so a 360 s first ping found it already dead. Pinging every 30 s keeps the
        // stream live through such proxies and bounds a half-open call to about interval +
        // timeout (50 s). Chowder's servers are native and set no ping policy, so frequent pings
        // are accepted (verified: 10 s pings across an 8-minute silent call). Through Modal, a
        // 450 s silent infer call failed at 361 s on 360 s pings and succeeded on 30 s pings. This
        // is transport liveness, not the application request deadline. Parked channels do not
        // send pings.
        .initial_stream_window_size(HTTP2_STREAM_WINDOW)
        .initial_connection_window_size(HTTP2_CONNECTION_WINDOW)
        .http2_keep_alive_interval(env_secs("CHOWDER_FLIGHT_KEEPALIVE_INTERVAL_S", 30))
        .keep_alive_timeout(env_secs("CHOWDER_FLIGHT_KEEPALIVE_TIMEOUT_S", 20))
        .keep_alive_while_idle(false);
    if let Some(tls) = tls {
        // Loading native roots or parsing a pinned CA can block; this is
        // once-per-channel setup, not per-row work.
        builder = crate::execution_boundary::run(move || {
            builder
                .tls_config(tls)
                .map_err(|e| exec_datafusion_err!("configure Flight TLS: {e}"))
        })
        .await?;
    }
    builder.connect().await.map_err(|e| {
        // tonic's connect Display is terse ("transport error"); walk the source chain so a TLS /
        // DNS / refused error surfaces its real cause (e.g. an untrusted cert or a name mismatch).
        let mut detail = e.to_string();
        let mut src = std::error::Error::source(&e);
        while let Some(s) = src {
            detail.push_str(&format!(": {s}"));
            src = s.source();
        }
        exec_datafusion_err!("connect to Flight endpoint '{endpoint}': {detail}")
    })
}

/// Metadata key carrying the account key on every call to a server's control endpoint.
pub(crate) const ACCOUNT_KEY_HEADER: &str = "chowder-account-key";

/// What a [`RemoteConfig`] authenticates with. The kind is explicit, never inferred from the value.
#[derive(Clone, PartialEq, Eq)]
enum Credential {
    /// A configured client credential: `<account key>` or `<account key>.<front-door credential>`,
    /// split at the FIRST `.`. The account key rides `chowder-account-key`; the front-door
    /// credential (opaque, may itself contain `.`), which a proxy in front of the server requires,
    /// rides `authorization: Bearer`.
    Account {
        account_key: String,
        front_door: Option<String>,
    },
    /// A lease grant's bearer, sent unchanged as `authorization: Bearer <token>`.
    LeaseBearer(String),
}

impl Credential {
    /// Parse a configured account credential. Errors never include the credential.
    fn account(raw: &str) -> DFResult<Self> {
        let (account_key, front_door) = match raw.split_once('.') {
            None => (raw, None),
            Some((key, front_door)) => {
                if front_door.is_empty() {
                    return Err(exec_datafusion_err!(
                        "invalid Flight credential: the front-door credential after '.' is empty; \
                         expected <account key> or <account key>.<front-door credential>"
                    ));
                }
                (key, Some(front_door.to_owned()))
            }
        };
        if account_key.is_empty() {
            return Err(exec_datafusion_err!(
                "invalid Flight credential: the account key is empty; expected <account key> or \
                 <account key>.<front-door credential>"
            ));
        }
        Ok(Self::Account {
            account_key: account_key.to_owned(),
            front_door,
        })
    }

    fn metadata(&self) -> DFResult<tonic::metadata::MetadataMap> {
        fn sensitive(value: String, what: &str) -> DFResult<MetadataValue<tonic::metadata::Ascii>> {
            // The parse error names no bytes of the value.
            let mut value = MetadataValue::try_from(value).map_err(|_| {
                exec_datafusion_err!("invalid Flight {what}: not valid header text")
            })?;
            value.set_sensitive(true);
            Ok(value)
        }
        let mut metadata = tonic::metadata::MetadataMap::new();
        let bearer = match self {
            Self::Account {
                account_key,
                front_door,
            } => {
                metadata.insert(
                    ACCOUNT_KEY_HEADER,
                    sensitive(account_key.clone(), "account key")?,
                );
                front_door.as_deref()
            }
            Self::LeaseBearer(token) => Some(token.as_str()),
        };
        if let Some(bearer) = bearer {
            metadata.insert(
                "authorization",
                sensitive(format!("Bearer {bearer}"), "bearer credential")?,
            );
        }
        Ok(metadata)
    }
}

impl fmt::Debug for Credential {
    /// Manual so no secret part is ever printed.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Account { front_door, .. } => f
                .debug_struct("Account")
                .field("account_key", &"<redacted>")
                .field("front_door", &front_door.as_ref().map(|_| "<redacted>"))
                .finish(),
            Self::LeaseBearer(_) => f.debug_tuple("LeaseBearer").field(&"<redacted>").finish(),
        }
    }
}

/// Remote compute configuration. `Ok(None)` from [`RemoteConfig::resolve`] means every
/// function runs locally; `Some` means offload over Arrow Flight. Carries everything the tonic factory
/// needs to open an AUTHENTICATED channel to a hosted `chowder.serve()` — the same secure-by-bind model
/// as the native parse/media clients, so one `location`+`token` drives both faces.
#[derive(Clone)]
pub(crate) struct RemoteConfig {
    /// The gRPC endpoint of the Flight compute service, tonic-normalized (e.g. `http://127.0.0.1:50051`).
    pub(crate) endpoint: String,
    /// The credential sent as sensitive metadata on every Flight request ([`Credential`]). An
    /// account credential when configured (`Engine(token=…)` or `CHOWDER_API_TOKEN`);
    /// a lease bearer for a config built from a lease grant; `None` for an anonymous loopback server.
    credential: Option<Credential>,
    /// Path to a PEM CA (`CHOWDER_FLIGHT_TLS_ROOT`). When set, trust is PINNED to that CA ALONE (the OS
    /// root store is NOT also trusted), so a `grpc+tls://` server with a private/self-signed cert
    /// validates AND a public-CA cert for the host is rejected. `None` = OS roots only (a publicly-
    /// CA-signed endpoint). Consulted only for an `https://` endpoint.
    tls_root: Option<String>,
    /// Trust pinned to one CA and server name, as a data lease grants for its direct endpoint
    /// (see [`data_lease`]): only that identity is accepted, whatever the host name.
    pinned: Option<PinnedTrust>,
    /// The ONE HTTP/2 channel to `endpoint`, shared by every EXECUTION-time consumer of this config —
    /// all AI operators ([`RemoteBackend`]) AND remote `read_documents` ([`crate::flight::parse`]).
    /// `RemoteConfig` is resolved ONCE per session (`resolve`) and cloned to each consumer; the `Arc`
    /// makes every clone share this same `OnceCell`, so the whole session multiplexes its Flight streams
    /// over a SINGLE connection (HTTP/2 multiplexes concurrent `DoExchange`s) instead of dialing one per
    /// operator/parse. Lazily connected by the first consumer on the session query runtime (`rt`, which
    /// drives execution and outlives every query), so the cached channel stays runtime-stable. The
    /// plan-time capability action is the deliberate exception — it runs on a throwaway
    /// current-thread runtime and dials its own transient channel (see there) — and so is a leased
    /// AI unit, whose exchanges spread over several connections ([`Self::on_own_connection`]).
    channel: Arc<OnceCell<Channel>>,
    /// Successful/incompatible negotiation is shared for the session. Transient
    /// unavailability is never published into this cell and can be retried.
    capabilities: Arc<std::sync::OnceLock<ServerCapabilities>>,
    /// Direct data endpoints leased from a server that offers them (see [`data_lease`]).
    data_plane: Arc<data_lease::DataPlane>,
    /// When the endpoint last answered, shared by the session. A scaled-to-zero server
    /// (for example on Modal) answers a cold request with Unavailable (HTTP 503) or a
    /// failed connection while it starts; a query waits for it only after a quiet spell.
    reached: Arc<std::sync::Mutex<Option<std::time::Instant>>>,
    /// Serializes the wait for a starting endpoint, so one probe covers concurrent callers.
    /// Held across network waits: never take it while holding the Python GIL.
    probing: Arc<std::sync::Mutex<()>>,
    /// The last failed probe, reused by its execution and by callers that waited on it.
    /// A short-lived state lock, never held across I/O, so it is safe to take anywhere.
    failed: Arc<std::sync::Mutex<Option<FailedProbe>>>,
    /// An execution snapshot: its capabilities (or their failure) were settled when the
    /// execution started, on the blocking boundary, and are never re-probed during it.
    settled: bool,
}

#[derive(Clone)]
struct PinnedTrust {
    ca_pem: String,
    server_name: String,
}

/// A readiness probe that ended without reaching the server.
struct FailedProbe {
    at: std::time::Instant,
    execution: Option<u64>,
    capabilities: ServerCapabilities,
}

/// What ends a readiness wait early: the query's cancellation or the session's close.
pub(crate) struct ReadinessStop(Vec<tokio_util::sync::CancellationToken>);

impl ReadinessStop {
    fn is_cancelled(&self) -> bool {
        self.0.iter().any(|token| token.is_cancelled())
    }

    async fn cancelled(&self) {
        futures::future::select_all(self.0.iter().map(|token| Box::pin(token.cancelled()))).await;
    }
}

/// An endpoint that answered within this window is taken to be running: shorter than a
/// scaled-to-zero server's idle window, so a warm session pays no readiness probe.
const RECENT_CONTACT: std::time::Duration = std::time::Duration::from_secs(30);

/// How long a query waits for a starting endpoint (`CHOWDER_FLIGHT_READY_TIMEOUT_S`).
pub(crate) fn ready_budget() -> std::time::Duration {
    env_secs("CHOWDER_FLIGHT_READY_TIMEOUT_S", 120)
}

/// Whether a Flight failure means "the endpoint is starting": a transport signal, never a
/// server's answer (see [`remote_status::is_starting`]). A status the server itself sent —
/// `Unavailable` with its reason included — fails at once with that reason, as do
/// authentication, incompatibility and other server-side errors.
pub(crate) fn flight_error_starting(error: &FlightError) -> bool {
    matches!(error, FlightError::Tonic(status) if remote_status::is_starting(status))
}

fn endpoint_starting(error: &DataFusionError) -> bool {
    matches!(error, DataFusionError::External(inner)
        if inner.downcast_ref::<FlightError>().is_some_and(flight_error_starting))
}

/// Retry `attempt` while the endpoint is starting, with backoff, until `budget` runs out.
/// Each attempt is given the time left, so the budget bounds the whole wait. Any other
/// outcome, success or failure, returns at once, except one: after the endpoint answered
/// "starting", an attempt that fails having used all the time it was given (a front end too slow
/// to answer within the budget's last sliver) is the readiness timeout it really is, not an
/// "unresponsive" endpoint.
fn retry_while_starting<T>(
    mut attempt: impl FnMut(std::time::Duration) -> DFResult<T>,
    budget: std::time::Duration,
    stop: &ReadinessStop,
) -> DFResult<T> {
    let deadline = std::time::Instant::now() + budget;
    let mut delay = std::time::Duration::from_millis(250);
    // The endpoint's last "starting" answer, once it has given one.
    let mut starting: Option<String> = None;
    loop {
        if stop.is_cancelled() {
            return Err(exec_datafusion_err!(
                "waiting for the remote endpoint was cancelled"
            ));
        }
        let given = deadline.saturating_duration_since(std::time::Instant::now());
        let began = std::time::Instant::now();
        match attempt(given) {
            Err(error)
                if endpoint_starting(&error) && std::time::Instant::now() + delay >= deadline =>
            {
                return Err(exec_datafusion_err!(
                    "timed out waiting for the remote endpoint to start ({}s): {error}",
                    ready_budget().as_secs()
                ));
            }
            Err(error) if endpoint_starting(&error) => {
                // Back off in short slices, so cancellation or session close ends the wait.
                let wake = std::time::Instant::now() + delay;
                while std::time::Instant::now() < wake && !stop.is_cancelled() {
                    std::thread::sleep(std::time::Duration::from_millis(50));
                }
                delay = (delay * 2).min(std::time::Duration::from_secs(2));
                starting = Some(error.to_string());
            }
            Err(_) if starting.is_some() && began.elapsed() >= given => {
                return Err(exec_datafusion_err!(
                    "timed out waiting for the remote endpoint to start ({}s): {}",
                    ready_budget().as_secs(),
                    starting.unwrap_or_default()
                ));
            }
            result => return result,
        }
    }
}

/// A Flight client over the client's HTTP layer ([`http_status::HttpStatusChannel`]), so every
/// status it returns says whether the server sent it (arrow-flight's `FlightClient` is bound to a
/// bare `Channel`, below which nothing can observe the wire).
pub(crate) struct DataClient {
    inner: arrow_flight::flight_service_client::FlightServiceClient<http_status::HttpStatusChannel>,
    metadata: tonic::metadata::MetadataMap,
}

impl DataClient {
    /// The metadata (authorization) every request carries.
    pub(crate) fn metadata(&self) -> &tonic::metadata::MetadataMap {
        &self.metadata
    }

    pub(crate) fn inner_mut(
        &mut self,
    ) -> &mut arrow_flight::flight_service_client::FlightServiceClient<http_status::HttpStatusChannel>
    {
        &mut self.inner
    }

    /// `FlightClient::do_exchange`'s contract: an error in `request` ends the upload and is
    /// reported ahead of anything the server answers afterwards.
    pub(crate) async fn do_exchange(
        &mut self,
        request: impl futures::Stream<Item = Result<arrow_flight::FlightData, FlightError>>
            + Send
            + 'static,
    ) -> Result<arrow_flight::decode::FlightDataDecoder, FlightError> {
        use futures::StreamExt;
        let (sender, upload_error) = futures::channel::oneshot::channel();
        let mut sender = Some(sender);
        let upload = request.scan((), move |_, item| {
            futures::future::ready(match item {
                Ok(data) => Some(data),
                Err(error) => {
                    if let Some(sender) = sender.take() {
                        let _ = sender.send(error);
                    }
                    None
                }
            })
        });
        let mut request = tonic::Request::new(upload);
        *request.metadata_mut() = self.metadata.clone();
        let response = self.inner.do_exchange(request).await?.into_inner();
        Ok(arrow_flight::decode::FlightDataDecoder::new(UploadFirst {
            upload_error,
            response: Box::pin(response),
        }))
    }
}

/// A response stream that yields the upload's error, once it has one, before the server's next
/// answer.
struct UploadFirst {
    upload_error: futures::channel::oneshot::Receiver<FlightError>,
    response: std::pin::Pin<
        Box<dyn futures::Stream<Item = Result<arrow_flight::FlightData, tonic::Status>> + Send>,
    >,
}

impl futures::Stream for UploadFirst {
    type Item = Result<arrow_flight::FlightData, FlightError>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        use futures::{FutureExt, StreamExt};
        if let std::task::Poll::Ready(Ok(error)) = self.upload_error.poll_unpin(cx) {
            return std::task::Poll::Ready(Some(Err(error)));
        }
        self.response
            .poll_next_unpin(cx)
            .map(|item| item.map(|item| item.map_err(FlightError::from)))
    }
}

impl fmt::Debug for RemoteConfig {
    /// Manual (not derived) so no credential is EVER printed — a derived `Debug` on the config
    /// would leak it into plan-debug output / logs (e.g. via a holder's derived `Debug`).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RemoteConfig")
            .field("endpoint", &self.endpoint)
            .field("credential", &self.credential)
            .field("tls_root", &self.tls_root)
            .field("pinned", &self.pinned.as_ref().map(|pin| &pin.server_name))
            .finish()
    }
}

impl RemoteConfig {
    /// A negotiated per-expression work window, not a physical GPU/replica count.
    pub(crate) fn ai_stream_window(&self, route: &str) -> DFResult<usize> {
        let capabilities = self.capabilities();
        if let Some(error) = &capabilities.discovery_error {
            // A server's refusal stays the typed refusal; anything else names discovery.
            return Err(match &error.remote {
                Some(remote) => DataFusionError::External(Box::new(remote.clone())),
                None => exec_datafusion_err!("remote capability discovery failed: {error}"),
            });
        }
        if capabilities
            .ai_faces
            .as_ref()
            .is_some_and(|faces| !faces.iter().any(|face| face == route))
        {
            return Err(exec_datafusion_err!(
                "no advertised inference support for AI route {route:?}"
            ));
        }
        if ![ai_stream::FEATURE, "output_identity"]
            .iter()
            .all(|required| {
                capabilities
                    .features
                    .iter()
                    .any(|feature| feature == required)
            })
        {
            return Err(exec_datafusion_err!("remote AI requires the current bounded duplex streaming contract for route {route:?}; upgrade the server"));
        }
        capabilities
            .models
            .get(route)
            .and_then(|model| model.ai_stream_window)
            .ok_or_else(|| exec_datafusion_err!("remote AI requires the current bounded duplex streaming contract for route {route:?}; upgrade the server"))
    }
    /// The remote switch, session-scoped. `endpoint` and `token` arrive already resolved: Python's
    /// `Engine` decides local or remote once (`location=`, `remote=`, `CHOWDER_REMOTE`,
    /// `CHOWDER_API_URL`, `CHOWDER_API_TOKEN`), so this reads no environment for them. The token is
    /// an account credential (see [`Credential::Account`]); a malformed one is an error. TLS root:
    /// `CHOWDER_FLIGHT_TLS_ROOT` (a PEM path). `Ok(None)` (no endpoint) keeps chowder fully local.
    pub(crate) fn resolve(
        endpoint: Option<String>,
        token: Option<String>,
    ) -> DFResult<Option<Self>> {
        let Some(endpoint) = endpoint.filter(|e| !e.trim().is_empty()) else {
            return Ok(None);
        };
        let credential = token
            .filter(|t| !t.trim().is_empty())
            .map(|raw| Credential::account(&raw))
            .transpose()?;
        Ok(Some(Self::with_credential(&endpoint, credential)))
    }

    /// A config for a lease grant's endpoint, authenticated by the grant's bearer exactly as
    /// issued (never split, never an account key). `None` for an empty location.
    pub(crate) fn for_lease(location: &str, token: &str) -> Option<Self> {
        if location.trim().is_empty() {
            return None;
        }
        let credential = (!token.trim().is_empty()).then(|| Credential::LeaseBearer(token.into()));
        Some(Self::with_credential(location, credential))
    }

    /// This config on a connection of its own: the same endpoint, credential and trust, with a
    /// channel no other clone shares. A leased unit's exchanges spread over several of these.
    pub(crate) fn on_own_connection(&self) -> Self {
        Self {
            channel: Arc::new(OnceCell::new()),
            ..self.clone()
        }
    }

    fn with_credential(endpoint: &str, credential: Option<Credential>) -> Self {
        Self {
            endpoint: normalize_endpoint(endpoint),
            credential,
            tls_root: env_nonblank("CHOWDER_FLIGHT_TLS_ROOT"),
            pinned: None,
            channel: Arc::new(OnceCell::new()),
            capabilities: Arc::new(std::sync::OnceLock::new()),
            data_plane: Arc::default(),
            reached: Arc::default(),
            probing: Arc::default(),
            failed: Arc::default(),
            settled: false,
        }
    }

    /// This session asking for `num_gpus` GPUs per GPU stage by default (`Engine(num_gpus=…)`);
    /// a session's `SET chowder.num_gpus` takes precedence, read when each query starts.
    pub(crate) fn with_num_gpus(self, num_gpus: u64) -> Self {
        self.data_plane.set_num_gpus(num_gpus);
        self
    }

    /// The Engine's `num_gpus`, when it set one.
    pub(crate) fn num_gpus(&self) -> Option<u64> {
        self.data_plane.num_gpus()
    }

    /// Trust only `ca_pem`'s certificate for `server_name` at this TLS endpoint: a data lease's
    /// direct endpoint, whose identity the lease grant (over an authenticated control
    /// connection) vouches for.
    pub(crate) fn with_pinned_trust(
        mut self,
        ca_pem: String,
        server_name: String,
    ) -> DFResult<Self> {
        if !self.endpoint.starts_with("https://") {
            return Err(exec_datafusion_err!(
                "pinned trust requires a grpc+tls:// endpoint"
            ));
        }
        self.pinned = Some(PinnedTrust {
            ca_pem,
            server_name,
        });
        Ok(self)
    }

    /// End every lease of the session's queries; the closing session needs them no more.
    pub(crate) fn release_data_lease(&self) {
        self.data_plane.release();
    }

    /// Cancelled when the session closes.
    pub(crate) fn session_closed(&self) -> tokio_util::sync::CancellationToken {
        self.data_plane.closed()
    }

    /// Route media bytes through the source's HeldLease identity (reservation-unit, query or standalone hold).
    pub(crate) async fn media_route(
        &self,
        held: &data_lease::HeldLease,
    ) -> DFResult<data_lease::Route> {
        data_lease::route(held, self).await
    }

    /// Plan media against a freshly fetched capability document.
    pub(crate) fn plan_media(&self, capabilities: &str) {
        self.data_plane.plan(capabilities);
    }

    /// The processing server's media facts, held for as long as the caller relies on them, on
    /// `query`'s media lease (a lease of the hold's own without one).
    pub(crate) async fn media_hold(
        &self,
        query: Option<&data_lease::QueryMediaLease>,
    ) -> DFResult<data_lease::Hold> {
        self.data_plane.hold(self, query).await
    }

    /// Lease one media processing server, as `unit` of a reservation, ended with `closed`.
    pub(crate) async fn media_unit(
        &self,
        closed: tokio_util::sync::CancellationToken,
        unit: Option<data_lease::UnitRef<'_>>,
    ) -> DFResult<data_lease::MediaUnit> {
        self.data_plane.media_lease(self, closed, unit).await
    }

    /// Lease document lane `lane` from this server, ended with `closed` (and the session).
    pub(crate) async fn document_lease(
        &self,
        lane: usize,
        closed: tokio_util::sync::CancellationToken,
        unit: Option<data_lease::UnitRef<'_>>,
    ) -> DFResult<data_lease::DocumentLease> {
        data_lease::document_lease(self, lane, closed, unit).await
    }

    /// Whether this server grants AI routes on leases (`ai_leases`).
    pub(crate) fn grants_ai_leases(&self) -> bool {
        self.capabilities()
            .features
            .iter()
            .any(|feature| feature == AI_LEASES_FEATURE)
    }

    /// Lease AI `route` from this server, and the pinned config that reaches the leased
    /// processing server. Its model facts must equal the ones planning read from this server:
    /// results are cached under them. The session's close ends it.
    pub(crate) async fn ai_lease(&self, route: &str) -> DFResult<(Self, data_lease::AiLease)> {
        self.ai_lease_on(route, self.data_plane.closed().child_token(), None)
            .await
    }

    /// [`Self::ai_lease`], ended with `closed`, as `unit` of a reservation if any.
    pub(crate) async fn ai_lease_on(
        &self,
        route: &str,
        closed: tokio_util::sync::CancellationToken,
        unit: Option<data_lease::UnitRef<'_>>,
    ) -> DFResult<(Self, data_lease::AiLease)> {
        let planned = self
            .capabilities()
            .models
            .get(route)
            .cloned()
            .ok_or_else(|| exec_datafusion_err!("no planned capability for AI route {route:?}"))?;
        let lease = data_lease::ai_lease(self, route, closed, unit).await?;
        if model_capability(&Value::Object(lease.facts.clone())) != planned {
            return Err(exec_datafusion_err!(
                "the AI deployment changed since planning; run the query again"
            ));
        }
        let config = Self::for_lease(&lease.location, &lease.token)
            .ok_or_else(|| exec_datafusion_err!("an AI data lease named no endpoint"))?
            .with_pinned_trust(lease.ca_pem.clone(), lease.server_name.clone())?;
        Ok((config, lease))
    }

    /// Register AI `route`'s lease with `execution`'s lease group, when this server grants AI
    /// leases. Nothing opens here: the group opens it once the execution opens its first lease
    /// (see [`lease_group`]). Reads only settled metadata, never the network.
    pub(crate) fn register_ai_lease(
        &self,
        execution: &crate::query_cancel::QueryCancellation,
        route: &str,
    ) {
        if !self.has_cached_capabilities() || !self.grants_ai_leases() {
            return;
        }
        let Ok(handle) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let (config, route) = (self.clone(), route.to_string());
        execution.ai_leases().register(
            route.clone(),
            handle,
            Box::new(move || Box::pin(async move { config.ai_lease(&route).await })),
        );
    }

    /// The raw `server_capabilities` document, read fresh (blocking: call it on the blocking
    /// boundary), for facts the parsed capabilities do not keep.
    pub(crate) fn raw_capabilities(
        &self,
        execution: Option<&crate::query_cancel::QueryCancellation>,
    ) -> DFResult<Vec<u8>> {
        plan_time_action_within(
            self,
            "server_capabilities",
            Vec::new(),
            env_secs("CHOWDER_FLIGHT_PLAN_TIMEOUT_S", 30),
            &self.readiness_stop(execution),
        )
    }

    /// Borrow cached metadata without copying; an unavailable attempt belongs
    /// only to this caller, so a subsequent query can recover on the same Engine.
    pub(crate) fn capabilities(&self) -> std::borrow::Cow<'_, ServerCapabilities> {
        self.capabilities_in(crate::query_cancel::current().as_deref())
    }

    /// [`Self::capabilities`] for `execution`, whose cancellation ends a readiness wait and
    /// whose other readers reuse a failed probe rather than waiting again.
    pub(crate) fn capabilities_in(
        &self,
        execution: Option<&crate::query_cancel::QueryCancellation>,
    ) -> std::borrow::Cow<'_, ServerCapabilities> {
        let stop = self.readiness_stop(execution);
        self.capabilities_with(execution.map(|e| e.execution_id()), |remaining| {
            let mut fetched = fetch_server_capabilities(self, remaining, &stop);
            fetched.interrupted = stop.is_cancelled();
            fetched
        })
    }

    /// What ends a readiness wait early: `execution`'s cancellation or the session's close.
    pub(crate) fn readiness_stop(
        &self,
        execution: Option<&crate::query_cancel::QueryCancellation>,
    ) -> ReadinessStop {
        let mut tokens = vec![self.data_plane.closed()];
        tokens.extend(execution.map(|e| e.stop_signal()));
        ReadinessStop(tokens)
    }

    /// Whether the endpoint answered within [`RECENT_CONTACT`].
    pub(crate) fn recently_reached(&self) -> bool {
        self.reached
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some_and(|at| at.elapsed() < RECENT_CONTACT)
    }

    /// A wait for this endpoint that failed earlier in `execution` (never a cancelled one),
    /// so the rest of that query does not wait again.
    pub(crate) fn failed_wait_for(&self, execution: u64) -> Option<remote_status::TerminalError> {
        let failed = self.failed.lock().unwrap_or_else(|e| e.into_inner());
        failed
            .as_ref()
            .filter(|probe| probe.execution == Some(execution))
            .map(|probe| {
                probe
                    .capabilities
                    .discovery_error
                    .clone()
                    .unwrap_or_else(|| {
                        remote_status::TerminalError::message("the remote endpoint did not start")
                    })
            })
    }

    /// Record a wait for this endpoint that ran out of budget in `execution`.
    pub(crate) fn record_failed_wait(
        &self,
        execution: Option<u64>,
        failure: remote_status::TerminalError,
    ) {
        *self.failed.lock().unwrap_or_else(|e| e.into_inner()) = Some(FailedProbe {
            at: std::time::Instant::now(),
            execution,
            capabilities: ServerCapabilities {
                discovery_error: Some(failure),
                ..Default::default()
            },
        });
    }

    /// Whether `other` belongs to the same session (clones and snapshots share its state).
    pub(crate) fn same_session(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.reached, &other.reached)
    }

    /// Record that the endpoint answered.
    pub(crate) fn mark_reached(&self) {
        *self.reached.lock().unwrap_or_else(|e| e.into_inner()) = Some(std::time::Instant::now());
    }

    fn capabilities_with(
        &self,
        execution: Option<u64>,
        fetch: impl FnOnce(std::time::Duration) -> ServerCapabilities,
    ) -> std::borrow::Cow<'_, ServerCapabilities> {
        use std::borrow::Cow;
        let answerable = |cached: &ServerCapabilities| {
            self.settled
                || cached.negotiation != CapabilityNegotiation::Unavailable
                    && self.recently_reached()
        };
        if let Some(cached) = self.capabilities.get() {
            if answerable(cached) {
                return Cow::Borrowed(cached);
            }
        }
        // Negotiate, or wait for a quiet endpoint that may have scaled to zero. One caller
        // probes; the time spent waiting for it counts against this caller's budget.
        let arrived = std::time::Instant::now();
        let _probing = self.probing.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(cached) = self.capabilities.get() {
            if answerable(cached) {
                return Cow::Borrowed(cached);
            }
        }
        // A probe that failed while this caller waited, or earlier in the same execution,
        // answers it too: one execution waits for a starting endpoint at most once.
        if let Some(probe) = self
            .failed
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            if probe.at >= arrived || (execution.is_some() && probe.execution == execution) {
                return Cow::Owned(probe.capabilities.clone());
            }
        }
        let fetched = fetch(ready_budget().saturating_sub(arrived.elapsed()));
        let mut failed = self.failed.lock().unwrap_or_else(|e| e.into_inner());
        if fetched.negotiation == CapabilityNegotiation::Unavailable {
            // A cancelled attempt fails only its own execution: another query's waiters
            // probe again with their own remaining budget.
            if !fetched.interrupted {
                *failed = Some(FailedProbe {
                    at: std::time::Instant::now(),
                    execution,
                    capabilities: fetched.clone(),
                });
            }
            return Cow::Owned(fetched);
        }
        *failed = None;
        drop(failed);
        self.mark_reached();
        // The first publication is kept: a later probe only confirms the endpoint is up.
        let _ = self.capabilities.set(fetched);
        Cow::Borrowed(self.capabilities.get().expect("published capabilities"))
    }

    /// Execution must settle negotiation once, including incompatible/unavailable
    /// peers, without making a failed attempt permanent for the next query.
    pub(crate) fn execution_snapshot(
        &self,
        execution: Option<&crate::query_cancel::QueryCancellation>,
    ) -> Self {
        let capabilities = self.capabilities_in(execution);
        let mut snapshot = self.clone();
        if let std::borrow::Cow::Owned(unavailable) = capabilities {
            snapshot.capabilities = Arc::new(std::sync::OnceLock::from(unavailable));
        }
        // Settled for this execution: a later read neither re-negotiates a failure nor
        // re-probes a quiet endpoint (which would block an async worker).
        snapshot.settled = true;
        snapshot
    }

    /// Runtime setup is metadata-only only after the synchronous plan-time
    /// negotiation has resolved, and only while reading it needs no I/O: a quiet
    /// endpoint is probed first (see [`Self::capabilities`]), which must happen on the
    /// blocking boundary. Do not initiate negotiation to answer this.
    pub(crate) fn has_cached_capabilities(&self) -> bool {
        self.capabilities.get().is_some_and(|cached| {
            self.settled
                || cached.negotiation != CapabilityNegotiation::Unavailable
                    && self.recently_reached()
        })
    }

    /// Non-blocking status view. Introspection must not turn an otherwise lazy Engine into a
    /// network dial, so a fresh remote session reports `not_negotiated`; once any planner route
    /// has negotiated capabilities, the exact safe client contract is returned.
    pub(crate) fn capability_status_json(&self) -> String {
        self.capabilities.get().map_or_else(
            || json!({ "state": "not_negotiated" }).to_string(),
            ServerCapabilities::status_json,
        )
    }

    /// The session's ONE shared channel to `endpoint`, connected lazily on first use and reused by every
    /// execution-time consumer (all AI faces + remote parse). Delegates the actual dial (secure-by-bind
    /// guard + TLS + connect) to [`Self::connect_channel`] exactly once; concurrent first-callers race
    /// into a single connect (`OnceCell`). A connect failure is NOT cached — the next query retries.
    pub(crate) async fn channel(&self) -> DFResult<Channel> {
        self.channel
            .get_or_try_init(|| self.connect_channel())
            .await
            .cloned()
    }

    /// Dial a fresh connected HTTP/2 channel to the endpoint (the secure-by-bind guard + TLS + connect).
    /// TLS engages for an `https://` endpoint (from `grpc+tls://`): the OS trust store (native roots —
    /// shared by the native clients) or a PINNED private CA from `CHOWDER_FLIGHT_TLS_ROOT`. A plaintext
    /// `http://` endpoint (loopback/test) skips TLS. Execution-time callers go through [`Self::channel`]
    /// (which memoizes ONE shared channel per session); plan-time capability discovery dials
    /// this directly, because it runs on a throwaway current-thread runtime that must not seed the shared
    /// session channel with a connection whose background task dies when that runtime is dropped.
    pub(crate) async fn connect_channel(&self) -> DFResult<Channel> {
        // Refuse any credential over non-loopback plaintext, matching the server’s bind policy.
        if self.credential.is_some()
            && self.endpoint.starts_with("http://")
            && !endpoint_is_loopback(&self.endpoint)
            // Share the server’s trusted-network opt-out; accept only explicit truthy values
            // so misspellings cannot enable plaintext credential transmission.
            && !crate::config::env_flag("CHOWDER_ALLOW_INSECURE_BIND")
        {
            return Err(exec_datafusion_err!(
                "refusing to send a credential in cleartext to non-loopback endpoint '{}': use a TLS \
                 endpoint (grpc+tls:// / https://) so the credential isn't exposed on the wire, or set \
                 CHOWDER_ALLOW_INSECURE_BIND=1 (both sides) for an already-trusted network",
                self.endpoint
            ));
        }
        let tls = if let Some(pin) = &self.pinned {
            Some(
                ClientTlsConfig::new()
                    .ca_certificate(Certificate::from_pem(pin.ca_pem.clone()))
                    .domain_name(pin.server_name.clone()),
            )
        } else if self.endpoint.starts_with("https://") {
            // A configured private CA replaces system roots rather than
            // augmenting them, preserving the intended trust pin.
            Some(match &self.tls_root {
                Some(ca_path) => {
                    let ca_path = ca_path.clone();
                    let pem = crate::execution_boundary::run(move || {
                        std::fs::read(&ca_path).map_err(|e| {
                            exec_datafusion_err!("read CHOWDER_FLIGHT_TLS_ROOT {ca_path}: {e}")
                        })
                    })
                    .await?;
                    ClientTlsConfig::new().ca_certificate(Certificate::from_pem(pem))
                }
                None => ClientTlsConfig::new().with_native_roots(),
            })
        } else {
            None
        };
        dial(&self.endpoint, tls).await
    }

    /// A [`DataClient`] on `channel` carrying this config's credential metadata (if any) on EVERY
    /// request (DoExchange + DoAction) — the auth the server enforces.
    pub(crate) fn flight_client(&self, channel: Channel) -> DFResult<DataClient> {
        // Lift tonic's default 4 MiB decoding cap: the data plane legitimately
        // carries rows bigger than that — one remote `read_images` row is a whole encoded image,
        // a parse batch a document's pages — and the cap failed the QUERY mid-stream with an
        // opaque message. The peer is chowder's own authenticated server, not an adversarial one;
        // per-message memory stays bounded by what the producer actually emits (max_batch_rows ×
        // real row content), which the pipeline already bounds.
        let inner = arrow_flight::flight_service_client::FlightServiceClient::new(
            http_status::HttpStatusChannel(channel),
        )
        .max_decoding_message_size(usize::MAX);
        Ok(DataClient {
            inner,
            metadata: self.authorization_metadata()?,
        })
    }

    /// The sensitive credential metadata for one request: `chowder-account-key` (plus
    /// `authorization: Bearer <front-door credential>` when present) for an account credential,
    /// `authorization: Bearer <lease token>` for a lease bearer, nothing when anonymous.
    pub(crate) fn authorization_metadata(&self) -> DFResult<tonic::metadata::MetadataMap> {
        self.credential.as_ref().map_or_else(
            || Ok(tonic::metadata::MetadataMap::new()),
            Credential::metadata,
        )
    }
}

/// What a remote server reports about ITSELF at plan time — facts the client cannot derive locally
/// but must know before it can cache or count correctly. Negotiated/incompatible
/// responses are session-memoized; unavailable attempts remain retryable.
///
/// An unsupported capability action is incompatible, not an alternate execution mode.
/// Consumers require the facts relevant to their operation before uploading input.
/// An advertised empty face list authoritatively means that no such routes are supported.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum CapabilityNegotiation {
    /// The action failed transiently or could not be reached. Retry on the next query;
    /// this state never permits execution through an alternate protocol.
    #[default]
    Unavailable,
    /// The server answered, but its capability document describes a different data-plane wire.
    Incompatible,
    /// A current-version capability document was parsed successfully.
    Negotiated,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ServerCapabilities {
    negotiation: CapabilityNegotiation,
    /// Preserve why discovery failed so authentication/transport errors are not
    /// mislabeled as an obsolete peer. Unavailable snapshots stay query-local.
    discovery_error: Option<remote_status::TerminalError>,
    /// The remote data-plane wire version. A mismatched capability document is ignored rather than
    /// used for planning; the actual exchange independently rejects mismatched versions.
    pub(crate) wire_version: Option<u8>,
    /// The size cap this server applies to shipped blobs, so the client's `count(*)` probe can count
    /// under the server's limit rather than the client's.
    pub(crate) max_file_bytes: Option<u64>,
    /// Per AI route (`infer:bool`/`infer`/`embed`), the server's model provenance and
    /// explicit output-equivalence identity. Remote cache authority comes from output_identity.
    pub(crate) models: std::collections::HashMap<String, ModelCapability>,
    /// Supported source and AI faces. `None` means an older/current-minimal server did not
    /// advertise the fact; `Some([])` authoritatively means it supports no faces of that kind.
    pub(crate) source_faces: Option<Vec<String>>,
    pub(crate) ai_faces: Option<Vec<String>>,
    /// Named semantic/protocol features only — never deployment topology.
    pub(crate) features: Vec<String>,
    /// The attempt ended because its own query was cancelled or its session closed. Says
    /// nothing about the server, so it is never shared with another execution's readers.
    interrupted: bool,
}

impl ServerCapabilities {
    fn status_json(&self) -> String {
        match self.negotiation {
            CapabilityNegotiation::Unavailable => {
                return json!({ "state": "unavailable" }).to_string();
            }
            CapabilityNegotiation::Incompatible => {
                return json!({
                    "state": "incompatible",
                    "wire_version": self.wire_version,
                })
                .to_string();
            }
            CapabilityNegotiation::Negotiated => {}
        }
        let models = self
            .models
            .iter()
            .map(|(route, capability)| {
                (
                    route.clone(),
                    json!({
                        "model": capability.model,
                        "model_hash": capability.model_hash,
                        "output_identity": capability.output_identity,
                        "confidence_method": capability.confidence_method,
                        "prompt_contract": capability.prompt_contract,
                        "dim": capability.dim,
                        "ai_stream_window": capability.ai_stream_window,
                        "image_geometry": capability.image_geometry.as_ref().map(geometry_json),
                    }),
                )
            })
            .collect::<serde_json::Map<_, _>>();
        json!({
            "state": "negotiated",
            "wire_version": self.wire_version,
            "faces": {
                "sources": self.source_faces,
                "ai": self.ai_faces,
            },
            "limits": { "max_file_bytes": self.max_file_bytes },
            "features": self.features,
            "models": models,
        })
        .to_string()
    }
}

/// Facts for the one model an advertised AI route serves. Named fields keep provenance and scoring
/// identity from becoming another positional cross-language contract.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct ModelCapability {
    pub(crate) ai_stream_window: Option<usize>,
    pub(crate) model: Option<String>,
    pub(crate) model_hash: Option<String>,
    pub(crate) output_identity: Option<String>,
    /// Present only for the structured route. Without it, constrained remote caching is disabled:
    /// a client cannot safely guess which server-side scoring semantics produced a score.
    pub(crate) confidence_method: Option<String>,
    /// Present for embed routes. `/v1/embeddings` does not apply the GGUF chat template, so this
    /// names the prompt formatting contract that defines the hosted vector space.
    pub(crate) prompt_contract: Option<String>,
    /// Required for embed routes. Planning uses this session-cached exact value;
    /// no second dimension resolver or fallback action exists.
    pub(crate) dim: Option<i32>,
    /// The input geometry the server's image processor resizes to (`image_geometry:
    /// {factor, min_pixels, max_pixels}`), when it advertises one. The client then prepares each
    /// `infer` or `embed` image to it before sending (`src/ai/image_prep.rs`); absent, images go
    /// as their original bytes.
    pub(crate) image_geometry: Option<ImageGeometry>,
}

/// The advertised `image_geometry`, or `None` when absent or malformed (any field missing, not a
/// positive integer, or `min_pixels` above `max_pixels`): a geometry the client cannot read is
/// one it does not have, and its images go as their original bytes.
fn image_geometry(value: Option<&Value>) -> Option<ImageGeometry> {
    let value = value?;
    let positive = |key: &str| value.get(key).and_then(Value::as_u64).filter(|n| *n > 0);
    let geometry = ImageGeometry {
        factor: u32::try_from(positive("factor")?).ok()?,
        min_pixels: positive("min_pixels")?,
        max_pixels: positive("max_pixels")?,
    };
    (geometry.min_pixels <= geometry.max_pixels).then_some(geometry)
}

fn geometry_json(geometry: &ImageGeometry) -> Value {
    json!({
        "factor": geometry.factor,
        "min_pixels": geometry.min_pixels,
        "max_pixels": geometry.max_pixels,
    })
}

/// One route's model facts, as a capability document (or an AI lease grant) states them.
fn model_capability(value: &Value) -> ModelCapability {
    let s = |k: &str| {
        value
            .get(k)
            .and_then(Value::as_str)
            .map(str::to_string)
            .filter(|x| !x.is_empty())
    };
    ModelCapability {
        ai_stream_window: value
            .get("ai_stream_window")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| (1..=4096).contains(n)),
        model: s("model"),
        model_hash: s("model_hash"),
        output_identity: s("output_identity"),
        confidence_method: s("confidence_method"),
        prompt_contract: s("prompt_contract"),
        dim: value
            .get("dim")
            .and_then(Value::as_i64)
            .and_then(|dim| i32::try_from(dim).ok())
            .filter(|dim| *dim > 0),
        image_geometry: image_geometry(value.get("image_geometry")),
    }
}

/// Parse the `server_capabilities` JSON. Unknown fields are ignored and a malformed field degrades
/// to `None` at parse time — a capability the client cannot read is a capability it
/// does not have. Operation-specific consumers reject absent required facts.
fn parse_capabilities(body: &[u8]) -> ServerCapabilities {
    let Ok(v) = serde_json::from_slice::<Value>(body) else {
        return ServerCapabilities::default();
    };
    let wire_version = v
        .get("wire_version")
        .and_then(Value::as_u64)
        .and_then(|value| u8::try_from(value).ok());
    if wire_version != Some(WIRE_VERSION) {
        return ServerCapabilities {
            negotiation: CapabilityNegotiation::Incompatible,
            wire_version,
            ..ServerCapabilities::default()
        };
    }
    let max_file_bytes = v
        .get("limits")
        .and_then(|limits| limits.get("max_file_bytes"))
        .and_then(Value::as_u64);
    let strings = |value: Option<&Value>| {
        value
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .filter(|value| !value.is_empty())
            .map(str::to_string)
            .collect::<Vec<_>>()
    };
    let faces = v.get("faces");
    let source_faces = faces
        .and_then(|faces| faces.get("sources"))
        .and_then(Value::as_array)
        .map(|_| strings(faces.and_then(|faces| faces.get("sources"))));
    let ai_faces = faces
        .and_then(|faces| faces.get("ai"))
        .and_then(Value::as_array)
        .map(|_| strings(faces.and_then(|faces| faces.get("ai"))));
    let features = strings(v.get("features"));
    let models = v
        .get("models")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .map(|(face, entry)| (face.clone(), model_capability(entry)))
        .collect();
    ServerCapabilities {
        negotiation: CapabilityNegotiation::Negotiated,
        discovery_error: None,
        wire_version,
        max_file_bytes,
        models,
        source_faces,
        ai_faces,
        features,
        interrupted: false,
    }
}

/// Ask the server what it can tell us about itself (see [`ServerCapabilities`]).
/// Synchronous, on a dedicated thread with a throwaway runtime + transient channel: planning
/// may run inside the engine's runtime, where a nested runtime would panic.
///
/// Unsupported actions are incompatible. Transport failures remain retryable; consumers reject
/// missing required facts rather than selecting an alternate execution shape.
fn fetch_server_capabilities(
    config: &RemoteConfig,
    budget: std::time::Duration,
    stop: &ReadinessStop,
) -> ServerCapabilities {
    let per_action = env_secs("CHOWDER_FLIGHT_PLAN_TIMEOUT_S", 30);
    capabilities_from_action(retry_while_starting(
        |remaining| {
            plan_time_action_within(
                config,
                "server_capabilities",
                Vec::new(),
                per_action.min(remaining),
                stop,
            )
        },
        budget,
        stop,
    ))
}

fn capabilities_from_action(result: DFResult<Vec<u8>>) -> ServerCapabilities {
    match result {
        Ok(body) => parse_capabilities(&body),
        Err(DataFusionError::External(error))
            if matches!(error.downcast_ref::<FlightError>(),
                Some(FlightError::Tonic(status)) if matches!(status.code(),
                    tonic::Code::Unimplemented | tonic::Code::NotFound)) =>
        {
            ServerCapabilities {
                negotiation: CapabilityNegotiation::Incompatible,
                ..Default::default()
            }
        }
        Err(error) => ServerCapabilities {
            discovery_error: Some({
                let mut failure = remote_status::TerminalError::of(&error);
                if let Some(remote) = failure.remote.as_mut().filter(|r| r.context.is_empty()) {
                    remote.context = "remote capability discovery failed".into();
                }
                failure
            }),
            ..Default::default()
        },
    }
}

/// One plan-time `DoAction` round trip, synchronously — the shared scaffolding behind
/// server and transcription capability discovery. Returns the FIRST result body.
///
/// Three things live here so no caller re-derives them:
/// * **A dedicated thread.** Planning may run INSIDE the engine's tokio runtime, where building or
///   blocking a nested runtime panics ("cannot start a runtime from within a runtime"). This thread
///   has no ambient runtime; the caller `.join()`s it.
/// * **A transient channel on a throwaway runtime** — deliberately NOT the shared `config.channel()`,
///   whose connection must be seeded by the session query runtime so it outlives this thread (its
///   background task would die with this runtime).
/// * **A timeout over connect AND the action** (`CHOWDER_FLIGHT_PLAN_TIMEOUT_S`), so a
///   reachable-but-unresponsive endpoint can't wedge planning — nothing here yields a batch, so the
///   `LIMIT` short-circuit can never trip in its place.
fn plan_time_action(config: &RemoteConfig, action: &str, body: Vec<u8>) -> DFResult<Vec<u8>> {
    let stop = config.readiness_stop(crate::query_cancel::current().as_deref());
    plan_time_action_within(
        config,
        action,
        body,
        env_secs("CHOWDER_FLIGHT_PLAN_TIMEOUT_S", 30),
        &stop,
    )
}

/// [`plan_time_action`] bounded by `timeout` (connect plus the action).
fn plan_time_action_within(
    config: &RemoteConfig,
    action: &str,
    body: Vec<u8>,
    timeout: std::time::Duration,
    stop: &ReadinessStop,
) -> DFResult<Vec<u8>> {
    let stop = ReadinessStop(stop.0.clone());
    let config = config.clone();
    let label = action.to_string();
    let action = label.clone();
    let joined = std::thread::spawn(move || -> DFResult<Vec<u8>> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| exec_datafusion_err!("{action} runtime: {e}"))?;
        let endpoint = config.endpoint.clone();
        rt.block_on(async move {
            let attempt = tokio::time::timeout(timeout, async {
                let channel = config.connect_channel().await?;
                // An intermediary's HTTP error (a starting server's 503) becomes its typed
                // gRPC status instead of a body-decoding failure, as for media capabilities.
                let mut client = arrow_flight::flight_service_client::FlightServiceClient::new(
                    http_status::HttpStatusChannel(channel),
                )
                .max_decoding_message_size(usize::MAX);
                let mut request = tonic::Request::new(Action {
                    r#type: action.clone(),
                    body: body.into(),
                });
                *request.metadata_mut() = config.authorization_metadata()?;
                // Preserve action status codes for capability negotiation and readiness.
                let status = |status: tonic::Status| {
                    DataFusionError::External(Box::new(FlightError::Tonic(Box::new(status))))
                };
                let mut results = client
                    .do_action(request)
                    .await
                    .map_err(status)?
                    .into_inner();
                let first = results
                    .try_next()
                    .await
                    .map_err(status)?
                    .ok_or_else(|| exec_datafusion_err!("{action} returned no result"))?;
                Ok(first.body.to_vec())
            });
            // Cancellation or session close abandons the request at once.
            tokio::select! {
                biased;
                _ = stop.cancelled() => Err(exec_datafusion_err!("{action} was cancelled")),
                result = attempt => result.map_err(|_| {
                    exec_datafusion_err!(
                        "{action} DoAction to '{endpoint}' timed out — endpoint unresponsive"
                    )
                })?,
            }
        })
    })
    .join();
    joined.unwrap_or_else(|_| Err(exec_datafusion_err!("{label} resolver thread panicked")))
}

/// Resolve the server-owned Whisper output revision lazily, only after a projected transcript has
/// encountered a real audio stream. Unlike general server capabilities this action may hash the
/// configured model, so it must not run during remote Engine construction.
#[cfg(feature = "audio")]
pub(crate) fn fetch_whisper_capability(config: &RemoteConfig) -> DFResult<String> {
    let body = plan_time_action(config, "transcription_capability", Vec::new())?;
    String::from_utf8(body)
        .map_err(|error| exec_datafusion_err!("transcription_capability result not utf8: {error}"))
}

/// The input Arrow schema for BOTH `infer` route exchanges (each takes a document + question).
/// Per-row args ride the batch (so a per-row `question` column works), NOT the descriptor — only the
/// function id + query-constants (e.g. `infer`'s JSON schema) ride the descriptor command. Column
/// order/names/nullability are the wire contract.
fn docqa_input_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("document", DataType::Utf8, true),
        Field::new("question", DataType::Utf8, true),
    ]))
}

/// Build the `(document, question)` wire batch. `inputs` is `(question, document)` per row — the
/// DISTINCT set (within-batch dedup ran ABOVE the port in [`crate::ai::call`]); a NULL is a distinct
/// key the server maps to a null-output envelope, so nullability is preserved on the wire.
fn docqa_input_batch(inputs: &[(Option<String>, Option<String>)]) -> DFResult<RecordBatch> {
    let documents: StringArray = inputs.iter().map(|(_, d)| d.as_deref()).collect();
    let questions: StringArray = inputs.iter().map(|(q, _)| q.as_deref()).collect();
    RecordBatch::try_new(
        docqa_input_schema(),
        vec![
            Arc::new(documents) as ArrayRef,
            Arc::new(questions) as ArrayRef,
        ],
    )
    .map_err(|e| exec_datafusion_err!("build doc/question input batch: {e}"))
}

/// A Flight client bound to one remote endpoint — the `Remote` arm of the compute port. Built per
/// operator instance (`RustRuntime`); the tonic channel is NOT owned here — it is the session-shared
/// one on [`RemoteConfig::channel`], so every operator + remote parse on the same config multiplexes
/// its `DoExchange`s over the default shared HTTP/2 connection. Reservation routes can use unit connections.
///
/// Every method receives the distinct inputs (including a distinct null) (dedup, the empty/all-null case, and
/// the scatter-back all live ABOVE the port in [`crate::ai::call`], shared with the `Local` arm), so it
/// just ships them over one `DoExchange` and returns raw distinct-row results. `counter` counts
/// the distinct inferences (the skipped rows are counted by the wrapper — total = `n`).
pub(crate) struct RemoteBackend {
    config: RemoteConfig,
    output_identity: Option<String>,
    stream_window: usize,
    vision: bool,
    /// The negotiated image geometry `infer` and `embed` images are prepared to before sending, or
    /// `None` (no geometry advertised, or not an image call) to send the original bytes.
    image_geometry: Option<ImageGeometry>,
    stream: tokio::sync::OnceCell<ai_stream::AiStream>,
    /// Under a GPU reservation, this expression on its stage's units (`None`: its own stream,
    /// as before the reservation). Resolved at the first row.
    stage: tokio::sync::OnceCell<Option<stage_dispatch::StageExpression>>,
    window: Arc<LiveWindow>,
    failure: Arc<ai_stream::TerminalFailure>,
}

/// An AI expression's in-flight window: its negotiated stream window, or, once its rows run on
/// a reservation's stage, the stage's window (the sum of its granted units' windows), which
/// rises as units are granted.
pub(crate) struct LiveWindow {
    base: usize,
    stage: std::sync::OnceLock<Arc<stage_dispatch::StageDispatch>>,
}

impl LiveWindow {
    pub(crate) fn get(&self) -> usize {
        self.stage
            .get()
            .map_or(self.base, |stage| stage.window().max(self.base))
    }
}

impl RemoteBackend {
    pub(crate) fn new(
        config: RemoteConfig,
        output_identity: Option<String>,
        stream_window: usize,
        vision: bool,
        image_geometry: Option<ImageGeometry>,
    ) -> Self {
        Self {
            config,
            output_identity,
            stream_window,
            vision,
            image_geometry,
            stream: tokio::sync::OnceCell::new(),
            stage: tokio::sync::OnceCell::new(),
            window: Arc::new(LiveWindow {
                base: stream_window,
                stage: std::sync::OnceLock::new(),
            }),
            failure: Arc::new(ai_stream::TerminalFailure::for_current_execution()),
        }
    }

    /// This expression's live in-flight window (see [`LiveWindow`]).
    pub(crate) fn live_window(&self) -> Arc<LiveWindow> {
        self.window.clone()
    }

    /// Start with the stage's window when the query's reservation already granted `route`'s
    /// stage (a bare call's later batches build a backend each).
    pub(crate) fn adopt_granted_stage(&self, route: &str) {
        let dispatch = self
            .failure
            .execution()
            .and_then(|execution| execution.upgrade())
            .and_then(|execution| execution.reservation())
            .and_then(|reservation| reservation.granted_dispatch(route));
        if let Some(dispatch) = dispatch {
            let _ = self.window.stage.set(dispatch);
        }
    }

    pub(crate) fn check_failure(&self, cx: &std::task::Context<'_>) -> DFResult<()> {
        self.failure.check(cx)
    }

    pub(crate) async fn finish(&self) -> DFResult<()> {
        if let Some(Some(stage)) = self.stage.get() {
            stage.finish().await?;
        }
        if let Some(stream) = self.stream.get() {
            stream.finish().await?;
        }
        Ok(())
    }

    /// Where this expression's rows go: its stage's units under a GPU reservation, else its
    /// own stream (`None`). Waits for the query's reservation on its first row.
    async fn stage_for(&self, cmd: &str) -> DFResult<Option<stage_dispatch::StageExpression>> {
        // The execution is upgraded only for this synchronous step, never held across an await:
        // its last owner must not drop on a runtime worker.
        let reservation = self
            .failure
            .execution()
            .and_then(|execution| execution.upgrade())
            .and_then(|execution| execution.reservation());
        let Some(reservation) = reservation else {
            return Ok(None);
        };
        let request: Value = serde_json::from_str(cmd)
            .map_err(|e| exec_datafusion_err!("invalid AI command: {e}"))?;
        let route = match request["fn"].as_str() {
            Some("infer") => request["route"].as_str(),
            _ => Some("embed"),
        }
        .ok_or_else(|| exec_datafusion_err!("an AI command names no route"))?;
        match reservation.ai_route(route).await? {
            reservation::AiRoute::Legacy => Ok(None),
            reservation::AiRoute::Stage(dispatch) => {
                let _ = self.window.stage.set(dispatch.clone());
                Ok(Some(dispatch.expression(self.failure.clone())))
            }
        }
    }

    /// `infer`: ship the distinct `(document, question)` batch over one `DoExchange` and hand the
    /// RAW per-row parses back. The caller ([`crate::ai::call`]) owns the envelope, the results cache
    /// and the error classification for BOTH arms, so a conformant-but-different server cannot
    /// diverge on any of them. `inputs` is the non-empty DISTINCT set (may include a null key).
    pub(crate) async fn boolean_rows(
        &self,
        inputs: &[(Option<String>, Option<String>)],
        counter: &Arc<CallCounter>,
    ) -> DFResult<PortRows<BooleanRow>> {
        let n = inputs.len();
        let cmd = json!({
            "v": WIRE_VERSION,
            "fn": "infer",
            "route": InferenceRoute::Boolean.id(),
            "output_identity": self.output_identity,
        })
        .to_string();
        let batches = self.exchange(cmd, docqa_input_batch(inputs)?).await?;
        let rows = decode_boolean_wire(&batches, n)?;
        counter.add_rows(n as u64);
        Ok(rows)
    }

    /// `infer` returns raw row parses with the whole GenerativeSchema in the descriptor.
    /// The client owns the declared output type and decodes constrained scalar/list/struct roots
    /// or free-form text without independently deriving a server-side output schema.
    pub(crate) async fn infer_rows(
        &self,
        inputs: &[(Option<String>, Option<InferInput>)],
        constraint: Option<InferConstraint<'_>>,
        counter: &Arc<CallCounter>,
    ) -> DFResult<PortRows<InferRow>> {
        let n = inputs.len();
        let images = self.vision;
        let input_batch = if images {
            let mut documents = Vec::with_capacity(n);
            for (_, input) in inputs {
                documents.push(match input {
                    Some(InferInput::Image(bytes)) => Some(bytes.as_slice()),
                    None => None,
                    Some(InferInput::Text(_)) => {
                        return Err(exec_datafusion_err!("mixed text/image infer wire batch"))
                    }
                });
            }
            let prepared = self.prepared(&documents).await?;
            substitute_prepared(&mut documents, &prepared);
            let schema = Arc::new(Schema::new(vec![
                Field::new("document", DataType::LargeBinary, true),
                Field::new("question", DataType::Utf8, true),
            ]));
            let questions: StringArray = inputs.iter().map(|(q, _)| q.as_deref()).collect();
            RecordBatch::try_new(
                schema,
                vec![
                    Arc::new(LargeBinaryArray::from(documents)),
                    Arc::new(questions),
                ],
            )
            .map_err(|e| exec_datafusion_err!("build image infer batch: {e}"))?
        } else {
            let text: Vec<_> = inputs
                .iter()
                .map(|(q, input)| {
                    Ok((
                        q.clone(),
                        match input {
                            Some(InferInput::Text(text)) => Some(text.clone()),
                            None => None,
                            Some(InferInput::Image(_)) => {
                                return Err(exec_datafusion_err!(
                                    "mixed text/image infer wire batch"
                                ));
                            }
                        },
                    ))
                })
                .collect::<DFResult<Vec<_>>>()?;
            docqa_input_batch(&text)?
        };
        // `schema` is absent (JSON null) for the FREE-FORM decoding mode, which is exactly how the
        // local arm spells it — the server omits `response_format` on the same condition, so offload
        // changes only WHERE the compute ran, never WHAT is returned.
        let cmd = json!({
            "v": WIRE_VERSION,
            "fn": "infer",
            "route": InferenceRoute::Structured.id(),
            "output_identity": self.output_identity,
            "input_kind": if images { "image" } else { "text" },
            "schema": constraint.map(|c| c.canonical_json_schema),
        })
        .to_string();
        let batches = self.exchange(cmd, input_batch).await?;
        let rows = decode_infer_wire(&batches, n)?;
        counter.add_rows(n as u64);
        Ok(rows)
    }

    /// `embed` (normalize rides the descriptor): ship the distinct texts and hand the raw vectors
    /// back. The caller builds the envelope (it holds `dim`, resolved at plan time via
    /// the selected model's capability).
    pub(crate) async fn embed_rows(
        &self,
        inputs: &[Option<EmbedInput>],
        normalize: bool,
        prompt_contract: &str,
        counter: &Arc<CallCounter>,
    ) -> DFResult<PortRows<EmbedRow>> {
        let n = inputs.len();
        let images = self.vision;
        // Declared before the batch's borrowed values, which may point into it.
        let prepared;
        let input = if images {
            let mut values = inputs
                .iter()
                .map(|input| match input {
                    Some(EmbedInput::Image(bytes)) => Ok(Some(bytes.as_slice())),
                    None => Ok(None),
                    Some(EmbedInput::Text(_)) => {
                        Err(exec_datafusion_err!("mixed text/image embed wire batch"))
                    }
                })
                .collect::<DFResult<Vec<_>>>()?;
            prepared = self.prepared(&values).await?;
            substitute_prepared(&mut values, &prepared);
            RecordBatch::try_new(
                Arc::new(Schema::new(vec![Field::new(
                    "image",
                    DataType::LargeBinary,
                    true,
                )])),
                vec![Arc::new(LargeBinaryArray::from(values)) as ArrayRef],
            )
        } else {
            let texts = inputs
                .iter()
                .map(|input| match input {
                    Some(EmbedInput::Text(text)) => Ok(Some(text.as_str())),
                    None => Ok(None),
                    Some(EmbedInput::Image(_)) => {
                        Err(exec_datafusion_err!("mixed text/image embed wire batch"))
                    }
                })
                .collect::<DFResult<Vec<_>>>()?;
            let texts = StringArray::from(texts);
            RecordBatch::try_new(embed_input_schema(), vec![Arc::new(texts) as ArrayRef])
        }
        .map_err(|e| exec_datafusion_err!("build embed input batch: {e}"))?;
        let cmd = json!({
            "v": WIRE_VERSION,
            "fn": "embed",
            "input_kind": if images { "image" } else { "text" },
            "output_identity": self.output_identity,
            "normalize": normalize,
            "prompt_contract": prompt_contract,
        })
        .to_string();
        let batches = self.exchange(cmd, input).await?;
        let rows = decode_embed_wire(&batches, n)?;
        counter.add_rows(n as u64);
        Ok(rows)
    }

    /// The batch's distinct images prepared to the negotiated geometry (`None` entries, or an
    /// empty vector without a geometry, send the original bytes). A server that advertises its
    /// geometry receives each image prepared to it, so its own resize is a no-op; without one it
    /// receives the original bytes, as before.
    async fn prepared(&self, images: &[Option<&[u8]>]) -> DFResult<Vec<Option<Vec<u8>>>> {
        match self.image_geometry {
            Some(geometry) => {
                let parallelism = std::thread::available_parallelism().map_or(1, usize::from);
                prepared_images(images, geometry, parallelism).await
            }
            None => Ok(Vec::new()),
        }
    }

    /// Submit bounded work to the runtime's duplex exchange. The shared client
    /// retains TLS, secure-bind checks and credential authentication.
    async fn exchange(&self, cmd: String, input: RecordBatch) -> DFResult<Vec<RecordBatch>> {
        let stage = self.stage.get_or_try_init(|| self.stage_for(&cmd)).await?;
        if let Some(stage) = stage {
            return stage.exchange(&cmd, input).await;
        }
        let stream = self
            .stream
            .get_or_try_init(|| async {
                ai_stream::AiStream::new(
                    self.config.clone(),
                    cmd.clone(),
                    input.schema(),
                    self.stream_window,
                    self.failure.clone(),
                )
            })
            .await?;
        stream.exchange(&cmd, input).await
    }
}

/// Point each image at its prepared copy, where preparation produced one.
fn substitute_prepared<'a>(images: &mut [Option<&'a [u8]>], prepared: &'a [Option<Vec<u8>>]) {
    for (image, prepared) in images.iter_mut().zip(prepared) {
        if let Some(prepared) = prepared {
            *image = Some(prepared.as_slice());
        }
    }
}

/// Concatenate one exchange's response batches into a single batch and assert its row count matches
/// `n` (the 1:1 alignment every face depends on). `what` names the face for the error text.
fn concat_wire(batches: &[RecordBatch], n: usize, what: &str) -> DFResult<RecordBatch> {
    let schema = batches
        .first()
        .map(|b| b.schema())
        .ok_or_else(|| exec_datafusion_err!("{what} exchange returned no wire batches"))?;
    let batch = concat_batches(&schema, batches)
        .map_err(|e| exec_datafusion_err!("concat {what} wire batches: {e}"))?;
    if batch.num_rows() != n {
        return Err(exec_datafusion_err!(
            "{what} exchange returned {} rows for {n} input rows",
            batch.num_rows()
        ));
    }
    Ok(batch)
}

/// Gather `fields` from `batch` BY NAME (not position) so the caller doesn't depend on the server's
/// column order; a missing column is a hard error naming `what`.
fn select_columns_by_name(
    batch: &RecordBatch,
    fields: &Fields,
    what: &str,
) -> DFResult<Vec<ArrayRef>> {
    fields
        .iter()
        .map(|f| {
            batch.column_by_name(f.name()).cloned().ok_or_else(|| {
                exec_datafusion_err!("{what} response missing column '{}'", f.name())
            })
        })
        .collect()
}

/// Reconstruct the RAW infer results + server provenance from the wire batches (SYMMETRIC with
/// `decode_infer_wire`/`decode_embed_wire`): a non-null `error` → a per-row `Err`, else a
/// `BooleanParsed`; `model`/`model_hash` are query-constant (read from the FIRST VALID row). The CLIENT
/// then calls `build_boolean_envelope`, so provenance-broadcast (every row, incl. null-input ones) and
/// null-output semantics match the Local arm — the client owns the envelope, not the server.
fn decode_boolean_wire(batches: &[RecordBatch], n: usize) -> DFResult<PortRows<BooleanRow>> {
    let batch = concat_wire(batches, n, "infer:bool")?;
    let output = batch
        .column_by_name("output")
        .and_then(|c| c.as_any().downcast_ref::<BooleanArray>())
        .ok_or_else(|| {
            exec_datafusion_err!("infer:bool wire column 'output' missing or not Boolean")
        })?;
    let confidence = f64_col(&batch, "confidence")?;
    let confidence_method = str_col(&batch, "confidence_method")?;
    let confidence_error = str_col(&batch, "confidence_error")?;
    let error = str_col(&batch, "error")?;
    let model = str_col(&batch, "model")?;
    let model_hash = str_col(&batch, "model_hash")?;
    let prompt_n = i64_col(&batch, "prompt_n")?;
    let prompt_ms = f64_col(&batch, "prompt_ms")?;
    let predicted_n = i64_col(&batch, "predicted_n")?;
    let predicted_ms = f64_col(&batch, "predicted_ms")?;
    // Optional: a classifier server sends its label probabilities; older servers omit them.
    let probability = |label: &str| -> DFResult<Option<&Float64Array>> {
        let name = format!("probability_{label}");
        batch
            .column_by_name(&name)
            .map(|c| {
                c.as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| exec_datafusion_err!("wire column '{name}' not Float64"))
            })
            .transpose()
    };
    let probabilities = [
        probability("true")?,
        probability("false")?,
        probability("unknown")?,
    ];

    let rows: Vec<BooleanRow> = (0..n)
        .map(|i| {
            if error.is_valid(i) {
                return Err(RowError(error.value(i).to_string()));
            }
            let scored = |a: Option<&Float64Array>| a.filter(|a| a.is_valid(i)).map(|a| a.value(i));
            let probabilities = match probabilities.map(scored) {
                [Some(t), Some(f), Some(u)] => Some([t, f, u]),
                _ => None,
            };
            Ok(BooleanParsed {
                answer: output.is_valid(i).then(|| output.value(i)),
                confidence: BooleanConfidence::from_wire(
                    confidence.is_valid(i).then(|| confidence.value(i)),
                    confidence_error
                        .is_valid(i)
                        .then(|| confidence_error.value(i).to_string()),
                    confidence_method
                        .is_valid(i)
                        .then(|| confidence_method.value(i).to_string()),
                ),
                raw_token: None, // not carried on the wire (not an envelope field)
                prompt_n: prompt_n.is_valid(i).then(|| prompt_n.value(i)),
                prompt_ms: prompt_ms.is_valid(i).then(|| prompt_ms.value(i)),
                predicted_n: predicted_n.is_valid(i).then(|| predicted_n.value(i)),
                predicted_ms: predicted_ms.is_valid(i).then(|| predicted_ms.value(i)),
                probabilities,
            })
        })
        .collect();
    let model = first_valid_str(model, n);
    let model_hash = first_valid_str(model_hash, n);
    Ok(PortRows {
        rows,
        model,
        model_hash,
    })
}

fn str_col<'a>(b: &'a RecordBatch, name: &str) -> DFResult<&'a StringArray> {
    b.column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .ok_or_else(|| exec_datafusion_err!("wire column '{name}' missing or not Utf8"))
}

/// Model provenance (`model`/`model_hash`) is query-constant — one server model stamps every inferred
/// row — so read it from the FIRST VALID row, not row 0. After dedup, row 0 can be a NULL/absent input
/// (whose provenance is null), which would otherwise drop the model stamp for the entire batch.
fn first_valid_str(a: &StringArray, n: usize) -> Option<String> {
    (0..n)
        .find(|&i| a.is_valid(i))
        .map(|i| a.value(i).to_string())
}

fn i64_col<'a>(b: &'a RecordBatch, name: &str) -> DFResult<&'a Int64Array> {
    b.column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<Int64Array>())
        .ok_or_else(|| exec_datafusion_err!("wire column '{name}' missing or not Int64"))
}

fn f64_col<'a>(b: &'a RecordBatch, name: &str) -> DFResult<&'a Float64Array> {
    b.column_by_name(name)
        .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
        .ok_or_else(|| exec_datafusion_err!("wire column '{name}' missing or not Float64"))
}

/// Reconstruct the raw infer results + server provenance from the wire batches. The wire carries the
/// RAW parse (not the decoded struct) so the client — which knows the output type — decodes it via
/// `build_infer_envelope`. Columns are selected BY NAME; a non-null `error` → a per-row `Err`, else an
/// `InferParsed`. `model`/`model_hash` are query-constant (the FIRST VALID row). Returns the per-row
/// results plus the provenance for the envelope builder.
fn decode_infer_wire(batches: &[RecordBatch], n: usize) -> DFResult<PortRows<InferRow>> {
    let batch = concat_wire(batches, n, "infer")?;
    let output_json = str_col(&batch, "output_json")?;
    let confidence_json = str_col(&batch, "confidence_json")?;
    let confidence_error = str_col(&batch, "confidence_error")?;
    let confidence_method = str_col(&batch, "confidence_method")?;
    let error = str_col(&batch, "error")?;
    let model = str_col(&batch, "model")?;
    let model_hash = str_col(&batch, "model_hash")?;
    let truncated = batch
        .column_by_name("truncated")
        .and_then(|c| c.as_any().downcast_ref::<BooleanArray>())
        .ok_or_else(|| {
            exec_datafusion_err!("infer wire column 'truncated' missing or not Boolean")
        })?;
    let prompt_n = i64_col(&batch, "prompt_n")?;
    let prompt_ms = f64_col(&batch, "prompt_ms")?;
    let predicted_n = i64_col(&batch, "predicted_n")?;
    let predicted_ms = f64_col(&batch, "predicted_ms")?;
    let opt_s = |a: &StringArray, i: usize| a.is_valid(i).then(|| a.value(i).to_string());

    let rows: Vec<InferRow> = (0..n)
        .map(|i| {
            if error.is_valid(i) {
                return Err(RowError(error.value(i).to_string()));
            }
            Ok(InferParsed {
                output_json: opt_s(output_json, i),
                output_validation: None,
                confidence: InferConfidence::from_wire(
                    opt_s(confidence_json, i),
                    opt_s(confidence_error, i),
                    opt_s(confidence_method, i),
                ),
                truncated: truncated.is_valid(i) && truncated.value(i),
                prompt_n: prompt_n.is_valid(i).then(|| prompt_n.value(i)),
                prompt_ms: prompt_ms.is_valid(i).then(|| prompt_ms.value(i)),
                predicted_n: predicted_n.is_valid(i).then(|| predicted_n.value(i)),
                predicted_ms: predicted_ms.is_valid(i).then(|| predicted_ms.value(i)),
            })
        })
        .collect();
    let model = first_valid_str(model, n);
    let model_hash = first_valid_str(model_hash, n);
    Ok(PortRows {
        rows,
        model,
        model_hash,
    })
}

fn embed_input_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![Field::new("text", DataType::Utf8, true)]))
}

/// Reconstruct the per-row embed results + provenance from the wire batches. The wire carries the raw
/// vectors (a `List<f32>` column), so the client builds the envelope: a non-null `error` → a per-row
/// `Err`; a null vector with no error → a null-input row (`None`); else the vector. `model`/`model_hash`
/// are query-constant (the FIRST VALID row).
fn decode_embed_wire(batches: &[RecordBatch], n: usize) -> DFResult<PortRows<EmbedRow>> {
    let batch = concat_wire(batches, n, "embed")?;
    let vectors = batch
        .column_by_name("vector")
        .and_then(|c| c.as_any().downcast_ref::<ListArray>())
        .ok_or_else(|| exec_datafusion_err!("embed wire column 'vector' missing or not List"))?;
    // The ELEMENT type errors loudly too (parity rule: a SYSTEMIC failure fails the stream, not
    // the rows): a conformant-but-different server sending List<Float64> is a wire-contract
    // violation — degrading it into N per-row "returned 0 floats" dimension errors sends the
    // operator debugging the model instead of the wire.
    if vectors.value_type() != DataType::Float32 {
        return Err(exec_datafusion_err!(
            "embed wire column 'vector' elements not Float32 (got {})",
            vectors.value_type()
        ));
    }
    let error = str_col(&batch, "error")?;
    let model = str_col(&batch, "model")?;
    let model_hash = str_col(&batch, "model_hash")?;
    // The current schema always carries usage. A null value means the backend
    // did not report it; a missing or mistyped column is a protocol error.
    let processed_tokens = batch
        .column_by_name("processed_tokens")
        .and_then(|column| column.as_any().downcast_ref::<UInt64Array>())
        .ok_or_else(|| {
            exec_datafusion_err!("embed wire column 'processed_tokens' missing or not UInt64")
        })?;
    let rows: Vec<EmbedRow> = (0..n)
        .map(|i| {
            if error.is_valid(i) {
                return Err(RowError(error.value(i).to_string()));
            }
            if vectors.is_null(i) {
                return Ok(None); // a null-INPUT row: not inferred, not a failure
            }
            let floats = vectors
                .value(i)
                .as_any()
                .downcast_ref::<Float32Array>()
                .map(|a| a.values().to_vec())
                .unwrap_or_default();
            Ok(Some(crate::ai::transport::EmbedParsed {
                vector: floats,
                processed_tokens: processed_tokens
                    .is_valid(i)
                    .then(|| processed_tokens.value(i)),
            }))
        })
        .collect();
    let model = first_valid_str(model, n);
    let model_hash = first_valid_str(model_hash, n);
    Ok(PortRows {
        rows,
        model,
        model_hash,
    })
}

#[cfg(test)]
mod input_kind_tests {
    use super::*;

    #[tokio::test]
    async fn mismatched_input_kinds_fail_before_opening_an_exchange() {
        for vision in [false, true] {
            let config = RemoteConfig::resolve(Some("grpc://127.0.0.1:0".into()), None)
                .unwrap()
                .expect("explicit endpoint");
            let backend = RemoteBackend::new(config, None, 1, vision, None);
            let wrong = if vision {
                InferInput::Text("text".into())
            } else {
                InferInput::Image(vec![1, 2, 3])
            };
            let counter = Arc::new(CallCounter::default());
            let error = backend
                .infer_rows(
                    &[(Some("question".into()), Some(wrong.clone()))],
                    None,
                    &counter,
                )
                .await
                .err()
                .expect("mismatched infer input must fail");
            assert!(error
                .to_string()
                .contains("mixed text/image infer wire batch"));
            let error = backend
                .embed_rows(&[Some(wrong)], true, "raw", &counter)
                .await
                .err()
                .expect("mismatched embed input must fail");
            assert!(error
                .to_string()
                .contains("mixed text/image embed wire batch"));
            assert!(backend.stream.get().is_none());
        }
    }
}

#[cfg(test)]
mod embed_wire_tests {
    use std::sync::Arc;

    use arrow::array::{
        ArrayRef, Float32Builder, ListBuilder, RecordBatch, StringArray, UInt64Array,
    };
    use arrow::datatypes::{DataType, Field, Schema};

    use super::decode_embed_wire;

    fn wire_batch(usage_column: Option<Option<u64>>) -> RecordBatch {
        let mut vector_builder = ListBuilder::new(Float32Builder::new());
        vector_builder.values().append_value(1.0);
        vector_builder.values().append_value(2.0);
        vector_builder.append(true);
        let vectors = Arc::new(vector_builder.finish()) as ArrayRef;

        let mut fields = vec![Field::new("vector", vectors.data_type().clone(), true)];
        let mut columns = vec![vectors];
        if let Some(usage) = usage_column {
            let usage = Arc::new(UInt64Array::from(vec![usage])) as ArrayRef;
            fields.push(Field::new(
                "processed_tokens",
                usage.data_type().clone(),
                true,
            ));
            columns.push(usage);
        }
        fields.extend([
            Field::new("error", DataType::Utf8, true),
            Field::new("model", DataType::Utf8, true),
            Field::new("model_hash", DataType::Utf8, true),
        ]);
        columns.extend([
            Arc::new(StringArray::from(vec![None::<&str>])) as ArrayRef,
            Arc::new(StringArray::from(vec![Some("embedder")])) as ArrayRef,
            Arc::new(StringArray::from(vec![Some("hash")])) as ArrayRef,
        ]);
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    }

    fn decoded_usage(batch: RecordBatch) -> Option<u64> {
        let decoded = decode_embed_wire(&[batch], 1).unwrap();
        decoded.rows[0]
            .as_ref()
            .ok()
            .and_then(|parsed| parsed.as_ref())
            .and_then(|parsed| parsed.processed_tokens)
    }

    #[test]
    fn embed_wire_preserves_authoritative_usage() {
        assert_eq!(decoded_usage(wire_batch(Some(Some(7)))), Some(7));
        assert_eq!(decoded_usage(wire_batch(Some(None))), None);
    }

    #[test]
    fn embed_wire_rejects_missing_usage_column() {
        let error = decode_embed_wire(&[wire_batch(None)], 1)
            .err()
            .expect("missing usage column");
        assert!(error.to_string().contains("processed_tokens"));
    }

    #[test]
    fn embed_wire_rejects_mistyped_usage_column() {
        let batch = wire_batch(Some(Some(7)));
        let index = batch.schema().index_of("processed_tokens").unwrap();
        let mut fields = batch.schema().fields().to_vec();
        fields[index] = Arc::new(Field::new("processed_tokens", DataType::Utf8, true));
        let mut columns = batch.columns().to_vec();
        columns[index] = Arc::new(StringArray::from(vec![Some("7")]));
        let malformed = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap();
        let error = decode_embed_wire(&[malformed], 1)
            .err()
            .expect("mistyped usage column");
        assert!(error.to_string().contains("processed_tokens"));
    }
}

#[cfg(test)]
mod infer_wire_tests {
    use std::sync::Arc;

    use arrow::array::{
        ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch, StringArray,
    };
    use arrow::datatypes::{Field, Schema};

    use super::{decode_boolean_wire, decode_infer_wire};
    use crate::ai::parse::{BooleanConfidence, InferConfidence, BOOLEAN_CONFIDENCE_METHOD};

    fn batch(columns: Vec<(&str, ArrayRef)>) -> RecordBatch {
        let fields = columns
            .iter()
            .map(|(name, values)| Field::new(*name, values.data_type().clone(), true))
            .collect::<Vec<_>>();
        let values = columns.into_iter().map(|(_, values)| values).collect();
        RecordBatch::try_new(Arc::new(Schema::new(fields)), values).unwrap()
    }

    fn strings(value: Option<&str>) -> ArrayRef {
        Arc::new(StringArray::from(vec![value]))
    }

    #[test]
    fn boolean_wire_preserves_internal_confidence_method() {
        let wire = batch(vec![
            ("output", Arc::new(BooleanArray::from(vec![Some(true)]))),
            ("confidence", Arc::new(Float64Array::from(vec![Some(0.9)]))),
            (
                "confidence_method",
                strings(Some(BOOLEAN_CONFIDENCE_METHOD)),
            ),
            ("confidence_error", strings(None)),
            ("error", strings(None)),
            ("model", strings(Some("boolean"))),
            ("model_hash", strings(Some(&"a".repeat(64)))),
            ("prompt_n", Arc::new(Int64Array::from(vec![Some(10)]))),
            ("prompt_ms", Arc::new(Float64Array::from(vec![Some(1.0)]))),
            ("predicted_n", Arc::new(Int64Array::from(vec![Some(1)]))),
            (
                "predicted_ms",
                Arc::new(Float64Array::from(vec![Some(0.1)])),
            ),
        ]);

        let decoded = decode_boolean_wire(&[wire], 1).unwrap();
        assert!(matches!(
            &decoded.rows[0].as_ref().unwrap().confidence,
            BooleanConfidence::Scored { method, .. } if method == BOOLEAN_CONFIDENCE_METHOD
        ));
    }

    #[test]
    fn structured_wire_preserves_internal_confidence_method() {
        let method = "field-confidence:test:v1";
        let wire = batch(vec![
            ("output_json", strings(Some(r#"{"n":1}"#))),
            ("confidence_json", strings(Some(r#"{"n":0.9}"#))),
            ("confidence_error", strings(None)),
            ("confidence_method", strings(Some(method))),
            ("error", strings(None)),
            ("model", strings(Some("structured"))),
            ("model_hash", strings(Some(&"b".repeat(64)))),
            ("truncated", Arc::new(BooleanArray::from(vec![Some(false)]))),
            ("prompt_n", Arc::new(Int64Array::from(vec![Some(10)]))),
            ("prompt_ms", Arc::new(Float64Array::from(vec![Some(1.0)]))),
            ("predicted_n", Arc::new(Int64Array::from(vec![Some(5)]))),
            (
                "predicted_ms",
                Arc::new(Float64Array::from(vec![Some(0.5)])),
            ),
        ]);

        let decoded = decode_infer_wire(&[wire], 1).unwrap();
        assert!(matches!(
            &decoded.rows[0].as_ref().unwrap().confidence,
            InferConfidence::Scored { method: actual, .. } if actual == method
        ));
    }
}

#[cfg(test)]
mod capability_tests {

    #[test]
    fn native_client_loopback_policy_rejects_hostname_lookalikes() {
        for host in ["localhost", "LOCALHOST", "127.0.0.1", "127.2.3.4", "[::1]"] {
            assert!(super::endpoint_is_loopback(&format!("http://{host}:8815")));
        }
        for host in [
            "localhost.example.org",
            "127.0.0.1.example.org",
            "[::2]",
            "192.0.2.1",
        ] {
            assert!(!super::endpoint_is_loopback(&format!("http://{host}:8815")));
        }
    }

    use super::{parse_capabilities, requests_source_ranges, CapabilityNegotiation, WIRE_VERSION};

    #[test]
    fn only_a_marked_media_request_asks_for_range_pulls() {
        assert!(requests_source_ranges(
            br#"{"fn":"media","size":10,"source_ranges":1}"#
        ));
        assert!(!requests_source_ranges(br#"{"fn":"media","size":10}"#));
        assert!(!requests_source_ranges(br#"{"source_ranges":true}"#));
        assert!(!requests_source_ranges(b"not json"));
    }

    #[test]
    fn unsupported_actions_are_incompatible_and_transport_failures_retry() {
        for code in [
            tonic::Code::Unimplemented,
            tonic::Code::NotFound,
            tonic::Code::Unavailable,
            tonic::Code::DeadlineExceeded,
            tonic::Code::Unauthenticated,
            tonic::Code::PermissionDenied,
            tonic::Code::Internal,
            tonic::Code::Unknown,
        ] {
            let incompatible = matches!(code, tonic::Code::Unimplemented | tonic::Code::NotFound);
            let remote = super::RemoteConfig::resolve(Some("grpc://127.0.0.1:1".into()), None)
                .unwrap()
                .unwrap();
            let fetch = || {
                super::capabilities_from_action(Err(super::DataFusionError::External(Box::new(
                    super::FlightError::Tonic(Box::new(tonic::Status::new(code, "probe"))),
                ))))
            };
            let caps = remote.capabilities_with(None, |_| fetch());
            assert_eq!(
                caps.negotiation,
                if incompatible {
                    CapabilityNegotiation::Incompatible
                } else {
                    CapabilityNegotiation::Unavailable
                }
            );
            assert!(caps.features.is_empty());
            assert_eq!(caps.discovery_error.is_some(), !incompatible);
            if let Some(error) = &caps.discovery_error {
                assert!(error.message.contains("probe"));
            }
            assert_eq!(remote.has_cached_capabilities(), incompatible);
            if incompatible {
                assert_eq!(
                    remote
                        .clone()
                        .capabilities_with(None, |_| panic!("incompatible rediscovery"))
                        .negotiation,
                    CapabilityNegotiation::Incompatible
                );
            } else {
                assert_eq!(
                    remote
                        .capabilities_with(None, |_| super::ServerCapabilities {
                            negotiation: CapabilityNegotiation::Negotiated,
                            ..Default::default()
                        })
                        .negotiation,
                    CapabilityNegotiation::Negotiated
                );
            }
        }
        // Error text must not turn transport/setup failures into permanent incompatibility.
        let caps = super::capabilities_from_action(Err(super::exec_datafusion_err!(
            "NotFound Unimplemented"
        )));
        assert_eq!(caps.negotiation, CapabilityNegotiation::Unavailable);
    }

    fn starting() -> super::DataFusionError {
        super::DataFusionError::External(Box::new(super::FlightError::Tonic(Box::new(
            super::remote_status::starting_status("Flight intermediary returned HTTP 503"),
        ))))
    }

    #[test]
    fn a_starting_endpoint_is_waited_for_and_other_failures_are_not() {
        // Unavailable (a starting server's front end answering 503) is retried until it answers.
        let mut attempts = 0;
        let answered = super::retry_while_starting(
            |_| {
                attempts += 1;
                match attempts {
                    1 | 2 => Err(starting()),
                    _ => Ok("capabilities"),
                }
            },
            std::time::Duration::from_secs(10),
            &super::ReadinessStop(Vec::new()),
        );
        assert_eq!(answered.unwrap(), "capabilities");
        assert_eq!(attempts, 3);
        // A failed connection (a mistyped or dead endpoint) fails at once.
        let mut attempts = 0;
        let refused = super::retry_while_starting::<()>(
            |_| {
                attempts += 1;
                Err(super::exec_datafusion_err!(
                    "connect to Flight endpoint 'http://127.0.0.1:1': connection refused"
                ))
            },
            std::time::Duration::from_secs(10),
            &super::ReadinessStop(Vec::new()),
        );
        assert!(refused.is_err());
        assert_eq!(attempts, 1);
        // Authentication, incompatibility and server errors fail at once.
        for code in [
            tonic::Code::Unauthenticated,
            tonic::Code::PermissionDenied,
            tonic::Code::Unimplemented,
            tonic::Code::Internal,
        ] {
            let mut attempts = 0;
            let failed = super::retry_while_starting::<()>(
                |_| {
                    attempts += 1;
                    Err(super::DataFusionError::External(Box::new(
                        super::FlightError::Tonic(Box::new(tonic::Status::new(code, "no"))),
                    )))
                },
                std::time::Duration::from_secs(10),
                &super::ReadinessStop(Vec::new()),
            );
            assert!(failed.is_err());
            assert_eq!(attempts, 1, "{code:?} must not be retried");
        }
        // The wait is bounded: a server that never starts fails with its last error.
        let started = std::time::Instant::now();
        let never = super::retry_while_starting::<()>(
            |_| Err(starting()),
            std::time::Duration::from_millis(600),
            &super::ReadinessStop(Vec::new()),
        );
        assert!(never.unwrap_err().to_string().contains("HTTP 503"));
        assert!(started.elapsed() < std::time::Duration::from_secs(2));
        // Each attempt gets only the time left, so the budget bounds the whole wait.
        let mut given = Vec::new();
        let _ = super::retry_while_starting::<()>(
            |remaining| {
                given.push(remaining);
                Err(starting())
            },
            std::time::Duration::from_millis(900),
            &super::ReadinessStop(Vec::new()),
        );
        assert!(given.len() >= 2);
        assert!(given
            .iter()
            .all(|left| *left <= std::time::Duration::from_millis(900)));
        assert!(given.windows(2).all(|pair| pair[1] < pair[0]));
        // The final retry runs: an endpoint ready after 500 ms of a 1 s budget is reached.
        let started = std::time::Instant::now();
        let ready = super::retry_while_starting(
            |_| {
                if started.elapsed() >= std::time::Duration::from_millis(500) {
                    Ok("capabilities")
                } else {
                    Err(starting())
                }
            },
            std::time::Duration::from_secs(1),
            &super::ReadinessStop(Vec::new()),
        );
        assert_eq!(ready.unwrap(), "capabilities");
        // After "starting", a retry that times out having used all its time (a front end too slow
        // for the budget's last sliver) reports the readiness timeout, not "unresponsive".
        let unresponsive = || {
            super::exec_datafusion_err!(
                "server_capabilities DoAction timed out — endpoint unresponsive"
            )
        };
        let mut calls = 0;
        let slow = super::retry_while_starting::<()>(
            |remaining| {
                calls += 1;
                if calls == 1 {
                    return Err(starting());
                }
                std::thread::sleep(remaining);
                Err(unresponsive())
            },
            std::time::Duration::from_millis(600),
            &super::ReadinessStop(Vec::new()),
        );
        let message = slow.unwrap_err().to_string();
        assert!(
            message.contains("timed out waiting for the remote endpoint to start"),
            "{message}"
        );
        assert!(message.contains("HTTP 503"), "{message}");
        // An endpoint that never answered "starting" keeps its own failure.
        let silent = super::retry_while_starting::<()>(
            |remaining| {
                std::thread::sleep(remaining);
                Err(unresponsive())
            },
            std::time::Duration::from_millis(200),
            &super::ReadinessStop(Vec::new()),
        );
        assert!(silent
            .unwrap_err()
            .to_string()
            .contains("endpoint unresponsive"));
        // The media path classifies the same failures.
        assert!(super::flight_error_starting(&super::FlightError::Tonic(
            Box::new(super::remote_status::starting_status(
                "Flight intermediary returned HTTP 503"
            ))
        )));
        assert!(!super::flight_error_starting(&super::FlightError::Tonic(
            Box::new(tonic::Status::unauthenticated("no"))
        )));
    }

    #[test]
    fn a_quiet_endpoint_is_probed_before_cached_capabilities_are_used() {
        let remote = super::RemoteConfig::resolve(Some("grpc://127.0.0.1:1".into()), None)
            .unwrap()
            .unwrap();
        let negotiated = || super::ServerCapabilities {
            negotiation: CapabilityNegotiation::Negotiated,
            ..Default::default()
        };
        assert_eq!(
            remote.capabilities_with(None, |_| negotiated()).negotiation,
            CapabilityNegotiation::Negotiated
        );
        // Recently reached: the cached capabilities are used with no probe.
        assert_eq!(
            remote
                .capabilities_with(None, |_| panic!("a warm endpoint is not probed"))
                .negotiation,
            CapabilityNegotiation::Negotiated
        );
        // Quiet for longer than the recent-contact window: the next query probes first.
        let quiet = || {
            *remote.reached.lock().unwrap() =
                Some(std::time::Instant::now() - super::RECENT_CONTACT * 2);
        };
        quiet();
        let mut probes = 0;
        let caps = remote.capabilities_with(None, |_| {
            probes += 1;
            negotiated()
        });
        assert_eq!(
            (caps.negotiation, probes),
            (CapabilityNegotiation::Negotiated, 1)
        );
        assert!(remote.recently_reached());
        // A probe that never reaches the server fails this query only; the cache survives.
        quiet();
        let unreachable = remote.capabilities_with(None, |_| super::ServerCapabilities {
            discovery_error: Some(super::remote_status::TerminalError::message(
                "did not start",
            )),
            ..Default::default()
        });
        assert_eq!(unreachable.negotiation, CapabilityNegotiation::Unavailable);
        assert!(remote.capabilities.get().is_some());
        assert!(!remote.recently_reached());
        // Quiet: reading the cache now needs a probe, so runtime setup must take the
        // blocking boundary rather than an async worker.
        assert!(!remote.has_cached_capabilities());
    }

    #[test]
    fn a_settled_execution_snapshot_is_never_probed_again() {
        let remote = super::RemoteConfig::resolve(Some("grpc://127.0.0.1:1".into()), None)
            .unwrap()
            .unwrap();
        assert_eq!(
            remote
                .capabilities_with(None, |_| super::ServerCapabilities {
                    negotiation: CapabilityNegotiation::Negotiated,
                    ..Default::default()
                })
                .negotiation,
            CapabilityNegotiation::Negotiated
        );
        *remote.reached.lock().unwrap() =
            Some(std::time::Instant::now() - super::RECENT_CONTACT * 2);
        // The execution settles on the blocking boundary: the quiet endpoint is probed once
        // (nothing listens here, so the probe fails) and the failure is recorded.
        let snapshot = remote.execution_snapshot(None);
        assert_eq!(
            snapshot.capabilities().negotiation,
            CapabilityNegotiation::Unavailable
        );
        // Later reads during the execution return what was settled, without probing.
        assert_eq!(
            snapshot
                .capabilities_with(None, |_| panic!("a settled snapshot is not probed again"))
                .negotiation,
            CapabilityNegotiation::Unavailable
        );
        assert!(snapshot.has_cached_capabilities());
        // The session keeps its negotiated capabilities for the next query.
        assert!(remote.capabilities.get().is_some());
    }

    #[test]
    fn unavailable_capabilities_are_retryable_but_success_is_shared() {
        let remote = super::RemoteConfig::resolve(Some("grpc://127.0.0.1:1".into()), None)
            .unwrap()
            .unwrap();
        assert_eq!(
            remote
                .capabilities_with(None, |_| Default::default())
                .negotiation,
            CapabilityNegotiation::Unavailable
        );
        assert!(!remote.has_cached_capabilities());
        let peer = remote.clone();
        let caps = peer.capabilities_with(None, |_| super::ServerCapabilities {
            negotiation: CapabilityNegotiation::Negotiated,
            features: vec!["parse_source_window".into()],
            ..Default::default()
        });
        assert_eq!(caps.features, ["parse_source_window"]);
        assert_eq!(
            remote
                .capabilities_with(None, |_| panic!("refetched cached capabilities"))
                .negotiation,
            CapabilityNegotiation::Negotiated
        );
    }

    #[test]
    fn one_execution_waits_for_a_starting_endpoint_at_most_once() {
        let remote = super::RemoteConfig::resolve(Some("grpc://127.0.0.1:1".into()), None)
            .unwrap()
            .unwrap();
        let failure = || super::ServerCapabilities {
            discovery_error: Some(super::remote_status::TerminalError::message(
                "still starting",
            )),
            ..Default::default()
        };
        // The first reader of execution 7 waits and fails; its other readers reuse that.
        assert_eq!(
            remote.capabilities_with(Some(7), |_| failure()).negotiation,
            CapabilityNegotiation::Unavailable
        );
        assert_eq!(
            remote
                .capabilities_with(Some(7), |_| panic!("the execution already waited"))
                .negotiation,
            CapabilityNegotiation::Unavailable
        );
        // A later execution waits afresh.
        let mut probed = false;
        let _ = remote.capabilities_with(Some(8), |_| {
            probed = true;
            failure()
        });
        assert!(probed);
    }

    #[test]
    fn callers_waiting_on_a_probe_share_its_result_and_its_clock() {
        let remote = super::RemoteConfig::resolve(Some("grpc://127.0.0.1:1".into()), None)
            .unwrap()
            .unwrap();
        let started = std::sync::Arc::new(std::sync::Barrier::new(2));
        let prober = {
            let (remote, started) = (remote.clone(), started.clone());
            std::thread::spawn(move || {
                let _ = remote.capabilities_with(None, |_| {
                    started.wait();
                    std::thread::sleep(std::time::Duration::from_millis(300));
                    super::ServerCapabilities::default()
                });
            })
        };
        started.wait();
        // Arriving while the probe runs: the failure answers this caller too, no new wait.
        let waiter = std::time::Instant::now();
        assert_eq!(
            remote
                .capabilities_with(None, |_| panic!("a waiter does not probe again"))
                .negotiation,
            CapabilityNegotiation::Unavailable
        );
        assert!(waiter.elapsed() < std::time::Duration::from_secs(2));
        prober.join().unwrap();
        // A caller's budget excludes nothing: time spent waiting for the lock is deducted.
        let (tx, rx) = std::sync::mpsc::channel();
        let holder = {
            let remote = remote.clone();
            std::thread::spawn(move || {
                let _ = remote.capabilities_with(Some(1), |_| {
                    tx.send(()).unwrap();
                    std::thread::sleep(std::time::Duration::from_millis(400));
                    super::ServerCapabilities {
                        negotiation: CapabilityNegotiation::Negotiated,
                        ..Default::default()
                    }
                });
            })
        };
        rx.recv().unwrap();
        // The probe succeeds while this caller waits, so it needs no budget at all.
        assert_eq!(
            remote
                .capabilities_with(Some(2), |_| panic!("the endpoint answered meanwhile"))
                .negotiation,
            CapabilityNegotiation::Negotiated
        );
        holder.join().unwrap();
    }

    #[test]
    fn a_cancelled_probe_does_not_fail_another_query() {
        let remote = super::RemoteConfig::resolve(Some("grpc://127.0.0.1:1".into()), None)
            .unwrap()
            .unwrap();
        let started = std::sync::Arc::new(std::sync::Barrier::new(2));
        // Query A's probe ends because A was cancelled, while query B waits on it.
        let cancelled = {
            let (remote, started) = (remote.clone(), started.clone());
            std::thread::spawn(move || {
                let _ = remote.capabilities_with(Some(1), |_| {
                    started.wait();
                    std::thread::sleep(std::time::Duration::from_millis(300));
                    super::ServerCapabilities {
                        discovery_error: Some(super::remote_status::TerminalError::message(
                            "server_capabilities was cancelled",
                        )),
                        interrupted: true,
                        ..Default::default()
                    }
                });
            })
        };
        started.wait();
        // B does not inherit A's cancellation: it probes the (healthy) server itself.
        let mut probed = false;
        let caps = remote.capabilities_with(Some(2), |_| {
            probed = true;
            super::ServerCapabilities {
                negotiation: CapabilityNegotiation::Negotiated,
                ..Default::default()
            }
        });
        assert!(probed);
        assert_eq!(caps.negotiation, CapabilityNegotiation::Negotiated);
        cancelled.join().unwrap();
        // A cancelled probe is not remembered for later readers either.
        assert!(remote.failed.lock().unwrap().is_none());
    }

    #[test]
    fn cancellation_ends_a_readiness_wait() {
        let token = tokio_util::sync::CancellationToken::new();
        let stop = super::ReadinessStop(vec![token.clone()]);
        let canceller = {
            let token = token.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(200));
                token.cancel();
            })
        };
        let started = std::time::Instant::now();
        let mut attempts = 0;
        let waited = super::retry_while_starting::<()>(
            |_| {
                attempts += 1;
                Err(starting())
            },
            std::time::Duration::from_secs(30),
            &stop,
        );
        canceller.join().unwrap();
        assert!(waited.unwrap_err().to_string().contains("cancelled"));
        // It stopped promptly, and no attempt starts after cancellation.
        assert!(started.elapsed() < std::time::Duration::from_secs(2));
        let after = attempts;
        assert!(super::retry_while_starting::<()>(
            |_| {
                attempts += 1;
                Err(starting())
            },
            std::time::Duration::from_secs(30),
            &stop,
        )
        .is_err());
        assert_eq!(attempts, after);
    }

    #[test]
    fn nonblocking_runtime_classification_requires_resolved_metadata() {
        let remote = super::RemoteConfig::resolve(Some("grpc://127.0.0.1:1".into()), None)
            .unwrap()
            .unwrap();
        let target = crate::ai::call::ComputeTarget::Remote(remote.clone());
        assert!(!target.nonblocking_runtime_init());
        // Inspecting the contract must not negotiate or install fallback metadata.
        assert!(!remote.has_cached_capabilities());
        assert!(remote
            .capabilities
            .set(super::ServerCapabilities {
                negotiation: CapabilityNegotiation::Negotiated,
                ..Default::default()
            })
            .is_ok());
        // Cached and recently reached: runtime setup needs no I/O.
        remote.mark_reached();
        assert!(target.nonblocking_runtime_init());
        // Quiet: reading the cache now probes the endpoint, which must not run on an
        // async worker, so runtime setup takes the blocking boundary again.
        *remote.reached.lock().unwrap() =
            Some(std::time::Instant::now() - super::RECENT_CONTACT * 2);
        assert!(!target.nonblocking_runtime_init());
    }

    /// A capability body at the CURRENT wire version, built from `WIRE_VERSION` rather than a
    /// literal.
    ///
    /// Negotiation is an exact-match rule, so a hardcoded number does not merely go stale — every
    /// payload carrying it silently becomes an *incompatibility* fixture the moment the wire
    /// version moves, and the tests that meant to exercise parsing stop reaching the parser at all.
    /// That happened at v8: four tests here still said `"v":6` and failed as `None`/unwrap panics
    /// rather than as a version mismatch, which is a confusing way to learn about a version bump.
    ///
    /// `key` permits negative tests for obsolete capability field spellings.
    fn capability_body(key: &str, rest: &str) -> String {
        format!(r#"{{"{key}":{WIRE_VERSION},{rest}}}"#)
    }

    /// `image_geometry` is parsed per route; absent or malformed means none, so the client sends
    /// original bytes.
    #[test]
    fn image_geometry_capability_is_parsed_only_when_valid() {
        let geometry = |value: &str| {
            parse_capabilities(
                capability_body(
                    "wire_version",
                    &format!(r#""models":{{"infer":{{"output_identity":"p"{value}}}}}"#),
                )
                .as_bytes(),
            )
            .models["infer"]
                .clone()
        };
        let present =
            geometry(r#","image_geometry":{"factor":32,"min_pixels":65536,"max_pixels":1048576}"#);
        let expected = crate::ai::image_prep::ImageGeometry {
            factor: 32,
            min_pixels: 65_536,
            max_pixels: 1_048_576,
        };
        assert_eq!(present.image_geometry, Some(expected));
        assert_eq!(geometry("").image_geometry, None);
        for invalid in [
            r#","image_geometry":null"#,
            r#","image_geometry":{"factor":0,"min_pixels":65536,"max_pixels":1048576}"#,
            r#","image_geometry":{"factor":32,"min_pixels":0,"max_pixels":1048576}"#,
            r#","image_geometry":{"factor":32,"min_pixels":65536,"max_pixels":-1}"#,
            r#","image_geometry":{"factor":32,"min_pixels":65536}"#,
            r#","image_geometry":{"factor":32.5,"min_pixels":65536,"max_pixels":1048576}"#,
            r#","image_geometry":{"factor":"32","min_pixels":65536,"max_pixels":1048576}"#,
            r#","image_geometry":{"factor":32,"min_pixels":2097152,"max_pixels":1048576}"#,
            r#","image_geometry":{"factor":8589934592,"min_pixels":65536,"max_pixels":1048576}"#,
            r#","image_geometry":[32,65536,1048576]"#,
        ] {
            assert_eq!(geometry(invalid).image_geometry, None, "{invalid}");
        }
    }

    #[test]
    fn structured_capability_keeps_one_named_confidence_identity() {
        let capabilities = parse_capabilities(
            capability_body(
                "wire_version",
                r#""models":{"infer":{"model":"qwen","model_hash":"abc","confidence_method":"field-confidence:geometric-mean:v2"},"embed":{"model":"qwen-vl","prompt_contract":"qwen3-vl-chat-v1"}}"#,
            )
            .as_bytes(),
        );
        let structured = capabilities.models.get("infer").unwrap();
        assert_eq!(structured.model.as_deref(), Some("qwen"));
        assert_eq!(structured.model_hash.as_deref(), Some("abc"));
        assert_eq!(
            structured.confidence_method.as_deref(),
            Some("field-confidence:geometric-mean:v2")
        );
        assert_eq!(
            capabilities
                .models
                .get("embed")
                .unwrap()
                .prompt_contract
                .as_deref(),
            Some("qwen3-vl-chat-v1")
        );
        assert_eq!(capabilities.negotiation, CapabilityNegotiation::Negotiated);
    }

    #[test]
    fn weight_and_output_identities_remain_distinct_with_negotiated_feature() {
        for negotiated in [false, true] {
            let feature = if negotiated {
                "output_identity"
            } else {
                "unknown"
            };
            let body = capability_body(
                "wire_version",
                &format!(
                    r#""features":["{feature}"],"models":{{"infer":{{"model_hash":"legacy","weight_hash":"weights","output_identity":"policy"}}}}"#
                ),
            );
            let capabilities = parse_capabilities(body.as_bytes());
            let model = &capabilities.models["infer"];
            assert_eq!(model.model_hash.as_deref(), Some("legacy"));
            assert_eq!(model.output_identity.as_deref(), Some("policy"));
        }
    }

    #[test]
    fn capability_presence_distinguishes_absent_from_authoritative_empty_faces() {
        let absent =
            parse_capabilities(capability_body("wire_version", r#""models":{}"#).as_bytes());
        assert_eq!(absent.source_faces, None);
        assert_eq!(absent.ai_faces, None);

        let empty = parse_capabilities(
            capability_body(
                "wire_version",
                r#""faces":{"sources":[],"ai":[]},"limits":{"max_file_bytes":42},"features":["safe-planning"]"#,
            )
            .as_bytes(),
        );
        assert_eq!(empty.source_faces, Some(vec![]));
        assert_eq!(empty.ai_faces, Some(vec![]));
        assert_eq!(empty.max_file_bytes, Some(42));
        assert_eq!(empty.features, ["safe-planning"]);
    }

    #[test]
    fn obsolete_capability_version_field_is_rejected() {
        let caps = parse_capabilities(capability_body("v", r#""models":{}"#).as_bytes());
        assert_eq!(caps.negotiation, CapabilityNegotiation::Incompatible);
        assert!(caps.models.is_empty());
    }

    #[test]
    fn incompatible_capability_is_observable_but_not_used() {
        // One version behind, derived rather than literal: the point of this fixture is "older
        // than us", which a hardcoded number stops expressing the moment WIRE_VERSION moves.
        let stale = WIRE_VERSION - 1;
        let capabilities = parse_capabilities(
            format!(
                r#"{{"wire_version":{stale},"faces":{{"sources":["document"],"ai":["embed"]}},"limits":{{"max_file_bytes":42}}}}"#
            )
            .as_bytes(),
        );
        assert_eq!(
            capabilities.negotiation,
            CapabilityNegotiation::Incompatible
        );
        assert_eq!(capabilities.wire_version, Some(stale));
        assert_eq!(capabilities.source_faces, None);
        assert_eq!(capabilities.ai_faces, None);
        assert_eq!(capabilities.max_file_bytes, None);
        assert!(capabilities.models.is_empty());
    }
}

#[cfg(test)]
mod credential_tests {
    use super::{Credential, RemoteConfig, ACCOUNT_KEY_HEADER};

    fn account(token: &str) -> RemoteConfig {
        RemoteConfig::resolve(Some("grpc://127.0.0.1:1".into()), Some(token.into()))
            .unwrap()
            .unwrap()
    }

    fn header(config: &RemoteConfig, key: &str) -> Vec<String> {
        let metadata = config.authorization_metadata().unwrap();
        metadata
            .get_all(key)
            .iter()
            .map(|value| {
                assert!(value.is_sensitive(), "{key} must be sensitive metadata");
                value.to_str().unwrap().to_owned()
            })
            .collect()
    }

    #[test]
    fn account_credential_splits_at_the_first_dot() {
        assert_eq!(
            Credential::account("key").unwrap(),
            Credential::Account {
                account_key: "key".into(),
                front_door: None,
            }
        );
        assert_eq!(
            Credential::account("key.front.door.jwt").unwrap(),
            Credential::Account {
                account_key: "key".into(),
                front_door: Some("front.door.jwt".into()),
            }
        );
    }

    #[test]
    fn empty_parts_are_refused_without_echoing_the_credential() {
        for raw in [".zq9front", "zq9key.", "."] {
            let error = Credential::account(raw).unwrap_err().to_string();
            assert!(error.contains("empty"), "{error}");
            assert!(!error.contains("zq9"), "the credential leaked: {error}");
            let error = RemoteConfig::resolve(Some("grpc://127.0.0.1:1".into()), Some(raw.into()))
                .unwrap_err()
                .to_string();
            assert!(!error.contains("zq9"), "the credential leaked: {error}");
        }
    }

    #[test]
    fn a_plain_account_key_sends_only_the_account_key_header() {
        let config = account("key-only");
        assert_eq!(header(&config, ACCOUNT_KEY_HEADER), ["key-only"]);
        assert!(header(&config, "authorization").is_empty());
    }

    #[test]
    fn a_front_door_credential_rides_authorization_bearer() {
        let config = account("key.front.door");
        assert_eq!(header(&config, ACCOUNT_KEY_HEADER), ["key"]);
        assert_eq!(header(&config, "authorization"), ["Bearer front.door"]);
    }

    #[test]
    fn a_lease_bearer_is_sent_unchanged_and_never_as_an_account_key() {
        let config = RemoteConfig::for_lease("grpc://127.0.0.1:1", "lease.with.dots").unwrap();
        assert_eq!(header(&config, "authorization"), ["Bearer lease.with.dots"]);
        assert!(header(&config, ACCOUNT_KEY_HEADER).is_empty());
        assert!(RemoteConfig::for_lease(" ", "lease").is_none());
    }

    #[test]
    fn a_config_on_its_own_connection_keeps_its_bearer_and_trust_but_not_the_channel() {
        let config = RemoteConfig::for_lease("https://127.0.0.1:1", "lease")
            .unwrap()
            .with_pinned_trust("ca".into(), "unit.invalid".into())
            .unwrap();
        let own = config.on_own_connection();
        assert!(!std::sync::Arc::ptr_eq(&config.channel, &own.channel));
        assert!(std::sync::Arc::ptr_eq(
            &config.channel,
            &config.clone().channel
        ));
        assert_eq!(header(&own, "authorization"), ["Bearer lease"]);
        assert_eq!(own.endpoint, config.endpoint);
        assert_eq!(
            own.pinned.as_ref().map(|p| &p.server_name),
            Some(&"unit.invalid".to_string())
        );
    }

    #[test]
    fn debug_redacts_every_secret_part() {
        for config in [
            account("zq9key.zq9front"),
            account("zq9key"),
            RemoteConfig::for_lease("grpc://127.0.0.1:1", "zq9lease").unwrap(),
        ] {
            let debug = format!("{config:?}");
            assert!(!debug.contains("zq9"), "a credential leaked: {debug}");
            assert!(debug.contains("<redacted>"), "{debug}");
        }
    }

    #[tokio::test]
    async fn plaintext_refusal_applies_to_an_account_key_alone() {
        let config = RemoteConfig::resolve(
            Some("grpc://example.com:50051".into()),
            Some("zq9key".into()),
        )
        .unwrap()
        .unwrap();
        let error = config.connect_channel().await.unwrap_err().to_string();
        assert!(
            error.contains("refusing to send a credential in cleartext"),
            "{error}"
        );
        assert!(!error.contains("zq9"), "{error}");
    }
}
