//! Data leases: the one way a session's media exchanges, and leased document
//! lanes, reach their server.
//!
//! Every media query first holds a `data_lease` exchange on the session channel.
//! The request names its `face`: `"media"` (the default), `"parse"` (one
//! document lane; see [`document_lease`]) or `"ai"` (one AI route's stream; see
//! [`ai_lease`]). The server's grant echoes the face and says where its exchanges
//! go and what the server that processes them is:
//!
//! - `location`: `"session"` (media uses the session channel itself), or a
//!   `grpc+tls://` endpoint that reaches the processing server directly (for a
//!   hosted server behind an HTTP/2 front end that limits bulk uploads);
//! - `server_name` + `ca_pem` (direct locations): the only identity trusted
//!   there, vouched for by the already-authenticated control connection;
//! - `token` (direct locations): the bearer accepted there for this lease only;
//! - `connections`: how many direct connections to spread exchanges across;
//! - `media_revision` (media): must equal the capability document's, so planning
//!   and processing describe the same media deployment;
//! - `media_result_identity` (media): the processing server's result identity (its
//!   decoder device included), which only that server can state;
//! - `route` + `ai` (AI): the route echoed, and the model facts the processing server
//!   serves it under, which must equal the ones the query planned with.
//!
//! A server may send heartbeats before the grant while it readies the processing
//! server (a cold model or decoder, or one waiting for capacity). Every lease (media, a
//! document lane, an AI route) waits through them up to one budget,
//! `CHOWDER_FLIGHT_LEASE_TIMEOUT_S`.
//!
//! Holding the lease keeps it (and its token) valid; ending it cancels the
//! lease's exchanges. Leases are query-scoped: nothing outlives the query that leased it
//! (src/flight/reservation.rs); keeping a processing server warm between queries is
//! the server's job. Under a GPU reservation ([`reserve`]) every lease names the reservation
//! and the unit it binds to. A lease or connection failure is an error: there is no alternate
//! route.

use super::{dial, http_status, RemoteConfig, WIRE_VERSION};
use crate::flight::remote_status::remote_status_error;
use arrow_flight::flight_service_client::FlightServiceClient;
use arrow_flight::{FlightData, FlightDescriptor};
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use futures::StreamExt;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::Duration;
use tokio::sync::{mpsc, Mutex, OnceCell};
use tokio_util::sync::CancellationToken;
use tonic::metadata::{MetadataMap, MetadataValue};
use tonic::transport::{Certificate, Channel, ClientTlsConfig};

/// How long a lease (media, a document lane, an AI route) or a GPU reservation waits for its
/// grant: its processing server may be cold (a snapshot restore) or waiting for capacity, and
/// the server's heartbeats keep the request open meanwhile. One budget for every lease.
pub(crate) fn grant_wait() -> Duration {
    crate::config::env_secs("CHOWDER_FLIGHT_LEASE_TIMEOUT_S", 600)
}
/// Without a reservation, a query stream's further document lanes (`lane` 1, 2, ...) are
/// optional parallelism and fail fast: the stream continues on the lanes it has. A reserved lane
/// is required, like every other lease.
const OPTIONAL_GRANT_TIMEOUT: Duration = Duration::from_secs(120);

/// How long document lane `lane` (of a reservation's `unit`, if any) waits for its grant.
fn lane_wait(lane: usize, reserved: bool) -> Duration {
    if reserved || lane == 0 {
        grant_wait()
    } else {
        OPTIONAL_GRANT_TIMEOUT
    }
}
/// Bound on the plan-time capability read a media lease checks its grant against.
const CAPABILITY_TIMEOUT: Duration = Duration::from_secs(120);

const MAX_CONNECTIONS: usize = 16;

/// The session's data-lease state, shared by every clone of one [`RemoteConfig`]. It holds no
/// lease: every lease belongs to one query ([`QueryMediaLease`], a reservation's units).
#[derive(Default)]
pub(crate) struct DataPlane {
    /// The `media_revision` of the latest media capability document: every grant
    /// must describe this same media deployment.
    expected_revision: StdMutex<Option<String>>,
    /// Parent of every lease's `closed` token; cancelled when the session closes.
    released: CancellationToken,
    /// GPUs for each GPU stage the session asks for by default (`Engine(num_gpus=…)`).
    num_gpus: std::sync::OnceLock<u64>,
}

/// A query's media lease, outside a GPU reservation: leased on the query's first media work,
/// reused by its sources (re-leased after a redeploy), and ended when the query ends.
#[derive(Default)]
pub(crate) struct QueryMediaLease {
    lease: Mutex<Option<Arc<Lease>>>,
    /// Cancelled when the query ends: every lease leased here ends with it.
    closed: CancellationToken,
}

impl QueryMediaLease {
    /// The query ended: end its media lease.
    pub(crate) fn close(&self) {
        self.closed.cancel();
    }
}

impl Drop for QueryMediaLease {
    fn drop(&mut self) {
        self.closed.cancel();
    }
}

/// A lease request's place in a GPU reservation: the reservation's id and the unit (`0..units`
/// of its stage) the lease binds to.
#[derive(Clone, Copy, Debug)]
pub(crate) struct UnitRef<'a> {
    pub(crate) reservation: &'a str,
    pub(crate) unit: usize,
}

impl UnitRef<'_> {
    fn mark(unit: Option<Self>, request: &mut Value) {
        if let Some(unit) = unit {
            request["reservation"] = json!(unit.reservation);
            request["unit"] = json!(unit.unit);
        }
    }
}

/// What a lease is for: the exchanges its grant admits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Face {
    Media,
    Parse,
    Ai,
}

impl Face {
    fn name(self) -> &'static str {
        match self {
            Face::Media => "media",
            Face::Parse => "parse",
            Face::Ai => "ai",
        }
    }
}

/// What the processing server states about its media output.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Facts {
    pub(crate) media_revision: String,
    pub(crate) media_result_identity: String,
}

/// One of a unit's source slots, held by a source's [`Hold`] and returned when it drops.
pub(crate) type Slot = Box<dyn std::any::Any + Send + Sync>;

/// A source's hold on a media lease and the facts it granted. Under a GPU reservation it also
/// holds one of its unit's source slots, released with the hold.
pub(crate) struct Hold {
    pub(crate) facts: Facts,
    _claim: Claim,
    _slot: Option<Slot>,
    /// A lease this hold leased for itself (no query owns one): it ends once the hold and every
    /// exchange routed on it are gone.
    _owned: Option<Arc<tokio_util::sync::DropGuard>>,
}

impl Hold {
    /// The held lease, for the media exchanges of the source that holds it.
    pub(crate) fn lease(&self) -> HeldLease {
        HeldLease {
            lease: self._claim.lease.clone(),
            _owned: self._owned.clone(),
        }
    }
}

/// Where one exchange sends its bytes, and the claim that keeps its lease alive.
pub(crate) struct Route {
    pub(crate) channel: Channel,
    pub(crate) metadata: MetadataMap,
    _claim: Claim,
}

/// Names a session-routed media exchange's lease, so the server can bind the
/// exchange to it: ending the lease cancels it, as on a direct endpoint.
pub(crate) const SESSION_LEASE_HEADER: &str = "x-chowder-data-lease";

enum Target {
    Session(MetadataValue<tonic::metadata::Ascii>),
    Direct(Box<DirectTarget>),
}

struct DirectTarget {
    location: String,
    tls: ClientTlsConfig,
    metadata: MetadataMap,
    channels: Vec<OnceCell<Channel>>,
    active: Vec<AtomicUsize>,
    /// Connections whose dial failed; new exchanges avoid them.
    failed: Vec<AtomicBool>,
}

pub(crate) struct Lease {
    target: Target,
    /// A media lease's facts; `None` for a document lane.
    facts: Option<Facts>,
    users: AtomicUsize,
    /// Cancelled when the lease stream ends, fails or is released.
    closed: CancellationToken,
}

struct Claim {
    lease: Arc<Lease>,
    slot: Option<usize>,
}

impl Drop for Claim {
    fn drop(&mut self) {
        if let (Some(slot), Target::Direct(direct)) = (self.slot, &self.lease.target) {
            direct.active[slot].fetch_sub(1, Ordering::Relaxed);
        }
        self.lease.users.fetch_sub(1, Ordering::Release);
    }
}

impl Lease {
    /// The session location, or the least busy direct connection that has not
    /// failed (lowest index on ties). Concurrent callers may pick the same slot;
    /// that only costs balance, never correctness.
    fn claim(self: &Arc<Self>) -> Option<Claim> {
        if self.closed.is_cancelled() {
            return None;
        }
        let slot = match &self.target {
            Target::Session(_) => None,
            Target::Direct(direct) => Some(
                (0..direct.active.len())
                    .filter(|&slot| !direct.failed[slot].load(Ordering::Relaxed))
                    .min_by_key(|&slot| direct.active[slot].load(Ordering::Relaxed))?,
            ),
        };
        self.users.fetch_add(1, Ordering::Acquire);
        if let (Some(slot), Target::Direct(direct)) = (slot, &self.target) {
            direct.active[slot].fetch_add(1, Ordering::Relaxed);
        }
        Some(Claim {
            lease: self.clone(),
            slot,
        })
    }

    /// A claim on no connection: it keeps the lease (and so the processing
    /// server whose facts the caller relies on) from being released.
    fn hold(self: &Arc<Self>) -> Option<Claim> {
        if self.closed.is_cancelled() {
            return None;
        }
        self.users.fetch_add(1, Ordering::Acquire);
        Some(Claim {
            lease: self.clone(),
            slot: None,
        })
    }
}

impl Drop for DataPlane {
    fn drop(&mut self) {
        self.release();
    }
}

impl DataPlane {
    /// Record the media revision a freshly fetched capability document plans against.
    pub(crate) fn plan(&self, capabilities: &str) {
        let revision = serde_json::from_str::<Value>(capabilities)
            .ok()
            .and_then(|value| value["media_revision"].as_str().map(str::to_string));
        if let Ok(mut expected) = self.expected_revision.lock() {
            *expected = revision;
        }
    }

    pub(crate) fn set_num_gpus(&self, num_gpus: u64) {
        let _ = self.num_gpus.set(num_gpus);
    }

    pub(crate) fn num_gpus(&self) -> Option<u64> {
        self.num_gpus.get().copied()
    }

    /// The session is closing: end its queries' leases now, and lease no more.
    pub(crate) fn release(&self) {
        self.released.cancel();
    }

    /// Cancelled when the session closes, so its outstanding remote work stops.
    pub(crate) fn closed(&self) -> CancellationToken {
        self.released.clone()
    }

    /// The revision this session planned media against: the capability document's, or, when
    /// this session has not read one yet, the one the server advertises now.
    async fn planned_revision(&self, config: &RemoteConfig) -> DFResult<String> {
        let planned = self
            .expected_revision
            .lock()
            .ok()
            .and_then(|expected| expected.clone());
        match planned {
            Some(revision) => Ok(revision),
            None => media_revision(config, &self.released).await,
        }
    }

    /// Lease one media processing server (as `unit` of a reservation, if any), ended when
    /// `closed` is cancelled. Its grant must describe the planned media deployment.
    pub(crate) async fn media_lease(
        &self,
        config: &RemoteConfig,
        closed: CancellationToken,
        unit: Option<UnitRef<'_>>,
    ) -> DFResult<MediaUnit> {
        if self.released.is_cancelled() {
            return Err(exec_datafusion_err!("the session is closed"));
        }
        let expected = self.planned_revision(config).await?;
        let mut request = json!({ "v": WIRE_VERSION, "fn": "data_lease", "face": "media" });
        UnitRef::mark(unit, &mut request);
        let lease = acquire(config, closed, Face::Media, request).await?;
        if lease.facts.as_ref().map(|facts| &facts.media_revision) != Some(&expected) {
            lease.closed.cancel();
            return Err(exec_datafusion_err!(
                "the media deployment changed since planning; run the query again"
            ));
        }
        Ok(MediaUnit(lease))
    }

    /// The processing server's facts, held: while the hold lives, the source's media exchanges
    /// use this same lease, so the facts stay true for them. `query` is the query's media lease,
    /// reused by its sources; without one (no query owns this hold) the hold leases its own,
    /// which ends with it.
    pub(crate) async fn hold(
        &self,
        config: &RemoteConfig,
        query: Option<&QueryMediaLease>,
    ) -> DFResult<Hold> {
        let Some(query) = query else {
            let unit = self
                .media_lease(config, self.released.child_token(), None)
                .await?;
            let owned = unit.0.closed.clone().drop_guard();
            return unit
                .hold(None)
                .map(|hold| Hold {
                    _owned: Some(Arc::new(owned)),
                    ..hold
                })
                .ok_or_else(|| exec_datafusion_err!("the media data lease closed at once"));
        };
        for _ in 0..3 {
            let unit = {
                let mut held = query.lease.lock().await;
                let planned = self
                    .expected_revision
                    .lock()
                    .ok()
                    .and_then(|expected| expected.clone());
                // Reuse the query's lease only for the revision it planned against. After a
                // redeploy, lease afresh; the old lease still serves exchanges that already
                // hold it, and ends with the query.
                match held.as_ref().filter(|lease| {
                    !lease.closed.is_cancelled()
                        && lease.facts.as_ref().is_some_and(|facts| {
                            planned
                                .as_ref()
                                .is_none_or(|revision| *revision == facts.media_revision)
                        })
                }) {
                    Some(lease) => MediaUnit(lease.clone()),
                    None => {
                        if query.closed.is_cancelled() {
                            return Err(exec_datafusion_err!(
                                "the query ended before its media lease was granted"
                            ));
                        }
                        let unit = self
                            .media_lease(config, query.closed.child_token(), None)
                            .await?;
                        *held = Some(unit.0.clone());
                        unit
                    }
                }
            };
            if let Some(hold) = unit.hold(None) {
                return Ok(hold);
            }
        }
        Err(exec_datafusion_err!(
            "the media data lease kept closing; run the query again"
        ))
    }
}

/// One leased media processing server: a query's media lease, or one unit of a reservation's
/// media stage.
pub(crate) struct MediaUnit(Arc<Lease>);

impl MediaUnit {
    /// Cancelled once the lease has ended (released, revoked, expired or lost).
    pub(crate) fn ended(&self) -> CancellationToken {
        self.0.closed.clone()
    }

    /// A source's hold on this server, with `slot` (one of the unit's source slots) if any.
    /// `None` once the lease has ended.
    pub(crate) fn hold(&self, slot: Option<Slot>) -> Option<Hold> {
        let facts = self.0.facts.clone()?;
        let claim = self.0.hold()?;
        Some(Hold {
            facts,
            _claim: claim,
            _slot: slot,
            _owned: None,
        })
    }
}

/// The route for one media exchange, on exactly the lease its source holds:
/// the processing server whose identity the source was looked up under. If
/// that lease has ended, the exchange fails rather than moving to another
/// server whose results would carry a different identity.
pub(crate) async fn route(held: &HeldLease, config: &RemoteConfig) -> DFResult<Route> {
    route_on(&held.lease, config).await?.ok_or_else(|| {
        exec_datafusion_err!("the media data lease ended during the query; run the query again")
    })
}

/// A source's held lease, which its media exchanges route on.
#[derive(Clone)]
pub(crate) struct HeldLease {
    lease: Arc<Lease>,
    /// Keeps a hold's own lease alive while an exchange routes on it.
    _owned: Option<Arc<tokio_util::sync::DropGuard>>,
}

/// `None` when `lease` closed before it could be claimed.
async fn route_on(lease: &Arc<Lease>, config: &RemoteConfig) -> DFResult<Option<Route>> {
    let direct = match &lease.target {
        Target::Session(name) => {
            let Some(claim) = lease.claim() else {
                return Ok(None);
            };
            let mut metadata = config.authorization_metadata()?;
            metadata.insert(SESSION_LEASE_HEADER, name.clone());
            return Ok(Some(Route {
                channel: config.channel().await?,
                metadata,
                _claim: claim,
            }));
        }
        Target::Direct(direct) => direct,
    };
    let DirectTarget {
        location,
        tls,
        metadata,
        channels,
        failed,
        ..
    } = direct.as_ref();
    // Dial outside the lease lock: one slow connection must not hold up the
    // others. A connection that fails to dial is skipped; the exchange tries
    // the lease's other connections.
    let mut last_error = None;
    while let Some(claim) = lease.claim() {
        let slot = claim.slot.expect("direct claims name a connection");
        match channels[slot]
            .get_or_try_init(|| dial(location, Some(tls.clone())))
            .await
        {
            Ok(channel) => {
                return Ok(Some(Route {
                    channel: channel.clone(),
                    metadata: metadata.clone(),
                    _claim: claim,
                }))
            }
            Err(error) => {
                failed[slot].store(true, Ordering::Relaxed);
                last_error = Some(error);
            }
        }
    }
    if lease.closed.is_cancelled() && last_error.is_none() {
        return Ok(None);
    }
    // No direct connection works (for example a network that allows only
    // port 443): end this lease, so the next query leases afresh.
    lease.closed.cancel();
    Err(exec_datafusion_err!(
        "cannot reach the media data endpoint {location}: {}",
        last_error.map_or_else(|| "no connection".to_string(), |e| e.to_string())
    ))
}

/// The validated lease grant. Anything missing or malformed rejects the lease.
#[derive(PartialEq)]
struct Grant {
    /// `None` for the session location.
    direct: Option<Direct>,
    /// Every lease names itself: a direct endpoint's bearer, or the session
    /// lease that session-routed media exchanges carry.
    token: String,
    connections: usize,
    /// Media facts; `None` for a document lane or an AI route.
    facts: Option<Facts>,
    /// An AI lease's model facts (a JSON object); `None` for other faces.
    ai: Option<serde_json::Map<String, Value>>,
}

// The lease token never reaches a formatted value.
impl std::fmt::Debug for Grant {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Grant")
            .field("direct", &self.direct)
            .field("token", &"<redacted>")
            .field("connections", &self.connections)
            .field("facts", &self.facts)
            .field("ai", &self.ai)
            .finish()
    }
}

#[derive(Debug, PartialEq)]
struct Direct {
    location: String,
    server_name: String,
    ca_pem: String,
}

/// What a lease request asked for, which its grant must echo.
#[derive(Clone, Copy)]
struct Requested<'a> {
    face: Face,
    /// An AI lease's route.
    route: Option<&'a str>,
}

impl<'a> From<Face> for Requested<'a> {
    fn from(face: Face) -> Self {
        Self { face, route: None }
    }
}

/// Validate a grant for a lease requested for `face`: the grant must name the same face
/// (and, for an AI lease, the same route).
fn grant<'a>(metadata: &[u8], requested: impl Into<Requested<'a>>) -> DFResult<Grant> {
    let Requested { face, route } = requested.into();
    let value: Value = serde_json::from_slice(metadata)
        .map_err(|error| exec_datafusion_err!("invalid data lease: {error}"))?;
    let text = |key: &str| {
        value[key]
            .as_str()
            .filter(|text| !text.trim().is_empty())
            .map(str::to_string)
            .ok_or_else(|| exec_datafusion_err!("data lease is missing {key}"))
    };
    if value["type"] != "lease" {
        return Err(exec_datafusion_err!("expected a data lease message"));
    }
    let granted = text("face")?;
    if granted != face.name() {
        return Err(exec_datafusion_err!(
            "data lease granted for {granted:?} exchanges, requested {:?}",
            face.name()
        ));
    }
    let connections = value["connections"]
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .filter(|n| (1..=MAX_CONNECTIONS).contains(n))
        .ok_or_else(|| exec_datafusion_err!("data lease has an invalid connection count"))?;
    let facts = match face {
        Face::Media => Some(Facts {
            media_revision: text("media_revision")?,
            media_result_identity: text("media_result_identity")?,
        }),
        Face::Parse | Face::Ai => None,
    };
    let ai =
        match face {
            Face::Ai => {
                let granted = text("route")?;
                if Some(granted.as_str()) != route {
                    return Err(exec_datafusion_err!(
                        "AI data lease granted for route {granted:?}, requested {route:?}"
                    ));
                }
                Some(value["ai"].as_object().cloned().ok_or_else(|| {
                    exec_datafusion_err!("AI data lease is missing its model facts")
                })?)
            }
            Face::Media | Face::Parse => None,
        };
    let location = text("location")?;
    let direct = if location == "session" {
        match face {
            Face::Media => {}
            // A document lane or an AI route is another server: the session connection is not one.
            Face::Parse => {
                return Err(exec_datafusion_err!(
                    "a document lane lease needs a direct data endpoint"
                ))
            }
            Face::Ai => {
                return Err(exec_datafusion_err!(
                    "an AI data lease needs a direct data endpoint"
                ))
            }
        }
        None
    } else {
        let authority = location
            .strip_prefix("grpc+tls://")
            .filter(|rest| !rest.is_empty() && !rest.contains('/'))
            .ok_or_else(|| {
                exec_datafusion_err!(
                    "data lease location must be \"session\" or grpc+tls://host:port"
                )
            })?;
        Some(Direct {
            location: format!("https://{authority}"),
            server_name: text("server_name")?,
            ca_pem: text("ca_pem")?,
        })
    };
    Ok(Grant {
        direct,
        token: text("token")?,
        connections,
        facts,
        ai,
    })
}

async fn media_revision(config: &RemoteConfig, stop: &CancellationToken) -> DFResult<String> {
    let deadline = tokio::time::Instant::now() + CAPABILITY_TIMEOUT;
    let timed_out = || exec_datafusion_err!("media capability discovery timed out");
    let body = while_starting(
        config,
        "media capability discovery",
        CAPABILITY_TIMEOUT,
        stop,
        || async {
            let mut client = control_client(config).await.map_err(Attempt::Failed)?;
            let mut request = tonic::Request::new(arrow_flight::Action {
                r#type: "server_capabilities".into(),
                body: Default::default(),
            });
            *request.metadata_mut() = config.authorization_metadata().map_err(Attempt::Failed)?;
            let failed = |status: tonic::Status| {
                Attempt::of(status, |status| {
                    remote_status_error("media capability discovery failed", &status)
                })
            };
            let mut results = tokio::time::timeout_at(deadline, client.do_action(request))
                .await
                .map_err(|_| Attempt::Failed(timed_out()))?
                .map_err(failed)?
                .into_inner();
            // An action answers with one result: nothing was exchanged before it arrives.
            tokio::time::timeout_at(deadline, results.next())
                .await
                .map_err(|_| Attempt::Failed(timed_out()))?
                .ok_or_else(|| {
                    Attempt::Failed(exec_datafusion_err!("empty media capability response"))
                })?
                .map(|result| result.body)
                .map_err(failed)
        },
    )
    .await?;
    let value: Value = serde_json::from_slice(&body)
        .map_err(|error| exec_datafusion_err!("invalid media capabilities: {error}"))?;
    value["media_revision"]
        .as_str()
        .filter(|revision| !revision.is_empty())
        .map(str::to_string)
        .ok_or_else(|| exec_datafusion_err!("the server did not advertise a media revision"))
}

/// A leased document lane: one more server for a query's document stream. Its pinned
/// identity and bearer build the lane's connection; dropping (or [`Self::release`]) ends the
/// lease, which the server answers by revoking the lane's exchanges.
pub(crate) struct DocumentLease {
    /// The lane's direct endpoint, `https://host:port`.
    pub(crate) location: String,
    pub(crate) server_name: String,
    pub(crate) ca_pem: String,
    pub(crate) token: String,
    lease: Arc<Lease>,
    _claim: Claim,
}

impl DocumentLease {
    /// Cancelled once the lease has ended (released, revoked, expired or lost).
    pub(crate) fn ended(&self) -> CancellationToken {
        self.lease.closed.clone()
    }

    /// End the lease now (its server stops the lane's exchanges).
    pub(crate) fn release(&self) {
        self.lease.closed.cancel();
    }
}

impl Drop for DocumentLease {
    fn drop(&mut self) {
        self.release();
    }
}

// The lease token never reaches a formatted value.
impl std::fmt::Debug for DocumentLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DocumentLease")
            .field("location", &self.location)
            .field("server_name", &self.server_name)
            .field("token", &"<redacted>")
            .finish()
    }
}

/// Lease document lane `lane` (a placement hint: distinct lanes of one query are meant for
/// distinct parse processes), as `unit` of a reservation if any. The lease lives until the
/// returned value is released or dropped, or `closed` is cancelled.
pub(crate) async fn document_lease(
    config: &RemoteConfig,
    lane: usize,
    closed: CancellationToken,
    unit: Option<UnitRef<'_>>,
) -> DFResult<DocumentLease> {
    let mut request =
        json!({ "v": WIRE_VERSION, "fn": "data_lease", "face": "parse", "lane": lane });
    UnitRef::mark(unit, &mut request);
    let wait = lane_wait(lane, unit.is_some());
    let (grant, responses, upload) =
        open(config, Face::Parse.into(), request, wait, &closed).await?;
    let direct = grant.direct.ok_or_else(|| {
        exec_datafusion_err!("a document lane lease needs a direct data endpoint")
    })?;
    let lease = Arc::new(Lease {
        // A lane's exchanges use the connection its caller builds from this lease; the
        // target only names the endpoint.
        target: Target::Direct(Box::new(DirectTarget {
            location: direct.location.clone(),
            tls: ClientTlsConfig::new(),
            metadata: MetadataMap::new(),
            channels: Vec::new(),
            active: Vec::new(),
            failed: Vec::new(),
        })),
        facts: None,
        users: AtomicUsize::new(0),
        closed,
    });
    let claim = lease
        .hold()
        .ok_or_else(|| exec_datafusion_err!("the document lane lease closed at once"))?;
    keep(lease.clone(), responses, upload);
    Ok(DocumentLease {
        location: direct.location,
        server_name: direct.server_name,
        ca_pem: direct.ca_pem,
        token: grant.token,
        lease,
        _claim: claim,
    })
}

/// A leased AI route: the processing server that streams one AI expression's rows. Its pinned
/// identity and bearer build the stream's connection; dropping it (or [`Self::release`]) ends
/// the lease, which the server answers by cancelling the stream's exchange.
pub(crate) struct AiLease {
    /// The processing server's direct endpoint, `https://host:port`.
    pub(crate) location: String,
    pub(crate) server_name: String,
    pub(crate) ca_pem: String,
    pub(crate) token: String,
    /// The model facts the processing server serves the route under.
    pub(crate) facts: serde_json::Map<String, Value>,
    /// How many direct connections the grant lets the holder spread its exchanges across.
    pub(crate) connections: usize,
    lease: Arc<Lease>,
    _claim: Claim,
}

impl AiLease {
    /// Cancelled once the lease has ended (released, revoked, expired or lost).
    pub(crate) fn ended(&self) -> CancellationToken {
        self.lease.closed.clone()
    }

    /// End the lease now (its server cancels the stream's exchange).
    pub(crate) fn release(&self) {
        self.lease.closed.cancel();
    }

    /// Whether the lease still holds: not released, revoked, expired or lost.
    pub(crate) fn is_live(&self) -> bool {
        !self.lease.closed.is_cancelled()
    }
}

impl Drop for AiLease {
    fn drop(&mut self) {
        self.release();
    }
}

// The lease token never reaches a formatted value.
impl std::fmt::Debug for AiLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AiLease")
            .field("location", &self.location)
            .field("server_name", &self.server_name)
            .field("token", &"<redacted>")
            .finish()
    }
}

/// Lease AI `route` from this server. The grant may wait for a
/// cold model server, with heartbeats, up to the required-lease budget. The lease lives until the
/// returned value is released or dropped, or `closed` is cancelled.
pub(crate) async fn ai_lease(
    config: &RemoteConfig,
    route: &str,
    closed: CancellationToken,
    unit: Option<UnitRef<'_>>,
) -> DFResult<AiLease> {
    let mut request = json!({
        "v": WIRE_VERSION,
        "fn": "data_lease",
        "face": "ai",
        "route": route,
    });
    UnitRef::mark(unit, &mut request);
    let requested = Requested {
        face: Face::Ai,
        route: Some(route),
    };
    let (grant, responses, upload) =
        open(config, requested, request, grant_wait(), &closed).await?;
    let direct = grant
        .direct
        .ok_or_else(|| exec_datafusion_err!("an AI data lease needs a direct data endpoint"))?;
    let facts = grant
        .ai
        .ok_or_else(|| exec_datafusion_err!("AI data lease is missing its model facts"))?;
    let lease = Arc::new(Lease {
        // The stream's connection is built by its caller from this lease; the target only
        // names the endpoint.
        target: Target::Direct(Box::new(DirectTarget {
            location: direct.location.clone(),
            tls: ClientTlsConfig::new(),
            metadata: MetadataMap::new(),
            channels: Vec::new(),
            active: Vec::new(),
            failed: Vec::new(),
        })),
        facts: None,
        users: AtomicUsize::new(0),
        closed,
    });
    let claim = lease
        .hold()
        .ok_or_else(|| exec_datafusion_err!("the AI data lease closed at once"))?;
    keep(lease.clone(), responses, upload);
    Ok(AiLease {
        location: direct.location,
        server_name: direct.server_name,
        ca_pem: direct.ca_pem,
        token: grant.token,
        facts,
        connections: grant.connections,
        lease,
        _claim: claim,
    })
}

/// Open a lease exchange for `request` and read its grant for `requested`, waiting up to
/// `wait` through any heartbeats the server sends before the grant. An endpoint that is
/// still starting (see [`while_starting`]) is asked again until it first answers; from then
/// the grant deadline alone governs the wait, and the request is never repeated.
async fn open(
    config: &RemoteConfig,
    requested: Requested<'_>,
    request: Value,
    wait: Duration,
    stop: &CancellationToken,
) -> DFResult<(
    Grant,
    tonic::Streaming<FlightData>,
    mpsc::Sender<FlightData>,
)> {
    let (metadata, responses, upload) = answer(config, "data lease", request, wait, stop).await?;
    let grant = grant(&metadata, requested)?;
    if grant.direct.is_some() && !control_is_private(&config.endpoint) {
        // The control connection vouches for the data endpoint: over plaintext,
        // anyone on the path could substitute the CA and read the bearer.
        return Err(exec_datafusion_err!(
            "refusing a direct data lease over a plaintext control connection; connect with grpc+tls://"
        ));
    }
    Ok((grant, responses, upload))
}

/// Open a held control exchange for `request` (`what` names it: a data lease, a GPU
/// reservation) and read its first answer that is not a heartbeat, waiting up to `wait` through
/// any heartbeats the server sends first. An endpoint that is still starting (see
/// [`while_starting`]) is asked again until it first answers; from then the deadline alone
/// governs the wait, and the request is never repeated. A server's refusal keeps its status.
async fn answer(
    config: &RemoteConfig,
    what: &'static str,
    request: Value,
    wait: Duration,
    stop: &CancellationToken,
) -> DFResult<(
    Vec<u8>,
    tonic::Streaming<FlightData>,
    mpsc::Sender<FlightData>,
)> {
    let deadline = tokio::time::Instant::now() + wait;
    let (mut responses, upload, first) = while_starting(config, what, wait, stop, || {
        open_once(config, what, &request)
    })
    .await?;
    let heartbeat = |message: &FlightData| {
        serde_json::from_slice::<Value>(&message.app_metadata)
            .is_ok_and(|value| value["type"] == "heartbeat")
    };
    let metadata = if heartbeat(&first) {
        // Dropping the exchange on cancellation ends whatever the server may still grant.
        until_stopped(
            config,
            what,
            stop,
            first_grant(&mut responses, what, deadline),
        )
        .await?
    } else {
        first.app_metadata.to_vec()
    };
    Ok((metadata, responses, upload))
}

/// One attempt at [`answer`], up to the server's first answer (a heartbeat or the grant).
/// Only a failure before that answer can be [`Attempt::Starting`].
async fn open_once(
    config: &RemoteConfig,
    what: &'static str,
    request: &Value,
) -> Result<
    (
        tonic::Streaming<FlightData>,
        mpsc::Sender<FlightData>,
        FlightData,
    ),
    Attempt,
> {
    let (upload, receiver) = mpsc::channel::<FlightData>(1);
    let mut opening = FlightData::new();
    opening.flight_descriptor = Some(FlightDescriptor::new_cmd(request.to_string()));
    upload
        .try_send(opening)
        .map_err(|error| Attempt::Failed(exec_datafusion_err!("{what}: {error}")))?;
    let input = futures::stream::unfold(receiver, |mut receiver| async {
        receiver.recv().await.map(|frame| (frame, receiver))
    });
    let mut client = control_client(config).await.map_err(Attempt::Failed)?;
    let mut request = tonic::Request::new(input);
    *request.metadata_mut() = config.authorization_metadata().map_err(Attempt::Failed)?;
    let refused = |status: tonic::Status| {
        Attempt::of(status, |status| {
            remote_status_error(format!("{what} refused"), &status)
        })
    };
    // [`while_starting`] bounds this attempt by the readiness budget, which never exceeds
    // the grant deadline.
    let mut responses = client
        .do_exchange(request)
        .await
        .map_err(refused)?
        .into_inner();
    let first = responses
        .next()
        .await
        .ok_or_else(|| Attempt::Failed(exec_datafusion_err!("{what} ended before its grant")))?
        .map_err(refused)?;
    Ok((responses, upload, first))
}

/// The grant's metadata: the first lease message that is not a heartbeat, by `deadline`.
/// The server has answered by now, so every failure is final.
async fn first_grant<S>(
    responses: &mut S,
    what: &str,
    deadline: tokio::time::Instant,
) -> DFResult<Vec<u8>>
where
    S: futures::Stream<Item = Result<FlightData, tonic::Status>> + Unpin,
{
    loop {
        let message = tokio::time::timeout_at(deadline, responses.next())
            .await
            .map_err(|_| exec_datafusion_err!("{what} timed out"))?
            .ok_or_else(|| exec_datafusion_err!("{what} ended before its grant"))?
            .map_err(|status| remote_status_error(format!("{what} refused"), &status))?;
        let heartbeat = serde_json::from_slice::<Value>(&message.app_metadata)
            .is_ok_and(|value| value["type"] == "heartbeat");
        if !heartbeat {
            return Ok(message.app_metadata.to_vec());
        }
    }
}

/// A Flight client on the session channel whose intermediary HTTP failures (a starting
/// server's front end answering 502/503/504 with its own, non-gRPC body) arrive as their
/// typed gRPC status rather than a body-decoding failure.
async fn control_client(
    config: &RemoteConfig,
) -> DFResult<FlightServiceClient<http_status::HttpStatusChannel>> {
    Ok(
        FlightServiceClient::new(http_status::HttpStatusChannel(config.channel().await?))
            .max_decoding_message_size(usize::MAX),
    )
}

/// How one attempt at a first request ended without a result.
#[derive(Debug)]
enum Attempt {
    /// The endpoint is starting, and the request exchanged nothing with it: safe to repeat.
    Starting(tonic::Status),
    Failed(datafusion::error::DataFusionError),
}

impl std::fmt::Display for Attempt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Attempt::Starting(status) => write!(f, "{status}"),
            Attempt::Failed(error) => write!(f, "{error}"),
        }
    }
}

impl Attempt {
    /// `status` as an attempt: [`Attempt::Starting`] when it is a transport "starting" signal
    /// ([`super::remote_status::is_starting`]), otherwise — including a server-sent
    /// `Unavailable` with its reason — the final failure `describe` makes of it.
    fn of(
        status: tonic::Status,
        describe: impl FnOnce(tonic::Status) -> datafusion::error::DataFusionError,
    ) -> Self {
        if super::remote_status::is_starting(&status) {
            Attempt::Starting(status)
        } else {
            Attempt::Failed(describe(status))
        }
    }
}

/// First delay between attempts at a starting endpoint; it doubles up to [`STARTING_MAX_DELAY`].
const STARTING_FIRST_DELAY: Duration = Duration::from_millis(250);
const STARTING_MAX_DELAY: Duration = Duration::from_secs(2);

/// `work`, ended at once when `stop` (the request's lease) or the session is cancelled.
/// Dropping `work` drops its exchange, which ends anything the server granted to it.
async fn until_stopped<T>(
    config: &RemoteConfig,
    what: &str,
    stop: &CancellationToken,
    work: impl std::future::Future<Output = DFResult<T>>,
) -> DFResult<T> {
    let session = config.data_plane.closed();
    tokio::select! {
        biased;
        _ = stop.cancelled() => Err(cancelled(what)),
        _ = session.cancelled() => Err(cancelled(what)),
        result = work => result,
    }
}

fn cancelled(what: &str) -> datafusion::error::DataFusionError {
    exec_datafusion_err!("{what} was cancelled")
}

/// Run `attempt` (a first request: a lease's opening up to its first answer, a capability
/// read) until it does not find the endpoint starting. A server scaled to zero is reachable
/// through an always-on front end that answers Unavailable while it starts; asking again
/// after a backoff is safe, because a starting attempt exchanged nothing.
///
/// The readiness budget (the shorter of `limit` and `CHOWDER_FLIGHT_READY_TIMEOUT_S`) bounds
/// the whole wait, each attempt included: a server that neither refuses nor answers ends the
/// wait at the budget. Cancelling `stop` (the request's lease) or closing the session ends it
/// at once, an attempt in flight included; whatever that attempt would have returned is
/// dropped, never handed back.
async fn while_starting<T, F, Fut>(
    config: &RemoteConfig,
    what: &str,
    limit: Duration,
    stop: &CancellationToken,
    mut attempt: F,
) -> DFResult<T>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Result<T, Attempt>>,
{
    let budget = limit.min(super::ready_budget());
    let started = tokio::time::Instant::now();
    let ready_by = started + budget;
    let session = config.data_plane.closed();
    // The client's own failure, not the server's refusal: an ordinary execution error.
    let unavailable = |reason: String| {
        exec_datafusion_err!(
            "server unavailable: {what} at '{}' {reason}; retried for {}s",
            config.endpoint,
            started.elapsed().as_secs()
        )
    };
    let mut delay = STARTING_FIRST_DELAY;
    loop {
        let outcome = tokio::select! {
            biased;
            _ = stop.cancelled() => return Err(cancelled(what)),
            _ = session.cancelled() => return Err(cancelled(what)),
            outcome = tokio::time::timeout_at(ready_by, attempt()) => outcome,
        };
        let status = match outcome {
            Err(_) => {
                return Err(unavailable(
                    "did not answer within the readiness budget".to_string(),
                ))
            }
            Ok(Ok(value)) => return Ok(value),
            Ok(Err(Attempt::Failed(error))) => return Err(error),
            Ok(Err(Attempt::Starting(status))) => status,
        };
        let pause = jittered(delay);
        if tokio::time::Instant::now() + pause >= ready_by {
            return Err(unavailable(format!(
                "was refused while the server was starting ({})",
                status.message()
            )));
        }
        tokio::select! {
            biased;
            _ = stop.cancelled() => return Err(cancelled(what)),
            _ = session.cancelled() => return Err(cancelled(what)),
            _ = tokio::time::sleep(pause) => {}
        }
        delay = (delay * 2).min(STARTING_MAX_DELAY);
    }
}

/// `delay` less up to half of it, so clients refused together do not return together.
fn jittered(delay: Duration) -> Duration {
    let entropy = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |now| now.subsec_nanos());
    delay - delay.mul_f64(f64::from(entropy % 1000) / 2000.0)
}

async fn acquire(
    config: &RemoteConfig,
    closed: CancellationToken,
    face: Face,
    request: Value,
) -> DFResult<Arc<Lease>> {
    let (grant, responses, upload) =
        open(config, face.into(), request, grant_wait(), &closed).await?;
    let target = match grant.direct {
        None => {
            let mut name = MetadataValue::try_from(grant.token.as_str())
                .map_err(|error| exec_datafusion_err!("invalid data lease token: {error}"))?;
            name.set_sensitive(true);
            Target::Session(name)
        }
        Some(direct) => {
            let mut metadata = MetadataMap::new();
            let mut bearer = MetadataValue::try_from(format!("Bearer {}", grant.token))
                .map_err(|error| exec_datafusion_err!("invalid data lease token: {error}"))?;
            bearer.set_sensitive(true);
            metadata.insert("authorization", bearer);
            Target::Direct(Box::new(DirectTarget {
                location: direct.location,
                tls: ClientTlsConfig::new()
                    .ca_certificate(Certificate::from_pem(direct.ca_pem))
                    .domain_name(direct.server_name),
                metadata,
                channels: (0..grant.connections).map(|_| OnceCell::new()).collect(),
                active: (0..grant.connections)
                    .map(|_| AtomicUsize::new(0))
                    .collect(),
                failed: (0..grant.connections)
                    .map(|_| AtomicBool::new(false))
                    .collect(),
            }))
        }
    };
    let lease = Arc::new(Lease {
        target,
        facts: grant.facts,
        users: AtomicUsize::new(0),
        closed,
    });
    keep(lease.clone(), responses, upload);
    Ok(lease)
}

/// Supervise the lease control exchange through `held`'s cloned cancellation token.
/// Server heartbeats prevent proxy idle expiry; ending the control stream/upload releases
/// the lease. This task does not retain the held Arc for the stream's lifetime.
fn keep(
    held: Arc<Lease>,
    responses: tonic::Streaming<FlightData>,
    upload: mpsc::Sender<FlightData>,
) {
    hold_open(held.closed.clone(), responses, upload);
}

/// Hold a control exchange open until `closed` is cancelled or the server ends it (which
/// cancels `closed`): its heartbeats keep proxies from idling it out, and dropping the stream
/// (with the upload) ends what it granted.
fn hold_open(
    closed: CancellationToken,
    mut responses: tonic::Streaming<FlightData>,
    upload: mpsc::Sender<FlightData>,
) {
    tokio::spawn(async move {
        let _upload = upload;
        loop {
            tokio::select! {
                _ = closed.cancelled() => break,
                message = responses.next() => match message {
                    Some(Ok(_heartbeat)) => {}
                    _ => break,
                },
            }
        }
        closed.cancel();
    });
}

/// A GPU reservation's grant: its id, and every stage's units as the server stated them.
#[derive(Debug, PartialEq)]
pub(crate) struct ReservationGrant {
    pub(crate) id: String,
    /// One entry per requested stage, in request order: `(units, lanes_per_unit)` (the lane
    /// count only for `parse`).
    pub(crate) units: Vec<(usize, Option<usize>)>,
    /// Why some stage got fewer GPUs than asked, in plain words.
    pub(crate) notice: Option<String>,
}

/// The most document lanes one parse unit may state (`lanes_per_unit`).
const MAX_LANES_PER_UNIT: usize = 16;

/// Validate a reservation grant for `stages` (the request's stage objects) asking for at most
/// `num_gpus` GPUs each. Every requested stage must be granted exactly once, with at least one
/// unit and at most `num_gpus` (the protocol bound when unset).
pub(crate) fn reservation_grant(
    metadata: &[u8],
    stages: &[Value],
    num_gpus: Option<u64>,
) -> DFResult<ReservationGrant> {
    let invalid = |why: &str| exec_datafusion_err!("invalid GPU reservation grant: {why}");
    let value: Value =
        serde_json::from_slice(metadata).map_err(|error| invalid(&error.to_string()))?;
    if value["type"] != "reservation" {
        return Err(invalid("expected a reservation message"));
    }
    let id = value["id"]
        .as_str()
        .filter(|id| !id.trim().is_empty())
        .ok_or_else(|| invalid("no id"))?
        .to_string();
    let granted = value["stages"]
        .as_array()
        .ok_or_else(|| invalid("no stages"))?;
    if granted.len() != stages.len() {
        return Err(invalid("the stages differ from the request"));
    }
    let most = num_gpus.unwrap_or(datafusion::sql::chowder::MAX_NUM_GPUS);
    let key = |stage: &Value| (stage["face"].clone(), stage["route"].clone());
    let mut units = Vec::with_capacity(stages.len());
    for requested in stages {
        let mut matching = granted.iter().filter(|stage| key(stage) == key(requested));
        let (Some(stage), None) = (matching.next(), matching.next()) else {
            return Err(invalid("a stage is missing or granted twice"));
        };
        let count = stage["units"]
            .as_u64()
            .filter(|count| (1..=most).contains(count))
            .and_then(|count| usize::try_from(count).ok())
            .ok_or_else(|| invalid("a stage has an invalid unit count"))?;
        let lanes = if requested["face"] == "parse" {
            Some(
                stage["lanes_per_unit"]
                    .as_u64()
                    .and_then(|lanes| usize::try_from(lanes).ok())
                    .filter(|lanes| (1..=MAX_LANES_PER_UNIT).contains(lanes))
                    .ok_or_else(|| invalid("the parse stage has an invalid lanes_per_unit"))?,
            )
        } else {
            None
        };
        units.push((count, lanes));
    }
    let notice = match &value["notice"] {
        Value::Null => None,
        Value::String(notice) if !notice.trim().is_empty() => Some(notice.clone()),
        _ => return Err(invalid("an invalid notice")),
    };
    Ok(ReservationGrant { id, units, notice })
}

/// Reserve GPUs for a query's `stages` (the request's stage objects) on the control server, up
/// to `num_gpus` each: the server grants every stage's units at once, or refuses before any GPU
/// starts. It may send heartbeats first, waited through up to the lease budget. The exchange
/// stays open until `closed` is cancelled (the query ended), which ends it and, on the server,
/// every lease opened under it; the server ending it cancels `closed`. `extends` names the
/// query's live reservation when this one adds a stage the query first needs mid-query.
pub(crate) async fn reserve(
    config: &RemoteConfig,
    stages: Vec<Value>,
    num_gpus: Option<u64>,
    extends: Option<&str>,
    closed: &CancellationToken,
) -> DFResult<ReservationGrant> {
    let mut request =
        json!({ "v": WIRE_VERSION, "fn": "gpu_reservation", "stages": stages.clone() });
    if let Some(num_gpus) = num_gpus {
        request["num_gpus"] = json!(num_gpus);
    }
    if let Some(extends) = extends {
        request["extends"] = json!(extends);
    }
    let (metadata, responses, upload) =
        answer(config, "GPU reservation", request, grant_wait(), closed).await?;
    let grant = reservation_grant(&metadata, &stages, num_gpus)?;
    hold_open(closed.clone(), responses, upload);
    Ok(grant)
}

/// Whether a grant received on `endpoint` stayed private: TLS, or this host.
fn control_is_private(endpoint: &str) -> bool {
    endpoint.starts_with("https://") || super::endpoint_is_loopback(endpoint)
}

/// A fresh CA and a server certificate for `server_name`, as PEM
/// `(ca_certificate, server_certificate, server_key)`. Serving processes create
/// one per process and keep the keys in memory; a lease hands clients the CA
/// over the authenticated control connection. The CA is separate from the
/// server certificate because rustls rejects a self-signed end-entity root.
#[pyo3::pyfunction]
pub(crate) fn data_lease_identity(server_name: &str) -> pyo3::PyResult<(String, String, String)> {
    identity(server_name)
        .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))
}

fn identity(server_name: &str) -> Result<(String, String, String), rcgen::Error> {
    use rcgen::{
        BasicConstraints, CertificateParams, DnType, ExtendedKeyUsagePurpose, IsCa, Issuer,
        KeyPair, KeyUsagePurpose,
    };
    let days = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs() / 86_400) as i64;
    // Valid from yesterday (clock skew) for ten years: a serving process may run
    // for months, and the keys live only in its memory.
    let date = |days| {
        let (year, month, day) = civil(days);
        rcgen::date_time_ymd(year, month, day)
    };
    let (not_before, not_after) = (date(days - 1), date(days + 3650));
    let ca_key = KeyPair::generate()?;
    let mut ca = CertificateParams::new(Vec::<String>::new())?;
    ca.is_ca = IsCa::Ca(BasicConstraints::Constrained(0));
    ca.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
    ca.distinguished_name
        .push(DnType::CommonName, "Chowder data lease CA");
    // Strict RFC 5280 verifiers (e.g. OpenSSL's X509_V_FLAG_X509_STRICT, the default in
    // Python 3.13's ssl) require key identifiers: rcgen writes the Subject Key Identifier,
    // and the Authority Key Identifier is opt-in.
    ca.use_authority_key_identifier_extension = true;
    (ca.not_before, ca.not_after) = (not_before, not_after);
    let ca_certificate = ca.self_signed(&ca_key)?;
    let issuer = Issuer::new(ca, ca_key);
    let server_key = KeyPair::generate()?;
    let mut server = CertificateParams::new(vec![server_name.to_string()])?;
    server.is_ca = IsCa::ExplicitNoCa;
    server.key_usages = vec![KeyUsagePurpose::DigitalSignature];
    server.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
    server.use_authority_key_identifier_extension = true;
    server
        .distinguished_name
        .push(DnType::CommonName, server_name);
    (server.not_before, server.not_after) = (not_before, not_after);
    let server_certificate = server.signed_by(&server_key, &issuer)?;
    Ok((
        ca_certificate.pem(),
        server_certificate.pem(),
        server_key.serialize_pem(),
    ))
}

/// Days since the Unix epoch as a (year, month, day) civil date.
fn civil(days: i64) -> (i32, u8, u8) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u8;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u8;
    let year = (yoe + era * 400 + i64::from(month <= 2)) as i32;
    (year, month, day)
}

/// A media unit on a lease that serves nothing, for dispatch tests.
#[cfg(test)]
pub(crate) fn test_media_unit() -> MediaUnit {
    MediaUnit(tests::lease(1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn message(fields: Value) -> Vec<u8> {
        let mut value = json!({
            "type": "lease",
            "face": "media",
            "location": "grpc+tls://r1.example.test:4433",
            "server_name": "worker.data.chowder.invalid",
            "ca_pem": "-----BEGIN CERTIFICATE-----",
            "token": "secret",
            "connections": 4,
            "media_revision": "revision",
            "media_result_identity": "identity",
        });
        for (key, field) in fields.as_object().unwrap() {
            value[key] = field.clone();
        }
        value.to_string().into_bytes()
    }

    #[test]
    fn civil_dates_match_known_days() {
        assert_eq!(civil(0), (1970, 1, 1));
        assert_eq!(civil(20_722), (2026, 9, 26));
        assert_eq!(civil(11_016), (2000, 2, 29));
    }

    #[test]
    fn grants_are_validated() {
        let parsed = grant(&message(json!({})), Face::Media).unwrap();
        let direct = parsed.direct.unwrap();
        assert_eq!(direct.location, "https://r1.example.test:4433");
        assert_eq!(parsed.connections, 4);
        assert_eq!(
            parsed.facts,
            Some(Facts {
                media_revision: "revision".into(),
                media_result_identity: "identity".into()
            })
        );
        // The session location needs no direct endpoint identity.
        let session = grant(
            &message(json!({
                "location": "session", "server_name": null, "ca_pem": null
            })),
            Face::Media,
        )
        .unwrap();
        assert!(session.direct.is_none());
        // Session leases name themselves too.
        assert!(grant(
            &message(json!({"location": "session", "token": null})),
            Face::Media
        )
        .is_err());
        for bad in [
            json!({"type": "heartbeat"}),
            json!({"location": "grpc://r1.example.test:4433"}),
            json!({"location": "grpc+tls://host:1/path"}),
            json!({"connections": 0}),
            json!({"connections": 17}),
            json!({"token": ""}),
            json!({"ca_pem": null}),
            json!({"media_revision": null}),
            json!({"media_result_identity": ""}),
            json!({"face": null}),
            json!({"face": "parse"}),
        ] {
            assert!(grant(&message(bad.clone()), Face::Media).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_document_lane_grant_names_its_face_and_a_direct_endpoint() {
        let parse = |fields| grant(&message(fields), Face::Parse);
        // A lane needs no media facts.
        let lane = parse(json!({
            "face": "parse", "media_revision": null, "media_result_identity": null
        }))
        .unwrap();
        assert!(lane.facts.is_none());
        assert_eq!(
            lane.direct.unwrap().location,
            "https://r1.example.test:4433"
        );
        // A media grant is never taken for a lane, and a lane is never the session itself.
        let error = parse(json!({})).err().unwrap();
        assert!(
            error.to_string().contains("granted for \"media\""),
            "{error}"
        );
        assert!(parse(json!({"face": "parse", "location": "session"})).is_err());
    }

    #[test]
    fn an_ai_grant_echoes_its_route_and_states_its_model() {
        let requested = |route| Requested {
            face: Face::Ai,
            route: Some(route),
        };
        let ai = |fields: Value| {
            let mut base = json!({
                "face": "ai", "route": "embed", "ai": {"model": "m", "model_hash": "h"},
                "media_revision": null, "media_result_identity": null,
            });
            for (key, field) in fields.as_object().unwrap() {
                base[key] = field.clone();
            }
            message(base)
        };
        let granted = grant(&ai(json!({})), requested("embed")).unwrap();
        assert_eq!(granted.ai.unwrap()["model_hash"], "h");
        assert!(granted.facts.is_none() && granted.direct.is_some());
        let refused = |fields, route| grant(&ai(fields), requested(route)).err().unwrap();
        // Another route's server, no model facts, or the session connection: never taken.
        assert!(refused(json!({}), "infer")
            .to_string()
            .contains("route \"embed\""));
        assert!(refused(json!({"ai": null}), "embed")
            .to_string()
            .contains("model facts"));
        assert!(refused(json!({"ai": "m"}), "embed")
            .to_string()
            .contains("model facts"));
        assert!(refused(json!({"route": null}), "embed")
            .to_string()
            .contains("route"));
        assert!(refused(json!({"location": "session"}), "embed")
            .to_string()
            .contains("direct data endpoint"));
        // A media or document grant is never taken for an AI lease, nor an AI one for them.
        assert!(grant(&message(json!({})), requested("embed")).is_err());
        assert!(grant(&ai(json!({})), Face::Media).is_err());
        assert!(grant(&ai(json!({})), Face::Parse).is_err());
    }

    fn frame(metadata: &str) -> Result<FlightData, tonic::Status> {
        let mut data = FlightData::new();
        data.app_metadata = metadata.as_bytes().to_vec().into();
        Ok(data)
    }

    #[test]
    fn a_first_or_reserved_lane_waits_like_any_lease_and_further_lanes_fail_fast() {
        assert_eq!(lane_wait(0, false), grant_wait());
        assert_eq!(lane_wait(1, false), OPTIONAL_GRANT_TIMEOUT);
        assert_eq!(lane_wait(7, true), grant_wait());
        assert!(grant_wait() >= OPTIONAL_GRANT_TIMEOUT);
    }

    fn stage(face: &str) -> Value {
        json!({ "face": face })
    }

    fn reservation(fields: Value) -> Vec<u8> {
        let mut value = json!({
            "type": "reservation",
            "id": "r1",
            "stages": [
                {"face": "parse", "units": 2, "lanes_per_unit": 2},
                {"face": "ai", "route": "infer", "units": 1},
            ],
        });
        for (key, field) in fields.as_object().unwrap() {
            value[key] = field.clone();
        }
        value.to_string().into_bytes()
    }

    #[test]
    fn a_reservation_grant_states_every_requested_stage_once() {
        let requested = vec![stage("parse"), json!({"face": "ai", "route": "infer"})];
        let granted = reservation_grant(&reservation(json!({})), &requested, Some(2)).unwrap();
        assert_eq!(granted.id, "r1");
        assert_eq!(granted.units, vec![(2, Some(2)), (1, None)]);
        assert_eq!(granted.notice, None);
        let noticed = reservation_grant(
            &reservation(json!({"notice": "infer got 1 of 2 GPUs"})),
            &requested,
            Some(2),
        )
        .unwrap();
        assert_eq!(noticed.notice.as_deref(), Some("infer got 1 of 2 GPUs"));
        let invalid = |fields: Value, num_gpus| {
            reservation_grant(&reservation(fields), &requested, num_gpus)
                .err()
                .unwrap()
                .to_string()
        };
        // More units than asked for, none, a missing stage, a stage twice, another stage.
        assert!(invalid(json!({}), Some(1)).contains("unit count"));
        let none = json!({"stages": [
            {"face": "parse", "units": 0, "lanes_per_unit": 1},
            {"face": "ai", "route": "infer", "units": 1}]});
        assert!(invalid(none, None).contains("unit count"));
        let missing = json!({"stages": [{"face": "parse", "units": 1, "lanes_per_unit": 1}]});
        assert!(invalid(missing, None).contains("differ"));
        let twice = json!({"stages": [
            {"face": "parse", "units": 1, "lanes_per_unit": 1},
            {"face": "parse", "units": 1, "lanes_per_unit": 1}]});
        assert!(invalid(twice, None).contains("missing or granted twice"));
        let other = json!({"stages": [
            {"face": "parse", "units": 1, "lanes_per_unit": 1},
            {"face": "ai", "route": "embed", "units": 1}]});
        assert!(invalid(other, None).contains("missing or granted twice"));
        // The parse stage states its lanes per unit; other messages are no grant.
        let lanes = json!({"stages": [
            {"face": "parse", "units": 1},
            {"face": "ai", "route": "infer", "units": 1}]});
        assert!(invalid(lanes, None).contains("lanes_per_unit"));
        assert!(invalid(json!({"type": "lease"}), None).contains("reservation message"));
        assert!(invalid(json!({"id": ""}), None).contains("no id"));
        assert!(invalid(json!({"notice": 3}), None).contains("notice"));
    }

    #[tokio::test]
    async fn a_reservation_waits_through_heartbeats_then_holds_its_exchange_open() {
        let grant = String::from_utf8(reservation(json!({
            "stages": [{"face": "media", "units": 2}],
        })))
        .unwrap();
        let endpoint = serve(0, vec![r#"{"type":"heartbeat"}"#.to_string(), grant], 0).await;
        let config = config_for(&endpoint);
        let closed = CancellationToken::new();
        let granted = reserve(&config, vec![stage("media")], Some(2), None, &closed)
            .await
            .unwrap();
        assert_eq!(granted.units, vec![(2, None)]);
        // This test server ends the exchange after its frames: the reservation ends with it.
        tokio::time::timeout(Duration::from_secs(5), closed.cancelled())
            .await
            .expect("an ended reservation exchange closes the reservation");
    }

    #[tokio::test]
    async fn a_refused_reservation_keeps_the_servers_status() {
        // ResourceExhausted (8), sent before any grant.
        let endpoint = serve(0, vec![], 8).await;
        let config = config_for(&endpoint);
        let error = reserve(
            &config,
            vec![stage("media")],
            None,
            None,
            &CancellationToken::new(),
        )
        .await
        .err()
        .unwrap();
        assert!(
            error.to_string().contains("GPU reservation refused"),
            "{error}"
        );
        let status = super::super::remote_status::find_remote_status(&error).expect("typed");
        assert_eq!(status.code, tonic::Code::ResourceExhausted);
        assert_eq!(endpoint.requests.load(Ordering::SeqCst), 1);
    }

    /// A local HTTP/2 Flight endpoint for lease openings. It answers the first `refuse`
    /// requests the way a starting server's front end does (HTTP 503 with a JSON body),
    /// then answers each with `answer`: gRPC frames, then a final gRPC status.
    struct Endpoint {
        location: String,
        requests: Arc<AtomicUsize>,
    }

    fn grpc_frame(metadata: &str) -> bytes::Bytes {
        let mut data = FlightData::new();
        data.app_metadata = metadata.as_bytes().to_vec().into();
        let encoded = prost::Message::encode_to_vec(&data);
        let mut frame = vec![0u8];
        frame.extend_from_slice(&(encoded.len() as u32).to_be_bytes());
        frame.extend_from_slice(&encoded);
        frame.into()
    }

    async fn serve(refuse: usize, answer: Vec<String>, status: u8) -> Endpoint {
        serve_after(refuse, answer, status, Duration::ZERO).await
    }

    /// [`serve`], answering each request only after `delay` (a long one: a silent server).
    async fn serve_after(
        refuse: usize,
        answer: Vec<String>,
        status: u8,
        delay: Duration,
    ) -> Endpoint {
        use http_body_util::{BodyExt, Full, StreamBody};
        use hyper::body::Frame;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let location = format!("grpc://{}", listener.local_addr().unwrap());
        let requests = Arc::new(AtomicUsize::new(0));
        let counted = requests.clone();
        tokio::spawn(async move {
            loop {
                let Ok((socket, _)) = listener.accept().await else {
                    return;
                };
                let counted = counted.clone();
                let answer = answer.clone();
                tokio::spawn(async move {
                    let service = hyper::service::service_fn(
                        move |request: hyper::Request<hyper::body::Incoming>| {
                            let seen = counted.fetch_add(1, Ordering::SeqCst) + 1;
                            let answer = answer.clone();
                            async move {
                                // Never read the opening: a refusal must not depend on it.
                                drop(request);
                                tokio::time::sleep(delay).await;
                                let response = if seen <= refuse {
                                    hyper::Response::builder()
                                        .status(503)
                                        .header("content-type", "application/json")
                                        .body(
                                            Full::new(bytes::Bytes::from_static(
                                                br#"{"error":"starting"}"#,
                                            ))
                                            .map_err(|never| match never {})
                                            .boxed(),
                                        )
                                } else {
                                    let mut frames: Vec<
                                        Result<Frame<bytes::Bytes>, std::convert::Infallible>,
                                    > = answer
                                        .iter()
                                        .map(|metadata| Ok(Frame::data(grpc_frame(metadata))))
                                        .collect();
                                    let mut trailers = hyper::HeaderMap::new();
                                    trailers
                                        .insert("grpc-status", status.to_string().parse().unwrap());
                                    frames.push(Ok(Frame::trailers(trailers)));
                                    hyper::Response::builder()
                                        .header("content-type", "application/grpc")
                                        .body(BodyExt::boxed(StreamBody::new(
                                            futures::stream::iter(frames),
                                        )))
                                };
                                Ok::<_, std::convert::Infallible>(response.unwrap())
                            }
                        },
                    );
                    let _ = hyper::server::conn::http2::Builder::new(
                        hyper_util::rt::TokioExecutor::new(),
                    )
                    .serve_connection(hyper_util::rt::TokioIo::new(socket), service)
                    .await;
                });
            }
        });
        Endpoint { location, requests }
    }

    fn session_grant() -> String {
        String::from_utf8(message(json!({
            "location": "session", "server_name": null, "ca_pem": null
        })))
        .unwrap()
    }

    fn config_for(endpoint: &Endpoint) -> RemoteConfig {
        RemoteConfig::resolve(Some(endpoint.location.clone()), None)
            .unwrap()
            .unwrap()
    }

    fn opening() -> Value {
        json!({ "v": WIRE_VERSION, "fn": "data_lease", "face": "media" })
    }

    #[tokio::test]
    async fn a_starting_endpoint_is_asked_again_until_it_grants() {
        let endpoint = serve(3, vec![session_grant()], 0).await;
        let config = config_for(&endpoint);
        let stop = CancellationToken::new();
        let (grant, _responses, _upload) = open(
            &config,
            Face::Media.into(),
            opening(),
            Duration::from_secs(30),
            &stop,
        )
        .await
        .unwrap();
        assert!(grant.direct.is_none());
        // Three refusals, then the grant: one request each.
        assert_eq!(endpoint.requests.load(Ordering::SeqCst), 4);
    }

    #[tokio::test]
    async fn an_endpoint_that_never_starts_is_reported_unavailable_within_the_budget() {
        let endpoint = serve(usize::MAX, vec![], 0).await;
        let config = config_for(&endpoint);
        let stop = CancellationToken::new();
        let started = Instant::now();
        let error = open(
            &config,
            Face::Media.into(),
            opening(),
            Duration::from_secs(2),
            &stop,
        )
        .await
        .err()
        .unwrap();
        assert!(
            started.elapsed() < Duration::from_secs(4),
            "{:?}",
            started.elapsed()
        );
        let message = error.to_string();
        assert!(
            message.contains("server unavailable: data lease"),
            "{message}"
        );
        assert!(message.contains("retried for"), "{message}");
        // Never the body-decoding failure a proxy's JSON page used to become.
        assert!(!message.contains("compression flag"), "{message}");
        // The client's own failure: final, and not a server's refusal.
        assert!(!super::super::endpoint_starting(&error), "{message}");
        assert!(
            super::super::remote_status::find_remote_status(&error).is_none(),
            "{message}"
        );
        assert!(endpoint.requests.load(Ordering::SeqCst) > 1);
    }

    #[tokio::test]
    async fn cancellation_ends_the_wait_for_a_starting_endpoint() {
        let endpoint = serve(usize::MAX, vec![], 0).await;
        let config = config_for(&endpoint);
        let stop = CancellationToken::new();
        let cancel = stop.clone();
        let requests = endpoint.requests.clone();
        tokio::spawn(async move {
            while requests.load(Ordering::SeqCst) == 0 {
                tokio::task::yield_now().await;
            }
            cancel.cancel();
        });
        let started = Instant::now();
        let error = open(
            &config,
            Face::Media.into(),
            opening(),
            Duration::from_secs(60),
            &stop,
        )
        .await
        .err()
        .unwrap();
        assert!(error.to_string().contains("cancelled"), "{error}");
        // Within one backoff, not the 60 s budget.
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "{:?}",
            started.elapsed()
        );
        // The session's close ends it the same way.
        let closing = serve(usize::MAX, vec![], 0).await;
        let config = config_for(&closing);
        config.data_plane.release();
        let error = open(
            &config,
            Face::Media.into(),
            opening(),
            Duration::from_secs(60),
            &stop.child_token(),
        )
        .await
        .err()
        .unwrap();
        assert!(error.to_string().contains("cancelled"), "{error}");
    }

    #[tokio::test]
    async fn an_endpoint_that_answered_is_never_asked_again() {
        // A heartbeat, then Unavailable: the server had the request, so it is not repeated.
        let endpoint = serve(0, vec![r#"{"type":"heartbeat"}"#.to_string()], 14).await;
        let config = config_for(&endpoint);
        let stop = CancellationToken::new();
        let error = open(
            &config,
            Face::Media.into(),
            opening(),
            Duration::from_secs(30),
            &stop,
        )
        .await
        .err()
        .unwrap();
        assert!(error.to_string().contains("data lease refused"), "{error}");
        assert_eq!(endpoint.requests.load(Ordering::SeqCst), 1);
        // Any other refusal fails at once too.
        let denied = serve(0, vec![], 16).await;
        let config = config_for(&denied);
        let error = open(
            &config,
            Face::Media.into(),
            opening(),
            Duration::from_secs(30),
            &stop,
        )
        .await
        .err()
        .unwrap();
        assert!(error.to_string().contains("data lease refused"), "{error}");
        assert_eq!(denied.requests.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn a_silent_server_ends_the_wait_at_the_readiness_budget() {
        // Accepts the connection, never answers: neither a refusal nor a heartbeat.
        let endpoint = serve_after(0, vec![], 0, Duration::from_secs(3600)).await;
        let config = config_for(&endpoint);
        let stop = CancellationToken::new();
        let started = Instant::now();
        let error = open(
            &config,
            Face::Media.into(),
            opening(),
            Duration::from_millis(300),
            &stop,
        )
        .await
        .err()
        .unwrap();
        // The budget, not the attempt's own (longer) deadline, ends it.
        assert!(
            started.elapsed() < Duration::from_millis(800),
            "{:?}",
            started.elapsed()
        );
        let message = error.to_string();
        assert!(
            message.contains("server unavailable: data lease"),
            "{message}"
        );
        assert!(message.contains("readiness budget"), "{message}");
        // The client's own failure: final, and not a server's refusal.
        assert!(!super::super::endpoint_starting(&error), "{message}");
        assert!(
            super::super::remote_status::find_remote_status(&error).is_none(),
            "{message}"
        );
    }

    #[tokio::test]
    async fn cancelling_an_attempt_in_flight_returns_cancelled_never_its_grant() {
        // The grant would arrive after the cancellation: it must not be handed back.
        let endpoint = serve_after(0, vec![session_grant()], 0, Duration::from_millis(500)).await;
        let config = config_for(&endpoint);
        let stop = CancellationToken::new();
        let cancel = stop.clone();
        let requests = endpoint.requests.clone();
        tokio::spawn(async move {
            while requests.load(Ordering::SeqCst) == 0 {
                tokio::task::yield_now().await;
            }
            cancel.cancel();
        });
        let started = Instant::now();
        let error = open(
            &config,
            Face::Media.into(),
            opening(),
            Duration::from_secs(30),
            &stop,
        )
        .await
        .err()
        .unwrap();
        assert!(error.to_string().contains("cancelled"), "{error}");
        assert!(
            started.elapsed() < Duration::from_millis(400),
            "{:?}",
            started.elapsed()
        );
        // After a heartbeat, the wait for the grant is cancellable too.
        let waiting = serve(0, vec![r#"{"type":"heartbeat"}"#.to_string()], 0).await;
        let config = config_for(&waiting);
        let stop = CancellationToken::new();
        let cancel = stop.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            cancel.cancel();
        });
        let started = Instant::now();
        let error = open(
            &config,
            Face::Media.into(),
            opening(),
            Duration::from_secs(30),
            &stop,
        )
        .await
        .err()
        .unwrap();
        let message = error.to_string();
        assert!(
            message.contains("cancelled") || message.contains("before its grant"),
            "{message}"
        );
        assert!(
            started.elapsed() < Duration::from_millis(600),
            "{:?}",
            started.elapsed()
        );
    }

    #[test]
    fn backoff_jitter_stays_within_half_the_delay() {
        for _ in 0..100 {
            let pause = jittered(Duration::from_millis(400));
            assert!(pause <= Duration::from_millis(400) && pause >= Duration::from_millis(200));
        }
    }

    #[tokio::test]
    async fn heartbeats_before_a_grant_are_waited_through() {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        let mut responses = futures::stream::iter(vec![
            frame(r#"{"type":"heartbeat"}"#),
            frame(r#"{"type":"heartbeat"}"#),
            frame(r#"{"type":"lease","face":"ai"}"#),
        ]);
        let grant = first_grant(&mut responses, "data lease", deadline)
            .await
            .unwrap();
        assert!(String::from_utf8(grant).unwrap().contains("lease"));
        // Heartbeats alone never grant: the lease ends without one.
        let mut ended = futures::stream::iter(vec![frame(r#"{"type":"heartbeat"}"#)]);
        let error = first_grant(&mut ended, "data lease", deadline)
            .await
            .err()
            .unwrap();
        assert!(error.to_string().contains("before its grant"), "{error}");
        // A server that only keeps the lease alive times out at the deadline.
        let mut pending = futures::stream::iter(vec![frame(r#"{"type":"heartbeat"}"#)])
            .chain(futures::stream::pending());
        let soon = tokio::time::Instant::now() + Duration::from_millis(50);
        let error = first_grant(&mut pending, "data lease", soon)
            .await
            .err()
            .unwrap();
        assert!(error.to_string().contains("timed out"), "{error}");
    }

    pub(super) fn lease(connections: usize) -> Arc<Lease> {
        Arc::new(Lease {
            target: Target::Direct(Box::new(DirectTarget {
                location: "https://127.0.0.1:1".into(),
                tls: ClientTlsConfig::new(),
                metadata: MetadataMap::new(),
                channels: (0..connections).map(|_| OnceCell::new()).collect(),
                active: (0..connections).map(|_| AtomicUsize::new(0)).collect(),
                failed: (0..connections).map(|_| AtomicBool::new(false)).collect(),
            })),
            facts: Some(Facts {
                media_revision: "revision".into(),
                media_result_identity: "identity".into(),
            }),
            users: AtomicUsize::new(0),
            closed: CancellationToken::new(),
        })
    }

    #[tokio::test]
    async fn exchanges_take_the_least_busy_connection_and_release_the_lease() {
        let lease = lease(3);
        let Target::Direct(direct) = &lease.target else {
            unreachable!()
        };
        let (active, failed) = (&direct.active, &direct.failed);
        let mut claims: Vec<_> = (0..3).map(|_| lease.claim().unwrap()).collect();
        let mut slots: Vec<_> = claims.iter().map(|claim| claim.slot.unwrap()).collect();
        slots.sort_unstable();
        assert_eq!(slots, [0, 1, 2]);
        let finished = claims
            .iter()
            .position(|claim| claim.slot == Some(1))
            .unwrap();
        claims.remove(finished);
        let next = lease.claim().unwrap();
        assert_eq!(next.slot, Some(1));
        drop(next);
        drop(claims);
        assert_eq!(lease.users.load(Ordering::Acquire), 0);
        // A connection that failed to dial is skipped; with none left, no claim.
        failed[0].store(true, Ordering::Relaxed);
        assert_eq!(lease.claim().unwrap().slot, Some(1));
        for failed in failed {
            failed.store(true, Ordering::Relaxed);
        }
        assert!(lease.claim().is_none());
        assert!(active.iter().all(|n| n.load(Ordering::Relaxed) == 0));
    }

    #[test]
    fn an_ended_lease_is_never_claimed_afterwards() {
        let lease = lease(2);
        lease.closed.cancel();
        // A caller that found the lease open just before it closed gets no
        // claim, so it leases afresh instead of using a revoked bearer.
        assert!(lease.claim().is_none());
        assert!(lease.hold().is_none(), "a closed lease is never held");
    }

    #[test]
    fn a_held_lease_holds_no_connection_and_a_unit_hold_keeps_its_slot() {
        let unit = MediaUnit(lease(2));
        let slots = Arc::new(tokio::sync::Semaphore::new(1));
        let hold = unit
            .hold(Some(Box::new(slots.clone().try_acquire_owned().unwrap())))
            .unwrap();
        assert_eq!(hold.facts.media_revision, "revision");
        let Target::Direct(direct) = &unit.0.target else {
            unreachable!()
        };
        assert!(direct.active.iter().all(|n| n.load(Ordering::Relaxed) == 0));
        assert_eq!(
            slots.available_permits(),
            0,
            "the hold keeps its source slot"
        );
        drop(hold);
        assert_eq!(slots.available_permits(), 1);
        assert_eq!(unit.0.users.load(Ordering::Acquire), 0);
    }

    #[test]
    fn a_query_media_lease_ends_with_its_query() {
        let query = QueryMediaLease::default();
        let lease = lease(1);
        *query.lease.try_lock().unwrap() = Some(lease.clone());
        let closed = query.closed.child_token();
        drop(query);
        assert!(
            closed.is_cancelled(),
            "a lease leased for the query ends with it"
        );
    }

    #[tokio::test]
    async fn an_exchange_never_leaves_the_lease_its_source_holds() {
        let held = HeldLease {
            lease: lease(1),
            _owned: None,
        };
        held.lease.closed.cancel();
        let config = RemoteConfig::resolve(Some("grpc://127.0.0.1:1".into()), None)
            .unwrap()
            .unwrap();
        // The held lease ended: the exchange fails instead of routing to a new
        // lease whose processing server may carry another identity.
        let error = route(&held, &config).await.err().unwrap();
        assert!(error.to_string().contains("lease ended"), "{error}");
    }

    #[test]
    fn direct_grants_need_a_private_control_connection() {
        assert!(control_is_private("https://gateway.example.test:443"));
        assert!(control_is_private("http://127.0.0.1:8815"));
        assert!(control_is_private("http://localhost:8815"));
        assert!(!control_is_private("http://gateway.example.test:8815"));
        assert!(!control_is_private("http://127.0.0.1.evil.test:8815"));
    }

    #[test]
    fn grant_debug_never_shows_the_lease_token() {
        let grant = Grant {
            direct: None,
            token: "secret-bearer".into(),
            connections: 1,
            facts: None,
            ai: None,
        };
        assert!(!format!("{grant:?}").contains("secret-bearer"));
    }
}
