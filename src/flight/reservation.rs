//! One query's GPU reservation: every GPU stage's units, reserved at once, up front.
//!
//! src/flight/reservation.rs, "The reservation". The query's stages are read from its
//! completed physical plan before it runs ([`super::stages`]) and recorded here. Nothing is sent
//! until the query's first real remote work triggers the reservation (a document lane, a media
//! hold, an AI row): a query answered entirely from caches reserves nothing.
//!
//! - **Server without `gpu_reservations`:** today's behaviour, one unit per stage, `num_gpus`
//!   ignored ([`Outcome::Legacy`]). The query's AI lease group opens as before; media holds the
//!   query's one media lease (`QueryCancellation::media_lease`).
//! - **Reservation:** one `gpu_reservation` exchange lists the stages the server leases (parse
//!   only with `document_leases`, AI only with `ai_leases`; media always) and `num_gpus`. The
//!   server grants 1..N units per stage or refuses before any GPU starts; the refusal fails the
//!   query at once, with the server's status. A grant's `notice` becomes one Python warning.
//! - **Cached documents take no GPU:** `parse` is listed only if a document scan has already
//!   missed the cache, or some scan's cache probe finds a source missing the cache's lookup hints
//!   (metadata only: no source is read). A scan whose hints all hit can still miss when it
//!   verifies a source's content (the file changed, or its entry was evicted): its first miss then
//!   reserves `parse` alone, on a second reservation exchange that names this one (`extends`),
//!   which the server grants within its cap or refuses, failing the query with its status.
//! - **Units:** at the grant every unit's lease opens at once (cold starts overlap), each naming
//!   the reservation and its unit index. A unit whose lease fails fails the query: a grant is a
//!   reservation, so there is no optional unit to skip.
//! - **Dispatch:** per stage, units pull work when they have credit (AI: [`StageDispatch`],
//!   documents: [`DocumentStage`], media: [`MediaStage`]).
//! - **Lifetime:** the reservation ends when its query ends (results exhausted, error, `LIMIT`,
//!   close, interrupt). Every lease opened under it ends with it; nothing outlives the query.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};

use datafusion::common::{exec_datafusion_err, Result as DFResult};
use futures::future::BoxFuture;
use serde_json::{json, Value};
use tokio::runtime::Handle;
use tokio::sync::{oneshot, watch};
use tokio_util::sync::CancellationToken;

use super::data_lease::{Hold, MediaUnit, UnitRef};
use super::document_stage::DocumentStage;
use super::remote_status::TerminalError;
use super::stage_dispatch::StageDispatch;
use super::stages::{AiStageKey, StageSet};
use super::RemoteConfig;
use crate::query_cancel::QueryCancellation;

/// The capability feature of a server that grants GPU reservations.
pub(crate) const FEATURE: &str = "gpu_reservations";
const AI_LEASES_FEATURE: &str = "ai_leases";
const DOCUMENT_LEASES_FEATURE: &str = "document_leases";
/// A unit's media source window when the server advertises none (the reader's own default).
const DEFAULT_MEDIA_SOURCE_WINDOW: usize = 4;

/// How a query's reservation turned out.
#[derive(Clone)]
pub(crate) enum Outcome {
    /// The server grants no reservations: one unit per stage, as before.
    Legacy,
    Granted(Arc<Granted>),
    /// The server refused, or the reservation could not be made: the query fails with it.
    Failed(TerminalError),
}

/// A granted reservation's stages.
pub(crate) struct Granted {
    pub(crate) id: String,
    notice: Option<String>,
    ai: HashMap<AiStageKey, Arc<StageDispatch>>,
    /// AI stages of the plan the server does not lease (no `ai_leases`): they run on the
    /// control connection, as before.
    unleased_ai: BTreeSet<AiStageKey>,
    /// The server leases documents: the query's document scans run on a document stage.
    parse_leased: bool,
    /// The query's document stage: started at the grant when `parse` was reserved, else by the
    /// first scan that misses the cache (or the failure that failed the query then).
    documents: tokio::sync::OnceCell<Result<Arc<DocumentStage>, Box<TerminalError>>>,
    media: Option<Arc<MediaStage>>,
}

/// Where an AI stream sends its rows.
pub(crate) enum AiRoute {
    /// As before the reservation: its own stream (and lease, on a server that leases AI).
    Legacy,
    /// The stage's units, through its dispatcher.
    Stage(Arc<StageDispatch>),
}

/// One query's GPU reservation. Held by its [`QueryCancellation`], which it refers to weakly.
pub(crate) struct Reservation {
    /// The control server, as the session reaches it.
    config: RemoteConfig,
    /// The same, with this execution's capabilities settled (never probed again): what the
    /// stages lease and plan their windows with.
    settled: std::sync::OnceLock<RemoteConfig>,
    stages: StageSet,
    num_gpus: Option<u64>,
    handle: Handle,
    /// Cancelled when the query ends: ends the reservation exchange and every unit's lease.
    closed: CancellationToken,
    execution: Weak<QueryCancellation>,
    started: AtomicBool,
    /// Without a reservation, the execution's AI lease group opens on its first lease or
    /// exchange (not on a media cache lookup's hold), as before.
    wants_group: AtomicBool,
    outcome: watch::Sender<Option<Outcome>>,
    notice_taken: AtomicBool,
    /// A document scan of the query missed the cache: the query needs `parse`.
    document_missed: AtomicBool,
    /// Notices of reservations made after the grant (a `parse` stage first needed mid-query).
    later_notices: std::sync::Mutex<std::collections::VecDeque<String>>,
}

impl Reservation {
    /// The reservation for `execution`'s `stages` on `config`'s server, asking for `num_gpus`
    /// GPUs each. Sends nothing until [`Self::trigger`].
    pub(crate) fn new(
        config: RemoteConfig,
        stages: StageSet,
        num_gpus: Option<u64>,
        handle: Handle,
        execution: &Arc<QueryCancellation>,
    ) -> Arc<Self> {
        Arc::new(Self {
            config,
            settled: std::sync::OnceLock::new(),
            stages,
            num_gpus,
            handle,
            closed: execution.stop_signal().child_token(),
            execution: Arc::downgrade(execution),
            started: AtomicBool::new(false),
            wants_group: AtomicBool::new(false),
            outcome: watch::Sender::new(None),
            notice_taken: AtomicBool::new(false),
            document_missed: AtomicBool::new(false),
            later_notices: std::sync::Mutex::new(std::collections::VecDeque::new()),
        })
    }

    /// The query is doing real remote work: reserve its stages, once. Cheap and idempotent.
    pub(crate) fn trigger(self: &Arc<Self>) {
        if self.started.swap(true, Ordering::AcqRel) {
            return;
        }
        let reservation = self.clone();
        self.handle.spawn(async move {
            let outcome = tokio::select! {
                biased;
                _ = reservation.closed.cancelled() => {
                    Outcome::Failed(TerminalError::message("the query ended before its GPU reservation"))
                }
                outcome = reservation.reserve() => outcome,
            };
            if let Outcome::Failed(error) = &outcome {
                if let Some(execution) = reservation.execution.upgrade() {
                    if !reservation.closed.is_cancelled() {
                        execution.fail_with(error.clone());
                    }
                }
            }
            let legacy = matches!(outcome, Outcome::Legacy);
            reservation.outcome.send_replace(Some(outcome));
            if legacy && reservation.wants_group.load(Ordering::Acquire) {
                reservation.open_group();
            }
        });
    }

    /// The execution opens a lease or an exchange: reserve its stages, and without a reservation
    /// open its AI lease group, as before reservations.
    pub(crate) fn trigger_leases(self: &Arc<Self>) {
        self.wants_group.store(true, Ordering::Release);
        if let Some(Outcome::Legacy) = self.settled() {
            self.open_group();
        }
        self.trigger();
    }

    fn open_group(&self) {
        if let Some(execution) = self.execution.upgrade() {
            execution.ai_leases().trigger();
        }
    }

    /// The reservation's outcome, triggering it if it was not yet.
    pub(crate) async fn outcome(self: &Arc<Self>) -> Outcome {
        self.trigger();
        let mut outcome = self.outcome.subscribe();
        let settled = outcome.wait_for(Option::is_some).await;
        match settled {
            Ok(outcome) => outcome.clone().expect("a settled outcome"),
            Err(_) => Outcome::Failed(TerminalError::message(
                "the query ended before its GPU reservation",
            )),
        }
    }

    /// The settled outcome, without waiting or triggering.
    pub(crate) fn settled(&self) -> Option<Outcome> {
        self.outcome.borrow().clone()
    }

    /// The grant's notice, once per query, then each later reservation's (`None` once taken,
    /// or without one).
    pub(crate) fn take_notice(&self) -> Option<String> {
        let Some(Outcome::Granted(granted)) = self.settled() else {
            return None;
        };
        if let Some(notice) = granted.notice.clone() {
            if !self.notice_taken.swap(true, Ordering::AcqRel) {
                return Some(notice);
            }
        }
        self.later_notices
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .pop_front()
    }

    /// Whether the query asked for `num_gpus` and the server ignores it (it grants no
    /// reservations), once per query.
    pub(crate) fn take_ignored_num_gpus(&self) -> Option<u64> {
        let num_gpus = self.num_gpus?;
        matches!(self.settled(), Some(Outcome::Legacy))
            .then_some(())
            .filter(|()| !self.notice_taken.swap(true, Ordering::AcqRel))
            .map(|()| num_gpus)
    }

    /// The query ended: end the reservation and every lease opened under it. Idempotent.
    pub(crate) fn close(&self) {
        self.closed.cancel();
    }

    /// Where an AI stream for `route` sends its rows. A stage missing from the plan's stage set
    /// is an internal error that fails the query ("stage not reserved").
    pub(crate) async fn ai_route(self: &Arc<Self>, route: &str) -> DFResult<AiRoute> {
        match self.outcome().await {
            Outcome::Legacy => Ok(AiRoute::Legacy),
            Outcome::Failed(error) => Err(error.to_datafusion()),
            Outcome::Granted(granted) => match granted.ai.get(route) {
                Some(dispatch) => Ok(AiRoute::Stage(dispatch.clone())),
                None if granted.unleased_ai.contains(route) => Ok(AiRoute::Legacy),
                None => Err(self.unreserved(&format!("AI route {route:?}"))),
            },
        }
    }

    /// The AI stage's dispatcher for `route` if the reservation is already granted, without
    /// waiting: a new expression starts with the stage's window.
    pub(crate) fn granted_dispatch(&self, route: &str) -> Option<Arc<StageDispatch>> {
        let Some(Outcome::Granted(granted)) = self.settled() else {
            return None;
        };
        granted.ai.get(route).cloned()
    }

    /// The query's document stage, or `None` to parse as before the reservation. A scan calls it
    /// at its first cache miss: under a grant without `parse` (every scan's lookup hints hit),
    /// that miss reserves the stage now ([`Self::reserve_parse`]), once for the query.
    pub(crate) async fn document_stage(self: &Arc<Self>) -> DFResult<Option<Arc<DocumentStage>>> {
        self.document_missed.store(true, Ordering::Release);
        match self.outcome().await {
            Outcome::Legacy => Ok(None),
            Outcome::Failed(error) => Err(error.to_datafusion()),
            Outcome::Granted(_) if self.stages.parse_scans == 0 => {
                Err(self.unreserved("document parsing"))
            }
            // The server does not lease documents: they parse on the control connection.
            Outcome::Granted(granted) if !granted.parse_leased => Ok(None),
            Outcome::Granted(granted) => granted
                .documents
                .get_or_init(|| self.reserve_parse(&granted.id))
                .await
                .clone()
                .map(Some)
                .map_err(|error| error.to_datafusion()),
        }
    }

    /// The document stage's window right now (the sum of its ready lanes' windows), if the
    /// query's documents run on a granted stage. Never waits.
    pub(crate) fn document_window(&self) -> Option<usize> {
        match self.settled()? {
            Outcome::Granted(granted) => granted
                .documents
                .get()
                .and_then(|stage| stage.as_ref().ok())
                .map(|stage| stage.window()),
            _ => None,
        }
    }

    /// The media stage's source window (the sum of its granted units' windows), if the query's
    /// media runs on a granted stage. Never waits.
    pub(crate) fn media_window(&self) -> Option<usize> {
        match self.settled()? {
            Outcome::Granted(granted) => granted.media.as_ref().map(|stage| stage.window()),
            _ => None,
        }
    }

    /// The media stage's granted units, if the query's media runs on a granted stage. Never
    /// waits.
    pub(crate) fn media_units(&self) -> Option<usize> {
        match self.settled()? {
            Outcome::Granted(granted) => granted.media.as_ref().map(|stage| stage.units()),
            _ => None,
        }
    }

    /// The media stage's debug lines so far (each unit's readiness), and once `finished` (the
    /// query's results are exhausted) the sources each unit was handed.
    pub(crate) fn take_media_diagnostics(&self, finished: bool) -> Vec<String> {
        match self.settled() {
            Some(Outcome::Granted(granted)) => granted
                .media
                .as_ref()
                .map(|stage| stage.take_diagnostics(finished))
                .unwrap_or_default(),
            _ => Vec::new(),
        }
    }

    /// Whether this query's media may run on a reservation's media stage: the plan has media
    /// scans and the reservation has not settled otherwise. Never waits.
    pub(crate) fn may_stage_media(&self) -> bool {
        self.stages.media_scans > 0
            && match self.settled() {
                None => true,
                Some(Outcome::Granted(granted)) => granted.media.is_some(),
                Some(_) => false,
            }
    }

    /// A source's hold on one of the media stage's units (waiting for a unit that can take it
    /// within its share), or `None` to hold the query's one media lease as before the reservation.
    pub(crate) async fn media_hold(self: &Arc<Self>) -> DFResult<Option<Hold>> {
        match self.outcome().await {
            Outcome::Legacy => Ok(None),
            Outcome::Failed(error) => Err(error.to_datafusion()),
            Outcome::Granted(granted) => match &granted.media {
                Some(stage) => stage.hold().await.map(Some),
                None => Err(self.unreserved("media")),
            },
        }
    }

    /// The internal error for work on a stage the plan walk did not record: it fails the query,
    /// so a missed stage shows up in tests rather than as an unbounded GPU claim.
    fn unreserved(&self, stage: &str) -> datafusion::common::DataFusionError {
        let error = TerminalError::message(format!(
            "stage not reserved: {stage} is not among the query's reserved GPU stages"
        ));
        if let Some(execution) = self.execution.upgrade() {
            execution.fail_with(error.clone());
        }
        error.to_datafusion()
    }

    async fn reserve(self: &Arc<Self>) -> Outcome {
        let config = self.config.clone();
        let execution = self.execution.clone();
        // This execution's capabilities, settled on the blocking boundary (fetched if not cached
        // yet), so nothing later probes the server from a runtime worker.
        let settled = crate::execution_boundary::run(move || {
            let upgraded = execution.upgrade();
            let settled = config.execution_snapshot(upgraded.as_deref());
            drop(upgraded);
            let capabilities = settled.capabilities();
            let features = capabilities.features.clone();
            let ok = capabilities.discovery_error.is_none();
            drop(capabilities);
            Ok((settled, features, ok))
        })
        .await;
        let features = match settled {
            Ok((settled, features, true)) => {
                let _ = self.settled.set(settled);
                features
            }
            // Without capabilities the stages' own paths report the failure as before.
            Ok((_, _, false)) | Err(_) => return self.legacy(),
        };
        let has = |feature: &str| features.iter().any(|known| known == feature);
        if !has(FEATURE) {
            return self.legacy();
        }
        let ai: Vec<AiStageKey> = if has(AI_LEASES_FEATURE) {
            self.stages.ai.iter().cloned().collect()
        } else {
            Vec::new()
        };
        let parse_leased = self.stages.parse_scans > 0 && has(DOCUMENT_LEASES_FEATURE);
        let media = self.stages.media_scans > 0;
        // With no other leased stage, `parse` is the reservation: reserved as before, so a
        // document that misses after all never leases lanes outside a reservation (and its cap).
        let parse = parse_leased && ((!media && ai.is_empty()) || self.parse_needed().await);
        let mut request = Vec::new();
        if parse {
            request.push(json!({ "face": "parse", "scans": self.stages.parse_scans }));
        }
        if media {
            request.push(json!({ "face": "media", "scans": self.stages.media_scans }));
        }
        for route in &ai {
            request.push(json!({ "face": "ai", "route": route }));
        }
        if request.is_empty() {
            // Nothing the server leases: the stages run on the control connection as before.
            return self.legacy();
        }
        let window_facts = match self.window_facts(parse).await {
            Ok(facts) => facts,
            Err(error) => return Outcome::Failed(TerminalError::of(&error)),
        };
        // The reservation exchange: ended by the query's end, or by the server.
        let exchange = self.closed.child_token();
        let grant = match super::data_lease::reserve(
            self.config(),
            request.clone(),
            self.num_gpus,
            None,
            &exchange,
        )
        .await
        {
            Ok(grant) => grant,
            Err(error) => return Outcome::Failed(TerminalError::of(&error)),
        };
        self.watch_exchange(exchange);
        let mut units = grant.units.into_iter();
        let mut granted = Granted {
            id: grant.id,
            notice: grant.notice,
            ai: HashMap::new(),
            unleased_ai: self
                .stages
                .ai
                .iter()
                .filter(|key| !ai.contains(key))
                .cloned()
                .collect(),
            parse_leased,
            documents: tokio::sync::OnceCell::new(),
            media: None,
        };
        if parse {
            let (count, lanes) = units.next().expect("a validated grant per stage");
            let stage = DocumentStage::start(
                self,
                &granted.id,
                count,
                lanes.unwrap_or(1),
                window_facts.documents.clone(),
            );
            let _ = granted.documents.set(Ok(stage));
        }
        if media {
            let (count, _) = units.next().expect("a validated grant per stage");
            granted.media = Some(MediaStage::start(
                self,
                &granted.id,
                count,
                window_facts.media,
            ));
        }
        for key in ai {
            let (count, _) = units.next().expect("a validated grant per stage");
            match StageDispatch::start(self, &granted.id, &key, count) {
                Ok(dispatch) => {
                    granted.ai.insert(key, dispatch);
                }
                Err(error) => return Outcome::Failed(TerminalError::of(&error)),
            }
        }
        Outcome::Granted(Arc::new(granted))
    }

    /// The server grants no reservations: the query's stages run as before.
    fn legacy(&self) -> Outcome {
        Outcome::Legacy
    }

    /// Whether the query's document scans need `parse`: a scan already missed the cache, or some
    /// scan's cache probe finds a source missing the cache's lookup hints (or has no probe). The
    /// probes read only listings and the cache catalog, never a source's content; a hint that
    /// passes here can still fail its content check, which [`Self::reserve_parse`] covers.
    async fn parse_needed(&self) -> bool {
        let missed = || self.document_missed.load(Ordering::Acquire);
        if missed() || self.stages.parse_probes.iter().any(Option::is_none) {
            return true;
        }
        let Some(execution) = self.execution.upgrade() else {
            return true;
        };
        let probes = self.stages.parse_probes.clone();
        let needed = crate::execution_boundary::run(move || {
            Ok(crate::query_cancel::with_current(&execution, || {
                probes.iter().flatten().any(|probe| probe.needed())
            }))
        })
        .await
        .unwrap_or(true);
        needed || missed()
    }

    /// Reserve `parse` for a query granted without it, whose document scan has missed the cache
    /// after all (a source whose lookup hint hit failed its content check): a second reservation
    /// exchange for `parse` alone, naming the query's reservation `extends` (so the server counts
    /// both as one query). Its lanes are leased under its own id. A refusal, or the exchange ending
    /// before the query, fails the query with the server's status.
    async fn reserve_parse(
        self: &Arc<Self>,
        extends: &str,
    ) -> Result<Arc<DocumentStage>, Box<TerminalError>> {
        let reserved = async {
            let facts = self.window_facts(true).await?;
            let exchange = self.closed.child_token();
            let stage = json!({ "face": "parse", "scans": self.stages.parse_scans });
            let grant = super::data_lease::reserve(
                self.config(),
                vec![stage],
                self.num_gpus,
                Some(extends),
                &exchange,
            )
            .await?;
            self.watch_exchange(exchange);
            if let Some(notice) = grant.notice {
                self.later_notices
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .push_back(notice);
            }
            let (count, lanes) = grant.units[0];
            Ok::<_, datafusion::common::DataFusionError>(DocumentStage::start(
                self,
                &grant.id,
                count,
                lanes.unwrap_or(1),
                facts.documents,
            ))
        };
        let result = tokio::select! {
            biased;
            _ = self.closed.cancelled() => Err(TerminalError::message(
                "the query ended before its document stage was reserved",
            )),
            result = reserved => result.map_err(|error| TerminalError::of(&error)),
        };
        if let Err(error) = &result {
            if let Some(execution) = self.execution.upgrade() {
                if !self.closed.is_cancelled() {
                    execution.fail_with(error.clone());
                }
            }
        }
        result.map_err(Box::new)
    }

    /// A reservation exchange the server ends mid-query ends every lease under it: the query
    /// fails with that, rather than with whatever its stages next meet.
    fn watch_exchange(&self, exchange: CancellationToken) {
        let (closed, execution) = (self.closed.clone(), self.execution.clone());
        self.handle.spawn(async move {
            exchange.cancelled().await;
            if !closed.is_cancelled() {
                if let Some(execution) = execution.upgrade() {
                    execution.fail_with(TerminalError::message(
                        "the GPU reservation ended during the query; run the query again",
                    ));
                }
                closed.cancel();
            }
        });
    }

    /// The control server's per-unit windows and document contract, read fresh: a unit's
    /// window is what one processing server admits, and every lane's contract must equal it.
    async fn window_facts(&self, documents: bool) -> DFResult<WindowFacts> {
        let config = self.config().clone();
        let execution = self.execution.clone();
        let body = crate::execution_boundary::run(move || {
            let upgraded = execution.upgrade();
            let body = config.raw_capabilities(upgraded.as_deref());
            drop(upgraded);
            body
        })
        .await?;
        let value: Value = serde_json::from_slice(&body)
            .map_err(|error| exec_datafusion_err!("invalid capabilities: {error}"))?;
        let media = value["limits"]["media_source_window"]
            .as_u64()
            .and_then(|window| usize::try_from(window).ok())
            .filter(|window| *window > 0)
            .unwrap_or(DEFAULT_MEDIA_SOURCE_WINDOW);
        let documents = if documents {
            Some(DocumentContract::of(&value).ok_or_else(|| {
                exec_datafusion_err!("invalid remote document source-concurrency limit")
            })?)
        } else {
            None
        };
        Ok(WindowFacts { media, documents })
    }

    /// The control server, with this execution's capabilities settled once reserved.
    pub(crate) fn config(&self) -> &RemoteConfig {
        self.settled.get().unwrap_or(&self.config)
    }

    pub(crate) fn handle(&self) -> &Handle {
        &self.handle
    }

    pub(crate) fn closed(&self) -> &CancellationToken {
        &self.closed
    }

    pub(crate) fn execution(&self) -> &Weak<QueryCancellation> {
        &self.execution
    }
}

struct WindowFacts {
    media: usize,
    documents: Option<DocumentContract>,
}

/// What every document lane's server must state as the control server does.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct DocumentContract {
    pub(crate) wire_version: Value,
    pub(crate) document_result_version: Value,
    pub(crate) max_file_bytes: Value,
    /// Documents one lane admits at once (`limits.document_source_window`).
    pub(crate) window: usize,
}

impl DocumentContract {
    pub(crate) fn of(capabilities: &Value) -> Option<Self> {
        let window = capabilities["limits"]["document_source_window"]
            .as_u64()
            .and_then(|window| usize::try_from(window).ok())
            .filter(|window| *window > 0)?;
        let features = capabilities["features"].as_array()?;
        let required = [
            "document_source_results",
            "parse_source_window",
            "parse_source_chunks",
        ];
        if !required
            .iter()
            .all(|feature| features.iter().any(|known| known == feature))
            || !capabilities["faces"]["sources"]
                .as_array()
                .is_some_and(|faces| faces.iter().any(|face| face == "document"))
        {
            return None;
        }
        Some(Self {
            wire_version: capabilities["wire_version"].clone(),
            document_result_version: capabilities["document_result_version"].clone(),
            max_file_bytes: capabilities["limits"]["max_file_bytes"].clone(),
            window,
        })
    }
}

/// One granted unit's lease, opened at the grant and shared by everything that uses the unit.
pub(crate) struct UnitLease<T> {
    outcome: watch::Receiver<Option<Result<Arc<T>, TerminalError>>>,
}

/// A granted unit's lease, which can end before its query does.
pub(crate) trait UnitEnd {
    /// Cancelled once the lease has ended (released, revoked, expired or lost).
    fn ended(&self) -> CancellationToken;
}

impl UnitEnd for MediaUnit {
    fn ended(&self) -> CancellationToken {
        MediaUnit::ended(self)
    }
}

impl UnitEnd for (RemoteConfig, super::data_lease::AiLease) {
    fn ended(&self) -> CancellationToken {
        self.1.ended()
    }
}

#[cfg(test)]
impl UnitEnd for () {
    fn ended(&self) -> CancellationToken {
        CancellationToken::new()
    }
}

/// How long a unit's ended lease waits before it fails the query, so an exchange that was running
/// on it reports the server's own reason (a revocation's) first.
const UNIT_END_GRACE: std::time::Duration = std::time::Duration::from_millis(500);

impl<T: UnitEnd + Send + Sync + 'static> UnitLease<T> {
    /// Open `open` on `reservation`'s runtime now. A failure fails the query: a granted unit is
    /// reserved, so there is no optional unit to skip. The query's end abandons the open. Once
    /// granted, the lease is watched until the query ends: a lease that ends first (revoked,
    /// expired, its server gone), idle or not, fails the query and ends the reservation, releasing
    /// every other unit.
    pub(crate) fn open(reservation: &Reservation, open: BoxFuture<'static, DFResult<T>>) -> Self {
        let (sender, outcome) = watch::channel(None);
        let closed = reservation.closed.clone();
        let execution = reservation.execution.clone();
        reservation.handle.spawn(async move {
            let opened = tokio::select! {
                biased;
                _ = closed.cancelled() => return,
                result = open => result,
            };
            let result = opened
                .map(Arc::new)
                .map_err(|error| TerminalError::of(&error));
            let ended = match &result {
                Ok(lease) => Some(lease.ended()),
                Err(error) => {
                    if !closed.is_cancelled() {
                        if let Some(execution) = execution.upgrade() {
                            execution.fail_with(error.clone());
                        }
                    }
                    None
                }
            };
            sender.send_replace(Some(result));
            let Some(ended) = ended else { return };
            tokio::select! {
                biased;
                _ = closed.cancelled() => return,
                _ = ended.cancelled() => {}
            }
            tokio::select! {
                biased;
                _ = closed.cancelled() => return,
                _ = tokio::time::sleep(UNIT_END_GRACE) => {}
            }
            if let Some(execution) = execution.upgrade() {
                execution.fail_with(TerminalError::message(
                    "a GPU unit's lease ended during the query; run the query again",
                ));
            }
            closed.cancel();
        });
        Self { outcome }
    }

    /// The unit's lease once granted; `None` if it failed (which failed the query) or the
    /// query ended first.
    pub(crate) async fn ready(&self) -> Option<Arc<T>> {
        let mut outcome = self.outcome.clone();
        let settled = outcome
            .wait_for(Option::is_some)
            .await
            .map(|settled| settled.clone());
        match settled {
            Ok(Some(Ok(lease))) => Some(lease),
            _ => None,
        }
    }
}

/// The media stage: one lease per granted unit and one FIFO queue of waiting sources. A source is
/// handed to a unit only when it can hold it within the unit's fair share, so no unit takes
/// sources another granted unit is about to need; a source then stays on that unit for its whole
/// life. src/flight/reservation.rs, "Media".
///
/// - **Share:** a unit holds at most `min(window, ceil(outstanding / units))` sources, where
///   `outstanding` counts the sources held and waiting and `units` the granted units (ready or
///   not: a granted unit's lease opens or fails the query). One unit therefore never takes a
///   burst meant for several, whichever lease turns ready first.
/// - **Choice:** the oldest waiting source goes to the ready unit holding the fewest sources
///   (the lowest-numbered on a tie).
/// - A source's slot is held with its [`Hold`] and returned when the hold drops (its exchange
///   ended), which hands the next waiting source out.
pub(crate) struct MediaStage {
    dispatch: Arc<MediaDispatch>,
}

struct MediaDispatch {
    state: std::sync::Mutex<MediaUnits>,
    /// Each unit's `media_source_window`.
    window: usize,
    /// When the stage started (its grant), for the diagnostics' times.
    started: std::time::Instant,
    closed: CancellationToken,
    execution: Weak<QueryCancellation>,
}

struct MediaUnits {
    waiting: std::collections::VecDeque<oneshot::Sender<DFResult<Hold>>>,
    /// Each granted unit's lease, once ready.
    ready: Vec<Option<Arc<MediaUnit>>>,
    /// Sources each unit holds now, and has been handed in all.
    held: Vec<usize>,
    handed: Vec<usize>,
    /// Lines for the query's debug log, taken on the thread that drains it.
    diagnostics: Vec<String>,
}

/// A source's slot on unit `unit`: returned to the stage when the source's hold drops.
struct MediaSlot {
    dispatch: Weak<MediaDispatch>,
    unit: usize,
}

impl Drop for MediaSlot {
    fn drop(&mut self) {
        if let Some(dispatch) = self.dispatch.upgrade() {
            dispatch.lock().held[self.unit] -= 1;
            dispatch.dispatch();
        }
    }
}

impl MediaStage {
    fn start(reservation: &Reservation, id: &str, units: usize, window: usize) -> Arc<Self> {
        let stage = Self::new(
            units,
            window,
            reservation.closed.clone(),
            reservation.execution.clone(),
        );
        for unit in 0..units {
            let config = reservation.config().clone();
            let closed = reservation.closed.child_token();
            let id = id.to_string();
            let lease = UnitLease::open(
                reservation,
                Box::pin(async move {
                    let reservation = UnitRef {
                        reservation: &id,
                        unit,
                    };
                    config.media_unit(closed, Some(reservation)).await
                }),
            );
            let dispatch = stage.dispatch.clone();
            let closed = reservation.closed.clone();
            reservation.handle.spawn(async move {
                if let Some(lease) = lease.ready().await {
                    dispatch.ready(unit, lease);
                }
                // The query's end drops the stage's hold on the unit (its lease and
                // connections), even while its reader is still referenced.
                closed.cancelled().await;
                dispatch.lock().ready[unit] = None;
            });
        }
        stage
    }

    fn new(
        units: usize,
        window: usize,
        closed: CancellationToken,
        execution: Weak<QueryCancellation>,
    ) -> Arc<Self> {
        Arc::new(Self {
            dispatch: Arc::new(MediaDispatch {
                state: std::sync::Mutex::new(MediaUnits {
                    waiting: std::collections::VecDeque::new(),
                    ready: vec![None; units],
                    held: vec![0; units],
                    handed: vec![0; units],
                    diagnostics: Vec::new(),
                }),
                window,
                started: std::time::Instant::now(),
                closed,
                execution,
            }),
        })
    }

    /// The stage's source window: the sum of its granted units' windows. Sources beyond the
    /// ready units' shares wait for the others, which every granted unit becomes or fails the
    /// query.
    fn window(&self) -> usize {
        self.dispatch
            .window
            .saturating_mul(self.dispatch.lock().ready.len())
    }

    /// The stage's granted units.
    fn units(&self) -> usize {
        self.dispatch.lock().ready.len()
    }

    /// A hold on a unit that can take the source within its share, in arrival order.
    async fn hold(&self) -> DFResult<Hold> {
        let dispatch = &self.dispatch;
        if dispatch.closed.is_cancelled() {
            return Err(dispatch.ended());
        }
        let (sender, hold) = oneshot::channel();
        dispatch.lock().waiting.push_back(sender);
        dispatch.dispatch();
        tokio::select! {
            biased;
            _ = dispatch.closed.cancelled() => Err(dispatch.ended()),
            hold = hold => hold.map_err(|_| dispatch.ended())?,
        }
    }

    /// The stage's debug lines so far: each unit's readiness, then, once `finished`, how many
    /// sources each unit was handed.
    fn take_diagnostics(&self, finished: bool) -> Vec<String> {
        let mut state = self.dispatch.lock();
        let mut lines = std::mem::take(&mut state.diagnostics);
        if finished && state.handed.iter().any(|handed| *handed > 0) {
            lines.push(format!(
                "sources handed to each media unit: {:?}",
                state.handed
            ));
            state.handed.iter_mut().for_each(|handed| *handed = 0);
        }
        lines
    }
}

impl MediaDispatch {
    fn lock(&self) -> std::sync::MutexGuard<'_, MediaUnits> {
        self.state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
    }

    /// Unit `unit`'s lease is granted: it takes waiting sources from now on.
    fn ready(self: &Arc<Self>, unit: usize, lease: Arc<MediaUnit>) {
        {
            let mut state = self.lock();
            let units = state.ready.len();
            state.ready[unit] = Some(lease);
            let waiting = state.waiting.len();
            let line = format!(
                "media unit {} of {units} ready {:.3} s after the grant, with {waiting} sources waiting",
                unit + 1,
                self.started.elapsed().as_secs_f64(),
            );
            state.diagnostics.push(line);
        }
        self.dispatch();
    }

    /// Hand waiting sources to units while one can take the oldest within its share. Sends
    /// outside the lock: a hold whose source stopped waiting drops its slot, which dispatches.
    fn dispatch(self: &Arc<Self>) {
        loop {
            let (waiter, handed) = {
                let mut state = self.lock();
                state.waiting.retain(|waiter| !waiter.is_closed());
                let Some(unit) = state.next_unit(self.window) else {
                    return;
                };
                let Some(waiter) = state.waiting.pop_front() else {
                    return;
                };
                let lease = state.ready[unit].clone().expect("a ready unit");
                if lease.ended().is_cancelled() {
                    // The unit's lease ended mid-query: one unit failing fails the query.
                    state.ready[unit] = None;
                    drop(state);
                    self.lease_ended(waiter);
                    continue;
                }
                state.held[unit] += 1;
                state.handed[unit] += 1;
                let slot = MediaSlot {
                    dispatch: Arc::downgrade(self),
                    unit,
                };
                (waiter, (lease, slot))
            };
            let (lease, slot) = handed;
            match lease.hold(Some(Box::new(slot))) {
                Some(hold) => {
                    // A source that stopped waiting drops the hold, and with it the slot.
                    let _ = waiter.send(Ok(hold));
                }
                // The lease ended just now (the refused hold dropped its slot).
                None => self.lease_ended(waiter),
            }
        }
    }

    /// A unit's lease ended mid-query: one unit failing fails the query.
    fn lease_ended(&self, waiter: oneshot::Sender<DFResult<Hold>>) {
        let error = TerminalError::message(
            "a media unit's data lease ended during the query; run the query again",
        );
        if let Some(execution) = self.execution.upgrade() {
            execution.fail_with(error.clone());
        }
        let _ = waiter.send(Err(error.to_datafusion()));
    }

    fn ended(&self) -> datafusion::common::DataFusionError {
        match self.execution.upgrade() {
            Some(execution) if execution.is_cancelled() => execution.execution_error(),
            _ => exec_datafusion_err!("the query's media stage ended"),
        }
    }
}

impl MediaUnits {
    /// The ready unit to hand the oldest waiting source to, if any can take it within its share.
    fn next_unit(&self, window: usize) -> Option<usize> {
        if self.waiting.is_empty() {
            return None;
        }
        let outstanding = self.held.iter().sum::<usize>() + self.waiting.len();
        let share = outstanding.div_ceil(self.ready.len().max(1)).min(window);
        (0..self.ready.len())
            .filter(|&unit| self.ready[unit].is_some() && self.held[unit] < share)
            .min_by_key(|&unit| self.held[unit])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::FutureExt;

    fn config() -> RemoteConfig {
        RemoteConfig::resolve(Some("grpc://127.0.0.1:1".into()), None)
            .unwrap()
            .unwrap()
    }

    fn stages(ai: &[&str]) -> StageSet {
        StageSet {
            ai: ai.iter().map(|route| route.to_string()).collect(),
            parse_scans: 0,
            parse_probes: Vec::new(),
            media_scans: 0,
        }
    }

    /// A reservation already granted with no AI dispatch, so no unit or server is involved.
    fn granted(
        execution: &Arc<QueryCancellation>,
        planned: StageSet,
        unleased: &[&str],
        notice: Option<&str>,
    ) -> Arc<Reservation> {
        let reservation =
            Reservation::new(config(), planned, Some(2), Handle::current(), execution);
        reservation.started.store(true, Ordering::Release);
        reservation
            .outcome
            .send_replace(Some(Outcome::Granted(Arc::new(Granted {
                id: "r".into(),
                notice: notice.map(str::to_string),
                ai: HashMap::new(),
                unleased_ai: stages(unleased).ai,
                parse_leased: false,
                documents: tokio::sync::OnceCell::new(),
                media: None,
            }))));
        reservation
    }

    #[tokio::test]
    async fn work_on_a_stage_the_plan_did_not_record_fails_the_query() {
        let execution = Arc::new(QueryCancellation::new(false));
        let reservation = granted(&execution, stages(&["infer"]), &[], None);
        let error = match reservation.ai_route("embed").await {
            Err(error) => error.to_string(),
            Ok(_) => panic!("an unreserved stage was dispatched"),
        };
        assert!(error.contains("stage not reserved"), "{error}");
        assert!(execution.is_cancelled(), "the query did not fail");
        assert!(execution
            .execution_error()
            .to_string()
            .contains("stage not reserved"));
        // Document and media work the plan did not record fail the same way.
        let execution = Arc::new(QueryCancellation::new(false));
        let reservation = granted(&execution, stages(&[]), &[], None);
        assert!(reservation.document_stage().await.is_err());
        assert!(execution.is_cancelled());
        let execution = Arc::new(QueryCancellation::new(false));
        let reservation = granted(&execution, stages(&[]), &[], None);
        assert!(reservation.media_hold().await.is_err());
        assert!(execution.is_cancelled());
    }

    #[tokio::test]
    async fn a_stage_the_server_does_not_lease_runs_as_before() {
        let execution = Arc::new(QueryCancellation::new(false));
        let reservation = granted(&execution, stages(&["infer"]), &["infer"], None);
        assert!(matches!(
            reservation.ai_route("infer").await,
            Ok(AiRoute::Legacy)
        ));
        assert!(!execution.is_cancelled());
    }

    #[tokio::test]
    async fn a_grants_notice_is_taken_once() {
        let execution = Arc::new(QueryCancellation::new(false));
        let reservation = granted(&execution, stages(&[]), &[], Some("infer got 1 of 2 GPUs"));
        assert_eq!(
            reservation.take_notice().as_deref(),
            Some("infer got 1 of 2 GPUs")
        );
        assert_eq!(reservation.take_notice(), None);
        assert_eq!(
            reservation.take_ignored_num_gpus(),
            None,
            "granted, not ignored"
        );
    }

    #[tokio::test]
    async fn an_ignored_num_gpus_is_reported_once() {
        let execution = Arc::new(QueryCancellation::new(false));
        let reservation = Reservation::new(
            config(),
            stages(&[]),
            Some(3),
            Handle::current(),
            &execution,
        );
        reservation.started.store(true, Ordering::Release);
        reservation.outcome.send_replace(Some(Outcome::Legacy));
        assert_eq!(reservation.take_ignored_num_gpus(), Some(3));
        assert_eq!(reservation.take_ignored_num_gpus(), None);
    }

    #[tokio::test]
    async fn a_failed_unit_lease_fails_the_query_and_the_querys_end_abandons_an_open() {
        let execution = Arc::new(QueryCancellation::new(false));
        let reservation =
            Reservation::new(config(), stages(&[]), None, Handle::current(), &execution);
        let failed: UnitLease<()> = UnitLease::open(
            &reservation,
            async { Err(exec_datafusion_err!("unit 1 could not start")) }.boxed(),
        );
        assert!(failed.ready().await.is_none());
        assert!(execution.is_cancelled());
        assert!(execution
            .execution_error()
            .to_string()
            .contains("unit 1 could not start"));
        let execution = Arc::new(QueryCancellation::new(false));
        let reservation =
            Reservation::new(config(), stages(&[]), None, Handle::current(), &execution);
        let pending: UnitLease<()> =
            UnitLease::open(&reservation, futures::future::pending().boxed());
        reservation.close();
        assert!(pending.ready().await.is_none());
        assert!(
            !execution.is_cancelled(),
            "ending the query is not a failure"
        );
    }

    struct Ends(CancellationToken);

    impl UnitEnd for Ends {
        fn ended(&self) -> CancellationToken {
            self.0.clone()
        }
    }

    #[tokio::test]
    async fn an_idle_unit_whose_lease_ends_fails_the_query_and_ends_the_reservation() {
        let execution = Arc::new(QueryCancellation::new(false));
        let reservation =
            Reservation::new(config(), stages(&[]), None, Handle::current(), &execution);
        let ends = CancellationToken::new();
        let token = ends.clone();
        let unit: UnitLease<Ends> =
            UnitLease::open(&reservation, async move { Ok(Ends(token)) }.boxed());
        assert!(unit.ready().await.is_some());
        assert!(!execution.is_cancelled());
        // No row ever reaches the unit: it is idle when its lease ends.
        ends.cancel();
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            reservation.closed().cancelled(),
        )
        .await
        .expect("the reservation ended");
        assert!(execution.is_cancelled());
        assert!(execution
            .execution_error()
            .to_string()
            .contains("lease ended during the query"));
        // The query's own end is not a unit's loss.
        let execution = Arc::new(QueryCancellation::new(false));
        let reservation =
            Reservation::new(config(), stages(&[]), None, Handle::current(), &execution);
        let ends = reservation.closed().child_token();
        let token = ends.clone();
        let unit: UnitLease<Ends> =
            UnitLease::open(&reservation, async move { Ok(Ends(token)) }.boxed());
        assert!(unit.ready().await.is_some());
        reservation.close();
        tokio::time::sleep(UNIT_END_GRACE * 2).await;
        assert!(!execution.is_cancelled());
    }

    #[tokio::test]
    async fn closing_the_query_closes_its_reservation() {
        let execution = Arc::new(QueryCancellation::new(false));
        let reservation =
            Reservation::new(config(), stages(&[]), None, Handle::current(), &execution);
        execution.record_reservation(reservation.clone());
        assert!(!reservation.closed().is_cancelled());
        execution.close_leases();
        assert!(reservation.closed().is_cancelled());
        assert!(!execution.is_cancelled());
        // A reservation recorded after its query stopped ends at once.
        let execution = Arc::new(QueryCancellation::new(false));
        execution.cancel();
        let reservation =
            Reservation::new(config(), stages(&[]), None, Handle::current(), &execution);
        execution.record_reservation(reservation.clone());
        assert!(reservation.closed().is_cancelled());
    }

    // Media dispatch.

    fn media_stage(units: usize, window: usize) -> (Arc<QueryCancellation>, Arc<MediaStage>) {
        let execution = Arc::new(QueryCancellation::new(false));
        let stage = MediaStage::new(
            units,
            window,
            execution.stop_signal().child_token(),
            Arc::downgrade(&execution),
        );
        (execution, stage)
    }

    fn ready(stage: &MediaStage, unit: usize) -> Arc<MediaUnit> {
        let lease = Arc::new(super::super::data_lease::test_media_unit());
        stage.dispatch.ready(unit, lease.clone());
        lease
    }

    fn held(stage: &MediaStage) -> Vec<usize> {
        stage.dispatch.lock().held.clone()
    }

    fn waiting(stage: &MediaStage) -> usize {
        stage.dispatch.lock().waiting.len()
    }

    /// Ask for `count` holds at once; each task keeps its hold until `release` fires.
    fn ask(
        stage: &Arc<MediaStage>,
        count: usize,
        release: &CancellationToken,
    ) -> Vec<tokio::task::JoinHandle<DFResult<()>>> {
        (0..count)
            .map(|_| {
                let (stage, release) = (stage.clone(), release.clone());
                tokio::spawn(async move {
                    let hold = stage.hold().await?;
                    release.cancelled().await;
                    drop(hold);
                    Ok(())
                })
            })
            .collect()
    }

    async fn settle() {
        for _ in 0..20 {
            tokio::task::yield_now().await;
        }
    }

    #[tokio::test]
    async fn the_first_ready_unit_takes_only_its_share_of_a_burst() {
        // The qualification's failure: one unit's lease turned ready first and its 64 slots took
        // the client's whole burst of 64; nothing moved when the second turned ready.
        let (_execution, stage) = media_stage(2, 64);
        let release = CancellationToken::new();
        ready(&stage, 0);
        let tasks = ask(&stage, 64, &release);
        settle().await;
        assert_eq!(held(&stage), [32, 0]);
        assert_eq!(waiting(&stage), 32);
        ready(&stage, 1);
        settle().await;
        assert_eq!(held(&stage), [32, 32]);
        assert_eq!(waiting(&stage), 0);
        release.cancel();
        for task in tasks {
            task.await.unwrap().unwrap();
        }
        assert_eq!(held(&stage), [0, 0]);
        let lines = stage.take_diagnostics(true);
        assert_eq!(lines.len(), 3, "{lines:?}");
        assert!(lines[0].starts_with("media unit 1 of 2 ready"), "{lines:?}");
        assert!(lines[0].ends_with("with 0 sources waiting"), "{lines:?}");
        assert!(lines[1].ends_with("with 32 sources waiting"), "{lines:?}");
        assert_eq!(lines[2], "sources handed to each media unit: [32, 32]");
        assert!(
            stage.take_diagnostics(true).is_empty(),
            "the counts are reported once"
        );
    }

    #[tokio::test]
    async fn a_lone_unit_takes_up_to_its_window_and_a_returned_slot_takes_the_next() {
        let (_execution, stage) = media_stage(1, 2);
        ready(&stage, 0);
        let first = CancellationToken::new();
        let early = ask(&stage, 2, &first);
        settle().await;
        let later = CancellationToken::new();
        let late = ask(&stage, 1, &later);
        settle().await;
        assert_eq!((held(&stage), waiting(&stage)), (vec![2], 1));
        first.cancel();
        for task in early {
            task.await.unwrap().unwrap();
        }
        settle().await;
        assert_eq!((held(&stage), waiting(&stage)), (vec![1], 0));
        later.cancel();
        for task in late {
            task.await.unwrap().unwrap();
        }
    }

    #[tokio::test]
    async fn a_waiting_source_goes_to_the_unit_holding_fewest() {
        let (_execution, stage) = media_stage(2, 8);
        ready(&stage, 0);
        ready(&stage, 1);
        // Two each; two return; three more over five outstanding: shares of three.
        let first = CancellationToken::new();
        let a = ask(&stage, 2, &first);
        settle().await;
        let rest = CancellationToken::new();
        let b = ask(&stage, 2, &rest);
        settle().await;
        assert_eq!(held(&stage), [2, 2]);
        first.cancel();
        for task in a {
            task.await.unwrap().unwrap();
        }
        settle().await;
        let c = ask(&stage, 3, &rest);
        settle().await;
        // Five outstanding over two units: shares of three, the fewest-held unit first.
        let now = held(&stage);
        assert_eq!(now.iter().sum::<usize>(), 5);
        assert!(now.iter().all(|held| *held <= 3), "{now:?}");
        rest.cancel();
        for task in b.into_iter().chain(c) {
            task.await.unwrap().unwrap();
        }
    }

    #[tokio::test]
    async fn a_source_that_stops_waiting_takes_no_slot() {
        let (_execution, stage) = media_stage(2, 4);
        let waiter = {
            let stage = stage.clone();
            tokio::spawn(async move { stage.hold().await.map(drop) })
        };
        settle().await;
        assert_eq!(waiting(&stage), 1);
        waiter.abort();
        let _ = waiter.await;
        ready(&stage, 0);
        settle().await;
        assert_eq!((held(&stage), waiting(&stage)), (vec![0, 0], 0));
        assert!(stage.take_diagnostics(true)[1..].is_empty());
    }

    #[tokio::test]
    async fn a_ready_unit_whose_lease_ended_fails_the_query() {
        let (execution, stage) = media_stage(2, 4);
        let lease = ready(&stage, 0);
        lease.ended().cancel();
        let error = stage.hold().await.map(drop).unwrap_err().to_string();
        assert!(
            error.contains("lease ended during the query") || execution.is_cancelled(),
            "{error}"
        );
        assert!(execution.is_cancelled());
    }
}
