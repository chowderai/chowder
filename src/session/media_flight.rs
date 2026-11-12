//! Python control-plane access to shared native Flight transport.
//! SQL sessions lend their runtime; standalone connections own a SafeRuntime.
//! Neither path adds a source scheduler or a result-cache owner.
use super::lifecycle::SafeRuntime;
use crate::flight::{
    media_client::{MediaClient, MediaCredits, MediaEvent, MediaSource},
    ParseSources, RemoteConfig, SharedSources,
};
use crate::source_io::python::{ByteSourceHandle, SourceDigestHandle};
use arrow_flight::{error::FlightError, Action};
use futures::TryStreamExt;
use pyo3::{
    exceptions::{PyRuntimeError, PyStopIteration},
    prelude::*,
    types::PyBytes,
};
use pyo3_arrow::{PyRecordBatch, PySchema};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Weak,
};
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

fn error<E: std::fmt::Display + 'static>(value: E) -> PyErr {
    // A remote refusal keeps its structure: one typed error with the server's message.
    if let Some(remote) = crate::flight::remote_status::find_remote_status_in(&value) {
        return super::error::remote_status_pyerr(
            super::error::SqlErrorPhase::Execution,
            &remote,
            value.to_string(),
        );
    }
    PyRuntimeError::new_err(value.to_string())
}

/// This source is starting real remote work for its execution (a document lane lease or a
/// media exchange): open the execution's registered AI leases at the same time, so their
/// processing servers start alongside this one.
fn trigger_execution_leases(py: Python<'_>) -> PyResult<()> {
    if let Some(execution) = crate::source_stop::current_execution(py)? {
        execution.trigger_leases();
    }
    Ok(())
}

/// Cache-free owner for server-to-server document forwarding. SQL sessions
/// continue to borrow the same transport implementation from their runtime.
#[pyclass(frozen, name = "_NativeFlightConnection", module = "chowder._native")]
pub(crate) struct NativeFlightConnection {
    transport: MediaFlightTransport,
    stop: CancellationToken,
    streams: std::sync::Mutex<Vec<Weak<ParseExchangeState>>>,
    calls: tokio::sync::RwLock<()>,
}

#[pymethods]
impl NativeFlightConnection {
    /// Without pinned trust, `token` is an account credential (`<account key>` or
    /// `<account key>.<front-door credential>`) for a server's control endpoint. `ca_pem` and
    /// `server_name` (both or neither) instead state a data lease grant's direct endpoint: trust
    /// is pinned to that one identity and `token` is the grant's bearer, sent unchanged.
    #[new]
    #[pyo3(signature = (location, token=None, *, ca_pem=None, server_name=None))]
    fn connect(
        location: String,
        token: Option<String>,
        ca_pem: Option<String>,
        server_name: Option<String>,
    ) -> PyResult<Self> {
        if location.trim().is_empty() {
            return Err(error("Flight connection requires an explicit location"));
        }
        let config = match (ca_pem, server_name) {
            // A malformed credential is a configuration error.
            (None, None) => RemoteConfig::resolve(Some(location), token)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
                .ok_or_else(|| error("Flight connection requires a location"))?,
            (Some(ca_pem), Some(server_name)) => {
                RemoteConfig::for_lease(&location, token.as_deref().unwrap_or_default())
                    .ok_or_else(|| error("Flight connection requires a location"))?
                    .with_pinned_trust(ca_pem, server_name)
                    .map_err(error)?
            }
            _ => return Err(error("pinned trust needs both ca_pem and server_name")),
        };
        Ok(Self {
            transport: MediaFlightTransport::new(config, SafeRuntime::shared()?),
            stop: CancellationToken::new(),
            streams: std::sync::Mutex::new(Vec::new()),
            calls: tokio::sync::RwLock::new(()),
        })
    }

    fn capabilities(&self, py: Python<'_>) -> PyResult<String> {
        let _call = py.detach(|| self.transport.runtime.block_on(self.calls.read()));
        self.transport.capabilities_with_stop(py, &self.stop, None)
    }

    /// Bounded read-only readiness for scale-to-zero peers. Never retries uploads.
    fn wait_ready(&self, py: Python<'_>, timeout_s: f64) -> PyResult<String> {
        let timeout = std::time::Duration::try_from_secs_f64(timeout_s)
            .map_err(|_| pyo3::exceptions::PyValueError::new_err("invalid readiness timeout"))?;
        let _call = py.detach(|| self.transport.runtime.block_on(self.calls.read()));
        self.transport
            .capabilities_with_stop(py, &self.stop, Some(timeout))
    }

    /// Open one parse exchange; the caller sends its sources while it runs (see
    /// `ParseFlightExchange::send_source`) and ends them with `finish_sources`.
    fn parse(
        &self,
        py: Python<'_>,
        command: String,
        schema: PySchema,
    ) -> PyResult<ParseFlightExchange> {
        let _call = py.detach(|| self.transport.runtime.block_on(self.calls.read()));
        let exchange = self
            .transport
            .parse_with_stop(py, command, schema, self.stop.clone())?;
        self.retain(&exchange);
        Ok(exchange)
    }

    fn close(&self, py: Python<'_>) {
        self.stop.cancel();
        py.detach(|| {
            self.transport.runtime.block_on(async {
                // Cancellation wakes active calls before waiting for admission to
                // drain, so a stalled upload cannot hold this barrier indefinitely.
                let _calls = self.calls.write().await;
                let streams: Vec<_> = self
                    .streams
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .drain(..)
                    .filter_map(|stream| stream.upgrade())
                    .collect();
                for stream in streams {
                    stream.retire().await;
                }
            })
        });
    }
}

impl NativeFlightConnection {
    /// Close retires every exchange this connection opened, even one Python still holds.
    fn retain(&self, exchange: &ParseFlightExchange) {
        let mut streams = self.streams.lock().unwrap_or_else(|e| e.into_inner());
        streams.retain(|stream| stream.strong_count() > 0);
        streams.push(Arc::downgrade(&exchange.state));
    }
}

impl Drop for NativeFlightConnection {
    fn drop(&mut self) {
        self.stop.cancel();
    }
}

#[pyclass(frozen, name = "_MediaFlightTransport", module = "chowder._native")]
pub(crate) struct MediaFlightTransport {
    config: RemoteConfig,
    runtime: Arc<SafeRuntime>,
}

impl MediaFlightTransport {
    fn parse_with_stop(
        &self,
        py: Python<'_>,
        command: String,
        schema: PySchema,
        connection_stop: CancellationToken,
    ) -> PyResult<ParseFlightExchange> {
        // One staged source ahead of the lanes' grants; the rest wait with their sender.
        let (sender, receiver) = tokio::sync::mpsc::channel(1);
        let shared = SharedSources::new(receiver);
        let lanes = Arc::new(LaneAccounting {
            shared: shared.clone(),
            sent: std::sync::atomic::AtomicUsize::new(0),
            finished: CancellationToken::new(),
        });
        let taken = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sources = ParseSources(shared, taken.clone());
        let schema = schema.into_inner();
        let command: serde_json::Value = serde_json::from_str(&command).map_err(error)?;
        let stop = crate::source_stop::current_signal(py)?
            .map_or_else(CancellationToken::new, |parent| parent.child_token());
        let stream = py.detach(|| {
            self.runtime.block_on(async {
                tokio::select! { biased;
                    _ = connection_stop.cancelled() => Err(error("Flight connection closed")),
                    _ = stop.cancelled() => Err(error("parse exchange cancelled")),
                    result = crate::flight::open_sources_exchange(
                        self.config.clone(), command.clone(), sources, schema.clone(),
                    ) => result.map_err(error),
                }
            })
        })?;
        Ok(ParseFlightExchange {
            state: Arc::new(ParseExchangeState::new(
                [lanes.until_idle(stream, taken)],
                crate::flight::document_stage::LaneFeed::closed(),
                stop,
                connection_stop,
                self.runtime.clone(),
            )),
            feed: Feed::Lane {
                sources: std::sync::Mutex::new(Some(sender)),
                lanes,
                command,
                schema,
            },
        })
    }

    /// The current execution's GPU reservation, if it has one.
    fn reservation(
        &self,
        py: Python<'_>,
    ) -> PyResult<Option<Arc<crate::flight::reservation::Reservation>>> {
        Ok(
            crate::source_stop::current_execution(py)?
                .and_then(|execution| execution.reservation()),
        )
    }

    /// Fresh metadata over the session channel, including terminal status validation.
    /// Deliberately not the memoized, reduced AI planning capability view.
    fn capabilities_with_stop(
        &self,
        py: Python<'_>,
        connection_stop: &CancellationToken,
        readiness_timeout: Option<std::time::Duration>,
    ) -> PyResult<String> {
        let stop = crate::source_stop::current_signal(py)?.unwrap_or_default();
        // Only a transport signal before any response is "starting" (a front end's HTTP
        // 502/503/504 without a gRPC status, a refused or reset connection; a status the
        // server sent, Unavailable included, is final), and it is waited out within the
        // readiness budget whenever it arrives: also just after the endpoint was reached, when
        // a serverless front end can still answer 503 while the replica it routes to
        // registers (measured on a serverless deployment: a cold documents unit's first
        // concurrent exchanges got 503s in the second after another request reached it). A stalled or
        // failing server keeps its ten-second bound per attempt. `wait_for_start` marks the
        // up-front wait for a quiet endpoint that may have scaled to zero (the same rule as
        // `RemoteConfig`): only that wait is shared across one query.
        let attempt_bound = std::time::Duration::from_secs(10);
        let wait_for_start = readiness_timeout.is_some() || !self.config.recently_reached();
        let total = readiness_timeout.unwrap_or_else(crate::flight::ready_budget);
        // An explicit readiness wait keeps bounding each attempt by its whole timeout.
        let per_attempt = readiness_timeout.unwrap_or(attempt_bound);
        // A wait that already failed earlier in this query (for example while planning a
        // count) answers this one too: one query waits for a starting endpoint once.
        let execution = crate::source_stop::current_execution(py)?.map(|e| e.execution_id());
        if wait_for_start {
            if let Some(failure) = execution.and_then(|id| self.config.failed_wait_for(id)) {
                return Err(error(failure));
            }
        }
        // The last "starting" answer, so a budget that runs out says why.
        let last_starting = std::sync::Mutex::new(None::<String>);
        let outcome = py.detach(|| {
            self.runtime.block_on(async {
                tokio::select! {
                    biased;
                    _ = connection_stop.cancelled() => Err(error("Flight connection closed")),
                    _ = stop.cancelled() => Err(error("media capability discovery cancelled")),
                    result = tokio::time::timeout(total, async {
                        loop {
                            match tokio::time::timeout(per_attempt, self.capabilities_once()).await {
                                Err(_) => return Err(error("media capability discovery timed out")),
                                Ok(Err((failure, true))) => {
                                    *last_starting.lock().unwrap_or_else(|e| e.into_inner()) =
                                        Some(failure.to_string());
                                    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                                }
                                Ok(Ok(body)) => {
                                    self.config.mark_reached();
                                    return Ok(body);
                                }
                                Ok(Err((failure, _))) => {
                                    return Err(error(crate::flight::remote_status::flight_error(
                                        "media capability discovery failed",
                                        failure,
                                    )))
                                }
                            }
                        }
                    }) => result.map_err(|_| {
                        match last_starting.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
                            Some(last) => error(format!(
                                "timed out waiting for the remote endpoint to start ({}s): {last}",
                                total.as_secs()
                            )),
                            None => error("media capability discovery timed out"),
                        }
                    })?,
                }
            })
        });
        // The transport-level starting signal persisted without a server gRPC response for the whole budget (not a stall, not cancelled):
        // the rest of this query reuses the failure instead of waiting again.
        let last = last_starting
            .into_inner()
            .unwrap_or_else(|e| e.into_inner());
        if let (Err(failure), Some(_)) = (&outcome, &last) {
            if !stop.is_cancelled() && !connection_stop.is_cancelled() {
                let remote = super::error::remote_status_of(py, failure);
                self.config.record_failed_wait(
                    execution,
                    crate::flight::remote_status::TerminalError {
                        message: failure.to_string(),
                        remote,
                    },
                );
            }
        }
        outcome
    }

    /// One capability request. The failure's flag is true only when the endpoint is
    /// starting: a transport signal before any response message (a front end's HTTP 503
    /// without a gRPC status, a refused or reset connection). A status the server sent,
    /// Unavailable included, and anything after a response message, is the server's answer.
    async fn capabilities_once(&self) -> Result<String, (FlightError, bool)> {
        let answered = |failure: FlightError| (failure, false);
        let channel = self
            .config
            .channel()
            .await
            .map_err(|error| answered(FlightError::ExternalError(Box::new(error))))?;
        let metadata = self
            .config
            .authorization_metadata()
            .map_err(|error| answered(FlightError::ExternalError(Box::new(error))))?;
        let mut client = arrow_flight::flight_service_client::FlightServiceClient::new(
            crate::flight::http_status::HttpStatusChannel(channel),
        )
        .max_decoding_message_size(usize::MAX);
        let mut request = tonic::Request::new(Action {
            r#type: "server_capabilities".into(),
            body: Default::default(),
        });
        *request.metadata_mut() = metadata;
        let mut results = match client.do_action(request).await {
            Ok(response) => response.into_inner(),
            Err(status) => {
                let starting = crate::flight::remote_status::is_starting(&status);
                return Err((FlightError::Tonic(Box::new(status)), starting));
            }
        };
        let before_answer = |status: tonic::Status| {
            let starting = crate::flight::remote_status::is_starting(&status);
            (FlightError::Tonic(Box::new(status)), starting)
        };
        let status = |status: tonic::Status| answered(FlightError::Tonic(Box::new(status)));
        let body = results
            .try_next()
            .await
            .map_err(before_answer)?
            .ok_or_else(|| {
                answered(FlightError::protocol(
                    "invalid media capabilities response count",
                ))
            })?;
        if results.try_next().await.map_err(status)?.is_some() {
            return Err(answered(FlightError::protocol(
                "invalid media capabilities response count",
            )));
        }
        let capabilities = String::from_utf8(body.body.to_vec())
            .map_err(|error| answered(FlightError::DecodeError(error.to_string())))?;
        self.config.plan_media(&capabilities);
        Ok(capabilities)
    }
}

#[pymethods]
impl MediaFlightTransport {
    /// Plan-time count probes reuse the existing synchronous capability snapshot.
    /// A readiness wait here belongs to the current query, so its scan does not wait again.
    #[getter]
    fn max_file_bytes(&self, py: Python<'_>) -> PyResult<Option<u64>> {
        let execution = crate::source_stop::current_execution(py)?;
        Ok(py.detach(|| {
            self.config
                .capabilities_in(execution.as_deref())
                .max_file_bytes
        }))
    }

    fn parse(
        &self,
        py: Python<'_>,
        command: String,
        schema: PySchema,
    ) -> PyResult<ParseFlightExchange> {
        self.parse_with_stop(py, command, schema, CancellationToken::new())
    }

    fn capabilities(&self, py: Python<'_>) -> PyResult<String> {
        self.capabilities_with_stop(py, &CancellationToken::new(), None)
    }

    /// Hold the current query reservation/unit or query lease and read the processing server's media facts
    /// (`media_revision`, `media_result_identity`). Leases if none is held, which
    /// starts the processing server. Without a query, use a standalone hold. Until the hold
    /// closes, media exchanges for that held identity use this lease, so the facts stay true
    /// through cache lookup and execution.
    fn media_lease(&self, py: Python<'_>) -> PyResult<MediaLeaseHold> {
        let stop = crate::source_stop::current_signal(py)?.unwrap_or_default();
        // A query's sources hold its media leases: one of its reservation's media units (the
        // first with a free source slot), or the query's one media lease outside a reservation.
        // A lease is held for no longer than its query.
        let execution = crate::source_stop::current_execution(py)?;
        let reservation = execution
            .as_ref()
            .and_then(|execution| execution.reservation());
        let hold = py.detach(|| {
            self.runtime.block_on(async {
                let held = async {
                    if let Some(reservation) = &reservation {
                        if let Some(hold) = reservation.media_hold().await? {
                            return Ok(hold);
                        }
                    }
                    self.config
                        .media_hold(
                            execution
                                .as_deref()
                                .map(|execution| execution.media_lease()),
                        )
                        .await
                };
                tokio::select! {
                    biased;
                    _ = stop.cancelled() => Err(error("media lease cancelled")),
                    hold = held => hold.map_err(error),
                }
            })
        })?;
        Ok(MediaLeaseHold {
            facts: serde_json::json!({
                "media_revision": hold.facts.media_revision,
                "media_result_identity": hold.facts.media_result_identity,
            })
            .to_string(),
            hold: std::sync::Mutex::new(Some(hold)),
        })
    }

    /// Open a scan on the current query's document stage (its reservation's lanes), or `None` to
    /// parse as before the reservation (`parse` on this server, or a leased first lane). Its
    /// first call is the query's first real document work: it waits for the reservation.
    fn document_scan(
        &self,
        py: Python<'_>,
        command: String,
        schema: PySchema,
    ) -> PyResult<Option<ParseFlightExchange>> {
        let Some(reservation) = self.reservation(py)? else {
            return Ok(None);
        };
        let stop = crate::source_stop::current_signal(py)?
            .map_or_else(CancellationToken::new, |parent| parent.child_token());
        let stage = py.detach(|| {
            self.runtime.block_on(async {
                tokio::select! { biased;
                    _ = stop.cancelled() => Err(error("parse exchange cancelled")),
                    stage = reservation.document_stage() => stage.map_err(error),
                }
            })
        })?;
        let Some(stage) = stage else {
            return Ok(None);
        };
        let command: serde_json::Value = serde_json::from_str(&command).map_err(error)?;
        let scan = stage.scan(command, schema.into_inner(), stop.clone());
        Ok(Some(ParseFlightExchange {
            state: Arc::new(ParseExchangeState::new(
                std::iter::empty(),
                scan.feed(),
                stop,
                CancellationToken::new(),
                self.runtime.clone(),
            )),
            feed: Feed::Stage { stage, scan },
        }))
    }

    /// The current query's media source window on its stage (the sum of its granted units'
    /// windows), once its reservation is granted; `None` otherwise. Never waits.
    fn media_window(&self, py: Python<'_>) -> PyResult<Option<usize>> {
        Ok(self
            .reservation(py)?
            .and_then(|reservation| reservation.media_window()))
    }

    /// The current query's granted media units, once its reservation is granted; `None`
    /// otherwise. Never waits.
    fn media_units(&self, py: Python<'_>) -> PyResult<Option<usize>> {
        Ok(self
            .reservation(py)?
            .and_then(|reservation| reservation.media_units()))
    }

    /// Whether the current query's media may run on a reservation's media stage, whose window
    /// then replaces one server's. Never waits.
    fn media_staged(&self, py: Python<'_>) -> PyResult<bool> {
        Ok(self
            .reservation(py)?
            .is_some_and(|reservation| reservation.may_stage_media()))
    }

    /// The current query's document window on its stage (the sum of its granted lanes' source
    /// windows), once its reservation is granted; `None` otherwise. Never waits.
    fn document_window(&self, py: Python<'_>) -> PyResult<Option<usize>> {
        Ok(self
            .reservation(py)?
            .and_then(|reservation| reservation.document_window()))
    }

    /// Lease document lane `lane` (a placement hint) and connect to its server. The
    /// connection trusts only the identity the grant states and authenticates with the
    /// lease's bearer; both stay native, so the bearer never reaches Python.
    fn document_lane(&self, py: Python<'_>, lane: usize) -> PyResult<DocumentLane> {
        let stop = crate::source_stop::current_signal(py)?.unwrap_or_default();
        trigger_execution_leases(py)?;
        let lease = py.detach(|| {
            self.runtime.block_on(async {
                tokio::select! {
                    biased;
                    _ = stop.cancelled() => Err(error("document lane lease cancelled")),
                    lease = self.config.document_lease(
                        lane, self.config.session_closed().child_token(), None,
                    ) => lease.map_err(error),
                }
            })
        })?;
        let config = RemoteConfig::for_lease(&lease.location, &lease.token)
            .ok_or_else(|| error("invalid document lane location"))?
            .with_pinned_trust(lease.ca_pem.clone(), lease.server_name.clone())
            .map_err(error)?;
        let connection = NativeFlightConnection {
            transport: MediaFlightTransport::new(config, self.runtime.clone()),
            stop: CancellationToken::new(),
            streams: std::sync::Mutex::new(Vec::new()),
            calls: tokio::sync::RwLock::new(()),
        };
        Ok(DocumentLane {
            connection: Py::new(py, connection)?,
            lease: std::sync::Mutex::new(Some(lease)),
        })
    }

    /// Start a range exchange from a pinned native source. Python sends only
    /// schema/options here and consumes semantic batches/events afterward.
    /// Every media exchange runs on the lease its source holds (`media_lease()`).
    #[allow(clippy::too_many_arguments)] // one flat Python FFI boundary
    #[pyo3(signature = (source, command, schema, *, lease, digest=None, readahead=crate::flight::media_protocol::READ_SIZE))]
    fn exchange(
        &self,
        py: Python<'_>,
        source: &ByteSourceHandle,
        command: String,
        schema: PySchema,
        lease: &MediaLeaseHold,
        digest: Option<&SourceDigestHandle>,
        readahead: usize,
    ) -> PyResult<MediaFlightExchange> {
        let held = lease.held()?;
        // The first media exchange is the source's first real remote work (a hold alone may
        // only serve a cache lookup): open the execution's AI leases alongside it.
        trigger_execution_leases(py)?;
        let source = MediaSource::new(source.snapshot()?, digest.map(SourceDigestHandle::shared))
            .and_then(|source| source.with_readahead(readahead))
            .map_err(error)?;
        let stop = crate::source_stop::current_signal(py)?
            .map_or_else(CancellationToken::new, |parent| parent.child_token());
        let client = {
            let _entered = self.runtime.enter();
            MediaClient::start(
                self.config.clone(),
                held,
                source,
                command,
                schema.into_inner(),
                stop.clone(),
            )
            .map_err(error)?
        };
        let credits = client.credits();
        Ok(MediaFlightExchange {
            touched: client.source_activity(),
            client: Mutex::new(Some(client)),
            credits,
            stop,
            runtime: self.runtime.clone(),
        })
    }
}

/// A leased document lane: the connection to its server and the lease it runs on.
/// Releasing it closes the connection (retiring its exchanges), then ends the lease.
#[pyclass(frozen, name = "_DocumentLane", module = "chowder._native")]
pub(crate) struct DocumentLane {
    connection: Py<NativeFlightConnection>,
    lease: std::sync::Mutex<Option<crate::flight::data_lease::DocumentLease>>,
}

#[pymethods]
impl DocumentLane {
    /// The lane's connection, for its parse exchanges.
    #[getter]
    fn transport(&self, py: Python<'_>) -> Py<NativeFlightConnection> {
        self.connection.clone_ref(py)
    }

    fn release(&self, py: Python<'_>) {
        self.connection.get().close(py);
        // Dropping the lease ends it; its server settles and revokes what is left.
        self.lease.lock().unwrap_or_else(|e| e.into_inner()).take();
    }
}

/// A held data lease and the facts its grant stated. Closing (or dropping) it
/// releases only the claim; the lease itself idles out once unused.
#[pyclass(frozen, name = "_MediaLeaseHold", module = "chowder._native")]
pub(crate) struct MediaLeaseHold {
    facts: String,
    hold: std::sync::Mutex<Option<crate::flight::data_lease::Hold>>,
}

impl MediaLeaseHold {
    fn held(&self) -> PyResult<crate::flight::data_lease::HeldLease> {
        self.hold
            .lock()
            .ok()
            .and_then(|hold| hold.as_ref().map(|hold| hold.lease()))
            .ok_or_else(|| error("the media lease hold is closed"))
    }
}

#[pymethods]
impl MediaLeaseHold {
    #[getter]
    fn facts(&self) -> &str {
        &self.facts
    }

    fn close(&self) {
        if let Ok(mut hold) = self.hold.lock() {
            hold.take();
        }
    }
}

type ParseStream =
    futures::stream::BoxStream<'static, datafusion::common::Result<crate::flight::ParseEvent>>;

/// What a query stream's lanes share: its sources, how many were sent, and whether sending
/// has finished.
struct LaneAccounting {
    shared: Arc<SharedSources>,
    sent: std::sync::atomic::AtomicUsize,
    finished: CancellationToken,
}

impl LaneAccounting {
    /// End `lane` once it can contribute nothing: sending finished, every sent source was
    /// taken, and none by this lane. A server that never granted (still starting, or queued
    /// behind other queries) then holds up nothing; ending the lane cancels its exchange.
    fn until_idle(
        self: &Arc<Self>,
        lane: ParseStream,
        taken: Arc<std::sync::atomic::AtomicUsize>,
    ) -> ParseStream {
        use futures::StreamExt;
        let lanes = self.clone();
        let idle = async move {
            lanes.finished.cancelled().await;
            let sent = lanes.sent.load(std::sync::atomic::Ordering::Acquire);
            lanes.shared.taken_at_least(sent).await;
            if taken.load(std::sync::atomic::Ordering::Acquire) > 0 {
                std::future::pending::<()>().await;
            }
        };
        lane.take_until(idle).boxed()
    }
}

#[pyclass(frozen, name = "_ParseFlightExchange", module = "chowder._native")]
pub(crate) struct ParseFlightExchange {
    state: Arc<ParseExchangeState>,
    feed: Feed,
}

/// Where a parse exchange's sources go.
enum Feed {
    /// A query stream's exchanges on one or more servers (the control server, or leased lanes
    /// added as the stream's backlog grows, without a reservation).
    Lane {
        /// The exchange's source sender; `None` once its sources are finished.
        sources:
            std::sync::Mutex<Option<tokio::sync::mpsc::Sender<arrow::record_batch::RecordBatch>>>,
        /// The sources every lane takes from and their accounting.
        lanes: Arc<LaneAccounting>,
        /// What a new lane is opened with.
        command: serde_json::Value,
        schema: arrow::datatypes::SchemaRef,
    },
    /// A scan on its query's document stage: its sources queue for the stage's lanes.
    Stage {
        stage: Arc<crate::flight::document_stage::DocumentStage>,
        scan: Arc<crate::flight::document_stage::StageScan>,
    },
}

// Share the exchange owner, not the parser or upload implementation. A
// connection owner can retire the same state even if Python retains a handle.
struct ParseExchangeState {
    /// Every lane's response stream, merged: one query stream over one or more servers.
    stream: Mutex<Option<futures::stream::SelectAll<ParseStream>>>,
    /// Lanes opened while a read holds `stream` (a document stage's scan opens a lane when it
    /// first has a source for it); the read merges them before its next event. The stream ends
    /// only once the feed is complete and every merged lane ended.
    feed: Arc<crate::flight::document_stage::LaneFeed>,
    stop: CancellationToken,
    connection_stop: CancellationToken,
    runtime: Arc<SafeRuntime>,
}

impl ParseExchangeState {
    /// A query stream's state with its lanes so far (`lanes`) and its feed of further ones.
    fn new(
        lanes: impl IntoIterator<Item = ParseStream>,
        feed: Arc<crate::flight::document_stage::LaneFeed>,
        stop: CancellationToken,
        connection_stop: CancellationToken,
        runtime: Arc<SafeRuntime>,
    ) -> Self {
        Self {
            stream: Mutex::new(Some(futures::stream::select_all(lanes))),
            feed,
            stop,
            connection_stop,
            runtime,
        }
    }

    async fn retire(&self) {
        self.stop.cancel();
        self.close_lanes();
        self.stream.lock().await.take();
    }

    /// Drop lanes added but not yet merged, and refuse any added from now on.
    fn close_lanes(&self) {
        self.feed.retire();
    }
}

#[pymethods]
impl ParseFlightExchange {
    /// The next response item: a page batch, or the name of a source the server finished
    /// (retired: no later rows for that source, including truncated/filtered/failed sources). Raises `StopIteration` at the exchange's natural end.
    fn read<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let event = py.detach(|| {
            self.state.runtime.block_on(async {
                let mut owner = self.state.stream.lock().await;
                let Some(stream) = owner.as_mut() else {
                    // A retired exchange is not a finished one: a connection close
                    // or cancellation must never read as a clean end of pages.
                    if self.state.connection_stop.is_cancelled() {
                        return Err(error("Flight connection closed"));
                    }
                    if self.state.stop.is_cancelled() {
                        return Err(error("parse exchange cancelled"));
                    }
                    return Ok(None);
                };
                let feed = self.state.feed.clone();
                let result = loop {
                    // Completion is read before merging: a lane added just before completion is
                    // merged in this same pass, so an empty, complete stream has truly ended.
                    let complete = feed.is_complete();
                    stream.extend(feed.take());
                    if stream.is_empty() && complete {
                        break Ok(None);
                    }
                    tokio::select! { biased;
                        _ = self.state.connection_stop.cancelled() => break Err(error("Flight connection closed")),
                        _ = self.state.stop.cancelled() => break Err(error("parse exchange cancelled")),
                        _ = feed.changed() => continue,
                        result = stream.try_next(), if !stream.is_empty() => match result {
                            // Every merged lane ended, but more may still open.
                            Ok(None) if !complete => continue,
                            result => break result.map_err(error),
                        },
                    }
                };
                if !matches!(&result, Ok(Some(_))) {
                    // Dropping the lanes first releases any lane's hold on the sources; a lane
                    // added meanwhile is dropped too.
                    owner.take();
                    self.state.close_lanes();
                    // The stream is over (a clean end, such as the server stopping at LIMIT, or
                    // a failure): no lane takes another source. Close the sources so a sender
                    // still waiting for room wakes with "upload closed" instead of waiting on a
                    // queue nobody drains.
                    match &self.feed {
                        Feed::Lane { lanes, .. } => lanes.shared.close().await,
                        Feed::Stage { scan, .. } => scan.stop(),
                    }
                }
                result
            })
        })?;
        match event {
            Some(crate::flight::ParseEvent::Pages(batch)) => {
                PyRecordBatch::new(batch).into_pyarrow(py)
            }
            Some(crate::flight::ParseEvent::SourceDone(source)) => {
                Ok(pyo3::types::PyString::new(py, &source).into_any())
            }
            None => Err(PyStopIteration::new_err(())),
        }
    }

    /// Send the next source of a streamed exchange: one row of the parse input schema. Waits
    /// (without the GIL) while the one staged source ahead of the server's grant is still
    /// pending, so a sender never runs ahead of the receiver's admission.
    fn send_source(&self, py: Python<'_>, source: PyRecordBatch) -> PyResult<()> {
        let source = source.into_inner();
        let (sources, lanes) = match &self.feed {
            Feed::Lane { sources, lanes, .. } => (sources, lanes),
            Feed::Stage { stage, scan } => {
                return py.detach(|| {
                    self.state.runtime.block_on(async {
                        tokio::select! { biased;
                            _ = self.state.connection_stop.cancelled() => Err(error("Flight connection closed")),
                            _ = self.state.stop.cancelled() => Err(error("parse exchange cancelled")),
                            sent = stage.submit(scan, source) => sent.map_err(|_| error("parse upload closed")),
                        }
                    })
                });
            }
        };
        let sender = sources
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .ok_or_else(|| error("parse exchange accepts no more sources"))?;
        py.detach(|| {
            self.state.runtime.block_on(async {
                tokio::select! { biased;
                    _ = self.state.connection_stop.cancelled() => Err(error("Flight connection closed")),
                    _ = self.state.stop.cancelled() => Err(error("parse exchange cancelled")),
                    sent = sender.send(source) => sent.map_err(|_| error("parse upload closed")),
                }
            })
        })?;
        lanes.sent.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        Ok(())
    }

    /// Add a lane (without a reservation): another exchange for this query stream, opened on
    /// `connection`'s server with the same command and the lane's `source_concurrency` (its share
    /// of the stream's window). It takes sources from the same stream as every other lane, one per
    /// grant, and its pages and completions merge into `read`. Closing `connection` retires the
    /// whole stream, like any other failure of one of its lanes. A stage scan's lanes come from its
    /// reservation instead.
    fn add_lane(
        &self,
        py: Python<'_>,
        connection: &NativeFlightConnection,
        source_concurrency: usize,
    ) -> PyResult<()> {
        let Feed::Lane {
            sources: senders,
            lanes,
            command,
            schema,
        } = &self.feed
        else {
            return Err(error("a stage scan's lanes come from its reservation"));
        };
        if source_concurrency == 0 {
            return Err(error("a lane needs a positive source window"));
        }
        if senders.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
            return Err(error("parse exchange accepts no more lanes"));
        }
        let mut command = command.clone();
        command["source_concurrency"] = serde_json::json!(source_concurrency);
        let taken = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let sources = ParseSources(lanes.shared.clone(), taken.clone());
        let config = connection.transport.config.clone();
        let schema = schema.clone();
        let stream = py.detach(|| {
            connection.transport.runtime.block_on(async {
                let _call = connection.calls.read().await;
                tokio::select! { biased;
                    _ = connection.stop.cancelled() => Err(error("Flight connection closed")),
                    _ = self.state.stop.cancelled() => Err(error("parse exchange cancelled")),
                    result = crate::flight::open_sources_exchange(config, command, sources, schema)
                        => result.map_err(error),
                }
            })
        })?;
        connection.retain(self);
        // Retired or ended while the lane opened: dropping it cancels its exchange.
        if !self.state.feed.add(lanes.until_idle(stream, taken)) {
            return Err(error("parse exchange closed"));
        }
        Ok(())
    }

    /// End a streamed exchange's sources; its upload ends after the last one is sent. A lane
    /// that took no source then ends at once, once every sent source has been taken.
    fn finish_sources(&self) {
        match &self.feed {
            Feed::Lane { sources, lanes, .. } => {
                sources.lock().unwrap_or_else(|e| e.into_inner()).take();
                lanes.finished.cancel();
            }
            Feed::Stage { scan, .. } => scan.finish(),
        }
    }

    fn close(&self, py: Python<'_>) {
        self.state.stop.cancel();
        self.finish_sources();
        if let Feed::Stage { scan, .. } = &self.feed {
            scan.stop();
        }
        py.detach(|| self.state.runtime.block_on(self.state.retire()));
    }
}

impl Drop for ParseFlightExchange {
    fn drop(&mut self) {
        self.state.stop.cancel();
        if let Feed::Stage { scan, .. } = &self.feed {
            scan.stop();
        }
    }
}

impl MediaFlightTransport {
    pub(super) fn new(config: RemoteConfig, runtime: Arc<SafeRuntime>) -> Self {
        Self { config, runtime }
    }
}

#[pyclass(frozen, name = "_MediaFlightExchange", module = "chowder._native")]
pub(crate) struct MediaFlightExchange {
    touched: Arc<AtomicBool>,
    client: Mutex<Option<MediaClient>>,
    // Credits must not wait for the receive mutex: a deferred downstream ACK
    // may be precisely what the concurrently pending read needs to progress.
    credits: MediaCredits,
    stop: CancellationToken,
    runtime: Arc<SafeRuntime>,
}

#[pymethods]
impl MediaFlightExchange {
    #[getter]
    fn source_touched(&self) -> bool {
        self.touched.load(Ordering::Acquire)
    }

    fn read_chunk<'py>(&self, py: Python<'py>) -> PyResult<crate::flight::PythonFlightChunk<'py>> {
        let event = py.detach(|| {
            self.runtime.block_on(async {
                let mut client = self.client.lock().await;
                match client.as_mut() {
                    Some(client) => client.next().await.map_err(error),
                    None => Ok(None),
                }
            })
        })?;
        match event {
            Some(MediaEvent::Batch(batch)) => {
                Ok((Some(PyRecordBatch::new(batch).into_pyarrow(py)?), None))
            }
            Some(MediaEvent::Metadata(bytes)) => Ok((None, Some(PyBytes::new(py, &bytes)))),
            None => Err(PyStopIteration::new_err(())),
        }
    }

    fn acknowledge(&self) -> PyResult<()> {
        self.credits.acknowledge().map_err(error)
    }

    fn close(&self, py: Python<'_>) {
        // Wake a concurrent read before acquiring its mutex. Explicit close
        // waits for task destruction; Drop itself never joins or calls Python.
        self.stop.cancel();
        py.detach(|| {
            self.runtime.block_on(async {
                if let Some(mut client) = self.client.lock().await.take() {
                    client.close().await;
                }
            })
        });
    }
}

#[cfg(test)]
mod owner_tests {
    use super::*;

    #[tokio::test]
    async fn retained_parse_state_retires_without_dropping_python_handle() {
        let state = Arc::new(ParseExchangeState::new(
            [Box::pin(futures::stream::pending()) as ParseStream],
            crate::flight::document_stage::LaneFeed::closed(),
            CancellationToken::new(),
            CancellationToken::new(),
            SafeRuntime::shared().unwrap(),
        ));
        let retained = state.clone();
        state.retire().await;
        assert!(retained.stop.is_cancelled());
        assert!(retained.stream.lock().await.is_none());
        state.retire().await;
    }

    #[tokio::test]
    async fn retirement_wakes_a_stalled_stream_before_acquiring_its_lock() {
        let state = Arc::new(ParseExchangeState::new(
            [Box::pin(futures::stream::pending()) as ParseStream],
            crate::flight::document_stage::LaneFeed::closed(),
            CancellationToken::new(),
            CancellationToken::new(),
            SafeRuntime::shared().unwrap(),
        ));
        let (entered, ready) = tokio::sync::oneshot::channel();
        let reader = state.clone();
        let task = tokio::spawn(async move {
            let mut stream = reader.stream.lock().await;
            entered.send(()).unwrap();
            tokio::select! {
                _ = reader.stop.cancelled() => {},
                _ = stream.as_mut().unwrap().try_next() => panic!("pending stream completed"),
            }
        });
        ready.await.unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(1), state.retire())
            .await
            .unwrap();
        task.await.unwrap();
        assert!(state.stream.lock().await.is_none());
    }
}
