//! One execution-owned, bounded duplex AI exchange. The row conveyor owns order,
//! memoization, and admission; this layer correlates completion-order wire rows.
//!
//! When the server grants AI routes on data leases, the stream leases its route first and
//! runs on the leased processing server; it holds the lease until the stream ends. The stream
//! takes the lease its execution's lease group opened early (see `lease_group`), or opens its
//! own when the first row reaches it; either way a query answered entirely from the results
//! cache leases nothing. A lost processing server fails the stream: rows are not re-sent
//! elsewhere.
//!
//! Under a GPU reservation a stream instead runs on one granted unit's lease
//! ([`AiStream::on_unit`]), one per (expression, unit, connection), and its rows arrive from the stage's
//! dispatcher with a unit credit each ([`AiStream::submit`]). The stream holds a row's credit
//! until the row's reply arrives or the exchange's end is confirmed (the completion receipt and
//! successful trailers, or a terminal error): the protocol has no per-row cancel, so a row on
//! the wire is the unit's work until then.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::Context;

use crate::flight::remote_status::{flight_error, remote_status_error, TerminalError};
use arrow::array::{Array, ArrayRef, RecordBatch, UInt64Array};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow_flight::decode::{DecodedPayload, FlightDataDecoder};
use arrow_flight::encode::FlightDataEncoderBuilder;
use arrow_flight::error::FlightError;
use arrow_flight::FlightDescriptor;
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use futures::{Future, FutureExt, StreamExt, TryStreamExt};
use serde_json::Value;
use tokio::sync::{mpsc, oneshot, watch, OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinHandle;

use super::RemoteConfig;

pub(super) const FEATURE: &str = "ai_stream";
pub(super) const ROW_ID: &str = "__chowder_row_id";
pub(super) type Reply = Result<RecordBatch, TerminalError>;
/// A row awaiting its reply, and the unit credit it holds meanwhile (dispatched rows only).
type Waiting = (oneshot::Sender<Reply>, Option<OwnedSemaphorePermit>);
type Pending = Arc<Mutex<HashMap<u64, Waiting>>>;

/// Execution failure is independent of row completion. The operator registers
/// before an exchange is lazily opened, and keeps listening while its source is
/// pending even when no row requests remain. One runtime has one owning operator.
#[derive(Default)]
pub(super) struct TerminalFailure {
    error: OnceLock<TerminalError>,
    waker: futures::task::AtomicWaker,
    execution: Option<std::sync::Weak<crate::query_cancel::QueryCancellation>>,
}

impl TerminalFailure {
    pub(super) fn for_current_execution() -> Self {
        Self {
            execution: crate::query_cancel::current().as_ref().map(Arc::downgrade),
            ..Self::default()
        }
    }

    fn fail(&self, error: TerminalError) {
        if let Some(execution) = self.execution.as_ref().and_then(std::sync::Weak::upgrade) {
            execution.fail_with(error.clone());
        }
        let _ = self.error.set(error);
        self.waker.wake();
    }

    /// The execution this failure belongs to (the one its backend was built in).
    pub(super) fn execution(
        &self,
    ) -> Option<std::sync::Weak<crate::query_cancel::QueryCancellation>> {
        self.execution.clone()
    }

    pub(super) fn check(&self, cx: &Context<'_>) -> DFResult<()> {
        // Register before checking: failure racing either side cannot lose a wake.
        self.waker.register(cx.waker());
        match self.error.get() {
            Some(error) => Err(error.to_datafusion()),
            None => Ok(()),
        }
    }
}

struct DriverGuard(JoinHandle<DFResult<()>>);

impl Drop for DriverGuard {
    fn drop(&mut self) {
        self.0.abort();
    }
}

pub(super) struct AiStream {
    command: String,
    input_schema: SchemaRef,
    wire_schema: SchemaRef,
    sender: Mutex<Option<mpsc::Sender<RecordBatch>>>,
    pending: Pending,
    slots: Arc<Semaphore>,
    window: usize,
    next_id: AtomicU64,
    driver: Mutex<Option<JoinHandle<DFResult<()>>>>,
    /// Set once the driver holds the processing server it streams to (its lease is granted, or
    /// it streams on the session). A row's deadline starts only then: waiting for a grant is
    /// bounded by the lease budget, not by the AI row deadline.
    ready: watch::Receiver<bool>,
    /// The driver's final message, published before pending replies drain. A row whose upload
    /// loses the race to the driver's exit (the server ended the exchange, e.g. with a terminal
    /// status) reports that message rather than its own closed input.
    outcome: watch::Receiver<Option<TerminalError>>,
    _driver_control: Option<Arc<dyn crate::query_cancel::ExecutionResource>>,
}

/// How a stream reaches its processing server.
enum Placement {
    /// Its own: the route's lease (taken from the execution's lease group, or opened) on a
    /// server that leases AI routes, else the session connection.
    Route,
    /// A reservation unit's leased server: `config` already reaches it. `held` lives exactly as
    /// long as the exchange (the driver that runs it): it is the exchange's place in its unit's
    /// count of open exchanges, released however the exchange ends (drained, failed, aborted).
    Unit { _held: Box<dyn Send> },
}

impl AiStream {
    pub(super) fn new(
        config: RemoteConfig,
        command: String,
        input_schema: SchemaRef,
        window: usize,
        failure: Arc<TerminalFailure>,
    ) -> DFResult<Self> {
        Self::start(
            config,
            command,
            input_schema,
            window,
            failure,
            Placement::Route,
        )
    }

    /// A stream on one reservation unit, whose leased server `config` reaches. Its rows come
    /// from the stage's dispatcher through [`Self::submit`], at most `window` at once. `held` is
    /// kept until the exchange has ended (see [`Placement::Unit`]).
    pub(super) fn on_unit(
        config: RemoteConfig,
        command: String,
        input_schema: SchemaRef,
        window: usize,
        failure: Arc<TerminalFailure>,
        held: Box<dyn Send>,
    ) -> DFResult<Self> {
        Self::start(
            config,
            command,
            input_schema,
            window,
            failure,
            Placement::Unit { _held: held },
        )
    }

    fn start(
        config: RemoteConfig,
        command: String,
        input_schema: SchemaRef,
        window: usize,
        failure: Arc<TerminalFailure>,
        placement: Placement,
    ) -> DFResult<Self> {
        let request: Value = serde_json::from_str(&command)
            .map_err(|e| exec_datafusion_err!("invalid AI command: {e}"))?;
        let mut fields = input_schema.fields().to_vec();
        fields.push(Arc::new(Field::new(ROW_ID, DataType::UInt64, false)));
        let wire_schema = Arc::new(Schema::new(fields));
        // A unit's stream takes a row only once its exchange has taken the last one, so the
        // unit's driver on a congested connection takes fewer rows (`stage_dispatch`). Its
        // rows in flight are bounded by the unit's credits, not this buffer.
        let buffer = match placement {
            Placement::Route => window,
            Placement::Unit { .. } => 1,
        };
        let (sender, receiver) = mpsc::channel(buffer);
        let pending: Pending = Arc::new(Mutex::new(HashMap::new()));
        let replies = pending.clone();
        let driver_schema = wire_schema.clone();
        let retired = tokio_util::sync::CancellationToken::new();
        // Construct before spawn: even an unpolled/aborted task acknowledges
        // destruction. The query can await this after the AiStream owner drops.
        let retirement = retired.clone().drop_guard();
        let (ready_tx, ready) = watch::channel(false);
        let (outcome_tx, outcome) = watch::channel(None);
        // The execution the backend captured when it was built, not a fresh thread-local read:
        // the stream must find the same lease group its operator registered with.
        let group = failure.execution.clone();
        let execution = group.as_ref().and_then(std::sync::Weak::upgrade);
        let driver = tokio::spawn(async move {
            let _retirement = retirement;
            supervise(
                drive(
                    config,
                    request,
                    driver_schema,
                    receiver,
                    &replies,
                    ready_tx,
                    group,
                    placement,
                ),
                &failure,
                &replies,
                &outcome_tx,
            )
            .await
        });
        let driver_control = execution.map(|query| query.register_task(&driver, retired));
        Ok(Self {
            command,
            input_schema,
            wire_schema,
            sender: Mutex::new(Some(sender)),
            pending,
            slots: Arc::new(Semaphore::new(window)),
            window,
            next_id: AtomicU64::new(0),
            driver: Mutex::new(Some(driver)),
            ready,
            outcome,
            _driver_control: driver_control,
        })
    }

    pub(super) async fn exchange(
        &self,
        command: &str,
        input: RecordBatch,
    ) -> DFResult<Vec<RecordBatch>> {
        if command != self.command || input.schema() != self.input_schema {
            return Err(exec_datafusion_err!(
                "AI stream request contract changed mid-execution"
            ));
        }
        // Normally one row from the shared conveyor. Keep the port's batch contract
        // for direct callers too, bounded by the SAME semaphore, not a second W.
        let rows = futures::stream::iter(0..input.num_rows()).map(|index| {
            let row = input.slice(index, 1);
            async move { self.row(row).await.map(|row| (index, row)) }
        });
        let mut rows: Vec<_> = rows.buffer_unordered(self.window).try_collect().await?;
        rows.sort_unstable_by_key(|(index, _)| *index);
        Ok(rows.into_iter().map(|(_, row)| row).collect())
    }

    async fn row(&self, input: RecordBatch) -> DFResult<RecordBatch> {
        let _permit = self
            .slots
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| exec_datafusion_err!("AI stream closed"))?;
        let id = self
            .next_id
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| exec_datafusion_err!("AI stream row identity exhausted"))?;
        let mut columns = input.columns().to_vec();
        columns.push(Arc::new(UInt64Array::from(vec![id])) as ArrayRef);
        let wire = RecordBatch::try_new(self.wire_schema.clone(), columns)?;
        let (reply, receive) = oneshot::channel();
        self.pending
            .lock()
            .expect("AI replies lock")
            .insert(id, (reply, None));
        let sender = self.sender.lock().expect("AI sender lock").clone();
        let send_result = match sender {
            Some(sender) => sender.send(wire).await.map_err(|_| ()),
            None => Err(()),
        };
        if send_result.is_err() {
            self.pending.lock().expect("AI replies lock").remove(&id);
            return Err(closed_input_error(self.outcome.clone()).await);
        }
        // Until the driver holds its processing server, the row waits on the lease grant, which
        // the driver bounds by the lease budget; a driver failure resolves the reply at once.
        let mut receive = receive;
        let mut ready = self.ready.clone();
        let reply = tokio::select! {
            reply = &mut receive => Some(reply),
            // A closed signal means the driver ended; the reply resolves with its outcome.
            _ = ready.wait_for(|ready| *ready) => None,
        };
        let reply = match reply {
            Some(reply) => Ok(reply),
            None => {
                tokio::time::timeout(
                    crate::config::env_secs("CHOWDER_AI_TIMEOUT_S", 600),
                    receive,
                )
                .await
            }
        };
        reply
            .map_err(|_| exec_datafusion_err!("Flight AI row deadline exceeded"))?
            .map_err(|_| exec_datafusion_err!("AI stream cancelled before row completion"))?
            .map_err(|error| error.to_datafusion())
    }

    /// Send one dispatched row, holding its unit `credit` until the row's reply arrives or the
    /// exchange ends (see the module docs). The reply goes to `reply` (discarded if nobody
    /// waits any more). A stream whose upload already closed answers with its final outcome.
    pub(super) async fn submit(
        &self,
        input: RecordBatch,
        reply: oneshot::Sender<Reply>,
        credit: OwnedSemaphorePermit,
    ) {
        let wire = self
            .next_id
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| exec_datafusion_err!("AI stream row identity exhausted"))
            .and_then(|id| {
                if input.schema() != self.input_schema || input.num_rows() != 1 {
                    return Err(exec_datafusion_err!(
                        "AI stream request contract changed mid-execution"
                    ));
                }
                let mut columns = input.columns().to_vec();
                columns.push(Arc::new(UInt64Array::from(vec![id])) as ArrayRef);
                Ok((id, RecordBatch::try_new(self.wire_schema.clone(), columns)?))
            });
        let (id, wire) = match wire {
            Ok(wire) => wire,
            Err(error) => {
                let _ = reply.send(Err(TerminalError::of(&error)));
                return;
            }
        };
        self.pending
            .lock()
            .expect("AI replies lock")
            .insert(id, (reply, Some(credit)));
        let sender = self.sender.lock().expect("AI sender lock").clone();
        let sent = match sender {
            Some(sender) => sender.send(wire).await.is_ok(),
            None => false,
        };
        if !sent {
            // Never on the wire: its credit returns now, and the reply carries the stream's
            // final outcome once the driver publishes it.
            let waiting = self.pending.lock().expect("AI replies lock").remove(&id);
            if let Some((reply, credit)) = waiting {
                drop(credit);
                let outcome = self.outcome.clone();
                tokio::spawn(async move {
                    let error = closed_input_error(outcome).await;
                    let _ = reply.send(Err(TerminalError::of(&error)));
                });
            }
        }
    }

    /// Called after all row tasks finish and before SQL EOF. Half-close upload,
    /// then require a validated completion receipt AND successful RPC trailers.
    pub(super) async fn finish(&self) -> DFResult<()> {
        self.sender.lock().expect("AI sender lock").take();
        let driver = self.driver.lock().expect("AI driver lock").take();
        if let Some(driver) = driver {
            let mut driver = DriverGuard(driver);
            tokio::time::timeout(
                crate::config::env_secs("CHOWDER_AI_TIMEOUT_S", 600),
                &mut driver.0,
            )
            .await
            .map_err(|_| exec_datafusion_err!("Flight AI completion deadline exceeded"))?
            .map_err(|e| exec_datafusion_err!("AI stream driver failed: {e}"))??;
        }
        Ok(())
    }
}

impl Drop for AiStream {
    fn drop(&mut self) {
        self.sender.get_mut().expect("AI sender lock").take();
        if let Some(driver) = self.driver.get_mut().expect("AI driver lock").take() {
            driver.abort();
        }
    }
}

/// The error for a row whose upload found the input closed. Input closes only when the driver
/// has ended (or is ending), so wait, bounded, for its final message: the server's terminal status
/// is the reason, not the closed channel. The wait shares a row's own reply bound; the driver
/// publishes within moments of closing. Falls back to the generic error when the driver ended
/// without an outcome (aborted) or never publishes one within the bound.
async fn closed_input_error(
    mut outcome: watch::Receiver<Option<TerminalError>>,
) -> datafusion::error::DataFusionError {
    let bound = crate::config::env_secs("CHOWDER_AI_TIMEOUT_S", 600);
    match tokio::time::timeout(bound, outcome.wait_for(Option::is_some)).await {
        Ok(Ok(error)) => error
            .as_ref()
            .map(TerminalError::to_datafusion)
            .unwrap_or_else(|| exec_datafusion_err!("AI stream input closed")),
        _ => exec_datafusion_err!("AI stream input closed"),
    }
}

/// The stream's lease on `route`: the one its execution's lease group opened early, taken
/// exactly once, or else its own (which triggers the group's other leases). A nontransient early failure belongs to this stream. Expired/revoked/abandoned or
/// temporarily capacity-refused early opens can trigger fresh acquisition unless execution stopped.
async fn lease_route(
    config: &RemoteConfig,
    route: &str,
    execution: Option<std::sync::Weak<crate::query_cancel::QueryCancellation>>,
) -> DFResult<(RemoteConfig, super::data_lease::AiLease)> {
    // The execution is upgraded only for synchronous steps, never held across an await: its
    // last owner must not drop on a runtime worker.
    let upgrade = || execution.as_ref().and_then(std::sync::Weak::upgrade);
    let parked = upgrade().and_then(|execution| {
        let parked = execution.ai_leases().take(&route.to_string());
        if parked.is_none() {
            execution.trigger_leases();
        }
        parked
    });
    let outcome = match parked {
        Some(parked) => Some(parked.await),
        None => None,
    };
    let settled = settle_parked(outcome, |(_, lease)| lease.is_live(), upgrade().as_deref());
    match settled {
        Settled::Use(leased) => leased,
        Settled::Stop(error) => Err(error),
        Settled::OpenFresh => config.ai_lease(route).await,
    }
}

/// What a stream does about its lease, given its parked early lease's outcome (`None`: none).
#[derive(Debug)]
enum Settled<T> {
    /// The early lease, or its failure, which is this stream's.
    Use(DFResult<T>),
    /// Open a lease now: none was parked, it ended while parked (revoked, expired), it was
    /// refused transiently (capacity may have freed since the early open), or its open was
    /// abandoned.
    OpenFresh,
    /// The query stopped (cancelled, or its group closed): open nothing more for it.
    Stop(datafusion::error::DataFusionError),
}

fn settle_parked<T>(
    outcome: Option<Result<DFResult<T>, oneshot::error::RecvError>>,
    live: impl FnOnce(&T) -> bool,
    execution: Option<&crate::query_cancel::QueryCancellation>,
) -> Settled<T> {
    match outcome {
        Some(Ok(Ok(leased))) if live(&leased) => return Settled::Use(Ok(leased)),
        Some(Ok(Err(error))) if !transient(&error) => return Settled::Use(Err(error)),
        _ => {}
    }
    match execution {
        Some(execution) if execution.is_cancelled() => Settled::Stop(execution.execution_error()),
        Some(execution) if execution.ai_leases().is_closed() => Settled::Stop(
            exec_datafusion_err!("the query ended before its AI lease was granted"),
        ),
        _ => Settled::OpenFresh,
    }
}

/// A refusal that may not hold minutes later: the server was out of capacity.
fn transient(error: &datafusion::error::DataFusionError) -> bool {
    crate::flight::remote_status::find_remote_status(error).is_some_and(|status| {
        matches!(
            status.code,
            tonic::Code::Unavailable | tonic::Code::ResourceExhausted
        )
    })
}

/// A task panic must reach the same terminal signal as a returned transport error.
async fn supervise(
    driver: impl Future<Output = DFResult<()>>,
    failure: &TerminalFailure,
    pending: &Pending,
    outcome: &watch::Sender<Option<TerminalError>>,
) -> DFResult<()> {
    let result = std::panic::AssertUnwindSafe(driver)
        .catch_unwind()
        .await
        .unwrap_or_else(|_| Err(exec_datafusion_err!("AI stream driver panicked")));
    if let Err(error) = &result {
        failure.fail(TerminalError::of(error));
    }
    let terminal = match &result {
        Ok(()) => TerminalError::message("AI stream ended before returning every submitted row"),
        Err(error) => TerminalError::of(error),
    };
    // Publish before draining: a row racing the driver's exit reads this, not "input closed".
    outcome.send_replace(Some(terminal.clone()));
    // The exchange has ended (receipt and trailers, or a terminal error): rows still waiting
    // get its outcome, and their unit credits return.
    for (_, (reply, _credit)) in pending.lock().expect("AI replies lock").drain() {
        let _ = reply.send(Err(terminal.clone()));
    }
    result
}

#[allow(clippy::too_many_arguments)]
async fn drive(
    config: RemoteConfig,
    request: Value,
    schema: SchemaRef,
    receiver: mpsc::Receiver<RecordBatch>,
    pending: &Pending,
    ready: watch::Sender<bool>,
    execution: Option<std::sync::Weak<crate::query_cancel::QueryCancellation>>,
    placement: Placement,
) -> DFResult<()> {
    // On a server that grants AI leases, stream on the leased processing server; holding
    // the lease for the whole stream keeps its exchange admitted there. A unit's stream is
    // already on its leased server, whose lease the stage holds.
    // `placement` lives until this exchange has ended: a unit exchange's count is held with it.
    let (config, _lease) = if matches!(placement, Placement::Route) && config.grants_ai_leases() {
        let route = match request["fn"].as_str() {
            Some("infer") => request["route"].as_str(),
            _ => Some("embed"),
        }
        .ok_or_else(|| exec_datafusion_err!("an AI command names no route"))?;
        let (leased, lease) = lease_route(&config, route, execution.clone()).await?;
        (leased, Some(lease))
    } else {
        (config, None)
    };
    // Rows' deadlines start now: the grant wait is over (or there was none).
    let _ = ready.send(true);
    let upload_stop = tokio_util::sync::CancellationToken::new();
    let upload_eof = Arc::new(AtomicBool::new(false));
    let input = futures::stream::unfold(
        (receiver, upload_eof.clone()),
        |(mut receiver, eof)| async move {
            match receiver.recv().await {
                Some(batch) => Some((Ok::<_, FlightError>(batch), (receiver, eof))),
                None => {
                    eof.store(true, Ordering::Release);
                    None
                }
            }
        },
    )
    .take_until(upload_stop.clone().cancelled_owned());
    let encoder = FlightDataEncoderBuilder::new()
        .with_schema(schema)
        .with_flight_descriptor(Some(FlightDescriptor::new_cmd(
            request.to_string().into_bytes(),
        )))
        .build(input);
    // Encoder errors must fail the response driver, not become silent upload EOF.
    let encoder_error = Arc::new(Mutex::new(None::<String>));
    let error = encoder_error.clone();
    let encoded = encoder
        .take_while(move |item| {
            if let Err(e) = item {
                *error.lock().expect("AI encoder lock") = Some(e.to_string());
            }
            futures::future::ready(item.is_ok())
        })
        .map(|item| item.expect("checked encoded item"));
    let mut client = config.flight_client(config.channel().await?)?;
    let mut upload = tonic::Request::new(encoded);
    *upload.metadata_mut() = client.metadata().clone();
    if let Some(execution) = execution.and_then(|execution| execution.upgrade()) {
        execution.progress().mark_remote_ai_dispatched();
    }
    // A conveyor may process an arbitrarily long source. Bound each row's wait
    // above, not the lifetime of the whole multi-row stream.
    let response = client
        .inner_mut()
        .do_exchange(upload)
        .await
        .map_err(|status| remote_status_error("Flight AI stream", &status))?
        .into_inner();
    let completed = Arc::new(AtomicU64::new(u64::MAX));
    let receipt = completed.clone();
    let aborted = upload_stop.clone();
    let abort_deadline = Arc::new(OnceLock::new());
    let deadline = abort_deadline.clone();
    let response = response
        .map_err(FlightError::from)
        .and_then(move |data| {
            let receipt = receipt.clone();
            let upload_stop = upload_stop.clone();
            let upload_eof = upload_eof.clone();
            let deadline = deadline.clone();
            async move {
                if data.data_header.is_empty() {
                    if !data.data_body.is_empty() || data.app_metadata.len() > 65536 {
                        return Err(FlightError::protocol("invalid AI stream metadata"));
                    }
                    let value: Value = serde_json::from_slice(&data.app_metadata)
                        .map_err(|_| FlightError::protocol("invalid AI stream control frame"))?;
                    match value["type"].as_str() {
                        Some("ai_abort") => {
                            // Half-close upload even when the source is parked.
                            // Bound the wait for authoritative trailers from this
                            // FIRST abort, not from the next source row or EOF.
                            deadline.get_or_init(|| {
                                tokio::time::Instant::now()
                                    + crate::config::env_secs("CHOWDER_AI_TIMEOUT_S", 600)
                            });
                            upload_stop.cancel();
                        }
                        Some("ai_complete") => {
                            if !upload_eof.load(Ordering::Acquire) {
                                return Err(FlightError::protocol(
                                    "AI completion receipt before upload EOF",
                                ));
                            }
                            let rows = value["rows"]
                                .as_u64()
                                .filter(|rows| *rows != u64::MAX)
                                .ok_or_else(|| {
                                    FlightError::protocol("invalid AI completion count")
                                })?;
                            if receipt.swap(rows, Ordering::Relaxed) != u64::MAX {
                                return Err(FlightError::protocol(
                                    "duplicate AI completion receipt",
                                ));
                            }
                        }
                        _ => return Err(FlightError::protocol("unknown AI stream control frame")),
                    }
                    return Ok(None);
                }
                Ok(Some(data))
            }
        })
        .try_filter_map(|data| futures::future::ready(Ok(data)));
    let mut decoder = FlightDataDecoder::new(response);
    let mut rows = 0_u64;
    let mut had_schema = false;
    loop {
        let next = decoder.try_next();
        tokio::pin!(next);
        let data = tokio::select! {
            result = &mut next => result,
            _ = aborted.cancelled() => {
                tokio::time::timeout_at(
                    *abort_deadline.get().expect("abort sets deadline before wake"),
                    &mut next,
                ).await.map_err(|_| exec_datafusion_err!(
                    "Flight AI completion deadline exceeded after abort"
                ))?
            }
        }
        .map_err(|e| flight_error("read Flight AI stream", e))?;
        let Some(data) = data else { break };
        match data.payload {
            DecodedPayload::Schema(_) if had_schema => {
                return Err(exec_datafusion_err!("multiple AI output schemas"))
            }
            DecodedPayload::Schema(_) => had_schema = true,
            DecodedPayload::RecordBatch(batch) => {
                if completed.load(Ordering::Relaxed) != u64::MAX {
                    return Err(exec_datafusion_err!("AI output after completion receipt"));
                }
                if batch
                    .schema()
                    .fields()
                    .iter()
                    .filter(|f| f.name() == ROW_ID)
                    .count()
                    != 1
                {
                    return Err(exec_datafusion_err!("invalid AI response identity schema"));
                }
                let index = batch.schema().index_of(ROW_ID)?;
                let ids = batch
                    .column(index)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .filter(|ids| ids.null_count() == 0)
                    .ok_or_else(|| exec_datafusion_err!("invalid AI response row identities"))?;
                let projection = (0..batch.num_columns())
                    .filter(|i| *i != index)
                    .collect::<Vec<_>>();
                let output = batch.project(&projection)?;
                for (offset, id) in ids.values().iter().enumerate() {
                    let (reply, credit) = pending
                        .lock()
                        .expect("AI replies lock")
                        .remove(id)
                        .ok_or_else(|| {
                            exec_datafusion_err!("unknown or duplicate AI row identity")
                        })?;
                    // The reply is delivered, or discarded if nobody waits any more; either way
                    // the unit has finished the row, so its credit returns.
                    let _ = reply.send(Ok(output.slice(offset, 1)));
                    drop(credit);
                    rows += 1;
                }
            }
            DecodedPayload::None => {}
        }
    }
    if let Some(error) = encoder_error.lock().expect("AI encoder lock").take() {
        return Err(exec_datafusion_err!("encode AI input: {error}"));
    }
    if aborted.is_cancelled()
        || !had_schema
        || completed.load(Ordering::Relaxed) != rows
        || !pending.lock().expect("AI replies lock").is_empty()
    {
        return Err(exec_datafusion_err!("incomplete AI stream"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_parked_lease_is_used_only_while_live_and_never_reopened_after_the_query_stops() {
        use super::{settle_parked, Settled};
        use crate::query_cancel::QueryCancellation;
        use datafusion::common::{exec_datafusion_err, Result as DFResult};
        use tokio::sync::oneshot::error::RecvError;

        type Outcome = Option<Result<DFResult<bool>, RecvError>>;
        let abandoned = || -> Outcome {
            let (sender, receiver) = tokio::sync::oneshot::channel::<DFResult<bool>>();
            drop(sender);
            Some(futures::executor::block_on(receiver))
        };
        let refused = |code: tonic::Code| -> Outcome {
            let status = crate::flight::remote_status::on_the_wire(tonic::Status::new(
                code,
                "capacity is full",
            ));
            Some(Ok(Err(crate::flight::remote_status::remote_status_error(
                "data lease refused",
                &status,
            ))))
        };
        let settle = |outcome: Outcome, execution: &QueryCancellation| {
            settle_parked(outcome, |live: &bool| *live, Some(execution))
        };
        let running = QueryCancellation::new(false);
        // A live lease is used; one that ended while parked is replaced; none parked opens.
        assert!(matches!(
            settle(Some(Ok(Ok(true))), &running),
            Settled::Use(Ok(true))
        ));
        assert!(matches!(
            settle(Some(Ok(Ok(false))), &running),
            Settled::OpenFresh
        ));
        assert!(matches!(settle(None, &running), Settled::OpenFresh));
        // A capacity refusal may have cleared since the early open: open once more.
        for code in [tonic::Code::Unavailable, tonic::Code::ResourceExhausted] {
            assert!(matches!(
                settle(refused(code), &running),
                Settled::OpenFresh
            ));
        }
        // Every other early failure is the taker's own, as opening it then would have been.
        for code in [
            tonic::Code::Unauthenticated,
            tonic::Code::InvalidArgument,
            tonic::Code::FailedPrecondition,
        ] {
            assert!(matches!(
                settle(refused(code), &running),
                Settled::Use(Err(error)) if error.to_string().contains("capacity is full")
            ));
        }
        let mismatch = Some(Ok(Err(exec_datafusion_err!(
            "the AI deployment changed since planning; run the query again"
        ))));
        assert!(matches!(
            settle(mismatch, &running),
            Settled::Use(Err(error)) if error.to_string().contains("deployment changed")
        ));
        // An abandoned open while the query runs: open a fresh lease.
        assert!(matches!(settle(abandoned(), &running), Settled::OpenFresh));
        // Exhausted (group closed, not cancelled): open nothing more, parked or not.
        running.close_leases();
        assert!(!running.is_cancelled());
        for outcome in [abandoned(), None, Some(Ok(Ok(false)))] {
            assert!(matches!(
                settle(outcome, &running),
                Settled::Stop(error) if error.to_string().contains("query ended")
            ));
        }
        // Cancelled: the query's own outcome, and nothing reopened.
        let cancelled = QueryCancellation::new(false);
        cancelled.cancel();
        for outcome in [abandoned(), None, refused(tonic::Code::Unavailable)] {
            assert!(matches!(
                settle(outcome, &cancelled),
                Settled::Stop(error)
                    if error.to_string().contains(crate::query_cancel::CANCELLED_MARKER)
            ));
        }
    }

    use super::*;
    use futures::task::{waker, ArcWake};
    use std::sync::atomic::AtomicUsize;

    #[derive(Default)]
    struct WakeCount(AtomicUsize);

    impl ArcWake for WakeCount {
        fn wake_by_ref(this: &Arc<Self>) {
            this.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn terminal_failure_is_sticky_and_wakes_the_current_operator() {
        let failure = TerminalFailure::default();
        let first = Arc::new(WakeCount::default());
        let first_waker = waker(first.clone());
        let second = Arc::new(WakeCount::default());
        let second_waker = waker(second.clone());
        assert!(failure.check(&Context::from_waker(&first_waker)).is_ok());
        assert!(failure.check(&Context::from_waker(&second_waker)).is_ok());
        failure.fail(TerminalError::message("failed trailers"));
        assert_eq!(first.0.load(Ordering::Relaxed), 0);
        assert_eq!(second.0.load(Ordering::Relaxed), 1);
        for _ in 0..2 {
            assert!(failure
                .check(&Context::from_waker(&second_waker))
                .unwrap_err()
                .to_string()
                .contains("failed trailers"));
        }
    }

    #[test]
    fn terminal_failure_before_registration_is_not_lost() {
        let failure = TerminalFailure::default();
        failure.fail(TerminalError::message("first failure"));
        failure.fail(TerminalError::message("later failure"));
        let wake = futures::task::noop_waker();
        assert!(failure
            .check(&Context::from_waker(&wake))
            .unwrap_err()
            .to_string()
            .contains("first failure"));
    }

    #[tokio::test]
    async fn driver_panic_notifies_operator_and_pending_rows() {
        let failure = TerminalFailure::default();
        let counter = Arc::new(WakeCount::default());
        let wake = waker(counter.clone());
        failure.check(&Context::from_waker(&wake)).unwrap();
        let (send, receive) = oneshot::channel();
        let pending = Arc::new(Mutex::new(HashMap::from([(0, (send, None))])));
        let (outcome, _) = watch::channel(None);
        let result = supervise(
            async { panic!("test driver panic") },
            &failure,
            &pending,
            &outcome,
        )
        .await;
        assert!(result.unwrap_err().to_string().contains("driver panicked"));
        assert_eq!(counter.0.load(Ordering::Relaxed), 1);
        assert!(failure.check(&Context::from_waker(&wake)).is_err());
        assert!(receive
            .await
            .unwrap()
            .unwrap_err()
            .message
            .contains("driver panicked"));
        assert!(pending.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn a_dispatched_rows_credit_returns_only_when_its_exchange_has_ended() {
        // A unit credit stays with its row while the exchange runs (the protocol has no per-row
        // cancel); the exchange's confirmed end (here, its driver's terminal error) returns it,
        // whether or not anyone still waits for the reply.
        let failure = TerminalFailure::default();
        let credits = Arc::new(Semaphore::new(2));
        let (wanted, reply) = oneshot::channel();
        let (unwanted, dropped) = oneshot::channel();
        drop(dropped);
        let pending: Pending = Arc::new(Mutex::new(HashMap::from([
            (
                0,
                (wanted, Some(credits.clone().try_acquire_owned().unwrap())),
            ),
            (
                1,
                (unwanted, Some(credits.clone().try_acquire_owned().unwrap())),
            ),
        ])));
        assert_eq!(credits.available_permits(), 0);
        let (outcome, _) = watch::channel(None);
        let (end, ended) = oneshot::channel::<()>();
        let driver = async move {
            let _ = ended.await;
            Err(exec_datafusion_err!("ai_abort: unit lost"))
        };
        let supervised = tokio::spawn({
            let pending = pending.clone();
            async move {
                let failure = failure;
                supervise(driver, &failure, &pending, &outcome).await
            }
        });
        tokio::task::yield_now().await;
        assert_eq!(
            credits.available_permits(),
            0,
            "credits returned before the exchange ended"
        );
        end.send(()).unwrap();
        assert!(supervised.await.unwrap().is_err());
        assert_eq!(credits.available_permits(), 2);
        assert!(reply
            .await
            .unwrap()
            .unwrap_err()
            .message
            .contains("unit lost"));
    }

    #[tokio::test]
    async fn a_row_racing_the_drivers_exit_reports_the_servers_terminal_status() {
        // The server ends the exchange with a terminal status while a row is still uploading: the
        // driver returns that error and drops its input. The row's send fails, and it must report
        // the server's status, not its own closed input.
        let failure = TerminalFailure::default();
        let pending: Pending = Arc::new(Mutex::new(HashMap::new()));
        let (outcome_tx, outcome) = watch::channel(None);
        let (sender, receiver) = mpsc::channel::<RecordBatch>(1);
        let driver = async move {
            drop(receiver);
            // The row observes the closed input before the driver's error is published.
            tokio::task::yield_now().await;
            Err(exec_datafusion_err!(
                "read Flight AI stream: status: ResourceExhausted, message: \"CREDITS_EXHAUSTED\""
            ))
        };
        let batch = RecordBatch::new_empty(Arc::new(Schema::empty()));
        let row = async {
            sender.closed().await;
            assert!(sender.send(batch).await.is_err(), "input is closed");
            closed_input_error(outcome).await.to_string()
        };
        let (message, result) =
            tokio::join!(row, supervise(driver, &failure, &pending, &outcome_tx));
        assert!(result.is_err());
        assert!(message.contains("CREDITS_EXHAUSTED"), "{message}");
        assert!(!message.contains("input closed"), "{message}");
    }

    #[tokio::test]
    async fn a_closed_input_without_a_published_outcome_stays_generic() {
        // An aborted driver (the stream was dropped) publishes nothing.
        let (outcome_tx, outcome) = watch::channel(None);
        drop(outcome_tx);
        let message = closed_input_error(outcome).await.to_string();
        assert!(message.contains("AI stream input closed"), "{message}");
    }
}
