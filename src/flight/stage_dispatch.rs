//! An AI stage's dispatch over its granted units (src/flight/reservation.rs, "AI
//! routes"). Query-owned: the reservation holds one per route, and every AI expression
//! of that stage submits its rows here.
//!
//! - **Units:** each granted unit's lease (opened at the grant) and its credit semaphore of the
//!   unit's advertised `ai_stream_window` W, one per unit for the whole query, whatever the
//!   number of expressions.
//! - **One FIFO queue** for the stage, bounded by the stage's total window (ΣW). Rows go out in
//!   submission order, so no expression starves.
//! - **One driver per unit:** take a credit from the unit's semaphore, then the next row, and send
//!   it on that expression's exchange to that unit. A driver takes a row only with a credit in
//!   hand, so no credit is held by an idle expression, and a chain of AI operators on one stage
//!   cannot deadlock on credits. A unit granted late joins the moment its lease is granted.
//! - **Connections per unit:** a unit's work spreads over up to
//!   `CHOWDER_FLIGHT_UNIT_CONNECTIONS` (default 4) of the connections its lease grants, one driver
//!   per connection, all taking the unit's one set of credits. One TCP connection's throughput is
//!   bounded by its send buffer over the round trip, so a far unit's uploads (images) need
//!   several. A connection's driver takes the next row only once its exchange has taken the last
//!   one, so a slow connection takes fewer rows.
//! - **Exchanges per (expression, unit, connection)**, opened when the expression's first row goes
//!   out on that connection; they share the unit's lease. Only credits and the queue are shared.
//!   An expression opens a further exchange on a unit only while the unit holds fewer open
//!   exchanges than connections, and otherwise reuses its own there. An exchange counts until it
//!   has ended (its driver holds the count, through a drain after its expression stopped early):
//!   a unit holds at most connections - 1 exchanges more than the expressions with one open on
//!   it, so a server that bounds its AI exchanges admits nearly as many expressions as with one
//!   connection. A connection beyond the first that cannot be dialed is left out; the others
//!   carry the unit's rows.
//! - **A credit lasts as long as its row's work on the unit:** the exchange holds it until the
//!   row's reply arrives (delivered, or discarded if nobody wants it) or the exchange's end is
//!   confirmed. Dropping a caller's row future only marks its reply unwanted; an expression that
//!   stops early half-closes its exchanges and lets them drain with the bounded `finish()`,
//!   rather than dropping them while the stage runs on.
//!
//! Ordering, deduplication, caching, quotas and envelopes all sit above this port, unchanged.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use arrow::array::RecordBatch;
use arrow::datatypes::SchemaRef;
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use futures::{StreamExt, TryStreamExt};
use tokio::runtime::Handle;
use tokio::sync::{mpsc, oneshot, Semaphore};
use tokio_util::sync::CancellationToken;

use super::ai_stream::{AiStream, Reply, TerminalFailure};
use super::data_lease::{AiLease, UnitRef};
use super::reservation::{Reservation, UnitLease};
use super::stages::AiStageKey;
use super::RemoteConfig;
use crate::query_cancel::QueryCancellation;

/// The most connections one unit's work spreads over (`CHOWDER_FLIGHT_UNIT_CONNECTIONS`, at most
/// the lease's granted count).
fn unit_connections() -> usize {
    crate::config::env_usize("CHOWDER_FLIGHT_UNIT_CONNECTIONS", 4)
}

/// One AI stage's units, queue and drivers.
pub(crate) struct StageDispatch {
    /// Each unit's advertised window W (equal for every unit: their model facts must match).
    window: usize,
    queue: mpsc::Sender<Submission>,
    /// Units whose lease is granted: the stage's window is `ready × W` from then on.
    ready: Arc<AtomicUsize>,
    closed: CancellationToken,
    handle: Handle,
    execution: Weak<QueryCancellation>,
}

/// One row on its way to a unit.
struct Submission {
    expression: Arc<Expression>,
    row: RecordBatch,
    reply: oneshot::Sender<Reply>,
    /// Fired when a unit's driver sends the row: its reply deadline starts then.
    sent: oneshot::Sender<()>,
}

struct AiUnit {
    index: usize,
    lease: UnitLease<(RemoteConfig, AiLease)>,
    credits: Arc<Semaphore>,
    /// Exchanges open on this unit, across the stage's expressions: each counted until it has
    /// ended (its driver holds its count, through any drain).
    exchanges: Arc<AtomicUsize>,
}

impl StageDispatch {
    /// Start the stage `key` with `units` granted units of `reservation` `id`: every unit's
    /// lease opens now, and each unit's driver starts pulling rows once its lease is granted.
    pub(crate) fn start(
        reservation: &Reservation,
        id: &str,
        key: &AiStageKey,
        units: usize,
    ) -> DFResult<Arc<Self>> {
        let route = key.clone();
        let window = reservation.config().ai_stream_window(&route)?;
        let (queue, receiver) = mpsc::channel(units.saturating_mul(window).max(1));
        let receiver = Arc::new(tokio::sync::Mutex::new(receiver));
        let dispatch = Arc::new(Self {
            window,
            queue,
            ready: Arc::new(AtomicUsize::new(0)),
            closed: reservation.closed().clone(),
            handle: reservation.handle().clone(),
            execution: reservation.execution().clone(),
        });
        for index in 0..units {
            let config = reservation.config().clone();
            let closed = reservation.closed().child_token();
            let (route, id) = (route.clone(), id.to_string());
            let lease = UnitLease::open(
                reservation,
                Box::pin(async move {
                    let unit = UnitRef {
                        reservation: &id,
                        unit: index,
                    };
                    config.ai_lease_on(&route, closed, Some(unit)).await
                }),
            );
            let unit = Arc::new(AiUnit {
                index,
                lease,
                credits: Arc::new(Semaphore::new(window)),
                exchanges: Arc::new(AtomicUsize::new(0)),
            });
            reservation
                .handle()
                .spawn(dispatch.clone().drive(unit, receiver.clone()));
        }
        Ok(dispatch)
    }

    /// The stage's window right now: the sum of its granted units' windows (one unit's before
    /// the first is granted). An operator's in-flight window follows it.
    pub(crate) fn window(&self) -> usize {
        self.window
            .saturating_mul(self.ready.load(Ordering::Acquire).max(1))
    }

    /// A new expression on this stage, with its own exchanges (one per (unit, connection), opened lazily with bounded reuse).
    pub(super) fn expression(self: &Arc<Self>, failure: Arc<TerminalFailure>) -> StageExpression {
        StageExpression {
            dispatch: self.clone(),
            expression: Arc::new(Expression {
                contract: Mutex::new(None),
                streams: Mutex::new(Streams::default()),
                failure,
                window: self.window,
                closed: self.closed.clone(),
                handle: self.handle.clone(),
            }),
        }
    }

    /// One unit's drivers: once its lease is granted, one per connection the unit uses.
    async fn drive(
        self: Arc<Self>,
        unit: Arc<AiUnit>,
        queue: Arc<tokio::sync::Mutex<mpsc::Receiver<Submission>>>,
    ) {
        let Some(leased) = unit.lease.ready().await else {
            // A failed unit lease already failed the query.
            return;
        };
        self.ready.fetch_add(1, Ordering::AcqRel);
        let connections = unit_connections().min(leased.1.connections).max(1);
        futures::future::join_all((0..connections).map(|connection| {
            // The first connection is the lease's own config; the others dial their own.
            let config = match connection {
                0 => leased.0.clone(),
                _ => leased.0.on_own_connection(),
            };
            self.pull(&unit, (connection, connections), config, &leased.0, &queue)
        }))
        .await;
    }

    /// One connection's driver: take a credit from the unit, then the next row, and send it on
    /// that row's expression's exchange on this connection. `connection` is `(this, of how many)`.
    async fn pull(
        &self,
        unit: &AiUnit,
        connection: (usize, usize),
        config: RemoteConfig,
        first: &RemoteConfig,
        queue: &tokio::sync::Mutex<mpsc::Receiver<Submission>>,
    ) {
        if connection.0 > 0 {
            // A further connection is extra bandwidth, dialed once the first connection is up
            // (whose failure fails the query, through its exchange): one that cannot be dialed is
            // left out, and the unit's other connections carry its rows (as a media lease skips
            // one).
            let dialed = tokio::select! {
                biased;
                _ = self.closed.cancelled() => return,
                dialed = async {
                    first.channel().await?;
                    config.channel().await
                } => dialed,
            };
            if dialed.is_err() {
                return;
            }
        }
        loop {
            let credit = tokio::select! {
                biased;
                _ = self.closed.cancelled() => return,
                credit = unit.credits.clone().acquire_owned() => match credit {
                    Ok(credit) => credit,
                    Err(_) => return,
                },
            };
            let submission = {
                let mut queue = tokio::select! {
                    biased;
                    _ = self.closed.cancelled() => return,
                    queue = queue.lock() => queue,
                };
                tokio::select! {
                    biased;
                    _ = self.closed.cancelled() => return,
                    submission = queue.recv() => submission,
                }
            };
            let Some(submission) = submission else { return };
            if submission.reply.is_closed() {
                // Nobody waits for this row any more: it is never sent, and the credit returns.
                continue;
            }
            let Some(stream) = submission.expression.stream_on(unit, connection, &config) else {
                // The expression already finished: the row is not needed.
                continue;
            };
            let stream = match stream {
                Ok(stream) => stream,
                Err(error) => {
                    let _ = submission
                        .reply
                        .send(Err(super::remote_status::TerminalError::of(&error)));
                    continue;
                }
            };
            let _ = submission.sent.send(());
            // A send waits for its exchange to take the row; the query's end stops the wait, so
            // no driver (and so no unit lease) outlives the query.
            tokio::select! {
                biased;
                _ = self.closed.cancelled() => return,
                () = stream.submit(submission.row, submission.reply, credit) => {}
            }
        }
    }

    fn ended(&self) -> datafusion::common::DataFusionError {
        match self.execution.upgrade() {
            Some(execution) if execution.is_cancelled() => execution.execution_error(),
            _ => exec_datafusion_err!("the query's AI stage ended before the row was sent"),
        }
    }
}

/// One expression's view of its stage: what a `RemoteBackend` submits rows through.
pub(crate) struct StageExpression {
    dispatch: Arc<StageDispatch>,
    expression: Arc<Expression>,
}

impl StageExpression {
    /// Send `input`'s rows (normally one) through the stage and return their replies in input
    /// order. Every row of one expression carries the same command and schema.
    pub(crate) async fn exchange(
        &self,
        cmd: &str,
        input: RecordBatch,
    ) -> DFResult<Vec<RecordBatch>> {
        self.expression.check_contract(cmd, &input.schema())?;
        let rows = futures::stream::iter(0..input.num_rows()).map(|index| {
            let row = input.slice(index, 1);
            async move { self.row(row).await.map(|row| (index, row)) }
        });
        let mut rows: Vec<_> = rows
            .buffer_unordered(self.dispatch.window())
            .try_collect()
            .await?;
        rows.sort_unstable_by_key(|(index, _)| *index);
        Ok(rows.into_iter().map(|(_, row)| row).collect())
    }

    async fn row(&self, row: RecordBatch) -> DFResult<RecordBatch> {
        let dispatch = &self.dispatch;
        let (reply, replied) = oneshot::channel();
        let (sent, sending) = oneshot::channel();
        let submission = Submission {
            expression: self.expression.clone(),
            row,
            reply,
            sent,
        };
        tokio::select! {
            biased;
            _ = dispatch.closed.cancelled() => return Err(dispatch.ended()),
            queued = dispatch.queue.send(submission) => queued.map_err(|_| dispatch.ended())?,
        }
        // Waiting for a unit's credit (and its lease) is bounded by the query, not by the row
        // deadline, which starts once a unit sends the row.
        tokio::select! {
            biased;
            _ = dispatch.closed.cancelled() => return Err(dispatch.ended()),
            sending = sending => sending.map_err(|_| dispatch.ended())?,
        }
        tokio::time::timeout(
            crate::config::env_secs("CHOWDER_AI_TIMEOUT_S", 600),
            replied,
        )
        .await
        .map_err(|_| exec_datafusion_err!("Flight AI row deadline exceeded"))?
        .map_err(|_| exec_datafusion_err!("AI stream cancelled before row completion"))?
        .map_err(|error| error.to_datafusion())
    }

    /// The expression's end before SQL EOF: half-close each of its exchanges and require a
    /// validated completion receipt and successful trailers from each.
    pub(crate) async fn finish(&self) -> DFResult<()> {
        self.expression.finish().await
    }
}

impl Drop for Expression {
    fn drop(&mut self) {
        // An expression that stops early (LIMIT on its branch, an operator closing) lets its
        // exchanges drain, holding their rows' credits until the server confirms the end, rather
        // than aborting them while the stage runs on. Whoever drops the last reference (the
        // backend, or a driver that just sent one of its rows) starts the drain. At the query's
        // end everything is dropped with the reservation instead.
        let streams = self.streams.get_mut().unwrap_or_else(|e| e.into_inner());
        if streams.finished || streams.by_unit.is_empty() || self.closed.is_cancelled() {
            return;
        }
        streams.finished = true;
        let streams: Vec<_> = streams.by_unit.drain().map(|(_, stream)| stream).collect();
        let closed = self.closed.clone();
        self.handle.spawn(async move {
            tokio::select! {
                biased;
                _ = closed.cancelled() => {}
                _ = futures::future::join_all(streams.iter().map(|stream| stream.finish())) => {}
            }
        });
    }
}

#[derive(Default)]
struct Streams {
    /// Set once the expression finished: no exchange opens afterwards.
    finished: bool,
    /// Keyed by (unit, connection).
    by_unit: std::collections::HashMap<(usize, usize), Arc<AiStream>>,
}

/// One exchange in its unit's count of open exchanges, held by the exchange's driver.
struct Live(Arc<AtomicUsize>);

impl Drop for Live {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

struct Expression {
    /// The command and input schema of the expression's rows, fixed by its first row.
    contract: Mutex<Option<(String, SchemaRef)>>,
    streams: Mutex<Streams>,
    failure: Arc<TerminalFailure>,
    window: usize,
    closed: CancellationToken,
    handle: Handle,
}

impl Expression {
    fn check_contract(&self, cmd: &str, schema: &SchemaRef) -> DFResult<()> {
        let mut contract = self.contract.lock().expect("AI expression lock");
        match contract.as_ref() {
            Some((command, input)) if command == cmd && input == schema => Ok(()),
            Some(_) => Err(exec_datafusion_err!(
                "AI stream request contract changed mid-execution"
            )),
            None => {
                *contract = Some((cmd.to_string(), schema.clone()));
                Ok(())
            }
        }
    }

    /// This expression's exchange on `unit`'s connection `(this, of how many)`, opened now if it
    /// has none there yet; `None` once the expression finished. An expression already on the
    /// unit opens another only while the unit holds fewer open exchanges than connections, and
    /// otherwise reuses its own: a unit holds at most connections - 1 more than the expressions
    /// with one open on it.
    fn stream_on(
        &self,
        unit: &AiUnit,
        (connection, connections): (usize, usize),
        config: &RemoteConfig,
    ) -> Option<DFResult<Arc<AiStream>>> {
        let slot = (unit.index, connection);
        let mut streams = self.streams.lock().expect("AI expression lock");
        if streams.finished {
            return None;
        }
        if let Some(stream) = streams.by_unit.get(&slot) {
            return Some(Ok(stream.clone()));
        }
        let mine = streams
            .by_unit
            .iter()
            .filter(|((index, _), _)| *index == unit.index)
            .min_by_key(|((_, connection), _)| *connection)
            .map(|(_, stream)| stream.clone());
        match mine {
            Some(stream)
                if unit
                    .exchanges
                    .try_update(Ordering::AcqRel, Ordering::Acquire, |opened| {
                        (opened < connections).then_some(opened + 1)
                    })
                    .is_err() =>
            {
                return Some(Ok(stream));
            }
            Some(_) => {}
            None => {
                unit.exchanges.fetch_add(1, Ordering::AcqRel);
            }
        }
        // Counted from here until the exchange has ended: the exchange's driver holds it, through
        // a drain after the expression ends early, an error or an abort. A failed open below
        // uncounts it at once.
        let live = Live(unit.exchanges.clone());
        let Some((command, schema)) = self.contract.lock().expect("AI expression lock").clone()
        else {
            return Some(Err(exec_datafusion_err!("an AI row without its contract")));
        };
        let stream = AiStream::on_unit(
            config.clone(),
            command,
            schema,
            self.window,
            self.failure.clone(),
            Box::new(live),
        )
        .map(Arc::new);
        if let Ok(stream) = &stream {
            streams.by_unit.insert(slot, stream.clone());
        }
        Some(stream)
    }

    async fn finish(&self) -> DFResult<()> {
        let streams: Vec<_> = {
            let mut streams = self.streams.lock().expect("AI expression lock");
            streams.finished = true;
            streams.by_unit.values().cloned().collect()
        };
        let mut first = None;
        for result in futures::future::join_all(streams.iter().map(|stream| stream.finish())).await
        {
            if let (Err(error), None) = (result, &first) {
                first = Some(error);
            }
        }
        first.map_or(Ok(()), Err)
    }
}
