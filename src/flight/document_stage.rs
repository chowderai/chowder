//! A query's document stage over its granted parse units (src/flight/reservation.rs,
//! "Documents"). Query-owned: the reservation holds one, and every `read_documents` scan of the
//! query sends its sources here.
//!
//! - **Lanes come from the grant:** `units × lanes_per_unit` document lanes, leased once at the
//!   grant, all at once, each naming its unit. Every lane's server must state the control
//!   server's document contract. Lanes do not grow with the backlog.
//! - **Credits are shared, exchanges are per scan.** A parse exchange's command is per scan (its
//!   `kind`, `columns`, `filters` and exchange-wide `limit`), so scans never share one: each scan
//!   opens its own exchange on a lane when it first has a source for that lane, sharing the
//!   lane's lease and connection. Each lane has a semaphore of its `document_source_window`
//!   source slots for the whole query.
//! - **One FIFO queue of `(scan, source)`** for the stage. A lane's driver takes a slot, then the
//!   next item, and sends that source on that scan's exchange for the lane; the slot is released
//!   at the source's `parse_source_done` (its retirement on the server) or when that exchange
//!   ends. The server grants per exchange, as before, and the client answers a grant only with a
//!   slot in hand, so sources in process on a lane never exceed its window, however many scans.
//! - **Results route back per scan by construction:** each exchange carries one scan's pages,
//!   merged in completion order into that scan's stream. A document never spans lanes.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use arrow::array::{Array, RecordBatch, StringArray};
use arrow::datatypes::SchemaRef;
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use futures::stream::{BoxStream, StreamExt};
use serde_json::{json, Value};
use tokio::sync::{mpsc, Notify, OwnedSemaphorePermit, Semaphore};
use tokio_util::sync::CancellationToken;

use super::data_lease::{DocumentLease, UnitRef};
use super::parse::{ParseEvent, ParseSources, SharedSources};
use super::reservation::{DocumentContract, Reservation, UnitLease};
use super::RemoteConfig;
use crate::query_cancel::QueryCancellation;

/// One lane's parse stream for a scan, or the scan's merged lanes.
pub(crate) type ParseStream = BoxStream<'static, DFResult<ParseEvent>>;

/// A leased document lane: its lease and the pinned connection that reaches its server.
pub(crate) struct LaneServer {
    _lease: DocumentLease,
    config: RemoteConfig,
}

impl super::reservation::UnitEnd for LaneServer {
    fn ended(&self) -> CancellationToken {
        self._lease.ended()
    }
}

struct DocLane {
    index: usize,
    lease: UnitLease<LaneServer>,
    slots: Arc<Semaphore>,
}

struct Item {
    scan: Arc<StageScan>,
    source: RecordBatch,
}

/// The query's document stage: its lanes, their source slots and the stage's queue.
pub(crate) struct DocumentStage {
    /// Each lane's `document_source_window`.
    window: usize,
    ready: AtomicUsize,
    queue: mpsc::Sender<Item>,
    closed: CancellationToken,
    execution: Weak<QueryCancellation>,
}

impl DocumentStage {
    /// Start the stage with `units × lanes_per_unit` lanes of reservation `id`: every lane's lease
    /// opens now, and each lane's driver starts taking sources once its lease is granted.
    pub(crate) fn start(
        reservation: &Reservation,
        id: &str,
        units: usize,
        lanes_per_unit: usize,
        contract: Option<DocumentContract>,
    ) -> Arc<Self> {
        let lanes = units.saturating_mul(lanes_per_unit).max(1);
        let window = contract.as_ref().map_or(1, |contract| contract.window);
        let (queue, receiver) = mpsc::channel(lanes);
        let receiver = Arc::new(tokio::sync::Mutex::new(receiver));
        let stage = Arc::new(Self {
            window,
            ready: AtomicUsize::new(0),
            queue,
            closed: reservation.closed().clone(),
            execution: reservation.execution().clone(),
        });
        for index in 0..lanes {
            let config = reservation.config().clone();
            let closed = reservation.closed().child_token();
            let id = id.to_string();
            let contract = contract.clone();
            let lease = UnitLease::open(
                reservation,
                Box::pin(async move {
                    let unit = UnitRef {
                        reservation: &id,
                        unit: index / lanes_per_unit,
                    };
                    lane_server(&config, index, closed, unit, contract).await
                }),
            );
            let lane = Arc::new(DocLane {
                index,
                lease,
                slots: Arc::new(Semaphore::new(window)),
            });
            reservation
                .handle()
                .spawn(stage.clone().drive(lane, receiver.clone()));
        }
        stage
    }

    /// The stage's window right now: the sum of its granted lanes' windows (one lane's before the
    /// first is granted). A scan's own source window still caps that scan inside it.
    pub(crate) fn window(&self) -> usize {
        self.window
            .saturating_mul(self.ready.load(Ordering::Acquire).max(1))
    }

    /// A new scan on this stage, with `command` (its parse request) and `schema` (its pages).
    /// `stop` ends it (the scan's stream closing, its query stopping).
    pub(crate) fn scan(
        &self,
        command: Value,
        schema: SchemaRef,
        stop: CancellationToken,
    ) -> Arc<StageScan> {
        Arc::new(StageScan {
            command,
            schema,
            stop,
            exchanges: Mutex::new(HashMap::new()),
            feed: Arc::new(LaneFeed::default()),
            // One for the unfinished scan itself: see `StageScan::queued`.
            queued: AtomicUsize::new(1),
            finished: AtomicBool::new(false),
        })
    }

    /// Queue `scan`'s next `source` (one row of the parse input schema) for the next lane with a
    /// free slot. Waits while the stage's queue is full.
    pub(crate) async fn submit(&self, scan: &Arc<StageScan>, source: RecordBatch) -> DFResult<()> {
        scan.queued.fetch_add(1, Ordering::AcqRel);
        let item = Item {
            scan: scan.clone(),
            source,
        };
        let sent = tokio::select! {
            biased;
            _ = self.closed.cancelled() => Err(self.ended()),
            _ = scan.stop.cancelled() => Err(exec_datafusion_err!("parse exchange cancelled")),
            sent = self.queue.send(item) => sent.map_err(|_| self.ended()),
        };
        if sent.is_err() {
            scan.dequeued();
        }
        sent
    }

    fn ended(&self) -> datafusion::common::DataFusionError {
        match self.execution.upgrade() {
            Some(execution) if execution.is_cancelled() => execution.execution_error(),
            _ => exec_datafusion_err!("the query's document stage ended"),
        }
    }

    /// One lane's driver: once its lease is granted, take a slot, then the next item, and send
    /// that source on its scan's exchange for this lane.
    async fn drive(
        self: Arc<Self>,
        lane: Arc<DocLane>,
        queue: Arc<tokio::sync::Mutex<mpsc::Receiver<Item>>>,
    ) {
        let Some(server) = lane.lease.ready().await else {
            // A failed lane lease already failed the query.
            return;
        };
        self.ready.fetch_add(1, Ordering::AcqRel);
        loop {
            let slot = tokio::select! {
                biased;
                _ = self.closed.cancelled() => return,
                slot = lane.slots.clone().acquire_owned() => match slot {
                    Ok(slot) => slot,
                    Err(_) => return,
                },
            };
            let item = {
                let mut queue = tokio::select! {
                    biased;
                    _ = self.closed.cancelled() => return,
                    queue = queue.lock() => queue,
                };
                tokio::select! {
                    biased;
                    _ = self.closed.cancelled() => return,
                    item = queue.recv() => item,
                }
            };
            let Some(Item { scan, source }) = item else {
                return;
            };
            scan.route(lane.index, &server.config, self.window, slot, source)
                .await;
            scan.dequeued();
        }
    }
}

/// The lane's lease, its pinned connection, and the check that its server states the control
/// server's document contract.
async fn lane_server(
    config: &RemoteConfig,
    lane: usize,
    closed: CancellationToken,
    unit: UnitRef<'_>,
    contract: Option<DocumentContract>,
) -> DFResult<LaneServer> {
    let lease = config.document_lease(lane, closed, Some(unit)).await?;
    let lane_config = RemoteConfig::for_lease(&lease.location, &lease.token)
        .ok_or_else(|| exec_datafusion_err!("invalid document lane location"))?
        .with_pinned_trust(lease.ca_pem.clone(), lease.server_name.clone())?;
    let checked = lane_config.clone();
    let body = crate::execution_boundary::run(move || checked.raw_capabilities(None)).await?;
    let stated = serde_json::from_slice::<Value>(&body)
        .ok()
        .as_ref()
        .and_then(DocumentContract::of);
    if stated != contract {
        return Err(exec_datafusion_err!(
            "a document lane's server has a different contract"
        ));
    }
    Ok(LaneServer {
        _lease: lease,
        config: lane_config,
    })
}

/// New lane streams for a scan's reader, and the signal that wakes it.
pub(crate) struct LaneFeed {
    /// Opened lane streams the reader has not merged yet; `None` once the reader retired.
    added: Mutex<Option<Vec<ParseStream>>>,
    notify: Notify,
    /// Every source of the scan has been routed and its lanes' uploads closed.
    complete: AtomicBool,
}

impl Default for LaneFeed {
    /// A feed still open for lanes: its reader waits for them until it is complete.
    fn default() -> Self {
        Self {
            added: Mutex::new(Some(Vec::new())),
            notify: Notify::new(),
            complete: AtomicBool::new(false),
        }
    }
}

impl LaneFeed {
    /// A feed whose reader ends with its merged streams (one fixed set of lanes).
    pub(crate) fn closed() -> Arc<Self> {
        let feed = Self::default();
        feed.complete.store(true, Ordering::Release);
        Arc::new(feed)
    }

    /// Hand a new lane stream to the reader; dropped (cancelling its exchange) once it retired.
    pub(crate) fn add(&self, stream: ParseStream) -> bool {
        let added = match self
            .added
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
        {
            Some(added) => {
                added.push(stream);
                true
            }
            None => false,
        };
        self.notify.notify_one();
        added
    }

    /// The streams added since the last call.
    pub(crate) fn take(&self) -> Vec<ParseStream> {
        self.added
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    /// No further streams: the reader retired. Unmerged streams are dropped.
    pub(crate) fn retire(&self) {
        self.added.lock().unwrap_or_else(|e| e.into_inner()).take();
        self.notify.notify_one();
    }

    /// Whether the producer has signaled completion (distinct from reader retirement).
    pub(crate) fn is_complete(&self) -> bool {
        self.complete.load(Ordering::Acquire)
    }

    /// Wait for a new stream or completion.
    pub(crate) async fn changed(&self) {
        self.notify.notified().await;
    }

    fn mark_complete(&self) {
        self.complete.store(true, Ordering::Release);
        self.notify.notify_one();
    }
}

struct LaneExchange {
    /// The exchange's source feed; dropped when the scan's sources are complete, which ends its
    /// upload after the last source.
    sources: Option<mpsc::Sender<RecordBatch>>,
    /// Slots held by the exchange's sources in process, by source name.
    inflight: Arc<Mutex<HashMap<String, OwnedSemaphorePermit>>>,
    /// Cancelled once the exchange's stream ended (complete, failed, or stopped at its LIMIT).
    ended: CancellationToken,
}

/// One scan on the document stage: its per-lane exchanges and its reader's feed.
pub(crate) struct StageScan {
    command: Value,
    schema: SchemaRef,
    stop: CancellationToken,
    exchanges: Mutex<HashMap<usize, LaneExchange>>,
    feed: Arc<LaneFeed>,
    /// Sources submitted and not yet routed to a lane, plus one until the scan finishes: whoever
    /// takes it to zero completes the scan, so finishing and the last routing never both miss it.
    queued: AtomicUsize,
    /// The scan sends no more sources (its own count was given back).
    finished: AtomicBool,
}

impl StageScan {
    /// The scan's reader feed.
    pub(crate) fn feed(&self) -> Arc<LaneFeed> {
        self.feed.clone()
    }

    /// The scan sends no more sources: once every queued source is routed, its lanes' uploads end.
    pub(crate) fn finish(&self) {
        if !self.finished.swap(true, Ordering::AcqRel) {
            self.dequeued();
        }
    }

    /// The scan stopped (its stream closed or the query stopped): its queued sources are dropped.
    pub(crate) fn stop(&self) {
        self.stop.cancel();
        if !self.finished.swap(true, Ordering::AcqRel) {
            self.queued.fetch_sub(1, Ordering::AcqRel);
        }
        self.complete();
    }

    fn dequeued(&self) {
        if self.queued.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.complete();
        }
    }

    /// Every source is routed: close each lane exchange's sources (ending its upload after the
    /// last), and tell the reader no lane will be added. Idempotent.
    fn complete(&self) {
        let senders: Vec<_> = self
            .exchanges
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values_mut()
            .filter_map(|exchange| exchange.sources.take())
            .collect();
        drop(senders);
        self.feed.mark_complete();
    }

    /// Send `source` on this scan's exchange for `lane` (opened now if it has none), holding
    /// `slot` until the server retires the source or the exchange ends.
    async fn route(
        &self,
        lane: usize,
        config: &RemoteConfig,
        window: usize,
        slot: OwnedSemaphorePermit,
        source: RecordBatch,
    ) {
        if self.stop.is_cancelled() {
            return;
        }
        let Some(name) = source_name(&source) else {
            self.fail(exec_datafusion_err!("a parse source without a name"));
            return;
        };
        let opened = {
            let exchanges = self.exchanges.lock().unwrap_or_else(|e| e.into_inner());
            exchanges.get(&lane).map(|exchange| {
                (
                    exchange
                        .sources
                        .clone()
                        .filter(|_| !exchange.ended.is_cancelled()),
                    exchange.inflight.clone(),
                    exchange.ended.clone(),
                )
            })
        };
        let (sender, inflight, ended) = match opened {
            Some((Some(sender), inflight, ended)) => (sender, inflight, ended),
            // The exchange already ended. At its LIMIT the source is not needed; without one, a
            // lane that ends before its sources would lose this source's pages.
            Some((None, _, _)) => {
                if self.command["limit"].is_null() && !self.feed.is_complete() {
                    self.fail(exec_datafusion_err!(
                        "remote document stream ended before its sources"
                    ));
                }
                return;
            }
            None => match self.open(lane, config, window).await {
                Ok(opened) => opened,
                Err(error) => {
                    self.fail(error);
                    return;
                }
            },
        };
        inflight
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(name.clone(), slot);
        let sent = tokio::select! {
            biased;
            _ = self.stop.cancelled() => false,
            _ = ended.cancelled() => false,
            sent = sender.send(source) => sent.is_ok(),
        };
        if !sent {
            inflight
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&name);
        }
    }

    async fn open(
        &self,
        lane: usize,
        config: &RemoteConfig,
        window: usize,
    ) -> DFResult<(
        mpsc::Sender<RecordBatch>,
        Arc<Mutex<HashMap<String, OwnedSemaphorePermit>>>,
        CancellationToken,
    )> {
        let (sender, receiver) = mpsc::channel(window.max(1));
        let sources = ParseSources(SharedSources::new(receiver), Arc::new(AtomicUsize::new(0)));
        let mut command = self.command.clone();
        command["source_concurrency"] = json!(window);
        let stream = tokio::select! {
            biased;
            _ = self.stop.cancelled() => return Err(exec_datafusion_err!("parse exchange cancelled")),
            opened = super::open_sources_exchange(config.clone(), command, sources, self.schema.clone()) => opened?,
        };
        let inflight = Arc::new(Mutex::new(HashMap::new()));
        let ended = CancellationToken::new();
        if !self
            .feed
            .add(tracked(stream, inflight.clone(), ended.clone()))
        {
            return Err(exec_datafusion_err!("parse exchange closed"));
        }
        let mut exchanges = self.exchanges.lock().unwrap_or_else(|e| e.into_inner());
        // Completed while this lane opened: its upload ends at once.
        let sources = (!self.feed.is_complete()).then(|| sender.clone());
        exchanges.insert(
            lane,
            LaneExchange {
                sources,
                inflight: inflight.clone(),
                ended: ended.clone(),
            },
        );
        Ok((sender, inflight, ended))
    }

    /// End the scan's stream with `error`: its reader reports it.
    fn fail(&self, error: datafusion::common::DataFusionError) {
        self.feed
            .add(futures::stream::once(async move { Err(error) }).boxed());
    }
}

/// A lane exchange's stream that releases a source's slot at its `parse_source_done`, and every
/// slot it still holds when it ends (completed, failed or dropped).
fn tracked(
    stream: ParseStream,
    inflight: Arc<Mutex<HashMap<String, OwnedSemaphorePermit>>>,
    ended: CancellationToken,
) -> ParseStream {
    struct Release(
        Arc<Mutex<HashMap<String, OwnedSemaphorePermit>>>,
        CancellationToken,
    );
    impl Drop for Release {
        fn drop(&mut self) {
            self.1.cancel();
            self.0.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }
    let release = Release(inflight, ended);
    stream
        .map(move |event| {
            if let Ok(ParseEvent::SourceDone(name)) = &event {
                release
                    .0
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(name);
            }
            event
        })
        .boxed()
}

fn source_name(source: &RecordBatch) -> Option<String> {
    let names = source.column(0).as_any().downcast_ref::<StringArray>()?;
    (source.num_rows() == 1 && !names.is_null(0)).then(|| names.value(0).to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan() -> Arc<StageScan> {
        Arc::new(StageScan {
            command: json!({ "limit": null }),
            schema: Arc::new(arrow::datatypes::Schema::empty()),
            stop: CancellationToken::new(),
            exchanges: Mutex::new(HashMap::new()),
            feed: Arc::new(LaneFeed::default()),
            // One for the unfinished scan itself: see `StageScan::queued`.
            queued: AtomicUsize::new(1),
            finished: AtomicBool::new(false),
        })
    }

    #[test]
    fn a_scan_completes_only_once_finished_with_every_source_routed() {
        let scan = scan();
        scan.queued.fetch_add(2, Ordering::AcqRel);
        scan.finish();
        assert!(!scan.feed.is_complete(), "two sources are still queued");
        scan.dequeued();
        assert!(!scan.feed.is_complete());
        scan.dequeued();
        assert!(scan.feed.is_complete());
        // Unfinished, an empty queue is not the end: more sources may come.
        let open = scan_open();
        assert!(!open.feed.is_complete());
    }

    fn scan_open() -> Arc<StageScan> {
        let scan = scan();
        scan.queued.fetch_add(1, Ordering::AcqRel);
        scan.dequeued();
        assert_eq!(
            scan.queued.load(Ordering::Acquire),
            1,
            "the scan's own count remains"
        );
        scan
    }

    #[test]
    fn completion_closes_every_lanes_sources() {
        let scan = scan();
        let (sender, mut receiver) = mpsc::channel::<RecordBatch>(1);
        scan.exchanges.lock().unwrap().insert(
            0,
            LaneExchange {
                sources: Some(sender),
                inflight: Arc::default(),
                ended: CancellationToken::new(),
            },
        );
        scan.finish();
        assert!(receiver.try_recv().is_err());
        assert!(
            matches!(
                receiver.try_recv(),
                Err(mpsc::error::TryRecvError::Disconnected)
            ),
            "the lane's upload did not end"
        );
    }

    #[test]
    fn a_feed_hands_new_lanes_to_its_reader_until_it_retires() {
        let feed = LaneFeed::default();
        assert!(feed.add(futures::stream::empty().boxed()));
        assert_eq!(feed.take().len(), 1);
        assert!(feed.take().is_empty());
        feed.retire();
        assert!(
            !feed.add(futures::stream::empty().boxed()),
            "a retired feed takes no lane"
        );
        assert!(LaneFeed::closed().is_complete());
    }

    #[tokio::test]
    async fn a_lanes_slot_returns_at_its_sources_completion_or_the_exchanges_end() {
        let slots = Arc::new(Semaphore::new(2));
        let inflight = Arc::new(Mutex::new(HashMap::new()));
        for name in ["a.pdf", "b.pdf"] {
            inflight
                .lock()
                .unwrap()
                .insert(name.to_string(), slots.clone().try_acquire_owned().unwrap());
        }
        assert_eq!(slots.available_permits(), 0);
        let ended = CancellationToken::new();
        let events: Vec<DFResult<ParseEvent>> = vec![Ok(ParseEvent::SourceDone("a.pdf".into()))];
        let mut stream = tracked(
            futures::stream::iter(events)
                .chain(futures::stream::pending())
                .boxed(),
            inflight.clone(),
            ended.clone(),
        );
        assert!(matches!(
            stream.next().await,
            Some(Ok(ParseEvent::SourceDone(_)))
        ));
        assert_eq!(slots.available_permits(), 1, "a.pdf's server retired it");
        assert!(!ended.is_cancelled());
        drop(stream);
        assert_eq!(
            slots.available_permits(),
            2,
            "the exchange ended: b.pdf's slot returns"
        );
        assert!(ended.is_cancelled());
    }

    #[tokio::test]
    async fn a_lane_that_ended_without_a_limit_fails_the_scan() {
        let scan = scan();
        let ended = CancellationToken::new();
        ended.cancel();
        let (sender, _receiver) = mpsc::channel::<RecordBatch>(1);
        scan.exchanges.lock().unwrap().insert(
            0,
            LaneExchange {
                sources: Some(sender),
                inflight: Arc::default(),
                ended,
            },
        );
        let names = StringArray::from(vec![Some("a.pdf")]);
        let source = RecordBatch::try_new(
            Arc::new(arrow::datatypes::Schema::new(vec![
                arrow::datatypes::Field::new("name", arrow::datatypes::DataType::Utf8, true),
            ])),
            vec![Arc::new(names)],
        )
        .unwrap();
        let slot = Arc::new(Semaphore::new(1)).try_acquire_owned().unwrap();
        let config = RemoteConfig::resolve(Some("grpc://127.0.0.1:1".into()), None)
            .unwrap()
            .unwrap();
        scan.route(0, &config, 1, slot, source).await;
        let mut failed = scan.feed.take();
        assert_eq!(failed.len(), 1);
        let error = failed[0].next().await.unwrap().err().unwrap();
        assert!(
            error.to_string().contains("ended before its sources"),
            "{error}"
        );
    }
}
