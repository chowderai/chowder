//! Shared native Flight ingress. Deployment policy and model work stay behind
//! the required handler interface; RPC lifetime and cancellation stay here.
//! Python bridges deployment policy and semantic backend work, not byte dispatch.
use arrow_flight::flight_service_server::FlightService;
use arrow_flight::*;
use futures::{stream::BoxStream, Stream, StreamExt, TryStreamExt};
use std::sync::{Arc, OnceLock};
use tokio_util::sync::CancellationToken;
use tonic::{metadata::MetadataMap, Request, Response, Status, Streaming};

pub type ReplyStream<T> = BoxStream<'static, std::result::Result<T, Status>>;

/// Preserve Tonic's normal socket policy when serving a prebound listener.
/// `serve_with_incoming_shutdown` does not apply the builder's TCP options.
/// Small bidirectional range/control messages must not wait for Nagle batching.
pub(crate) fn tcp_incoming(
    listener: tokio::net::TcpListener,
) -> tonic::transport::server::TcpIncoming {
    tonic::transport::server::TcpIncoming::from(listener).with_nodelay(Some(true))
}

/// A served connection that the server can close on its own, whatever its peer does.
///
/// Tonic's graceful shutdown waits for every connection to close. HTTP/2 closes one only
/// after the peer acknowledges the GOAWAY ping, so a peer that is gone without the
/// transport saying so — e.g. behind an intermediary that holds its connection open —
/// holds shutdown forever. Once `severed` is cancelled, every read and write fails, so
/// hyper ends the connection and its streams as if the peer had disconnected.
pub(crate) struct Severable {
    inner: tokio::net::TcpStream,
    /// This connection's own child token: waiting on it never contends with other connections.
    severed: std::pin::Pin<Box<tokio_util::sync::WaitForCancellationFutureOwned>>,
    token: CancellationToken,
}

impl Severable {
    fn new(inner: tokio::net::TcpStream, severed: &CancellationToken) -> Self {
        let token = severed.child_token();
        Self {
            inner,
            severed: Box::pin(token.clone().cancelled_owned()),
            token,
        }
    }

    /// Run one I/O call unless severed. Each call checks this connection's own (uncontended)
    /// token; only a call that would wait registers the task to be woken when it is severed.
    fn io<T>(
        &mut self,
        cx: &mut std::task::Context<'_>,
        call: impl FnOnce(
            std::pin::Pin<&mut tokio::net::TcpStream>,
            &mut std::task::Context<'_>,
        ) -> std::task::Poll<std::io::Result<T>>,
    ) -> std::task::Poll<std::io::Result<T>> {
        use std::future::Future;
        use std::task::Poll;
        let severed = || {
            Poll::Ready(Err(std::io::Error::new(
                std::io::ErrorKind::ConnectionAborted,
                "server shutdown grace elapsed",
            )))
        };
        if self.token.is_cancelled() {
            return severed();
        }
        match call(std::pin::Pin::new(&mut self.inner), cx) {
            Poll::Pending if self.severed.as_mut().poll(cx).is_ready() => severed(),
            other => other,
        }
    }
}

impl tokio::io::AsyncRead for Severable {
    fn poll_read(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        self.io(cx, |io, cx| io.poll_read(cx, buf))
    }
}

impl tokio::io::AsyncWrite for Severable {
    fn poll_write(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        self.io(cx, |io, cx| io.poll_write(cx, buf))
    }

    fn poll_write_vectored(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        bufs: &[std::io::IoSlice<'_>],
    ) -> std::task::Poll<std::io::Result<usize>> {
        self.io(cx, |io, cx| io.poll_write_vectored(cx, bufs))
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    fn poll_flush(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        self.io(cx, |io, cx| io.poll_flush(cx))
    }

    fn poll_shutdown(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        self.io(cx, |io, cx| io.poll_shutdown(cx))
    }
}

impl tonic::transport::server::Connected for Severable {
    type ConnectInfo = <tokio::net::TcpStream as tonic::transport::server::Connected>::ConnectInfo;

    fn connect_info(&self) -> Self::ConnectInfo {
        self.inner.connect_info()
    }
}

/// [`tcp_incoming`] whose connections all close once `severed` is cancelled.
pub(crate) fn severable_incoming(
    listener: tokio::net::TcpListener,
    severed: CancellationToken,
) -> impl Stream<Item = std::io::Result<Severable>> + Send + 'static {
    tcp_incoming(listener).map(move |io| io.map(|io| Severable::new(io, &severed)))
}

pub(crate) type EncodedBatch = std::vec::IntoIter<FlightData>;

/// Preserve one semantic batch as one wire batch, including zero-row control
/// batches. Arrow's streaming splitter drops empty batches; that would lose
/// attached source-admission metadata and violate media's one-batch/one-credit
/// contract. Use upstream IPC encoding without splitting or dictionary hydration.
pub(crate) fn encode_batch(
    batch: arrow::record_batch::RecordBatch,
) -> std::result::Result<EncodedBatch, Status> {
    use arrow::ipc::writer::{
        CompressionContext, DictionaryTracker, IpcDataGenerator, IpcWriteOptions,
    };
    let generator = IpcDataGenerator::default();
    let options = IpcWriteOptions::default();
    let mut dictionaries = DictionaryTracker::new(false);
    // Register the same dictionary IDs as the published schema before encoding
    // values. The generic batches_to_flight_data utility does not initialize its
    // tracker from the schema in our pinned Arrow release.
    generator.schema_to_bytes_with_dictionary_tracker(&batch.schema(), &mut dictionaries, &options);
    let (values, batch) = generator
        .encode(
            &batch,
            &mut dictionaries,
            &options,
            &mut CompressionContext::default(),
        )
        .map_err(|error| Status::invalid_argument(error.to_string()))?;
    Ok(values
        .into_iter()
        .chain(std::iter::once(batch))
        .map(Into::into)
        .collect::<Vec<_>>()
        .into_iter())
}

/// Preserve one request identity across IPC frames. PyArrow sends a descriptor-
/// only opening frame and repeats that descriptor on its schema frame.
pub(crate) fn input_frames(
    input: impl Stream<Item = std::result::Result<FlightData, Status>> + Send + 'static,
) -> impl Stream<Item = std::result::Result<FlightData, error::FlightError>> + Send {
    let mut first = true;
    let mut descriptor = None;
    input
        .map_err(error::FlightError::from)
        .try_filter_map(move |frame| {
            let opening = std::mem::replace(&mut first, false);
            if opening {
                descriptor = frame.flight_descriptor.clone();
            }
            let result =
                if frame.flight_descriptor.is_some() && frame.flight_descriptor != descriptor {
                    Err(error::FlightError::protocol("changed exchange descriptor"))
                } else if opening
                    && frame.data_header.is_empty()
                    && frame.data_body.is_empty()
                    && frame.app_metadata.is_empty()
                {
                    Ok(None)
                } else {
                    Ok(Some(frame))
                };
            futures::future::ready(result)
        })
}

/// One exchange's terminal authority. Child cancellation cannot mask its error
/// in the ingress parent's shutdown branch. Shared by media and batch adapters.
pub(crate) struct ExchangeLifetime {
    pub(crate) stop: CancellationToken,
    error: OnceLock<Status>,
    deadline: tokio::sync::watch::Sender<Option<tokio::time::Instant>>,
}

impl ExchangeLifetime {
    pub(crate) fn new(parent: CancellationToken) -> Self {
        Self {
            stop: parent.child_token(),
            error: OnceLock::new(),
            deadline: tokio::sync::watch::channel(None).0,
        }
    }
    pub(crate) fn status(&self) -> Status {
        self.error
            .get()
            .cloned()
            .unwrap_or_else(|| Status::cancelled("Flight exchange closed"))
    }
    pub(crate) fn fail(&self, error: Status) {
        let _ = self.error.set(error);
        self.stop.cancel();
    }

    pub(crate) fn backend_closed(&self, message: &'static str) -> Status {
        // Failure can land after select polls cancellation but before it sees
        // channel EOF. Preserve that terminal status rather than masking it.
        self.check()
            .err()
            .unwrap_or_else(|| Status::internal(message))
    }

    /// Tighten an exchange-owned deadline; existing transport waits observe it.
    /// No timer task, polling thread, or borrowed Python callback is retained.
    pub(crate) fn configure_deadline(
        &self,
        remaining: std::time::Duration,
    ) -> std::result::Result<(), Status> {
        let at = tokio::time::Instant::now()
            .checked_add(remaining)
            .ok_or_else(|| Status::invalid_argument("invalid exchange deadline"))?;
        self.deadline.send_modify(|deadline| {
            *deadline = Some(deadline.map_or(at, |previous| previous.min(at)));
        });
        Ok(())
    }

    pub(crate) fn check(&self) -> std::result::Result<(), Status> {
        if self
            .deadline
            .borrow()
            .is_some_and(|at| at <= tokio::time::Instant::now())
        {
            self.fail(Status::deadline_exceeded(
                "exchange request deadline exceeded",
            ));
        }
        if self.stop.is_cancelled() {
            Err(self.status())
        } else {
            Ok(())
        }
    }

    pub(crate) async fn cancelled(&self) {
        let mut deadline = self.deadline.subscribe();
        loop {
            if self.check().is_err() {
                return;
            }
            let current = *deadline.borrow_and_update();
            tokio::select! { biased;
                _ = self.stop.cancelled() => return,
                _ = async { match current {
                    Some(at) => tokio::time::sleep_until(at).await,
                    None => futures::future::pending().await,
                }} => { self.fail(Status::deadline_exceeded("exchange request deadline exceeded")); return; },
                _ = deadline.changed() => {},
            }
        }
    }
}

#[tonic::async_trait]
pub trait FlightHandler: Send + Sync + 'static {
    /// What authentication established about the caller. Authorization runs once
    /// per request, and its result travels with that request.
    type Identity: Send + 'static;

    /// Every supported request must pass deployment authentication before its
    /// body or handler is consumed. No permissive default implementation.
    async fn authorize(
        &self,
        metadata: &MetadataMap,
    ) -> std::result::Result<Self::Identity, Status>;
    async fn action(
        &self,
        action: Action,
        metadata: MetadataMap,
        identity: Self::Identity,
        stop: CancellationToken,
    ) -> std::result::Result<ReplyStream<arrow_flight::Result>, Status>;
    async fn exchange(
        &self,
        input: Streaming<FlightData>,
        metadata: MetadataMap,
        identity: Self::Identity,
        stop: CancellationToken,
    ) -> std::result::Result<ReplyStream<FlightData>, Status>;
}

pub struct FlightIngress<H: FlightHandler> {
    handler: Arc<H>,
    stop: CancellationToken,
}

impl<H: FlightHandler> Clone for FlightIngress<H> {
    fn clone(&self) -> Self {
        Self {
            handler: self.handler.clone(),
            stop: self.stop.clone(),
        }
    }
}

impl<H: FlightHandler> FlightIngress<H> {
    pub fn new(handler: Arc<H>, stop: CancellationToken) -> Self {
        Self { handler, stop }
    }
}

fn scoped<T: Send + 'static>(
    input: ReplyStream<T>,
    stop: CancellationToken,
    guard: tokio_util::sync::DropGuard,
) -> ReplyStream<T> {
    futures::stream::try_unfold(
        (input, stop, guard),
        |(mut input, stop, guard)| async move {
            tokio::select! {
                biased;
                _ = stop.cancelled() => Err(Status::cancelled("Flight request cancelled")),
                item = input.next() => match item {
                    Some(Ok(item)) => Ok(Some((item, (input, stop, guard)))),
                    Some(Err(error)) => Err(error),
                    None => Ok(None),
                }
            }
        },
    )
    .boxed()
}

#[tonic::async_trait]
impl<H: FlightHandler> FlightService for FlightIngress<H> {
    type HandshakeStream = ReplyStream<HandshakeResponse>;
    type ListFlightsStream = ReplyStream<FlightInfo>;
    type DoGetStream = ReplyStream<FlightData>;
    type DoPutStream = ReplyStream<PutResult>;
    type DoActionStream = ReplyStream<arrow_flight::Result>;
    type ListActionsStream = ReplyStream<ActionType>;
    type DoExchangeStream = ReplyStream<FlightData>;

    async fn handshake(
        &self,
        _: Request<Streaming<HandshakeRequest>>,
    ) -> std::result::Result<Response<Self::HandshakeStream>, Status> {
        Err(Status::unimplemented("handshake"))
    }
    async fn list_flights(
        &self,
        _: Request<Criteria>,
    ) -> std::result::Result<Response<Self::ListFlightsStream>, Status> {
        Err(Status::unimplemented("list_flights"))
    }
    async fn get_flight_info(
        &self,
        _: Request<FlightDescriptor>,
    ) -> std::result::Result<Response<FlightInfo>, Status> {
        Err(Status::unimplemented("get_flight_info"))
    }
    async fn poll_flight_info(
        &self,
        _: Request<FlightDescriptor>,
    ) -> std::result::Result<Response<PollInfo>, Status> {
        Err(Status::unimplemented("poll_flight_info"))
    }
    async fn get_schema(
        &self,
        _: Request<FlightDescriptor>,
    ) -> std::result::Result<Response<SchemaResult>, Status> {
        Err(Status::unimplemented("get_schema"))
    }
    async fn do_get(
        &self,
        _: Request<Ticket>,
    ) -> std::result::Result<Response<Self::DoGetStream>, Status> {
        Err(Status::unimplemented("do_get"))
    }
    async fn do_put(
        &self,
        _: Request<Streaming<FlightData>>,
    ) -> std::result::Result<Response<Self::DoPutStream>, Status> {
        Err(Status::unimplemented("do_put"))
    }
    async fn list_actions(
        &self,
        _: Request<Empty>,
    ) -> std::result::Result<Response<Self::ListActionsStream>, Status> {
        Err(Status::unimplemented("list_actions"))
    }

    async fn do_action(
        &self,
        request: Request<Action>,
    ) -> std::result::Result<Response<Self::DoActionStream>, Status> {
        let stop = self.stop.child_token();
        let guard = stop.clone().drop_guard();
        tokio::select! {
            biased;
            _ = stop.cancelled() => Err(Status::cancelled("server shutting down")),
            result = async {
                let identity = self.handler.authorize(request.metadata()).await?;
                let metadata = request.metadata().clone();
                self.handler
                    .action(request.into_inner(), metadata, identity, stop.clone())
                    .await
            } => Ok(Response::new(scoped(result?, stop, guard))),
        }
    }

    async fn do_exchange(
        &self,
        request: Request<Streaming<FlightData>>,
    ) -> std::result::Result<Response<Self::DoExchangeStream>, Status> {
        let stop = self.stop.child_token();
        let guard = stop.clone().drop_guard();
        tokio::select! {
            biased;
            _ = stop.cancelled() => Err(Status::cancelled("server shutting down")),
            result = async {
                let identity = self.handler.authorize(request.metadata()).await?;
                let metadata = request.metadata().clone();
                self.handler
                    .exchange(request.into_inner(), metadata, identity, stop.clone())
                    .await
            } => Ok(Response::new(scoped(result?, stop, guard))),
        }
    }
}

#[cfg(test)]
mod tests {
    #[tokio::test]
    async fn backend_eof_preserves_failure_between_select_polls() {
        let life = ExchangeLifetime::new(CancellationToken::new());
        let (sender, mut receiver) = tokio::sync::mpsc::channel::<()>(1);
        let error = tokio::select! { biased;
            _ = life.cancelled() => panic!("cancellation must initially be pending"),
            value = async {
                // The first select arm has been polled. Reproduce a backend
                // publishing its failure before its final sender is dropped.
                life.fail(Status::deadline_exceeded("worker startup deadline"));
                drop(sender);
                receiver.recv().await
            } => value.ok_or_else(|| life.backend_closed("backend ended without completion")),
        }
        .unwrap_err();
        assert_eq!(error.code(), tonic::Code::DeadlineExceeded);
        assert_eq!(error.message(), "worker startup deadline");
    }

    #[tokio::test]
    async fn backend_eof_without_terminal_status_remains_internal_error() {
        let life = ExchangeLifetime::new(CancellationToken::new());
        let error = life.backend_closed("backend ended without completion");
        assert_eq!(error.code(), tonic::Code::Internal);
        assert_eq!(error.message(), "backend ended without completion");
    }

    #[tokio::test]
    async fn prebound_ingress_preserves_tonics_tcp_nodelay_default() {
        use futures::StreamExt;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let mut incoming = super::tcp_incoming(listener);
        let _client = tokio::net::TcpStream::connect(address).await.unwrap();
        let accepted = tokio::time::timeout(std::time::Duration::from_secs(2), incoming.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(accepted.nodelay().unwrap());
    }

    #[tokio::test]
    async fn severing_fails_pending_and_later_io_on_a_connection() {
        use futures::StreamExt;
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let sever = CancellationToken::new();
        let mut incoming = Box::pin(super::severable_incoming(listener, sever.clone()));
        let _client = tokio::net::TcpStream::connect(address).await.unwrap();
        let mut accepted = incoming.next().await.unwrap().unwrap();
        assert!(accepted.inner.nodelay().unwrap());
        let reading = tokio::spawn(async move {
            let mut buf = [0u8; 8];
            let read = accepted.read(&mut buf).await;
            (read.map_err(|e| e.kind()), accepted)
        });
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(!reading.is_finished(), "a silent peer's read stays pending");
        sever.cancel();
        let (read, mut accepted) = tokio::time::timeout(std::time::Duration::from_secs(2), reading)
            .await
            .expect("severing wakes a pending read")
            .unwrap();
        assert_eq!(read, Err(std::io::ErrorKind::ConnectionAborted));
        let write = accepted.write(b"x").await.map_err(|e| e.kind());
        assert_eq!(write, Err(std::io::ErrorKind::ConnectionAborted));
    }

    /// A peer that opens HTTP/2 and then goes silent never acknowledges the GOAWAY ping, so
    /// graceful shutdown alone never ends; severing its connection ends it.
    #[tokio::test]
    async fn severing_ends_a_graceful_shutdown_held_by_a_silent_peer() {
        use tokio::io::AsyncWriteExt;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let stop = CancellationToken::new();
        let sever = CancellationToken::new();
        let incoming = super::severable_incoming(listener, sever.clone());
        let serve = tokio::spawn(
            tonic::transport::Server::builder()
                .add_routes(tonic::service::Routes::default())
                .serve_with_incoming_shutdown(incoming, stop.clone().cancelled_owned()),
        );
        let mut peer = tokio::net::TcpStream::connect(address).await.unwrap();
        // Client preface and an empty SETTINGS frame; then nothing, ever.
        peer.write_all(b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n\0\0\0\x04\0\0\0\0\0")
            .await
            .unwrap();
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        stop.cancel();
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        assert!(
            !serve.is_finished(),
            "graceful shutdown waits for the silent peer"
        );
        sever.cancel();
        tokio::time::timeout(std::time::Duration::from_secs(2), serve)
            .await
            .expect("severing ends the shutdown")
            .unwrap()
            .unwrap();
        drop(peer);
    }

    use super::*;
    #[tokio::test]
    async fn consumer_drop_cancels_backend_without_a_python_callback() {
        let stop = CancellationToken::new();
        let stream = scoped::<FlightData>(
            futures::stream::pending().boxed(),
            stop.clone(),
            stop.clone().drop_guard(),
        );
        drop(stream);
        assert!(stop.is_cancelled());
    }
    #[tokio::test]
    async fn shutdown_wakes_a_stalled_result_instead_of_returning_success() {
        let stop = CancellationToken::new();
        let mut stream = scoped::<FlightData>(
            futures::stream::pending().boxed(),
            stop.clone(),
            stop.clone().drop_guard(),
        );
        stop.cancel();
        assert_eq!(
            stream.next().await.unwrap().unwrap_err().code(),
            tonic::Code::Cancelled
        );
        assert!(stream.next().await.is_none());
    }
    #[tokio::test]
    async fn failed_trailers_retire_the_backend_token() {
        let stop = CancellationToken::new();
        let mut stream = scoped::<FlightData>(
            futures::stream::once(async { Err(Status::data_loss("failed")) }).boxed(),
            stop.clone(),
            stop.clone().drop_guard(),
        );
        assert_eq!(
            stream.next().await.unwrap().unwrap_err().code(),
            tonic::Code::DataLoss
        );
        assert!(stop.is_cancelled());
    }
}
