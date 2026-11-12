//! Python control/backend bridge for native Flight ingress.
//! Backend calls use the existing registered blocking-work boundary. Public
//! binding/authentication policy is enforced by the Python serving owner.
use super::{
    batch_exchange::BatchExchange,
    media_exchange::MediaExchange,
    server::{FlightHandler, FlightIngress, ReplyStream},
};
use crate::{python_bridge::DeferredPy, source_io::python::ByteSourceHandle};
use arrow_flight::{
    decode::DecodedPayload, flight_service_server::FlightServiceServer, Action, FlightData,
};
use bytes::Bytes;
use futures::StreamExt;
use pyo3::{
    exceptions::{
        PyMemoryError, PyNotImplementedError, PyRuntimeError, PyStopIteration, PyValueError,
    },
    prelude::*,
    types::{PyBytes, PyDict},
};
use pyo3_arrow::{PyRecordBatch, PySchema};
use std::{
    net::SocketAddr,
    sync::{Arc, Mutex},
};
use tokio_util::sync::CancellationToken;
use tonic::{metadata::MetadataMap, Status, Streaming};

fn py_error(error: Status) -> PyErr {
    let name = match error.code() {
        tonic::Code::InvalidArgument | tonic::Code::OutOfRange => {
            return PyValueError::new_err(error.to_string())
        }
        tonic::Code::ResourceExhausted => return PyMemoryError::new_err(error.to_string()),
        tonic::Code::Unimplemented => return PyNotImplementedError::new_err(error.to_string()),
        tonic::Code::Cancelled => "FlightCancelledError",
        tonic::Code::Unavailable => "FlightUnavailableError",
        tonic::Code::DeadlineExceeded => "FlightTimedOutError",
        tonic::Code::Unauthenticated => "FlightUnauthenticatedError",
        tonic::Code::PermissionDenied => "FlightUnauthorizedError",
        tonic::Code::Internal => "FlightInternalError",
        _ => "FlightServerError",
    };
    Python::attach(|py| {
        match py
            .import("pyarrow.flight")
            .and_then(|module| module.getattr(name)?.call1((error.to_string(),)))
        {
            Ok(exception) => PyErr::from_value(exception),
            Err(import_error) => import_error,
        }
    })
}
fn status(error: impl std::fmt::Display) -> Status {
    Status::internal(error.to_string())
}

/// Backend policy exceptions already carry Flight semantics. Preserve them at
/// this control-plane boundary instead of turning overload/deadline/auth errors
/// into an unrelated Internal status. No exception inspection occurs per range.
fn backend_status(py: Python<'_>, error: PyErr) -> Status {
    if error.is_instance_of::<PyValueError>(py) {
        return Status::invalid_argument(error.to_string());
    }
    if error.is_instance_of::<PyMemoryError>(py) {
        return Status::resource_exhausted(error.to_string());
    }
    if error.is_instance_of::<PyNotImplementedError>(py) {
        return Status::unimplemented(error.to_string());
    }
    if let Ok(module) = py.import("pyarrow.flight") {
        for (name, code) in [
            ("FlightUnavailableError", tonic::Code::Unavailable),
            ("FlightTimedOutError", tonic::Code::DeadlineExceeded),
            ("FlightCancelledError", tonic::Code::Cancelled),
            ("FlightUnauthenticatedError", tonic::Code::Unauthenticated),
            ("FlightUnauthorizedError", tonic::Code::PermissionDenied),
            ("FlightInternalError", tonic::Code::Internal),
            ("FlightServerError", tonic::Code::Unknown),
        ] {
            if module
                .getattr(name)
                .is_ok_and(|class| error.value(py).is_instance(&class).unwrap_or(false))
            {
                return Status::new(code, error.to_string());
            }
        }
    }
    // Match the established FlightServerError contract for ordinary backend
    // exceptions. Internal is reserved for failures of the transport itself.
    Status::unknown(error.to_string())
}

async fn blocking<T: Send + 'static>(
    activity: Arc<crate::pipeline_rt::PythonActivity>,
    work: impl FnOnce(Python<'_>) -> Result<T, Status> + Send + 'static,
) -> Result<T, Status> {
    crate::execution_boundary::run_registered(move || Ok(Python::attach(work)), activity)
        .await
        .map_err(status)?
}

fn headers<'py>(py: Python<'py>, metadata: &MetadataMap) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    for key in metadata.keys() {
        if let tonic::metadata::KeyRef::Ascii(key) = key {
            let values: Vec<_> = metadata
                .get_all(key)
                .iter()
                .filter_map(|v| v.to_str().ok())
                .collect();
            result.set_item(key.as_str(), values)?;
        }
    }
    Ok(result)
}

#[pyclass(
    frozen,
    weakref,
    name = "_NativeMediaExchange",
    module = "chowder._native"
)]
pub(crate) struct NativeMediaExchange {
    inner: MediaExchange,
    size: u64,
    /// The client's source serves ranges locally: decoders may advise.
    advised: bool,
}

#[pymethods]
impl NativeMediaExchange {
    fn configure(&self, remaining_s: f64, max_upload_bytes: usize) -> PyResult<()> {
        let duration = std::time::Duration::try_from_secs_f64(remaining_s)
            .map_err(|_| PyValueError::new_err("invalid media remaining deadline"))?;
        self.inner
            .configure(duration, max_upload_bytes)
            .map_err(py_error)
    }

    fn statistics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let stats = self.inner.statistics();
        let result = PyDict::new(py);
        result.set_item("input_bytes", stats.input_bytes)?;
        result.set_item("input_rows", stats.input_rows)?;
        result.set_item("source_reads", stats.source_reads)?;
        result.set_item("source_wait_s", stats.source_wait_s)?;
        result.set_item("credit_waits", stats.credit_waits)?;
        result.set_item("credit_wait_s", stats.credit_wait_s)?;
        result.set_item("stale_bytes", stats.stale_bytes)?;
        result.set_item("repositions", stats.repositions)?;
        result.set_item("advised_spans", stats.advised_spans)?;
        Ok(result)
    }

    fn is_cancelled(&self) -> bool {
        self.inner.stop_signal().is_cancelled()
    }

    /// End the RPC as cancelled, e.g. when the data lease that admitted it ends.
    fn revoke(&self, reason: &str) {
        self.inner.fail(Status::cancelled(reason));
    }

    /// Hand a native source directly to the existing decoder/cursor factories.
    fn source(&self) -> ByteSourceHandle {
        let exchange = self.inner.clone();
        let read_at: crate::source_io::NativeReadAt = Arc::new(move |offset, length| {
            let exchange = exchange.clone();
            Box::pin(async move {
                exchange.read_at(offset, length).await.map_err(|error| {
                    std::io::Error::new(
                        if error.code() == tonic::Code::Cancelled {
                            std::io::ErrorKind::Interrupted
                        } else {
                            std::io::ErrorKind::Other
                        },
                        error.to_string(),
                    )
                })
            })
        });
        if !self.advised {
            return ByteSourceHandle::from_native_transport(self.size, read_at);
        }
        let advised = self.inner.clone();
        ByteSourceHandle::from_advised_transport(
            self.size,
            read_at,
            Arc::new(move |ranges| advised.advise(ranges)),
        )
    }

    fn write_batch(&self, py: Python<'_>, batch: PyRecordBatch) -> PyResult<()> {
        let batch = batch.into_inner();
        py.detach(|| crate::source_io::io_runtime().block_on(self.inner.write_batch(batch)))
            .map_err(py_error)
    }

    fn write_metadata(&self, py: Python<'_>, bytes: &[u8]) -> PyResult<()> {
        // Small semantic events still originate in backend Python code. Raw
        // media ranges use source(), never this control-plane conversion.
        let bytes = Bytes::copy_from_slice(bytes);
        py.detach(|| crate::source_io::io_runtime().block_on(self.inner.write_metadata(bytes)))
            .map_err(py_error)
    }

    fn finish(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| crate::source_io::io_runtime().block_on(self.inner.finish()))
            .map_err(py_error)
    }
}

struct PythonHandler {
    callback: Arc<DeferredPy>,
    activity: Arc<crate::pipeline_rt::PythonActivity>,
    max_message_bytes: usize,
}

#[pyclass(
    frozen,
    weakref,
    name = "_NativeBatchExchange",
    module = "chowder._native"
)]
struct NativeBatchExchange {
    inner: BatchExchange,
}

#[pymethods]
impl NativeBatchExchange {
    fn configure_deadline(&self, remaining_s: f64) -> PyResult<()> {
        let duration = std::time::Duration::try_from_secs_f64(remaining_s)
            .map_err(|_| PyValueError::new_err("invalid exchange remaining deadline"))?;
        self.inner.configure_deadline(duration).map_err(py_error)
    }

    /// Lock-free counters: readable from another thread while `read_source`
    /// (which releases the GIL) is assembling a file.
    fn statistics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let stats = self.inner.statistics();
        let result = PyDict::new(py);
        result.set_item("input_bytes", stats.input_bytes)?;
        result.set_item("input_rows", stats.input_rows)?;
        result.set_item("output_rows", stats.output_rows)?;
        Ok(result)
    }

    fn read_source<'py>(&self, py: Python<'py>, max_bytes: u64) -> PyResult<Bound<'py, PyAny>> {
        let batch = py
            .detach(|| {
                crate::source_io::io_runtime()
                    .block_on(super::parse::read_chunked_source(&self.inner, max_bytes))
            })
            .map_err(py_error)?
            // The upload ended between sources: the sender's stream is complete.
            .ok_or_else(|| PyStopIteration::new_err(()))?;
        PyRecordBatch::new(batch).into_pyarrow(py)
    }

    #[getter]
    fn schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let schema = py
            .detach(|| crate::source_io::io_runtime().block_on(self.inner.schema()))
            .map_err(py_error)?;
        PySchema::new(schema).into_pyarrow(py)
    }
    fn read_chunk<'py>(&self, py: Python<'py>) -> PyResult<super::PythonFlightChunk<'py>> {
        let frame = py
            .detach(|| crate::source_io::io_runtime().block_on(self.inner.read_chunk()))
            .map_err(py_error)?
            .ok_or_else(|| PyStopIteration::new_err(()))?;
        let metadata = frame.app_metadata();
        let batch = match frame.payload {
            DecodedPayload::RecordBatch(batch) => Some(PyRecordBatch::new(batch).into_pyarrow(py)?),
            _ => None,
        };
        Ok((
            batch,
            (!metadata.is_empty()).then(|| PyBytes::new(py, &metadata)),
        ))
    }
    fn begin(&self, py: Python<'_>, schema: PySchema) -> PyResult<()> {
        py.detach(|| crate::source_io::io_runtime().block_on(self.inner.begin(schema.into_inner())))
            .map_err(py_error)
    }
    fn write_batch(&self, py: Python<'_>, batch: PyRecordBatch) -> PyResult<()> {
        py.detach(|| {
            crate::source_io::io_runtime().block_on(self.inner.write_batch(batch.into_inner()))
        })
        .map_err(py_error)
    }
    fn write_metadata(&self, py: Python<'_>, bytes: &[u8]) -> PyResult<()> {
        let bytes = Bytes::copy_from_slice(bytes);
        py.detach(|| crate::source_io::io_runtime().block_on(self.inner.write_metadata(bytes)))
            .map_err(py_error)
    }
    fn is_cancelled(&self) -> bool {
        self.inner.stop_signal().is_cancelled()
    }

    /// End the RPC as cancelled, e.g. when the data lease that admitted it ends.
    fn revoke(&self, reason: &str) {
        self.inner.fail(Status::cancelled(reason));
    }

    fn write_with_metadata(
        &self,
        py: Python<'_>,
        batch: PyRecordBatch,
        metadata: &[u8],
    ) -> PyResult<()> {
        let metadata = Bytes::copy_from_slice(metadata);
        py.detach(|| {
            crate::source_io::io_runtime()
                .block_on(self.inner.write_with_metadata(batch.into_inner(), metadata))
        })
        .map_err(py_error)
    }
}

enum Prepared {
    Media(u64, usize, arrow::datatypes::SchemaRef),
    Batches,
}

enum BackendExchange {
    Media(MediaExchange, u64, bool),
    Batches(BatchExchange),
}

impl BackendExchange {
    fn stop_signal(&self) -> CancellationToken {
        match self {
            Self::Media(exchange, ..) => exchange.stop_signal(),
            Self::Batches(exchange) => exchange.stop_signal(),
        }
    }
    fn python(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self {
            Self::Media(exchange, size, advised) => Ok(Py::new(
                py,
                NativeMediaExchange {
                    inner: exchange.clone(),
                    size: *size,
                    advised: *advised,
                },
            )?
            .into_any()),
            Self::Batches(exchange) => Ok(Py::new(
                py,
                NativeBatchExchange {
                    inner: exchange.clone(),
                },
            )?
            .into_any()),
        }
    }
    async fn complete(&self) -> Result<(), Status> {
        match self {
            Self::Media(exchange, ..) => exchange.complete().await,
            Self::Batches(exchange) => exchange.complete().await,
        }
    }
    fn fail(&self, error: Status) {
        match self {
            Self::Media(exchange, ..) => exchange.fail(error),
            Self::Batches(exchange) => exchange.fail(error),
        }
    }
}

/// Drop a request's principal while attached, instead of parking it until the
/// next graveyard flush. A decref-only reference runs no Python code of its own.
fn release(py: Python<'_>, identity: Option<DeferredPy>) {
    if let Some(mut principal) = identity {
        let _ = principal.finalize(py);
    }
}

#[tonic::async_trait]
impl FlightHandler for PythonHandler {
    /// The principal the Python authorizer returned, if any. Held for a safe
    /// decref point, never finalized detached from the GIL.
    type Identity = Option<DeferredPy>;

    async fn authorize(&self, metadata: &MetadataMap) -> Result<Self::Identity, Status> {
        let callback = self.callback.clone();
        let metadata = metadata.clone();
        blocking(self.activity.clone(), move |py| {
            // A regular attached boundary: release references parked by earlier
            // requests that ended off the GIL (for example a principal whose
            // request was cancelled before its handler ran).
            crate::python_bridge::flush_python_graveyard(py);
            let headers = headers(py, &metadata).map_err(status)?;
            let principal = callback
                .bind(py)
                .call_method1("authorize", (headers,))
                // Neutral: one handler serves control (account key), lease and custom
                // authorizers alike, and an authorizer's own message may name a secret.
                .map_err(|_| Status::unauthenticated("missing or invalid credentials"))?;
            Ok((!principal.is_none()).then(|| DeferredPy::decref_only(principal.unbind())))
        })
        .await
    }

    async fn action(
        &self,
        action: Action,
        _: MetadataMap,
        identity: Self::Identity,
        _: CancellationToken,
    ) -> Result<ReplyStream<arrow_flight::Result>, Status> {
        let callback = self.callback.clone();
        let retirement = self.activity.enter().map_err(status)?;
        let iterator = blocking(self.activity.clone(), move |py| {
            // Actions do not use the principal: release it now, attached.
            release(py, identity);
            let result = callback
                .bind(py)
                .call_method1("action", (action.r#type, PyBytes::new(py, &action.body)))
                .map_err(|error| backend_status(py, error))?;
            let iterator = result
                .try_iter()
                .map_err(|error| backend_status(py, error))?;
            Ok(ActionIterator {
                iterator: DeferredPy::close_if_present(iterator.unbind().into_any()),
                _retirement: retirement,
            })
        })
        .await?;
        let state = (iterator, self.activity.clone(), self.max_message_bytes);
        Ok(
            futures::stream::try_unfold(state, |(iterator, activity, limit)| async move {
                let (value, iterator) = blocking(activity.clone(), move |py| {
                    let mut owner = iterator;
                    let iterator = &mut owner.iterator;
                    let result = (|| {
                        let mut values = iterator
                            .bind(py)
                            .try_iter()
                            .map_err(|error| backend_status(py, error))?;
                        let Some(value) = values.next() else {
                            return Ok(None);
                        };
                        let value = value.map_err(|error| backend_status(py, error))?;
                        let bytes = value.cast::<PyBytes>().map_err(status)?.as_bytes();
                        if bytes.len() > limit {
                            return Err(Status::resource_exhausted(
                                "action result exceeds configured message limit",
                            ));
                        }
                        Ok(Some(arrow_flight::Result {
                            body: Bytes::copy_from_slice(bytes),
                        }))
                    })();
                    match result {
                        Ok(None) => {
                            iterator
                                .finalize(py)
                                .map_err(|error| backend_status(py, error))?;
                            Ok((None, owner))
                        }
                        Ok(Some(value)) => Ok((Some(value), owner)),
                        Err(error) => {
                            // Preserve the primary failure if semantic close also fails.
                            let _ = iterator.finalize(py);
                            Err(error)
                        }
                    }
                })
                .await?;
                Ok(value.map(|value| (value, (iterator, activity, limit))))
            })
            .boxed(),
        )
    }

    async fn exchange(
        &self,
        mut input: Streaming<FlightData>,
        metadata: MetadataMap,
        identity: Self::Identity,
        stop: CancellationToken,
    ) -> Result<ReplyStream<FlightData>, Status> {
        let first = input
            .message()
            .await?
            .ok_or_else(|| Status::invalid_argument("missing Flight descriptor"))?;
        let command = first
            .flight_descriptor
            .as_ref()
            .ok_or_else(|| Status::invalid_argument("missing Flight descriptor"))?
            .cmd
            .clone();
        let advised = super::requests_source_ranges(&command);
        let callback = self.callback.clone();
        let (prepared, backend) = blocking(self.activity.clone(), move |py| {
            let result = (|| {
                let arguments = (PyBytes::new(py, &command), headers(py, &metadata)?);
                // The authorizer's principal, only when it returned one: handlers of
                // servers without an authorizer keep their two-argument signature.
                match &identity {
                    Some(principal) => {
                        let keywords = pyo3::types::PyDict::new(py);
                        keywords.set_item("principal", principal.bind(py))?;
                        callback.bind(py).call_method(
                            "prepare_exchange",
                            arguments,
                            Some(&keywords),
                        )
                    }
                    None => callback
                        .bind(py)
                        .call_method1("prepare_exchange", arguments),
                }
            })();
            // The handler now holds whatever it keeps of the principal. Release
            // this request's reference here, attached, whatever the outcome.
            release(py, identity);
            let result = result.map_err(|error| backend_status(py, error))?;
            let (kind, options, backend): (String, Bound<'_, PyAny>, Py<PyAny>) =
                result.extract().map_err(status)?;
            let prepared = match kind.as_str() {
                "media" => {
                    let (size, credits, schema): (u64, usize, PySchema) =
                        options.extract().map_err(status)?;
                    Prepared::Media(size, credits, schema.into_inner())
                }
                "batches" if options.is_none() => Prepared::Batches,
                _ => {
                    return Err(Status::invalid_argument(
                        "invalid backend exchange contract",
                    ))
                }
            };
            Ok((prepared, Arc::new(DeferredPy::decref_only(backend))))
        })
        .await?;
        let input = futures::stream::once(async { Ok(first) }).chain(input);
        let (exchange, stream) = match prepared {
            Prepared::Media(size, credits, schema) => {
                let (exchange, driver) = MediaExchange::new(size, credits, schema, stop)?;
                if advised {
                    exchange.accept_ranges();
                }
                (
                    BackendExchange::Media(exchange, size, advised),
                    driver.into_stream(input),
                )
            }
            Prepared::Batches => {
                let (exchange, stream) = BatchExchange::new(input, stop);
                (BackendExchange::Batches(exchange), stream)
            }
        };
        let exchange = Arc::new(exchange);
        let activity = self.activity.clone();
        let worker = tokio::spawn(async move {
            let backend_exchange = exchange.clone();
            let result = blocking(activity, move |py| {
                let outcome = (|| {
                    let token = Py::new(
                        py,
                        crate::source_stop::SourceStopToken::from_signal(
                            backend_exchange.stop_signal(),
                        ),
                    )
                    .map_err(status)?;
                    let cancel = py
                        .import(crate::python_bridge::cancel::MODULE)
                        .map_err(status)?;
                    let exchange = backend_exchange.python(py).map_err(status)?;
                    crate::python_bridge::with_python_cancel_token(
                        &cancel,
                        token.bind(py).as_any(),
                        || backend.bind(py).call1((exchange,)).map(|_| ()),
                    )
                    .map_err(|error| backend_status(py, error))
                })();
                // The request is over: release its backend (and what it captured,
                // such as the caller's principal) here, attached, on every outcome.
                if let Ok(mut backend) = Arc::try_unwrap(backend) {
                    let _ = backend.finalize(py);
                }
                outcome
            })
            .await;
            match result {
                Ok(()) => {
                    if let Err(error) = exchange.complete().await {
                        exchange.fail(error);
                    }
                }
                Err(error) => exchange.fail(error),
            }
        });
        Ok(futures::stream::try_unfold(
            (stream, BackendTask(worker)),
            |(mut stream, worker)| async move {
                stream
                    .next()
                    .await
                    .transpose()
                    .map(|item| item.map(|item| (item, (stream, worker))))
            },
        )
        .boxed())
    }
}

struct BackendTask(tokio::task::JoinHandle<()>);
impl Drop for BackendTask {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Keep shutdown's existing activity barrier alive while an action iterator is
/// in a response stream OR a completed blocking task's output. Per-poll permits
/// end before Tokio disposes of an abandoned task's output. Field order matters:
/// enqueue semantic close before releasing the lifetime permit, so shutdown's
/// subsequent attached graveyard flush cannot run ahead of retirement.
struct ActionIterator {
    iterator: DeferredPy,
    _retirement: crate::pipeline_rt::PythonActivityPermit,
}

/// A deployment's front end in front of a starting server: the next `refusals` requests are
/// answered with HTTP 503 and no gRPC status, before reaching the server — what a scaled-to-zero
/// server's always-on front end returns while the server starts. Zero passes every request.
/// An armed `fault` answers the next request for its gRPC method with a wire-level response of
/// its own (see [`WireFault`]) instead of the server's: what a proxy, a load balancer or a
/// broken peer can put on the wire.
#[derive(Clone)]
struct FrontEnd<S> {
    inner: S,
    refusals: Arc<std::sync::atomic::AtomicUsize>,
    /// How many requests it has refused.
    refused: Arc<std::sync::atomic::AtomicUsize>,
    fault: Arc<Mutex<Option<(String, WireFault)>>>,
}

/// A response written at the HTTP/2 layer, never by the Flight server.
#[derive(Clone, Copy, Debug)]
enum WireFault {
    /// HTTP 200 whose body ends without trailers (a stream a proxy truncated).
    Truncated,
    /// HTTP 200 whose trailers carry no `grpc-status`.
    TrailersWithoutStatus,
    /// HTTP 200 with a non-gRPC content type and an HTML body.
    NotGrpc,
    /// HTTP 200, then a body that is not gRPC framing.
    Garbage,
    /// Part of a message, then RST_STREAM.
    Reset,
    /// A trailers-only response: `grpc-status` 14 with a coded message in the headers.
    TrailersOnlyUnavailable,
    /// An empty body, then trailers with `grpc-status` 7 and a coded message.
    TrailersPermissionDenied,
    /// An empty body, then trailers with `grpc-status` 0 and an error-shaped message.
    OkWithErrorMessage,
    /// [`Self::TrailersOnlyUnavailable`] with Chowder's starting marker forged beside it.
    ForgedStarting,
    /// An empty body, then trailers with Chowder's wire-status marker forged and no
    /// `grpc-status`.
    ForgedWireStatus,
}

impl WireFault {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "truncated" => Self::Truncated,
            "trailers_without_status" => Self::TrailersWithoutStatus,
            "not_grpc" => Self::NotGrpc,
            "garbage" => Self::Garbage,
            "reset" => Self::Reset,
            "trailers_only_unavailable" => Self::TrailersOnlyUnavailable,
            "trailers_permission_denied" => Self::TrailersPermissionDenied,
            "ok_with_error_message" => Self::OkWithErrorMessage,
            "forged_starting" => Self::ForgedStarting,
            "forged_wire_status" => Self::ForgedWireStatus,
            _ => return None,
        })
    }

    fn response(self) -> tonic::codegen::http::Response<tonic::body::Body> {
        use http_body::Frame;
        use tonic::codegen::http::{HeaderMap, HeaderValue, Response};
        let trailers = |pairs: &[(&'static str, &'static str)]| {
            let mut map = HeaderMap::new();
            for (name, value) in pairs {
                map.insert(*name, HeaderValue::from_static(value));
            }
            Frame::trailers(map)
        };
        let data = |bytes: &'static [u8]| Frame::data(Bytes::from_static(bytes));
        let mut builder = Response::builder()
            .status(200)
            .header("content-type", "application/grpc");
        let frames: Vec<Result<Frame<Bytes>, std::io::Error>> = match self {
            Self::Truncated => vec![Ok(data(b"\x00\x00\x00\x00\x00"))],
            Self::TrailersWithoutStatus => vec![Ok(trailers(&[("x-proxy", "done")]))],
            Self::NotGrpc => {
                builder = Response::builder()
                    .status(200)
                    .header("content-type", "text/html");
                vec![Ok(data(b"<html><body>upstream error</body></html>"))]
            }
            Self::Garbage => vec![
                Ok(data(b"\x07\xff\xff\xff\xffnot grpc framing")),
                Ok(trailers(&[("grpc-status", "0")])),
            ],
            Self::Reset => vec![
                Ok(data(b"\x00\x00\x00\x00\x40partial")),
                Err(std::io::Error::other("stream reset by the front end")),
            ],
            Self::TrailersOnlyUnavailable => {
                builder = builder
                    .header("grpc-status", "14")
                    .header("grpc-message", "CAPACITY_FULL: capacity is full");
                Vec::new()
            }
            Self::ForgedStarting => {
                builder = builder
                    .header("grpc-status", "14")
                    .header("grpc-message", "CAPACITY_FULL: capacity is full")
                    .header("x-chowder-starting", "1");
                Vec::new()
            }
            Self::ForgedWireStatus => vec![Ok(trailers(&[
                ("x-chowder-wire-status", "1"),
                ("grpc-message", "PLAN_INACTIVE: subscribe to continue"),
            ]))],
            Self::TrailersPermissionDenied => vec![Ok(trailers(&[
                ("grpc-status", "7"),
                ("grpc-message", "PLAN_INACTIVE: subscribe to continue"),
            ]))],
            Self::OkWithErrorMessage => vec![Ok(trailers(&[
                ("grpc-status", "0"),
                ("grpc-message", "PLAN_INACTIVE: subscribe to continue"),
            ]))],
        };
        let body = http_body_util::StreamBody::new(futures::stream::iter(frames));
        builder
            .body(tonic::body::Body::new(body))
            .expect("static wire fault response")
    }
}

impl<S: tonic::server::NamedService> tonic::server::NamedService for FrontEnd<S> {
    const NAME: &'static str = S::NAME;
}

impl<S> tonic::codegen::Service<tonic::codegen::http::Request<tonic::body::Body>> for FrontEnd<S>
where
    S: tonic::codegen::Service<
            tonic::codegen::http::Request<tonic::body::Body>,
            Response = tonic::codegen::http::Response<tonic::body::Body>,
            Error = std::convert::Infallible,
        > + Clone
        + Send
        + 'static,
    S::Future: Send + 'static,
{
    type Response = tonic::codegen::http::Response<tonic::body::Body>;
    type Error = std::convert::Infallible;
    type Future = std::pin::Pin<
        Box<dyn std::future::Future<Output = Result<Self::Response, Self::Error>> + Send>,
    >;

    fn poll_ready(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx)
    }

    fn call(&mut self, request: tonic::codegen::http::Request<tonic::body::Body>) -> Self::Future {
        use std::sync::atomic::Ordering;
        let refused = self
            .refusals
            .try_update(Ordering::AcqRel, Ordering::Acquire, |left| {
                left.checked_sub(1)
            })
            .is_ok();
        let fault = {
            let mut armed = self.fault.lock().unwrap_or_else(|e| e.into_inner());
            match armed.as_ref() {
                Some((method, _)) if request.uri().path().ends_with(&format!("/{method}")) => {
                    armed.take().map(|(_, fault)| fault)
                }
                _ => None,
            }
        };
        if let Some(fault) = fault {
            return Box::pin(async move { Ok(fault.response()) });
        }
        if refused {
            self.refused.fetch_add(1, Ordering::AcqRel);
            return Box::pin(async {
                Ok(tonic::codegen::http::Response::builder()
                    .status(503)
                    .header("content-type", "text/plain")
                    .body(tonic::body::Body::empty())
                    .expect("static front-end response"))
            });
        }
        Box::pin(self.inner.call(request))
    }
}

/// Native endpoint owned by the existing public serving policy adapter.
#[pyclass(frozen, name = "_NativeFlightServer", module = "chowder._native")]
pub(crate) struct NativeFlightServer {
    port: u16,
    front_end_refusals: Arc<std::sync::atomic::AtomicUsize>,
    front_end_refused: Arc<std::sync::atomic::AtomicUsize>,
    front_end_fault: Arc<Mutex<Option<(String, WireFault)>>>,
    stop: CancellationToken,
    /// Closes every served connection: shutdown's bound on a peer that never lets one close.
    sever: CancellationToken,
    retired: CancellationToken,
    activity: Arc<crate::pipeline_rt::PythonActivity>,
    task: Mutex<Option<tokio::task::JoinHandle<Result<(), tonic::transport::Error>>>>,
}

#[pymethods]
impl NativeFlightServer {
    #[new]
    #[pyo3(signature = (address, handler, *, tls_identity=None, allow_network=false, max_message_bytes=67_108_864))]
    fn new(
        py: Python<'_>,
        address: &str,
        handler: Py<PyAny>,
        tls_identity: Option<(Vec<u8>, Vec<u8>)>,
        allow_network: bool,
        max_message_bytes: usize,
    ) -> PyResult<Self> {
        if !(1..=1_073_741_824).contains(&max_message_bytes) {
            return Err(PyValueError::new_err(
                "Flight max_message_bytes must be between 1 and 1073741824 bytes",
            ));
        }
        let address: SocketAddr = address
            .parse()
            .map_err(|_| PyValueError::new_err("expected numeric host:port"))?;
        if !address.ip().is_loopback() && !allow_network {
            return Err(PyValueError::new_err(
                "native qualification server is loopback-only",
            ));
        }
        let activity =
            crate::pipeline_rt::PythonActivity::register(None).map_err(PyRuntimeError::new_err)?;
        let handler = Arc::new(PythonHandler {
            callback: Arc::new(DeferredPy::decref_only(handler)),
            activity: activity.clone(),
            max_message_bytes,
        });
        py.detach(move || {
            let runtime = crate::source_io::io_runtime();
            let mut builder = tonic::transport::Server::builder()
                .initial_stream_window_size(super::HTTP2_STREAM_WINDOW)
                .initial_connection_window_size(super::HTTP2_CONNECTION_WINDOW);
            if let Some((certificate, key)) = tls_identity {
                builder = builder
                    .tls_config(
                        tonic::transport::ServerTlsConfig::new()
                            .identity(tonic::transport::Identity::from_pem(certificate, key)),
                    )
                    .map_err(|error| {
                        PyValueError::new_err(format!("invalid Flight TLS identity: {error}"))
                    })?;
            }
            let listener = runtime.block_on(tokio::net::TcpListener::bind(address))?;
            let port = listener.local_addr()?.port();
            let stop = CancellationToken::new();
            let retired = CancellationToken::new();
            let retirement = retired.clone().drop_guard();
            let shutdown = stop.clone();
            let ingress = FlightIngress::new(handler, stop.clone());
            let sever = CancellationToken::new();
            let incoming = super::server::severable_incoming(listener, sever.clone());
            let front_end_refusals = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let front_end_refused = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let front_end_fault = Arc::new(Mutex::new(None));
            let service = FrontEnd {
                inner: FlightServiceServer::new(ingress)
                    .max_decoding_message_size(max_message_bytes)
                    .max_encoding_message_size(max_message_bytes),
                refusals: front_end_refusals.clone(),
                refused: front_end_refused.clone(),
                fault: front_end_fault.clone(),
            };
            let task = runtime.spawn(async move {
                let _retirement = retirement;
                builder
                    .add_service(service)
                    .serve_with_incoming_shutdown(incoming, shutdown.cancelled_owned())
                    .await
            });
            Ok(Self {
                port,
                front_end_refusals,
                front_end_refused,
                front_end_fault,
                stop,
                sever,
                retired,
                activity,
                task: Mutex::new(Some(task)),
            })
        })
    }

    #[getter]
    fn port(&self) -> u16 {
        self.port
    }

    /// Answer the next `count` requests as a starting server's front end does — HTTP 503 with
    /// no gRPC status — before they reach the handler (qualifying clients against a
    /// scaled-to-zero deployment). Replaces any refusals still pending; 0 clears them.
    fn front_end_refusals(&self, count: usize) {
        self.front_end_refusals
            .store(count, std::sync::atomic::Ordering::Release);
    }

    /// Answer the next request for gRPC `method` (`DoAction`, `DoExchange`, ...) with the
    /// wire-level response `fault` names, written by the front end instead of the server:
    /// `truncated`, `trailers_without_status`, `not_grpc`, `garbage`, `reset`,
    /// `trailers_only_unavailable`, `trailers_permission_denied`, `ok_with_error_message`,
    /// `forged_starting` or `forged_wire_status`.
    fn front_end_fault(&self, method: String, fault: &str) -> PyResult<()> {
        let fault = WireFault::parse(fault)
            .ok_or_else(|| PyValueError::new_err(format!("unknown wire fault {fault:?}")))?;
        *self
            .front_end_fault
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some((method, fault));
        Ok(())
    }

    /// How many requests the front end has refused since the server started.
    #[getter]
    fn front_end_refused(&self) -> usize {
        self.front_end_refused
            .load(std::sync::atomic::Ordering::Acquire)
    }

    /// Serve until shutdown begins, the server retires or a signal arrives, then shut down
    /// with `grace_s` (see `shutdown`). With `retire=False`, return (or raise the signal)
    /// without shutting down: the caller owns shutdown, e.g. to share one grace across
    /// several endpoints.
    #[pyo3(signature = (grace_s=SHUTDOWN_GRACE_S, retire=true))]
    fn wait(&self, py: Python<'_>, grace_s: f64, retire: bool) -> PyResult<()> {
        let grace = shutdown_grace(grace_s)?;
        loop {
            // Shutdown begun elsewhere (`begin_shutdown`) ends the wait too: the serve task
            // itself may finish only once retirement severs a connection a peer holds.
            let retired = py.detach(|| {
                crate::source_io::io_runtime().block_on(async {
                    let ending = futures::future::select(
                        Box::pin(self.retired.cancelled()),
                        Box::pin(self.stop.cancelled()),
                    );
                    tokio::time::timeout(crate::query_cancel::POLL_INTERVAL, ending)
                        .await
                        .is_ok()
                })
            });
            if let Err(signal) = py.check_signals() {
                // Retire native callbacks before propagating a Python signal.
                if retire {
                    self.retire(py, grace)?;
                }
                return Err(signal);
            }
            if retired {
                break;
            }
        }
        if retire {
            self.retire(py, grace)?;
        }
        Ok(())
    }

    /// Begin shutdown without waiting: stop accepting, cancel in-flight exchanges and ask
    /// every connection to close. With `grace_s`, also start the deadline after which any
    /// connection still open is closed by the server, independent of when (or whether) a
    /// caller then waits in `shutdown`. The earliest armed deadline applies.
    #[pyo3(signature = (grace_s=None))]
    fn begin_shutdown(&self, grace_s: Option<f64>) -> PyResult<()> {
        let grace = grace_s.map(shutdown_grace).transpose()?;
        self.begin(grace);
        Ok(())
    }

    /// Stop serving and retire every RPC and backend callback.
    ///
    /// Graceful first: in-flight exchanges are cancelled and each connection is asked to close
    /// (HTTP/2 GOAWAY). A connection closes once its peer acknowledges; one whose peer is gone
    /// without the transport saying so — e.g. behind an intermediary that holds the connection
    /// open — never would, so after `grace_s` seconds the server closes every remaining
    /// connection itself. Well-behaved peers close well within the grace.
    #[pyo3(signature = (grace_s=SHUTDOWN_GRACE_S))]
    fn shutdown(&self, py: Python<'_>, grace_s: f64) -> PyResult<()> {
        let grace = shutdown_grace(grace_s)?;
        self.retire(py, grace)
    }
}

/// The native default shutdown grace, in seconds.
const SHUTDOWN_GRACE_S: f64 = 10.0;

fn shutdown_grace(grace_s: f64) -> PyResult<std::time::Duration> {
    if !(grace_s.is_finite() && grace_s >= 0.0) {
        return Err(PyValueError::new_err(
            "shutdown grace_s must be a finite, non-negative number of seconds",
        ));
    }
    // A finite grace beyond what a Duration holds is as good as unbounded.
    Ok(std::time::Duration::try_from_secs_f64(grace_s).unwrap_or(std::time::Duration::MAX))
}

impl NativeFlightServer {
    fn begin(&self, grace: Option<std::time::Duration>) {
        self.stop.cancel();
        self.activity.close();
        if let Some(grace) = grace {
            // A peer that has not let its connection close by then is closed here. Pure Rust
            // on the I/O runtime; it ends early once the server has retired.
            let sever = self.sever.clone();
            let retired = self.retired.clone();
            crate::source_io::io_runtime().spawn(async move {
                if retired
                    .run_until_cancelled(tokio::time::sleep(grace))
                    .await
                    .is_some()
                {
                    sever.cancel();
                }
            });
        }
    }

    fn retire(&self, py: Python<'_>, grace: std::time::Duration) -> PyResult<()> {
        self.begin(Some(grace));
        let task = self
            .task
            .lock()
            .map_err(|_| PyRuntimeError::new_err("server task lock poisoned"))?
            .take();
        let result = if let Some(task) = task {
            // The armed deadline severs any connection still open after the grace.
            py.detach(|| crate::source_io::io_runtime().block_on(task))
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))
                .and_then(|result| result.map_err(|e| PyRuntimeError::new_err(e.to_string())))
        } else {
            Ok(())
        };
        py.detach(|| self.activity.wait());
        crate::python_bridge::flush_python_graveyard(py);
        result
    }
}

impl Drop for NativeFlightServer {
    fn drop(&mut self) {
        self.stop.cancel();
    }
}
