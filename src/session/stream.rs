//! Synchronous Arrow stream bridge for asynchronous DataFusion execution.

use std::sync::{Arc, Mutex};

use datafusion::arrow::array::{RecordBatch, RecordBatchOptions, RecordBatchReader};
use datafusion::arrow::compute::cast;
use datafusion::arrow::datatypes::{DataType, Field, SchemaRef};
use datafusion::arrow::error::ArrowError;
use datafusion::execution::{SendableRecordBatchStream, TaskContext};
use datafusion::physical_plan::{ExecutionPlan, ExecutionPlanProperties};
use futures::StreamExt;
use pyo3::exceptions::PyIOError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyCapsule};
use pyo3_arrow::{PyRecordBatch, PyRecordBatchReader, PySchema};

use crate::query_cancel::{PythonCancellation, QueryCancellation};

use super::error::{map_query_error, map_stream_error, SqlErrorPhase};
use super::execution::{block_on_interruptible, require_sync_runtime_boundary};
use super::lifecycle::{ActiveQueries, ActiveQuery, SafeRuntime};

pub(super) enum PhysicalStreamState {
    /// The physical plan is complete, but DataFusion has not executed it. Some operators (notably
    /// `RepartitionExec`) spawn tasks from `execute()`, so retaining the plan/context here is what
    /// makes an untouched Relation genuinely dormant rather than merely unpolled.
    NotStarted {
        plan: Arc<dyn ExecutionPlan>,
        task_ctx: Arc<TaskContext>,
    },
    Running(SendableRecordBatchStream),
    /// Terminal is explicit: neither EOF nor cancellation may be confused with `NotStarted` and
    /// accidentally execute the plan a second time on a legal post-EOF C-stream poll.
    Finished,
}

pub(super) struct BlockingStreamReader {
    pub(super) state: PhysicalStreamState,
    pub(super) schema: SchemaRef,
    pub(super) rt: Arc<SafeRuntime>,
    pub(super) cancellation: Arc<QueryCancellation>,
    pub(super) active_queries: Arc<ActiveQueries>,
    pub(super) active: Option<ActiveQuery>,
    /// The session's remote location, whose GPU stages this execution reserves; `None` locally.
    pub(super) remote: Option<Box<crate::flight::RemoteConfig>>,
}

impl BlockingStreamReader {
    fn activate(&mut self) -> PyResult<()> {
        if self.active.is_none() {
            self.active = Some(self.active_queries.register(&self.cancellation)?);
        }
        Ok(())
    }

    fn cancel(&mut self) {
        self.cancellation.cancel();
        // Drop either the unstarted plan/context or the live stream. In both cases the terminal
        // state prevents a later poll from starting or restarting execution.
        self.state = PhysicalStreamState::Finished;
        self.active.take();
    }

    fn quiesce(&self, py: Python<'_>) {
        // Drop the consumer stream before waiting so stream-owned work releases
        // its backend-use guards. Blocked callback stacks hold no authority.
        let rt = &self.rt;
        let cancellation = &self.cancellation;
        py.detach(|| rt.block_on(cancellation.quiesce()));
    }

    fn start_if_needed(&mut self, py: Python<'_>) -> PyResult<bool> {
        match &self.state {
            PhysicalStreamState::Finished => return Ok(false),
            PhysicalStreamState::Running(_) => return Ok(true),
            PhysicalStreamState::NotStarted { .. } => {}
        }
        let state = std::mem::replace(&mut self.state, PhysicalStreamState::Finished);
        match state {
            PhysicalStreamState::Finished | PhysicalStreamState::Running(_) => {
                unreachable!("terminal and running streams return before state extraction")
            }
            PhysicalStreamState::NotStarted { plan, task_ctx } => {
                // Registration comes immediately before the first operation allowed to spawn
                // DataFusion tasks. Before this transition interrupt() deliberately ignores the
                // dormant result; after it, every worker inherits this query's cancellation token.
                self.activate()?;
                // The GPU stages come from the completed plan, before any task can start: the
                // reservation then never depends on which branch runs first. Nothing is sent
                // until the execution's first real remote work.
                if let Err(error) = self.record_stages(&plan, &task_ctx) {
                    self.active.take();
                    return Err(map_query_error(
                        &error,
                        &self.cancellation,
                        SqlErrorPhase::Planning,
                    ));
                }
                // `ExecutionPlan::execute()` is synchronous but may call `tokio::spawn` before it
                // returns its stream (RepartitionExec and Chowder's AI operators do). Enter the
                // owned runtime for this one-time transition, with the same interruptible bridge
                // used for planning and batch polls.
                // A single-partition root may do long work inline in one poll; poll it off this
                // thread unless it already is a boundary. With more partitions, DataFusion's own
                // merge polls them on spawned tasks.
                let isolate_root = plan.output_partitioning().partition_count() == 1
                    && !crate::execution_boundary::is_boundary(&plan);
                let started =
                    match block_on_interruptible(py, &self.rt, &self.cancellation, async move {
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            datafusion::physical_plan::execute_stream(plan, task_ctx)
                        }))
                        .unwrap_or_else(|payload| {
                            Err(crate::execution_boundary::panic_error(payload.as_ref()))
                        })
                    }) {
                        Ok(started) => started,
                        Err(error) => {
                            // A direct QueryStream reports the Python error without necessarily being
                            // dropped immediately; remove its active entry before returning terminal.
                            self.active.take();
                            return Err(error);
                        }
                    };
                let Some(started) = started else {
                    self.active.take();
                    return Err(self.cancellation.take_pyerr());
                };
                match started {
                    Ok(stream) => {
                        self.state =
                            PhysicalStreamState::Running(crate::execution_boundary::drive_root(
                                stream,
                                Arc::clone(&self.cancellation),
                                isolate_root,
                            ));
                        Ok(true)
                    }
                    Err(error) => {
                        self.active.take();
                        // Creating the physical plan remains eager in sql(); only an operator's
                        // execute() hook moves to first consumption under the lazy contract.
                        Err(map_query_error(
                            &error,
                            &self.cancellation,
                            SqlErrorPhase::Execution,
                        ))
                    }
                }
            }
        }
    }

    /// Record this execution's GPU reservation from `plan`'s stages (a remote session only). The
    /// query's `num_gpus` is read now and fixed for it: the session option, then the Engine's.
    fn record_stages(
        &self,
        plan: &Arc<dyn ExecutionPlan>,
        task_ctx: &Arc<TaskContext>,
    ) -> datafusion::common::Result<()> {
        let Some(remote) = &self.remote else {
            return Ok(());
        };
        let stages = crate::flight::stages::discover(plan);
        if stages.is_empty() {
            return Ok(());
        }
        let num_gpus = datafusion::sql::chowder::num_gpus(task_ctx.session_config().options())
            .or(remote.num_gpus());
        self.cancellation
            .record_reservation(crate::flight::reservation::Reservation::new(
                remote.as_ref().clone(),
                stages,
                num_gpus,
                self.rt.handle().clone(),
                &self.cancellation,
            ));
        Ok(())
    }

    /// Report the reservation's grant to Python, once per query, on the thread that drains it:
    /// a grant below the request becomes one `RuntimeWarning` with the server's reason, and an
    /// ignored `num_gpus` (a server without reservations) one debug log line.
    fn report_reservation(&self, py: Python<'_>) -> PyResult<()> {
        self.report_reservation_at(py, false)
    }

    /// [`Self::report_reservation`], and once `finished` (results exhausted) the media stage's
    /// per-unit source counts. The media stage's lines (a unit's readiness, the counts) are
    /// debug log lines.
    fn report_reservation_at(&self, py: Python<'_>, finished: bool) -> PyResult<()> {
        let Some(reservation) = self.cancellation.reservation() else {
            return Ok(());
        };
        let lines = reservation.take_media_diagnostics(finished);
        if !lines.is_empty() {
            // Observation only: a host logging filter that raises must not fail the query.
            let logged = py
                .import("logging")
                .and_then(|logging| logging.call_method1("getLogger", ("chowder.engine",)))
                .and_then(|logger| {
                    lines
                        .iter()
                        .try_for_each(|line| logger.call_method1("debug", ("%s", line)).map(drop))
                });
            drop(logged);
        }
        if let Some(notice) = reservation.take_notice() {
            let category = py.get_type::<pyo3::exceptions::PyRuntimeWarning>();
            py.import("warnings")?
                .call_method1("warn", (notice, category, 2))?;
        }
        if let Some(num_gpus) = reservation.take_ignored_num_gpus() {
            py.import("logging")?
                .call_method1("getLogger", ("chowder.engine",))?
                .call_method1(
                    "debug",
                    (
                        "the server grants no GPU reservations: num_gpus=%d is ignored",
                        num_gpus,
                    ),
                )?;
        }
        Ok(())
    }

    fn next_interruptible(
        &mut self,
        py: Python<'_>,
    ) -> PyResult<Option<Result<RecordBatch, ArrowError>>> {
        // A Python-backed source may hide a Chowder Relation behind a generic Arrow wrapper.
        // Polling that nested stream would synchronously drive this same runtime from one of its
        // workers. Reject at the lowest shared drain seam so both direct iteration and exported
        // Arrow C streams fail normally instead of reaching Tokio's nested-block_on panic.
        require_sync_runtime_boundary("poll a nested Chowder query")?;
        // Start (and register) exactly once. `Finished` is checked before activation: a
        // post-exhaustion poll is legal under the C-stream ABI and must not re-register a phantom
        // execution or restart the plan.
        if !self.start_if_needed(py)? {
            return Ok(None);
        };
        let PhysicalStreamState::Running(stream) = &mut self.state else {
            unreachable!("start_if_needed returned true without a running stream")
        };
        let next = block_on_interruptible(py, &self.rt, &self.cancellation, stream.next());
        match next {
            Err(error) => {
                self.cancel();
                self.quiesce(py);
                Err(error)
            }
            Ok(None) => {
                self.cancel();
                self.quiesce(py);
                Err(self.cancellation.take_pyerr())
            }
            Ok(Some(None)) => {
                self.state = PhysicalStreamState::Finished;
                self.active.take();
                // Exhausted, not cancelled: a still-referenced reader must not keep the
                // execution's untaken early leases (or its reservation) held.
                self.cancellation.close_leases();
                self.report_reservation_at(py, true)?;
                Ok(None)
            }
            Ok(Some(Some(Ok(batch)))) => match conform_to_schema(batch, &self.schema) {
                Ok(batch) => {
                    if let Err(error) = self.report_reservation(py) {
                        self.cancel();
                        self.quiesce(py);
                        return Err(error);
                    }
                    Ok(Some(Ok(batch)))
                }
                Err(error) => {
                    // A non-conforming batch is a plan defect, not a transient: end the stream.
                    self.cancel();
                    self.quiesce(py);
                    self.state = PhysicalStreamState::Finished;
                    self.active.take();
                    Ok(Some(Err(error)))
                }
            },
            Ok(Some(Some(Err(error)))) => {
                self.state = PhysicalStreamState::Finished;
                self.active.take();
                // Ended by an error batch, which claims no cancellation cause either: release
                // the untaken early leases now, as on exhaustion.
                self.cancellation.close_leases();
                if PythonCancellation::from_cancelled_message(
                    &error.to_string(),
                    &self.cancellation,
                )
                .is_some()
                {
                    Err(self.cancellation.take_pyerr())
                } else {
                    Ok(Some(Err(ArrowError::ExternalError(Box::new(error)))))
                }
            }
        }
    }
}

/// Present `batch` under the stream's declared schema. DataFusion operators may emit batches whose
/// field nullability (or metadata) differs from the plan schema: a `UNION ALL` hands each branch's
/// batches through unchanged, so a literal branch arrives `not null` under a nullable plan field.
/// Arrow consumers (pyarrow's `Table.from_batches`, C-stream readers) require every batch to carry
/// the declared schema, so relabel here, at the one seam every Python materializer drains.
/// `RecordBatch::try_new` keeps this honest: column types must match exactly, and a field the plan
/// declares non-nullable that actually holds nulls is an error, never hidden.
fn conform_to_schema(batch: RecordBatch, schema: &SchemaRef) -> Result<RecordBatch, ArrowError> {
    if batch.schema_ref() == schema {
        return Ok(batch);
    }
    let mismatch = |detail: String| {
        ArrowError::SchemaError(format!(
            "a result batch does not conform to the query's schema: {detail}"
        ))
    };
    if batch.num_columns() != schema.fields().len() {
        return Err(mismatch(format!(
            "{} columns, expected {}",
            batch.num_columns(),
            schema.fields().len()
        )));
    }
    let mut columns = Vec::with_capacity(batch.num_columns());
    for (column, field) in batch.columns().iter().zip(schema.fields()) {
        if column.data_type() == field.data_type() {
            columns.push(column.clone());
        } else if same_shape(column.data_type(), field.data_type()) {
            // Only nested nullability/metadata differs (e.g. a struct child): the cast relabels.
            columns.push(cast(column, field.data_type()).map_err(|e| mismatch(e.to_string()))?);
        } else {
            return Err(mismatch(format!(
                "column {:?} is {}, expected {}",
                field.name(),
                column.data_type(),
                field.data_type()
            )));
        }
    }
    let options = RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    RecordBatch::try_new_with_options(schema.clone(), columns, &options)
        .map_err(|e| mismatch(e.to_string()))
}

/// Equal data types up to nested field nullability and metadata — the only differences a result
/// batch may legitimately carry relative to its plan schema. Names, types and order must match.
fn same_shape(a: &DataType, b: &DataType) -> bool {
    use DataType::*;
    let field =
        |x: &Field, y: &Field| x.name() == y.name() && same_shape(x.data_type(), y.data_type());
    match (a, b) {
        (Struct(x), Struct(y)) => {
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(x, y)| field(x, y))
        }
        (List(x), List(y)) | (LargeList(x), LargeList(y)) => field(x, y),
        (Map(x, sx), Map(y, sy)) => sx == sy && field(x, y),
        (FixedSizeList(x, n), FixedSizeList(y, m)) => n == m && field(x, y),
        (Dictionary(k1, v1), Dictionary(k2, v2)) => k1 == k2 && same_shape(v1, v2),
        _ => a == b,
    }
}

impl Iterator for BlockingStreamReader {
    type Item = Result<RecordBatch, ArrowError>;
    fn next(&mut self) -> Option<Self::Item> {
        // Drive the stream with the GIL RELEASED: the poll re-enters Python
        // (PyGenExec / infer via `Python::attach`), possibly on a tokio worker
        // thread, so holding the GIL here would deadlock that attach. pyarrow already
        // drives this reader `with nogil`, but arro3 (and a future plan that spawns)
        // would not — `attach`-then-`detach` makes `next` correct regardless of caller.
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Python::attach(|py| match self.next_interruptible(py) {
                Ok(item) => item,
                Err(error) => {
                    let message =
                        if let Some(cancellation) = PythonCancellation::from_pyerr(py, &error) {
                            format!("{}: {error}", cancellation.marker())
                        } else {
                            error.to_string()
                        };
                    Some(Err(ArrowError::ExternalError(message.into())))
                }
            })
        })) {
            Ok(item) => item,
            Err(_) => Some(Err(ArrowError::ExternalError(
                "chowder: panic while polling the query plan (see stderr for the panic)".into(),
            ))),
        }
    }
}

impl Drop for BlockingStreamReader {
    fn drop(&mut self) {
        // C-stream consumers own this reader directly after export. Their early release must flip
        // the inherited producer token before the stream/generator teardown is deferred.
        self.cancel();
    }
}

impl RecordBatchReader for BlockingStreamReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

/// Python's direct query-consumption seam. Unlike a bare Arrow C stream, this can preserve a
/// pending `KeyboardInterrupt` as its original Python exception while still exporting the same
/// zero-copy C stream to external Arrow consumers.
#[pyclass(name = "QueryStream", module = "chowder._native")]
pub(crate) struct QueryStream {
    pub(super) state: Mutex<QueryStreamState>,
    pub(super) schema: SchemaRef,
    pub(super) cancellation: Arc<QueryCancellation>,
}

pub(super) enum QueryStreamState {
    Ready(BlockingStreamReader),
    InUse,
    Closed,
}

impl QueryStreamState {
    fn owns_execution(&self) -> bool {
        matches!(self, Self::Ready(_) | Self::InUse)
    }
}

impl QueryStream {
    fn take_for_next(&self) -> PyResult<Option<BlockingStreamReader>> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match std::mem::replace(&mut *state, QueryStreamState::InUse) {
            QueryStreamState::Ready(reader) => Ok(Some(reader)),
            QueryStreamState::Closed => {
                *state = QueryStreamState::Closed;
                Ok(None)
            }
            QueryStreamState::InUse => {
                *state = QueryStreamState::InUse;
                Err(PyIOError::new_err("query stream is already being consumed"))
            }
        }
    }

    fn restore_reader(&self, reader: BlockingStreamReader) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if matches!(*state, QueryStreamState::InUse) {
            *state = QueryStreamState::Ready(reader);
        }
        // A concurrent `close()` changes InUse -> Closed. Dropping `reader` here then completes
        // teardown and, critically, cannot resurrect the closed stream.
    }

    fn finish_reader(&self, reader: BlockingStreamReader) {
        *self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = QueryStreamState::Closed;
        drop(reader);
    }

    fn take_for_export(&self) -> PyResult<BlockingStreamReader> {
        self.take_for_next()?
            .ok_or_else(|| PyIOError::new_err("query stream is closed"))
    }
}

#[pymethods]
impl QueryStream {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let Some(mut reader) = self.take_for_next()? else {
            return Ok(None);
        };
        // A plan-poll panic (arrow kernel, tokio) unwinds to PyO3's PanicException boundary; an
        // unguarded unwind here would leave the state machine permanently InUse (every later
        // __next__ an OSError, `closed` false forever). Close the state and drop the reader
        // cleanly, then resume the unwind.
        let next = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            reader.next_interruptible(py)
        }));
        let next = match next {
            Ok(next) => next,
            Err(panic) => {
                self.finish_reader(reader);
                std::panic::resume_unwind(panic);
            }
        };
        match next {
            Ok(Some(Ok(batch))) => {
                self.restore_reader(reader);
                Ok(Some(PyRecordBatch::new(batch).into_pyarrow(py)?))
            }
            Ok(Some(Err(error))) => {
                self.finish_reader(reader);
                Err(map_stream_error(&error))
            }
            Ok(None) => {
                self.finish_reader(reader);
                Ok(None)
            }
            Err(error) => {
                self.finish_reader(reader);
                Err(error)
            }
        }
    }

    #[getter]
    fn schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        PySchema::new(self.schema.clone()).into_pyarrow(py)
    }

    #[getter]
    fn closed(&self) -> bool {
        matches!(
            *self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
            QueryStreamState::Closed
        )
    }

    fn close(&self, py: Python<'_>) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let previous = std::mem::replace(&mut *state, QueryStreamState::Closed);
        drop(state);
        if previous.owns_execution() {
            self.cancellation.cancel();
        }
        if let QueryStreamState::Ready(mut reader) = previous {
            reader.cancel();
            reader.quiesce(py);
        }
    }

    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Bound<'py, PyCapsule>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let reader = self.take_for_export()?;
        *self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = QueryStreamState::Closed;
        let exported = Py::new(py, PyRecordBatchReader::new(Box::new(reader)))?;
        exported
            .bind(py)
            .call_method1("__arrow_c_stream__", (requested_schema,))
    }
}

impl Drop for QueryStream {
    fn drop(&mut self) {
        // `__arrow_c_stream__` transfers the reader into PyArrow; after that this façade is only a
        // spent exporter, not the execution owner. Cancelling unconditionally here raced PyArrow's
        // first pull and made every direct C-stream export fail as self-cancelled.
        if self
            .state
            .get_mut()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .owns_execution()
        {
            self.cancellation.cancel();
        }
    }
}

#[cfg(test)]
mod conform_tests {
    use super::*;
    use datafusion::arrow::array::{Array, ArrayRef, Int64Array, StructArray};
    use datafusion::arrow::datatypes::Schema;

    fn batch(nullable: bool, values: Vec<Option<i64>>) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "a",
            DataType::Int64,
            nullable,
        )]));
        RecordBatch::try_new(schema, vec![Arc::new(Int64Array::from(values)) as ArrayRef]).unwrap()
    }

    #[test]
    fn a_non_null_batch_takes_the_nullable_plan_schema() {
        let plan = batch(true, vec![None]).schema();
        let out = conform_to_schema(batch(false, vec![Some(1)]), &plan).unwrap();
        assert_eq!(out.schema(), plan);
        assert_eq!(out.num_rows(), 1);
    }

    #[test]
    fn nulls_under_a_non_nullable_plan_field_are_an_error() {
        let plan = batch(false, vec![Some(1)]).schema();
        let error = conform_to_schema(batch(true, vec![None]), &plan).unwrap_err();
        assert!(error.to_string().contains("does not conform"), "{error}");
        // Without nulls the relabel is safe.
        assert!(conform_to_schema(batch(true, vec![Some(2)]), &plan).is_ok());
    }

    #[test]
    fn a_different_column_type_is_an_error_not_a_cast() {
        let plan = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, true)]));
        assert!(conform_to_schema(batch(true, vec![Some(1)]), &plan).is_err());
    }

    #[test]
    fn nested_child_nullability_is_relabelled() {
        let child = |nullable| Field::new("x", DataType::Int64, nullable);
        let strict = StructArray::from(vec![(
            Arc::new(child(false)),
            Arc::new(Int64Array::from(vec![1])) as ArrayRef,
        )]);
        let got = Arc::new(Schema::new(vec![Field::new(
            "s",
            strict.data_type().clone(),
            true,
        )]));
        let got = RecordBatch::try_new(got, vec![Arc::new(strict) as ArrayRef]).unwrap();
        let plan = Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::Struct(vec![child(true)].into()),
            true,
        )]));
        let out = conform_to_schema(got, &plan).unwrap();
        assert_eq!(out.schema(), plan);
    }
}
