//! Python-backed DataFusion table-provider planning and projection.

use std::collections::HashSet;
use std::sync::Arc;

use async_trait::async_trait;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::catalog::{Session, TableProvider};
use datafusion::common::Result;
use datafusion::datasource::TableType;
use datafusion::logical_expr::{Expr, TableProviderFilterPushDown};
use datafusion::physical_plan::ExecutionPlan;
use pyo3::prelude::*;
use pyo3_arrow::PySchema;

use super::execution::{PyGenExec, PyGenProgressRun};
use super::finalization::DeferredPy;
use super::invoke_count_probe;
use super::pushdown::{match_structural_filter, PushdownFilter};
use crate::source_progress;

/// Project `schema` by `projection` (or keep it whole), returning the projected schema AND its field
/// names in that order — the `columns` a source's producer receives. `None` projection = all
/// columns, no explicit column list.
pub(crate) fn project_schema_named(
    schema: &SchemaRef,
    projection: Option<&Vec<usize>>,
) -> Result<(SchemaRef, Option<Vec<String>>)> {
    match projection {
        Some(idx) => {
            let projected = Arc::new(schema.project(idx)?);
            let names = projected
                .fields()
                .iter()
                .map(|f| f.name().clone())
                .collect();
            Ok((projected, Some(names)))
        }
        None => Ok((schema.clone(), None)),
    }
}

/// Generic provider: a schema + a Python factory callable. `Py` isn't `Clone`
/// (needs the GIL), so the factory is held in an `Arc`.
///
/// **Factory contract:** each call must return a FRESH iterator that the factory does not retain
/// for reuse. When the native stream scope ends, the graveyard calls `close()` on that iterator if
/// it has one ([`DeferredPy::close_if_present`]) — unconditionally, not only when the native
/// reference is the last one, because prompt `LIMIT`/early-break cancellation cannot depend on
/// refcounting. A shared or cached iterator would therefore be closed out from under its other
/// holder. Returning a plain iterator with no `close()` is fine; every reader in
/// Chowder's internal Arrow producer modules return per-call generators.
#[pyclass(from_py_object, name = "PyGenProvider", module = "chowder._native")]
#[derive(Clone, Debug)]
pub(crate) struct PyGenProvider {
    schema: SchemaRef,
    factory: Arc<DeferredPy>,
    max_partitions: usize,
    /// Optional Python `() -> Optional[int]` that cheaply returns the EXACT row count without full
    /// decoding/parsing (metadata probes may read headers or page trees) (e.g. `read_images` = the matching-file count; `read_documents` = the
    /// summed pdfium page count). Consumed ONLY by [`CountStarProbeRule`](crate::count_star), which
    /// fires solely on a `count(*)` over this source and rewrites it to a literal — so the probe
    /// runs for `count(*)` and never for `LIMIT`/`SELECT *`. `None` = no probe (normal scan).
    /// See src/count_star.rs.
    count_probe: Option<Arc<DeferredPy>>,
    /// The CHEAP structural/metadata columns this source can bound work on BEFORE its expensive
    /// read (e.g. `read_videos` = `frame_timestamp_s`; `read_documents` = `page_number`) — declared per-reader in
    /// Python (like `count_probe`), so Rust stays schema-agnostic. A `col <cmp> literal` / `BETWEEN`
    /// filter on ONLY these columns is accepted **`Inexact`** in [`Self::supports_filters_pushdown`]
    /// (DataFusion keeps the `FilterExec` above, so it's a best-effort skip, never a correctness
    /// dependency) and threaded to the producer. Never content/parsed columns (you must read to test
    /// those). Empty ⟹ no pushdown. See src/count_star.rs.
    pushdown_cols: Arc<HashSet<String>>,
    /// Exact reporter phase owned by this source, when it publishes one. DataFusion's physical
    /// scan uses this identity only to report that its pushed fetch boundary was reached; the
    /// Python producer remains the authority for starting, advancing, and naturally finishing the
    /// phase. Generic Python tables leave it unset and incur no source-progress state.
    source_phase_id: Option<Arc<str>>,
    /// The GPU stage a scan of this source runs on a remote location (documents: `parse`, media:
    /// `media`), and the columns a scan may read without it; `None` for a source with no remote
    /// GPU work. Recorded on the scan so a query's stages are known from its plan before it runs
    /// (src/flight/reservation.rs, "Stages").
    gpu_stage: Option<GpuStage>,
}

/// The remote GPU stage a source's scans run on (see [`PyGenProvider::with_gpu_stage`]).
#[derive(Clone, Debug)]
struct GpuStage {
    stage: crate::flight::stages::SourceStage,
    /// Columns a scan may read without the stage.
    free: Arc<HashSet<String>>,
    /// Whether a scan has work for the stage, from cache lookup hints (`None`: always).
    needs: Option<crate::flight::stages::StageProbe>,
}

#[pymethods]
impl PyGenProvider {
    #[new]
    #[pyo3(signature = (
        schema,
        factory,
        count_probe=None,
        pushdown_cols=None,
        source_phase_id=None,
        max_partitions=1,
    ))]
    fn new(
        schema: PySchema,
        factory: Py<PyAny>,
        count_probe: Option<Py<PyAny>>,
        pushdown_cols: Option<Vec<String>>,
        source_phase_id: Option<String>,
        max_partitions: usize,
    ) -> Self {
        Self {
            max_partitions,
            schema: schema.into_inner(),
            factory: Arc::new(DeferredPy::decref_only(factory)),
            count_probe: count_probe.map(|probe| Arc::new(DeferredPy::decref_only(probe))),
            pushdown_cols: Arc::new(pushdown_cols.unwrap_or_default().into_iter().collect()),
            source_phase_id: source_phase_id.map(Arc::from),
            gpu_stage: None,
        }
    }

    /// This provider, its scans running on the remote GPU stage `stage` (`"parse"` or
    /// `"media"`) unless they read only `free_columns`. `needs`, if given, is a callable a query
    /// asks before its GPU reservation whether a scan has work for the stage, from the result
    /// cache's lookup hints alone (documents: whether some source misses them).
    #[pyo3(signature = (stage, free_columns=None, needs=None))]
    fn with_gpu_stage(
        &self,
        stage: &str,
        free_columns: Option<Vec<String>>,
        needs: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let stage = crate::flight::stages::SourceStage::parse(stage).ok_or_else(|| {
            pyo3::exceptions::PyValueError::new_err(format!("unknown GPU stage {stage:?}"))
        })?;
        Ok(Self {
            gpu_stage: Some(GpuStage {
                stage,
                free: Arc::new(free_columns.unwrap_or_default().into_iter().collect()),
                needs: needs.map(|probe| {
                    crate::flight::stages::StageProbe(Arc::new(DeferredPy::decref_only(probe)))
                }),
            }),
            ..self.clone()
        })
    }
}

impl PyGenProvider {
    /// The exact row count from this source's count probe, or `None` when there's no probe or it
    /// declined (returned `None` / raised). Called (under the GIL) from `CountStarProbeRule` at plan
    /// time — a cheap metadata-only count (glob listing / page-tree), which can read metadata bytes but avoids full body decoding/parsing.
    pub(crate) fn probe_row_count(&self) -> Option<usize> {
        let probe = self.count_probe.as_ref()?;
        // Fail-safe: a probe error degrades to a full scan (correct, just not O(metadata)) — but
        // logs first, or a probe that always raises silently reintroduces the full-corpus read.
        invoke_count_probe(probe, "count(*) probe")
    }
}

#[async_trait]
impl TableProvider for PyGenProvider {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
    fn table_type(&self) -> TableType {
        TableType::Base
    }

    /// A simple `col <cmp> literal` / `BETWEEN` on a declared cheap column is **`Inexact`** (the
    /// producer may skip work, DataFusion KEEPS the `FilterExec` above which rechecks emitted rows; producer pruning must still be conservative); everything else is `Unsupported` (stays in the `FilterExec` only). Never
    /// `Exact` — a coarse producer skip (stop-page-stream / grid-slice) can't reproduce the
    /// predicate's exact row-set. Inexact permits false positives, not false negatives:
    /// the retained filter cannot recover rows incorrectly pruned by the producer.
    fn supports_filters_pushdown(
        &self,
        filters: &[&Expr],
    ) -> Result<Vec<TableProviderFilterPushDown>> {
        Ok(filters
            .iter()
            .map(|f| {
                if match_structural_filter(f, &self.pushdown_cols).is_empty() {
                    TableProviderFilterPushDown::Unsupported
                } else {
                    TableProviderFilterPushDown::Inexact
                }
            })
            .collect())
    }

    async fn scan(
        &self,
        state: &dyn Session,
        projection: Option<&Vec<usize>>,
        filters: &[Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let (out_schema, col_names) = project_schema_named(&self.schema, projection)?;
        // `filters` are exactly the conjuncts we accepted `Inexact` (DataFusion drops `Unsupported`
        // ones); normalize each to its portable tuple(s) for the producer. Re-matching is defensive
        // + cheap (a plain `Expr` walk).
        let pushdown: Vec<PushdownFilter> = filters
            .iter()
            .flat_map(|f| match_structural_filter(f, &self.pushdown_cols))
            .collect();
        // A scan that reads only columns its source answers without remote GPU work is no stage.
        // A source without such columns (media) is a stage whatever it reads, an empty projection
        // (`SELECT 1`, a `count(*)` its probe declined) included: it still opens its exchanges.
        let gpu_stage = self.gpu_stage.as_ref().filter(|stage| match &col_names {
            Some(columns) => {
                stage.free.is_empty() || !columns.iter().all(|column| stage.free.contains(column))
            }
            None => true,
        });
        Ok(Arc::new(
            PyGenExec::new(
                out_schema,
                self.factory.clone(),
                self.max_partitions,
                col_names,
                limit,
                Arc::new(pushdown),
                crate::query_cancel::progress_enabled_from_config(state.config_options())
                    .then(|| self.source_phase_id.as_ref().zip(limit))
                    .flatten()
                    .map(|(phase_id, limit)| {
                        source_progress::RegisteredSourceProgress::new(PyGenProgressRun::new(
                            phase_id.clone(),
                            limit,
                        ))
                    }),
            )
            .with_gpu_stage(
                gpu_stage.map(|stage| stage.stage),
                gpu_stage.and_then(|stage| stage.needs.clone()),
            ),
        ))
    }
}
