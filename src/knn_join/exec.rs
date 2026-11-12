//! `KnnJoinExec` — the physical cross-table kNN join, plus the planner pair that
//! carries it: `KnnJoinPlanner` (an `ExtensionPlanner`) and `KnnQueryPlanner` (the `QueryPlanner`
//! that installs the extension planner — the only DF54 seam that can plan a custom `Extension` node).
//!
//! Exact mode is index-free: for each query row, cosine against every corpus row, top-k by
//! descending cosine. Blocking (both inputs collected), single-partition, bounded — the same
//! streaming carve-out as `KnnGraphExec`. Approximate mode swaps the inner loop for a usearch
//! build-once/probe-many strategy; the rule, node, and planner are unchanged.

use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

use arrow::array::new_null_array;
use arrow::array::{
    Array, ArrayRef, AsArray, BooleanArray, FixedSizeListArray, Float64Array, UInt32Array,
};
use arrow::buffer::NullBuffer;
use arrow::compute::{cast, interleave, take};
use arrow::datatypes::{DataType, Field, Float32Type, SchemaRef};
use arrow::record_batch::RecordBatch;
use async_trait::async_trait;
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use datafusion::execution::context::QueryPlanner;
use datafusion::execution::{SessionState, TaskContext};
use datafusion::logical_expr::{LogicalPlan, UserDefinedLogicalNode};
use datafusion::physical_expr::{
    create_physical_expr, Distribution, EquivalenceProperties, PhysicalExpr,
};
use datafusion::physical_plan::common::collect;
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream,
};
use datafusion::physical_planner::{DefaultPhysicalPlanner, ExtensionPlanner, PhysicalPlanner};
use futures::TryStreamExt;
use rayon::prelude::*;

use super::node::KnnJoinNode;
use crate::knn::{build_index, fingerprint_arrays, BuiltIndex, KnnIndexCache};
use crate::similarity::dot;

/// Prefix for this operator's error/ctx messages (matches the `neighbors():` / `clusterize():` style).
const CTX: &str = "knn join:";

/// How the cross-table kNN join picks its corpus-side strategy. `Auto` (the default) decides
/// exact-vs-index at EXECUTION time from the real cardinalities (`choose_index`); `Exact` / `Approx`
/// force one path (reproducibility/audit, or bypass the heuristic).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KnnJoinMode {
    Auto,
    Exact,
    Approx,
}

pub(crate) struct KnnJoinExec {
    query: Arc<dyn ExecutionPlan>,
    corpus: Arc<dyn ExecutionPlan>,
    query_vec: Arc<dyn PhysicalExpr>,
    corpus_vec: Arc<dyn PhysicalExpr>,
    carried: Vec<Arc<dyn PhysicalExpr>>,
    k: usize,
    /// LEFT JOIN LATERAL: preserve a query row with no neighbors (emit it once with NULL nn.*).
    preserve_unmatched: bool,
    /// The `JOIN … ON <pred>` residual predicate over the output schema (`query.*` ++ `nn.*`), applied to
    /// the (query, neighbor) pairs AFTER the top-k are chosen. `None` for `CROSS JOIN LATERAL` / `ON true`.
    filter: Option<Arc<dyn PhysicalExpr>>,
    /// Corpus-side strategy: `Auto` decides exact-vs-index at execute time from the real cardinalities;
    /// `Exact` / `Approx` force one path. The index (usearch HNSW) is build-once/probe-many, sub-linear.
    mode: KnnJoinMode,
    /// Session-scoped usearch index cache (shared with the self-kNN operator): a re-run over the same
    /// immutable corpus embedding column reuses the built index instead of rebuilding it.
    cache: Arc<KnnIndexCache>,
    out_schema: SchemaRef,
    props: Arc<PlanProperties>,
}

impl KnnJoinExec {
    #[allow(clippy::too_many_arguments)]
    fn new(
        query: Arc<dyn ExecutionPlan>,
        corpus: Arc<dyn ExecutionPlan>,
        query_vec: Arc<dyn PhysicalExpr>,
        corpus_vec: Arc<dyn PhysicalExpr>,
        carried: Vec<Arc<dyn PhysicalExpr>>,
        k: usize,
        preserve_unmatched: bool,
        filter: Option<Arc<dyn PhysicalExpr>>,
        mode: KnnJoinMode,
        cache: Arc<KnnIndexCache>,
        out_schema: SchemaRef,
    ) -> Self {
        // BLOCKING (both inputs collected), single output partition, bounded — the kNN streaming
        // carve-out, like KnnGraphExec.
        let props = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(out_schema.clone()),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Self {
            query,
            corpus,
            query_vec,
            corpus_vec,
            carried,
            k,
            preserve_unmatched,
            filter,
            mode,
            cache,
            out_schema,
            props,
        }
    }

    pub(crate) fn progress_query_expr(&self) -> &Arc<dyn PhysicalExpr> {
        &self.query_vec
    }

    pub(crate) fn progress_corpus_exprs(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        std::iter::once(&self.corpus_vec)
            .chain(self.carried.iter())
            .collect()
    }

    pub(crate) fn progress_filter_expr(&self) -> Option<&Arc<dyn PhysicalExpr>> {
        self.filter.as_ref()
    }
}

impl fmt::Debug for KnnJoinExec {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "KnnJoinExec")
    }
}

impl DisplayAs for KnnJoinExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        let join = if self.preserve_unmatched {
            "left"
        } else {
            "inner"
        };
        let mode = match self.mode {
            KnnJoinMode::Auto => "auto",
            KnnJoinMode::Exact => "exact",
            KnnJoinMode::Approx => "approx(hnsw)",
        };
        let on = if self.filter.is_some() {
            ", on-filter"
        } else {
            ""
        };
        write!(
            f,
            "KnnJoinExec: k={}, metric=cosine, {mode}, {join}{on}",
            self.k
        )
    }
}

impl ExecutionPlan for KnnJoinExec {
    fn name(&self) -> &str {
        "KnnJoinExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.query, &self.corpus]
    }
    /// Both inputs coalesced to one partition (we collect them whole); DataFusion's EnforceDistribution
    /// inserts the coalesce.
    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![Distribution::SinglePartition, Distribution::SinglePartition]
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(KnnJoinExec::new(
            children[0].clone(),
            children[1].clone(),
            self.query_vec.clone(),
            self.corpus_vec.clone(),
            self.carried.clone(),
            self.k,
            self.preserve_unmatched,
            self.filter.clone(),
            self.mode,
            self.cache.clone(),
            self.out_schema.clone(),
        )))
    }

    fn execute(
        &self,
        _partition: usize,
        ctx: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        let query = self.query.clone();
        let corpus = self.corpus.clone();
        let query_vec = self.query_vec.clone();
        let corpus_vec = self.corpus_vec.clone();
        let carried = self.carried.clone();
        let k = self.k;
        let preserve_unmatched = self.preserve_unmatched;
        let filter = self.filter.clone();
        let mode = self.mode;
        let cache = self.cache.clone();
        let out_schema = self.out_schema.clone();

        // Admit only pure columns over pointer-stable sources. File/filtered/computed
        // inputs allocate new buffers per run, producing never-hit entries whose pins
        // would retain the decoded corpus.
        let cacheable = crate::operators::knn::is_pure_column_ref(&self.corpus_vec)
            && crate::operators::knn::stable_source_batches(&self.corpus);
        let fut = async move {
            let corpus_batches = collect(corpus.execute(0, ctx.clone())?).await?;
            let query_batches = collect(query.execute(0, ctx.clone())?).await?;
            let batches = knn_join(
                query_batches,
                corpus_batches,
                &query_vec,
                &corpus_vec,
                &carried,
                k,
                preserve_unmatched,
                cacheable,
                filter.as_ref(),
                mode,
                &cache,
                out_schema.clone(),
            )?;
            Ok::<_, datafusion::common::DataFusionError>(futures::stream::iter(
                batches.into_iter().map(Ok),
            ))
        };
        let stream = futures::stream::once(fut).try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.out_schema.clone(),
            stream,
        )))
    }
}

/// Normalize an embedding column to `FixedSizeList<Float32>` for the usearch arm — the same
/// acceptance the exact arm's [`fsl_f32`] gives (it CASTS the child), so the two arms agree on
/// which embedding types a join accepts instead of the row set erroring only past the auto-mode
/// threshold. Returns `(array, was_cast)`: a cast allocates fresh buffers every
/// execution, so a cast corpus must BYPASS the buffer-identity index cache (the H9 admission rule
/// — fingerprinting it would insert one never-hit pinned entry per run).
fn normalize_fsl_f32(arr: ArrayRef) -> DFResult<(ArrayRef, bool)> {
    let DataType::FixedSizeList(field, dim) = arr.data_type() else {
        return Err(exec_datafusion_err!(
            "{CTX} embedding must be a FixedSizeList<Float32, N> column"
        ));
    };
    if field.data_type() == &DataType::Float32 {
        return Ok((arr, false));
    }
    let target = DataType::FixedSizeList(
        Arc::new(Field::new(
            field.name(),
            DataType::Float32,
            field.is_nullable(),
        )),
        *dim,
    );
    let cast_arr = cast(&arr, &target)
        .map_err(|e| exec_datafusion_err!("{CTX} vector cast to f32 failed: {e}"))?;
    Ok((cast_arr, true))
}

fn fsl_f32(arr: &ArrayRef) -> DFResult<(Cow<'_, [f32]>, usize, Option<NullBuffer>)> {
    let fsl = arr
        .as_any()
        .downcast_ref::<FixedSizeListArray>()
        .ok_or_else(|| {
            exec_datafusion_err!(
                "{CTX} expected a FixedSizeList<numeric, N> vector column, got {}",
                arr.data_type()
            )
        })?;
    let n = fsl.len();
    let dim = fsl.value_length() as usize;
    // Account for a sliced parent: row 0 begins at `offset * dim` in the (un-sliced) child buffer.
    let base = fsl.offset() * dim;
    let child = fsl.values();
    // BORROW the child buffer when it's already Float32 (the common case — no copy); only the cast
    // branch must allocate. The query path reads the returned slice directly (zero copies), and the
    // corpus build `extend_from_slice`s it into the contiguous slab (one copy, not two). The borrow
    // is tied to `arr`, so callers must hold `arr` in a local — a temporary would dangle.
    if child.data_type() == &DataType::Float32 {
        let vals = &child.as_primitive::<Float32Type>().values()[base..base + n * dim];
        Ok((Cow::Borrowed(vals), dim, fsl.nulls().cloned()))
    } else {
        let casted = cast(child, &DataType::Float32)
            .map_err(|e| exec_datafusion_err!("{CTX} vector cast to f32 failed: {e}"))?;
        let vals = casted.as_primitive::<Float32Type>().values()[base..base + n * dim].to_vec();
        Ok((Cow::Owned(vals), dim, fsl.nulls().cloned()))
    }
}

/// The corpus side, prepared ONCE for all query batches: either a usearch HNSW index (APPROXIMATE,
/// build-once/probe-many, sub-linear in the corpus) or the raw f32 slab + per-row norms (EXACT brute
/// force). Both yield the same per-row `(corpus_ordinal, cosine_sim)` neighbor lists.
enum CorpusSide {
    Exact {
        cvals: Vec<f32>,
        dim: usize,
        norms: Vec<f32>,
    },
    Index {
        built: BuiltIndex,
    },
}

// Compare exact and cold-index costs in dot-product units, cancelling dimension.
// Require a clear estimated index win; small corpora/few queries stay exact.
// These conservative, dimensionless ratios need no per-machine calibration:
// clock, cores and SIMD cancel; memory-access differences are secondary.
// See src/knn/mod.rs for the cost model and its assumptions.
const KAPPA_BUILD: f64 = 40.0; // HNSW build cost per corpus node, relative to one dot product
const KAPPA_PROBE: f64 = 3.0; //  HNSW probe cache-miss penalty, relative to one sequential dot
const AUTO_MARGIN: f64 = 1.5; //  require this predicted speedup before leaving the exact (correct) path
/// Below this corpus size the HNSW graph is degenerate (poor recall) so `Auto` always picks exact here, on RECALL grounds
/// (independent of `|a|`), not as a performance floor.
const AUTO_EXACT_CORPUS_FLOOR: usize = 4096;

/// `Auto`'s exact-vs-index decision from the real runtime cardinalities. `true` → build/probe the usearch
/// index. `query_rows` = `|a|`, `corpus_rows` = `|b|`, `ef` = the probe's search expansion.
fn choose_index(query_rows: usize, corpus_rows: usize, ef: usize) -> bool {
    if corpus_rows < AUTO_EXACT_CORPUS_FLOOR {
        return false;
    }
    let (a, b) = (query_rows as f64, corpus_rows as f64);
    let logb = b.log2();
    let ef_eff = ef.min(corpus_rows) as f64;
    let exact = a * b;
    let index = KAPPA_BUILD * b * logb + a * KAPPA_PROBE * (ef_eff + logb);
    exact > AUTO_MARGIN * index
}

#[allow(clippy::too_many_arguments)]
fn knn_join(
    query_batches: Vec<RecordBatch>,
    corpus_batches: Vec<RecordBatch>,
    query_vec: &Arc<dyn PhysicalExpr>,
    corpus_vec: &Arc<dyn PhysicalExpr>,
    carried: &[Arc<dyn PhysicalExpr>],
    k: usize,
    preserve_unmatched: bool,
    cacheable: bool,
    filter: Option<&Arc<dyn PhysicalExpr>>,
    mode: KnnJoinMode,
    cache: &KnnIndexCache,
    out_schema: SchemaRef,
) -> DFResult<Vec<RecordBatch>> {
    // Keep corpus batches separate. Global neighbor ordinals map through prefix sums
    // to (batch, local) addresses for interleave; never concatenate carried columns.
    let corpus_n: usize = corpus_batches.iter().map(|b| b.num_rows()).sum();
    let mut boundaries: Vec<usize> = Vec::with_capacity(corpus_batches.len() + 1);
    boundaries.push(0);
    for b in &corpus_batches {
        boundaries.push(boundaries.last().unwrap() + b.num_rows());
    }
    // `carried_by_batch[b]` = batch `b`'s carried columns, in `carried` order.
    let carried_by_batch: Vec<Vec<ArrayRef>> = corpus_batches
        .iter()
        .map(|b| {
            carried
                .iter()
                .map(|e| e.evaluate(b).and_then(|c| c.into_array(b.num_rows())))
                .collect::<DFResult<_>>()
        })
        .collect::<DFResult<_>>()?;

    // Exact vs index. `k==0` (no neighbors requested) has no work either way → the cheap exact path,
    // regardless of mode (hoisted, so it also short-circuits the `Auto` cardinality sum). Otherwise `Auto`
    // decides from the REAL cardinalities (the operator is blocking → `|a|` and `|b|` are exact, not
    // estimated); `Exact`/`Approx` force a path.
    let use_index = k > 0
        && match mode {
            KnnJoinMode::Exact => false,
            KnnJoinMode::Approx => true,
            KnnJoinMode::Auto => {
                let query_n: usize = query_batches.iter().map(|b| b.num_rows()).sum();
                // usearch's probe beam is `max(expansion_search, k)`; we leave `expansion_search` at its
                // default (64, same as neighbors()/clusterize()), so the real beam — and thus the cost the
                // heuristic must price — is `max(64, k)`.
                choose_index(query_n, corpus_n, k.max(64))
            }
        };

    // Prepare the corpus side once. An empty corpus / k==0 is NOT special-cased: under LEFT every query
    // row is preserved with NULL nn.*, which the per-batch loop + `preserve_unmatched` handle uniformly.
    let side = if use_index {
        // Evaluate the corpus embedding PER ORIGINAL BATCH (not the concat) so the buffer-identity
        // fingerprint is pointer-stable across re-runs → the session index cache HITS on a MemTable.
        let mut any_cast = false;
        let corpus_embs: Vec<ArrayRef> = corpus_batches
            .iter()
            .map(|b| {
                let arr = corpus_vec
                    .evaluate(b)
                    .and_then(|c| c.into_array(b.num_rows()))?;
                let (arr, was_cast) = normalize_fsl_f32(arr)?;
                any_cast |= was_cast;
                Ok(arr)
            })
            .collect::<DFResult<_>>()?;
        // A cast corpus decodes fresh buffers per run — never admissible to the buffer-identity
        // cache (see normalize_fsl_f32).
        let built = build_or_cached_index(&corpus_embs, corpus_n, cache, cacheable && !any_cast)?;
        // No `set_search_expansion`: usearch's default `expansion_search` (64) already makes the probe
        // beam `max(64, k)` — the same recall/speed posture as neighbors()/clusterize().
        CorpusSide::Index { built }
    } else {
        // Evaluate the corpus embedding PER ORIGINAL BATCH (like the index arm) and append into
        // ONE contiguous f32 slab — the brute-force kernel needs contiguity, but only for the
        // embedding column, never a fused copy of every corpus column. Norms once; a null or
        // zero-magnitude corpus row → norm 0 → skipped (cosine undefined).
        let mut cvals: Vec<f32> = Vec::new();
        let mut norms: Vec<f32> = Vec::with_capacity(corpus_n);
        let mut dim = 0usize;
        for b in &corpus_batches {
            let carr = corpus_vec.evaluate(b)?.into_array(b.num_rows())?;
            let (vals, d, cnulls) = fsl_f32(&carr)?;
            if dim == 0 {
                dim = d;
                cvals.reserve_exact(corpus_n * d);
            }
            for j in 0..b.num_rows() {
                norms.push(if cnulls.as_ref().is_some_and(|n| n.is_null(j)) {
                    0.0
                } else {
                    dot(&vals[j * d..][..d], &vals[j * d..][..d]).sqrt()
                });
            }
            cvals.extend_from_slice(&vals);
        }
        CorpusSide::Exact { cvals, dim, norms }
    };

    let mut out = Vec::with_capacity(query_batches.len());
    for qb in &query_batches {
        if qb.num_rows() == 0 {
            continue;
        }
        let per_row = match &side {
            CorpusSide::Exact { cvals, dim, norms } => {
                neighbors_exact(qb, query_vec, cvals, *dim, norms, k, corpus_n)?
            }
            CorpusSide::Index { built } => neighbors_index(qb, query_vec, built, k)?,
        };
        out.push(build_output_batch(
            qb,
            per_row,
            &carried_by_batch,
            &boundaries,
            preserve_unmatched,
            filter,
            &out_schema,
        )?);
    }
    if out.is_empty() {
        out.push(RecordBatch::new_empty(out_schema));
    }
    // (Each output batch's column order is query.* ++ carried.* ++ score, matching out_schema; the
    // query columns come straight off `qb` in its own schema order.)
    Ok(out)
}

/// EXACT per-batch neighbors: for each query row, cosine against EVERY corpus row, top-k by descending
/// cosine. Rayon over query rows (`collect` preserves row order); within a row, sorted nearest-first.
fn neighbors_exact(
    qb: &RecordBatch,
    query_vec: &Arc<dyn PhysicalExpr>,
    cvals: &[f32],
    dim: usize,
    norms: &[f32],
    k: usize,
    corpus_n: usize,
) -> DFResult<Vec<Vec<(u32, f64)>>> {
    let n = qb.num_rows();
    let qarr = query_vec.evaluate(qb)?.into_array(n)?;
    let (qvals, qdim, qnulls) = fsl_f32(&qarr)?;
    if corpus_n > 0 && qdim != dim {
        // (dim is discovered per corpus batch, so an EMPTY corpus has none to compare — and
        // nothing to score; every query row just gets an empty list.)
        return Err(exec_datafusion_err!(
            "kNN join: query/corpus vector width mismatch ({qdim} vs {dim})"
        ));
    }
    let kk = k.min(corpus_n);
    Ok((0..n)
        .into_par_iter()
        .map(|i| {
            if qnulls.as_ref().is_some_and(|nb| nb.is_null(i)) {
                return Vec::new();
            }
            let q = &qvals[i * dim..][..dim];
            let qn = dot(q, q).sqrt();
            if qn == 0.0 {
                return Vec::new();
            }
            let mut scored: Vec<(f32, u32)> = (0..corpus_n)
                .filter_map(|j| {
                    let cn = norms[j];
                    if cn == 0.0 {
                        return None;
                    }
                    let cos = dot(q, &cvals[j * dim..][..dim]) / (qn * cn);
                    Some((cos, j as u32))
                })
                .collect();
            // Top-kk by DESCENDING cosine: partition in O(corpus_n) so the kk best form the prefix, then
            // sort only that prefix (O(kk·log kk)) — avoids a full O(corpus_n·log corpus_n) sort per row.
            let desc = |a: &(f32, u32), b: &(f32, u32)| {
                b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal)
            };
            if kk < scored.len() {
                scored.select_nth_unstable_by(kk, desc);
                scored.truncate(kk);
            }
            scored.sort_unstable_by(desc);
            scored.into_iter().map(|(cos, j)| (j, cos as f64)).collect()
        })
        .collect())
}

/// APPROXIMATE per-batch neighbors: probe the prebuilt usearch index with each query row. `probe_batch_cross`
/// already returns cosine SIMILARITY (the shared engine flips usearch's distance at the edge boundary), so it
/// passes straight through; the keys are corpus ordinals.
fn neighbors_index(
    qb: &RecordBatch,
    query_vec: &Arc<dyn PhysicalExpr>,
    built: &BuiltIndex,
    k: usize,
) -> DFResult<Vec<Vec<(u32, f64)>>> {
    let n = qb.num_rows();
    let emb = query_vec.evaluate(qb)?.into_array(n)?;
    let (emb, _) = normalize_fsl_f32(emb)?;
    let edges = built.probe_batch_cross(&emb, k, CTX)?;
    Ok(edges
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|(key, sim)| (key as u32, sim as f64))
                .collect()
        })
        .collect())
}

/// Assemble one output batch from flat take-indices: `query.*` gathered by `qtake`, `carried.*` by
/// `ctake` (nullable → NULL nn.* wherever the corpus index is null), then the trailing `score` column.
///
/// The carried gather runs over the corpus HELD AS BATCHES: each global ordinal in `ctake` resolves
/// to a `(batch, local)` address for arrow `interleave` — the multi-array `take`, so no fused corpus
/// copy exists. A NULL `ctake` entry (the LEFT null-pad) gathers index 0 of a one-row all-NULL
/// source array appended after the batches (`interleave` has no null-injection of its own); its type
/// comes off `out_schema`, so the empty-corpus case (zero batches) needs no special-casing.
fn assemble(
    qb: &RecordBatch,
    qtake: &UInt32Array,
    ctake: &UInt32Array,
    score: ArrayRef,
    carried_by_batch: &[Vec<ArrayRef>],
    boundaries: &[usize],
    out_schema: &SchemaRef,
) -> DFResult<RecordBatch> {
    let mut cols: Vec<ArrayRef> = qb
        .columns()
        .iter()
        .map(|c| take(c, qtake, None))
        .collect::<Result<_, _>>()?;
    let n_batches = carried_by_batch.len();
    // One address vector shared by every carried column; NULL → the appended null source.
    let addrs: Vec<(usize, usize)> = (0..ctake.len())
        .map(|i| {
            if ctake.is_valid(i) {
                crate::knn::global_to_batch_local(ctake.value(i) as usize, boundaries)
            } else {
                (n_batches, 0)
            }
        })
        .collect();
    let n_carried = out_schema.fields().len() - qb.num_columns() - 1;
    for c in 0..n_carried {
        let null_src = new_null_array(out_schema.field(qb.num_columns() + c).data_type(), 1);
        let mut arrays: Vec<&dyn Array> = carried_by_batch
            .iter()
            .map(|cols| cols[c].as_ref())
            .collect();
        arrays.push(null_src.as_ref());
        cols.push(interleave(&arrays, &addrs)?);
    }
    cols.push(score);
    Ok(RecordBatch::try_new(out_schema.clone(), cols)?)
}

/// Flatten per-row neighbors into parallel `(query_idx, Some(corpus_idx), Some(sim))` take-index vectors
/// for ALL matched pairs, nearest-first in query-row order. Capacities are pre-reserved to the exact pair
/// count (one O(rows) pre-sum) so the fill does no reallocations.
fn flatten_pairs(per_row: &[Vec<(u32, f64)>]) -> (Vec<u32>, Vec<Option<u32>>, Vec<Option<f64>>) {
    let total: usize = per_row.iter().map(Vec::len).sum();
    let (mut q, mut c, mut s) = (
        Vec::with_capacity(total),
        Vec::with_capacity(total),
        Vec::with_capacity(total),
    );
    for (i, row) in per_row.iter().enumerate() {
        for (j, sim) in row {
            q.push(i as u32);
            c.push(Some(*j));
            s.push(Some(*sim));
        }
    }
    (q, c, s)
}

/// Assemble the output batch: `query.*` (gathered per neighbor) ++ `carried.*` (by corpus ordinal) ++
/// score.
///
/// The `JOIN … ON` residual predicate (`filter`) is evaluated against the MATCHED (query, neighbor) pairs
/// and drops those that fail — SQL semantics: it filters the top-k AFTER they're chosen, it does NOT
/// change which top-k are chosen (a NULL result is FALSE). Under LEFT a query row whose neighbors are ALL
/// dropped (or that had none) is preserved once with NULL nn.*; CROSS/INNER drops it.
///
/// ONE uniform pass builds the final take-indices (surviving pairs ++ LEFT null-pads) → a single
/// `assemble`, for every (filter × preserve) combination. The only extra work on the filter path is a
/// throwaway candidate batch to evaluate the predicate against — the physical expr is bound to the full
/// output schema, so it needs every column.
fn build_output_batch(
    qb: &RecordBatch,
    per_row: Vec<Vec<(u32, f64)>>,
    carried_by_batch: &[Vec<ArrayRef>],
    boundaries: &[usize],
    preserve_unmatched: bool,
    filter: Option<&Arc<dyn PhysicalExpr>>,
    out_schema: &SchemaRef,
) -> DFResult<RecordBatch> {
    // Per-pair keep mask, only when there's a predicate. `None` ⇒ keep every pair (no allocation, no
    // candidate build). The candidate carries all matched pairs so the full-schema `filter` can evaluate.
    let keep: Option<BooleanArray> = match filter {
        Some(f) => {
            let (q, c, s) = flatten_pairs(&per_row);
            let cand = assemble(
                qb,
                &UInt32Array::from(q),
                &UInt32Array::from(c),
                Arc::new(Float64Array::from(s)) as ArrayRef,
                carried_by_batch,
                boundaries,
                out_schema,
            )?;
            Some(
                f.evaluate(&cand)?
                    .into_array(cand.num_rows())?
                    .as_boolean()
                    .clone(),
            )
        }
        None => None,
    };

    // One grouped pass → the FINAL take-indices: surviving pairs (mask true, or all when no filter), plus
    // a NULL-padded row for any query row left with zero survivors under LEFT. `p` walks the flat mask in
    // the same order `flatten_pairs` produced it. A null mask entry counts as "not kept" (SQL ON semantics).
    let total: usize = per_row.iter().map(Vec::len).sum();
    let (mut q, mut c, mut s): (Vec<u32>, Vec<Option<u32>>, Vec<Option<f64>>) = (
        Vec::with_capacity(total),
        Vec::with_capacity(total),
        Vec::with_capacity(total),
    );
    let mut p = 0usize;
    for (i, row) in per_row.iter().enumerate() {
        let mut alive = false;
        for (j, sim) in row {
            let kept = keep.as_ref().is_none_or(|m| m.is_valid(p) && m.value(p));
            p += 1;
            if kept {
                q.push(i as u32);
                c.push(Some(*j));
                s.push(Some(*sim));
                alive = true;
            }
        }
        if !alive && preserve_unmatched {
            q.push(i as u32);
            c.push(None);
            s.push(None);
        }
    }
    assemble(
        qb,
        &UInt32Array::from(q),
        &UInt32Array::from(c),
        Arc::new(Float64Array::from(s)) as ArrayRef,
        carried_by_batch,
        boundaries,
        out_schema,
    )
}

/// Build a usearch cosine index over the corpus embedding, reusing a session-cached one when the source
/// buffers are pointer-stable (a MemTable re-run). Shares `fingerprint_arrays` + `build_index` with the
/// self-kNN operator (one cache-key + one build path for both surfaces).
fn build_or_cached_index(
    corpus_embs: &[ArrayRef],
    corpus_n: usize,
    cache: &KnnIndexCache,
    cacheable: bool,
) -> DFResult<BuiltIndex> {
    // An empty corpus yields an empty index (probe → empty lists); bypass the cache (its build closure
    // requires a non-empty `shared()`).
    if corpus_n == 0 {
        return build_index(corpus_embs, CTX);
    }
    // Use the shared pointer-stability admission gate; ephemeral decoded buffers
    // would create never-hit cache entries that retain the corpus.
    if !cacheable {
        return build_index(corpus_embs, CTX);
    }
    match fingerprint_arrays(corpus_embs) {
        Some((key, pin)) => {
            let idx = cache.get_or_build(key, pin, || {
                let built = build_index(corpus_embs, CTX)?;
                let shared = built
                    .shared()
                    .ok_or_else(|| exec_datafusion_err!("{CTX} empty corpus index"))?;
                Ok((shared, built.estimate_bytes()))
            })?;
            Ok(BuiltIndex::from_cached(idx, corpus_n))
        }
        None => build_index(corpus_embs, CTX),
    }
}

/// The `ExtensionPlanner` that lowers a `KnnJoinNode` to `KnnJoinExec`. Resolves the stored logical
/// column exprs to physical exprs against each input's schema (query_vec over the query input, corpus
/// exprs over the corpus input), and carries the session index cache + the exact/index mode.
#[derive(Debug)]
struct KnnJoinPlanner {
    cache: Arc<KnnIndexCache>,
    mode: KnnJoinMode,
}

#[async_trait]
impl ExtensionPlanner for KnnJoinPlanner {
    async fn plan_extension(
        &self,
        _planner: &dyn PhysicalPlanner,
        node: &dyn UserDefinedLogicalNode,
        logical_inputs: &[&LogicalPlan],
        physical_inputs: &[Arc<dyn ExecutionPlan>],
        session_state: &SessionState,
    ) -> DFResult<Option<Arc<dyn ExecutionPlan>>> {
        let Some(knn) = node.as_any().downcast_ref::<KnnJoinNode>() else {
            return Ok(None);
        };
        let props = session_state.execution_props();
        let query_schema = logical_inputs[0].schema();
        let corpus_schema = logical_inputs[1].schema();
        let query_vec = create_physical_expr(&knn.query_vec, query_schema, props)?;
        let corpus_vec = create_physical_expr(&knn.corpus_vec, corpus_schema, props)?;
        let carried = knn
            .carried
            .iter()
            .map(|e| create_physical_expr(e, corpus_schema, props))
            .collect::<DFResult<Vec<_>>>()?;
        // The ON residual predicate is resolved against the OUTPUT schema (query.* ++ nn.*) — it may
        // reference either side (`nn.sim_score > 0.5`, `length(nn.text) > 210`, `nn.score > a.threshold`).
        let filter = knn
            .filter
            .as_ref()
            .map(|f| create_physical_expr(f, &knn.schema, props))
            .transpose()?;
        // Exec's schema MUST equal node.schema() (hard-checked by ensure_schema_matches).
        let out_schema: SchemaRef = Arc::new(knn.schema.as_arrow().clone());
        Ok(Some(Arc::new(KnnJoinExec::new(
            physical_inputs[0].clone(),
            physical_inputs[1].clone(),
            query_vec,
            corpus_vec,
            carried,
            knn.k,
            knn.preserve_unmatched,
            filter,
            self.mode,
            self.cache.clone(),
            out_schema,
        ))))
    }
}

/// The `QueryPlanner` chowder installs: a `DefaultPhysicalPlanner` carrying our `ExtensionPlanner`. This
/// is the ONLY DF54 seam that can plan a custom `Extension` node (the default query planner builds a
/// plain `DefaultPhysicalPlanner` with no extension planners).
#[derive(Debug)]
pub(crate) struct KnnQueryPlanner {
    cache: Arc<KnnIndexCache>,
    mode: KnnJoinMode,
}

impl KnnQueryPlanner {
    /// `cache` is the session's shared kNN index cache (same instance as the self-kNN graph planner);
    /// `mode` is the corpus-side strategy (`Auto` picks exact-vs-index per query from the cardinalities).
    pub(crate) fn new(cache: Arc<KnnIndexCache>, mode: KnnJoinMode) -> Self {
        Self { cache, mode }
    }
}

#[async_trait]
impl QueryPlanner for KnnQueryPlanner {
    async fn create_physical_plan(
        &self,
        logical_plan: &LogicalPlan,
        session_state: &SessionState,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let planner = DefaultPhysicalPlanner::with_extension_planners(vec![
            Arc::new(crate::knn::KnnGraphPlanner {
                cache: self.cache.clone(),
            }),
            Arc::new(KnnJoinPlanner {
                cache: self.cache.clone(),
                mode: self.mode,
            }),
        ]);
        planner
            .create_physical_plan(logical_plan, session_state)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::choose_index;

    #[test]
    fn auto_exact_for_small_or_few_index_for_large_joins() {
        let ef = 64;
        // Tiny corpus → exact regardless of |a| (recall floor): a huge query side can't justify a
        // degenerate HNSW graph on a cache-resident corpus.
        assert!(!choose_index(10_000_000, 100, ef));
        assert!(!choose_index(10, 100, ef));
        // Large corpus, FEW queries → exact (the build never amortizes — the single-query-retrieval shape).
        assert!(!choose_index(50, 1_000_000, ef));
        assert!(choose_index(100_000, 1_000_000, ef));
        assert!(choose_index(5_000, 100_000, ef));
    }
}
