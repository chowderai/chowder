//! Physical kNN operators for neighbors and clusterize across SQL expression positions.
//!
//! KnnGraphNode is lowered by its extension planner before physical optimization.
//! There is no scalar row-at-a-time fallback. Surface controls neighbor versus
//! cluster formatting; computed operands arrive from ordinary producer projections.
//!
//! The graph operator blocks to index the whole relation but executes its input once.
//! Add/probe/emit incrementally by batch, without concatenating the embedding column.
//! Hold in-memory batches for reuse; spill other sources and reread that owned file,
//! never the input plan (a repartitioned scan may be single-use). Single-partition stream
//! ordinals identify rows for the interleave gather. See `src/knn/mod.rs`.

use std::fmt;
use std::sync::Arc;

use datafusion::arrow::array::{Array, ArrayRef, RecordBatch};
use datafusion::arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
use datafusion::common::{DataFusionError, Result as DFResult};
use datafusion::datasource::memory::{DataSourceExec, MemorySourceConfig};
use datafusion::execution::TaskContext;
use datafusion::physical_expr::expressions::Column;
use datafusion::physical_expr::{EquivalenceProperties, PhysicalExpr, ScalarFunctionExpr};
use datafusion::physical_plan::execution_plan::{Boundedness, EmissionType};
use datafusion::physical_plan::stream::RecordBatchStreamAdapter;
use datafusion::physical_plan::{
    DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties,
    SendableRecordBatchStream,
};
use futures::{StreamExt, TryStreamExt};

use crate::knn::{
    build_index, build_nested_neighbors, dense_labels, nested_neighbors_type, union_edges,
    BuiltIndex, IndexKey, KnnIndexCache, NeighborList, StreamIndexBuilder,
};
use crate::operators::spill::{read_carried_mmap, spill_stream, BatchSpill, SpillWriter};

/// Evaluate the carried-column exprs over `batch` → their arrays. The matching struct-field types are
/// supplied by the logical graph node, so this doesn't
/// re-derive them per batch.
fn eval_nest_cols(
    exprs: &[Arc<dyn PhysicalExpr>],
    batch: &RecordBatch,
    n_rows: usize,
) -> DFResult<Vec<ArrayRef>> {
    exprs
        .iter()
        .map(|e| e.evaluate(batch)?.into_array(n_rows))
        .collect()
}

/// Output schema for `KnnGraphExec`: `base`'s fields verbatim + one appended nullable result column
/// `(name, ty)`, preserving `base`'s metadata.
fn append_column(base: &SchemaRef, name: &str, ty: DataType) -> SchemaRef {
    let mut fields: Vec<Field> = base.fields().iter().map(|f| f.as_ref().clone()).collect();
    fields.push(Field::new(name, ty, true));
    Arc::new(Schema::new(fields).with_metadata(base.metadata().clone()))
}

/// The exact, order-sensitive identity of the SOURCE embedding column across the per-batch evaluated
/// arrays `embs` — `(data_ptr, len, dim, null_ptr, null_offset)` per batch — PLUS the arrays to pin. The data pointer is shared
/// across zero-copy slices of the same Arrow buffer, so re-scanning the same immutable in-memory column
/// (which hands back the same buffers) yields the SAME key → the cached index is reused; any data change
/// (or a batch reorder, which shifts row ordinals) changes it. The arrays are held in the cache entry to
/// PIN their buffers alive, so a `data_ptr` can't be freed and re-used at the same address by a different
/// column (ABA). `None` = don't cache: the embedding isn't a pure column reference (a computed
/// `embed(...)` recomputes each run → no stable identity), or an array isn't a `FixedSizeList<f32>`.
/// O(#batches). Only reached on the in-memory path — the streaming path never caches (out-of-core scans
/// hand back fresh buffers each read → the fingerprint would never match anyway).
fn fingerprint_embedding(
    embedding: &Arc<dyn PhysicalExpr>,
    embs: &[ArrayRef],
) -> Option<(IndexKey, Vec<ArrayRef>)> {
    // Only a pure column ref has buffer identity stable across re-runs (a computed `embed(...)`
    // recomputes each run); the fingerprint itself is shared with the cross-table join.
    is_pure_column_ref(embedding)
        .then(|| crate::knn::fingerprint_arrays(embs))
        .flatten()
}

/// Is `expr` a pure reference to STORED data — a bare `Column`, or `get_field`/struct-access bottoming
/// out in a `Column` (`text_embedding.output`) — with no per-run computation? Only then is the buffer
/// identity stable across re-runs (a `neighbors(embed(content).output, …)` recomputes each run).
pub(crate) fn is_pure_column_ref(expr: &Arc<dyn PhysicalExpr>) -> bool {
    if expr.downcast_ref::<Column>().is_some() {
        return true;
    }
    if let Some(sf) = expr.downcast_ref::<ScalarFunctionExpr>() {
        // `text_embedding.output` lowers to `get_field(text_embedding, 'output')`.
        if sf
            .fun()
            .inner()
            .is::<datafusion::functions::core::getfield::GetFieldFunc>()
        {
            let children = sf.children();
            if let Some(first) = children.first() {
                return is_pure_column_ref(first);
            }
        }
    }
    false
}

#[derive(Clone)]
pub(crate) enum Surface {
    /// `clusterize(col [, min_similarity])` → one `Int64` cluster_id per row (connected components of
    /// the kNN graph, edges kept at similarity `≥ min_similarity`).
    Cluster { k: usize, min_similarity: f32 },
    /// `neighbors(col, k, <cols>)` → per row, an `ARRAY<STRUCT<similarity, *carried columns>>` of
    /// its `k` nearest OTHER rows in the relation, nearest-first (self-excluded). `nest_cols` are the
    /// carried columns (the expanded projection arg, over the input).
    Nested {
        k: usize,
        nest_cols: Vec<Arc<dyn PhysicalExpr>>,
        fields: Fields,
    },
}

impl Surface {
    /// Error-message prefix identifying the caller (`crate::knn` downcast/probe errors).
    fn ctx_label(&self) -> &'static str {
        match self {
            Surface::Cluster { .. } => "clusterize():",
            Surface::Nested { .. } => "neighbors():",
        }
    }
    fn out_type(&self) -> DataType {
        match self {
            Surface::Cluster { .. } => DataType::Int64,
            Surface::Nested { fields, .. } => nested_neighbors_type(fields),
        }
    }
}

pub(crate) struct KnnGraphExec {
    input: Arc<dyn ExecutionPlan>,
    /// The embedding expression — resolves to a `FixedSizeList<f32, dim>` column on the child.
    embedding: Arc<dyn PhysicalExpr>,
    surface: Surface,
    /// Name of the appended output column (the outer `ProjectionExec` refs this).
    field_name: String,
    /// Session-scoped index cache — a re-run over the same immutable embedding column reuses the
    /// built usearch index instead of rebuilding it. See `crate::knn::cache`.
    cache: Arc<KnnIndexCache>,
    out_schema: SchemaRef,
    props: Arc<PlanProperties>,
}

impl KnnGraphExec {
    pub(crate) fn new(
        input: Arc<dyn ExecutionPlan>,
        embedding: Arc<dyn PhysicalExpr>,
        surface: Surface,
        field_name: String,
        cache: Arc<KnnIndexCache>,
    ) -> DFResult<Self> {
        let input_schema = input.schema();
        let out_type = surface.out_type();
        let out_schema = append_column(&input_schema, &field_name, out_type);
        // BLOCKING (EmissionType::Final), single partition, bounded (can't index an unbounded stream).
        let mut equivalence = EquivalenceProperties::new(out_schema.clone());
        equivalence.add_orderings(
            input
                .properties()
                .eq_properties
                .oeq_class()
                .iter()
                .map(|o| o.iter().cloned().collect::<Vec<_>>()),
        );
        let props = Arc::new(PlanProperties::new(
            equivalence,
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Ok(Self {
            input,
            embedding,
            surface,
            field_name,
            cache,
            out_schema,
            props,
        })
    }

    /// Expressions evaluated once for each input row, exposed to the completed-plan progress audit.
    pub(crate) fn progress_expressions(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        let mut expressions = vec![&self.embedding];
        if let Surface::Nested { nest_cols, .. } = &self.surface {
            expressions.extend(nest_cols);
        }
        expressions
    }
}

impl fmt::Debug for KnnGraphExec {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "KnnGraphExec")
    }
}

impl DisplayAs for KnnGraphExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        match &self.surface {
            Surface::Cluster { k, min_similarity } => {
                write!(
                    f,
                    "KnnGraphExec: clusterize(k={k}, min_similarity={min_similarity})"
                )
            }
            Surface::Nested { k, .. } => {
                write!(f, "KnnGraphExec: neighbors(nested, k={k})")
            }
        }
    }
}

impl ExecutionPlan for KnnGraphExec {
    fn name(&self) -> &str {
        "KnnGraphExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }
    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.input]
    }
    fn required_input_distribution(&self) -> Vec<datafusion::physical_expr::Distribution> {
        vec![datafusion::physical_expr::Distribution::SinglePartition]
    }
    fn maintains_input_order(&self) -> Vec<bool> {
        vec![true]
    }
    fn cardinality_effect(&self) -> datafusion::physical_plan::execution_plan::CardinalityEffect {
        datafusion::physical_plan::execution_plan::CardinalityEffect::Equal
    }
    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(Arc::new(KnnGraphExec::new(
            children[0].clone(),
            self.embedding.clone(),
            self.surface.clone(),
            self.field_name.clone(),
            self.cache.clone(),
        )?))
    }

    fn execute(
        &self,
        _partition: usize,
        ctx: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        let input = self.input.clone();
        let out_schema = self.out_schema.clone();
        let embedding = self.embedding.clone();
        let surface = self.surface.clone();
        let cache = self.cache.clone();
        // Execute the input once; incremental `index.add()` build; per-batch emit — NEVER `concat` the
        // embedding column. An in-memory MemTable HOLDS its batches (shared `Arc`s, ~free) and caches the
        // index (`run_held`); any other source SPILLS to disk and re-reads it (`run_spilled`). See
        // `src/knn/mod.rs`.
        let in_memory = input_is_in_memory(&self.input);
        // Cache admission is STRICTER than residency: held-but-copying inputs (a filtered MemTable)
        // still hold cheaply, but must not fingerprint (fresh buffers per run → dead entries; H9).
        let cacheable = stable_source_batches(&self.input);
        let fut = async move {
            run_knn(
                input, ctx, embedding, surface, cache, in_memory, cacheable, out_schema,
            )
            .await
        };
        let stream = futures::stream::once(fut).try_flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.out_schema.clone(),
            stream,
        )))
    }
}

/// True iff `input` bottoms out (down a single-input chain) in an in-memory (`MemorySourceConfig`)
/// scan — a MemTable / frame table. This determines hold-versus-spill residency, not pointer stability: copying nodes can
/// still sit above a memory scan. Cache admission uses the stricter gate below. Any file/remote/other source, or a
/// multi-input node, is out-of-core → the streaming path. Mirrors `ai_rules::projection_reaches_file_scan`.
fn input_is_in_memory(input: &Arc<dyn ExecutionPlan>) -> bool {
    let mut node: Arc<dyn ExecutionPlan> = Arc::clone(input);
    loop {
        if let Some(dse) = node.downcast_ref::<DataSourceExec>() {
            return dse.data_source().is::<MemorySourceConfig>();
        }
        let children = node.children();
        let [single] = children.as_slice() else {
            return false;
        };
        node = Arc::clone(single);
    }
}

/// True iff `input`'s batches are POINTER-STABLE across re-executions — the cache-admission gate,
/// STRICTER than [`input_is_in_memory`] (which drives hold-vs-spill and walks any single-input
/// chain): only nodes that forward the scan's `Arc`s UNCHANGED are admissible — the two coalesce
/// shapes (`CoalescePartitionsExec` / `OrderedCoalesceExec`, which merge partition streams without
/// touching batches) over a `MemorySourceConfig` scan. A COPYING node (`FilterExec` compacts,
/// `CoalesceBatchesExec` concatenates, a computing projection allocates) yields FRESH buffers every
/// execution: fingerprinting those minted a new never-hit cache entry per run, each pinning its
/// arrays — permanently dead entries the byte-weigher never counted. The join
/// side shares this gate, so both cache surfaces admit a conservative set of shared-Arc sources for which the
/// pin is ~free and a re-run can actually HIT.
///
/// Bare-column projections/LIMITs are absorbed into the scan by DataFusion, so
/// the hot paths (bare rerun, limited queries, subqueries, multi-partition cross-operator sharing)
/// all still cache. Known deliberate misses (rebuild-only, no wrongness): `LIMIT k OFFSET m`
/// leaves a GlobalLimitExec above the scan (its deterministic zero-copy slices WOULD hit —
/// candidate passthrough if pagination over MemTables ever matters) and a 100%-selectivity filter.
pub(crate) fn stable_source_batches(input: &Arc<dyn ExecutionPlan>) -> bool {
    use datafusion::physical_plan::coalesce_partitions::CoalescePartitionsExec;

    use crate::operators::ordered_coalesce::OrderedCoalesceExec;

    let mut node: Arc<dyn ExecutionPlan> = Arc::clone(input);
    loop {
        if let Some(dse) = node.downcast_ref::<DataSourceExec>() {
            return dse.data_source().is::<MemorySourceConfig>();
        }
        let passthrough = node.downcast_ref::<CoalescePartitionsExec>().is_some()
            || node.downcast_ref::<OrderedCoalesceExec>().is_some();
        if !passthrough {
            return false;
        }
        let children = node.children();
        let [single] = children.as_slice() else {
            return false;
        };
        node = Arc::clone(single);
    }
}

/// Prefix-sum row boundaries (len = n_batches+1) from per-batch lengths — maps a global ordinal to
/// `(batch, local)` for the `interleave` gather.
fn boundaries_from_lens(lens: impl IntoIterator<Item = usize>) -> Vec<usize> {
    let mut acc = 0usize;
    let mut b = vec![0usize];
    for l in lens {
        acc += l;
        b.push(acc);
    }
    b
}

/// Append `col` to `batch`'s columns under `out_schema` (input fields + the one appended result field).
fn append_result(
    batch: &RecordBatch,
    col: ArrayRef,
    out_schema: &SchemaRef,
) -> DFResult<RecordBatch> {
    let mut cols = batch.columns().to_vec();
    cols.push(col);
    RecordBatch::try_new(out_schema.clone(), cols).map_err(DataFusionError::from)
}

/// An immediately exhausted stream with no RecordBatch items, for an empty relation.
fn empty_stream(out_schema: SchemaRef) -> SendableRecordBatchStream {
    let s = futures::stream::empty::<DFResult<RecordBatch>>();
    Box::pin(RecordBatchStreamAdapter::new(out_schema, s))
}

/// The EMIT pass, unified across regimes: for each input batch (held or reread from spill) append the per-row
/// result column (`col_for(global_offset, len)` → the batch's slice), streaming output batch-by-batch
/// (never one fused output). `base` is `stream::iter(held)` (in-memory) or the owned spill stream.
fn emit_appended<S, F>(base: S, out_schema: SchemaRef, mut col_for: F) -> SendableRecordBatchStream
where
    S: futures::Stream<Item = DFResult<RecordBatch>> + Send + 'static,
    F: FnMut(usize, usize) -> DFResult<ArrayRef> + Send + 'static,
{
    let sch = out_schema.clone();
    let mut off = 0usize;
    let stream = base.map(move |r| {
        let batch = r?;
        let len = batch.num_rows();
        let cur = off;
        off += len; // advance BEFORE col_for so a mid-stream error can't leave a stale offset
        let col = col_for(cur, len)?;
        append_result(&batch, col, &sch)
    });
    Box::pin(RecordBatchStreamAdapter::new(out_schema, stream))
}

/// For the `neighbors` (nested) surface, where the carried columns live during its whole-relation
/// random-access gather:
/// - `Hold` — zero-copy `Arc` views in RAM. The source batches are pointer-stable (an in-memory
///   MemTable, or a small out-of-core input held under budget), so keeping views costs no data copy.
/// - `Spill(ctx)` — a separate **mmap-able** IPC carried spill. The source batches are heap-decoded off a
///   DISK spill, so holding all of them would re-materialize the projection and defeat the input spill;
///   instead we spill just the carried columns and read them back as **mmap-backed zero-copy** views
///   (`read_carried_mmap`), so the whole relation's carried columns cost ~no committed heap.
enum CarriedResidency {
    Hold,
    Spill(Arc<TaskContext>),
}

/// The PROBE pass + the `emit_appended` result-column closure — the ONE surface tail shared by BOTH
/// residency regimes (`run_held` / `run_spilled`); only the BUILD head differs (hold+cache vs
/// stream+spill). `probe` yields, per input batch, `(embedding_array, batch, num_rows)` — the embedding
/// to probe with, the batch itself for `neighbors`' carried-column gather, and its row count. The two
/// surfaces diverge only in what they accumulate: `clusterize` folds each slab of edges into an online
/// union-find (holding just `parent[n]`); `neighbors` collects the edges + the carried columns (per
/// `carried` residency) for the random-access `interleave` gather. Returns the closure `emit_appended`
/// calls per emitted batch.
#[allow(clippy::type_complexity)]
fn probe_and_appender<I>(
    built: &BuiltIndex,
    surface: &Surface,
    probe: I,
    carried: CarriedResidency,
) -> DFResult<Box<dyn FnMut(usize, usize) -> DFResult<ArrayRef> + Send>>
where
    I: Iterator<Item = DFResult<(ArrayRef, RecordBatch, usize)>>,
{
    let n = built.n();
    let ctx_label = surface.ctx_label();
    match surface {
        Surface::Cluster { k, min_similarity } => {
            let mut parent: Vec<usize> = (0..n).collect();
            let mut off = 0usize;
            for item in probe {
                let (emb, _batch, nr) = item?;
                let edges = built.probe_batch(&emb, *k, off, ctx_label)?;
                union_edges(&mut parent, off, &edges, *min_similarity);
                off += nr;
            }
            let cluster_id = dense_labels(&mut parent, n);
            Ok(Box::new(move |off, len| Ok(cluster_id.slice(off, len))))
        }
        Surface::Nested {
            k,
            nest_cols,
            fields,
        } => {
            let fields = fields.clone();
            let carried_schema = Arc::new(Schema::new(fields.clone()));
            // `Hold` → accumulate zero-copy views; `Spill` → stream each batch's carried columns to a
            // mmap-able IPC spill (created lazily so an empty relation writes nothing).
            let mut writer: Option<SpillWriter> = match &carried {
                CarriedResidency::Spill(ctx) => Some(BatchSpill::create(&carried_schema, ctx)?),
                CarriedResidency::Hold => None,
            };
            let mut edges: Vec<NeighborList> = Vec::with_capacity(n);
            let mut held: Vec<Vec<ArrayRef>> = Vec::new();
            let mut lens: Vec<usize> = Vec::new();
            let mut off = 0usize;
            for item in probe {
                let (emb, batch, nr) = item?;
                edges.extend(built.probe_batch(&emb, *k, off, ctx_label)?);
                let cols = eval_nest_cols(nest_cols, &batch, nr)?;
                match writer.as_mut() {
                    Some(w) => w.write(&RecordBatch::try_new(carried_schema.clone(), cols)?)?,
                    None => held.push(cols),
                }
                lens.push(nr);
                off += nr;
            }
            // Resolve the carried columns: held zero-copy views, or mmap-backed zero-copy views off the
            // sealed carried spill — `build_nested_neighbors` gathers from either identically.
            let carried: Vec<Vec<ArrayRef>> = match writer {
                Some(w) => read_carried_mmap(Arc::new(w.finish()?))?,
                None => held,
            };
            let bounds = boundaries_from_lens(lens);
            Ok(Box::new(move |off, len| {
                build_nested_neighbors(len, &edges[off..off + len], &carried, &bounds, &fields)
            }))
        }
    }
}

// Build the index incrementally. Hold shared MemTable batches; spill other sources
// for probe/emit so the corpus does not remain in committed heap. Execute input
// only once: RepartitionExec channels are one-shot.
#[allow(clippy::too_many_arguments)]
async fn run_knn(
    input: Arc<dyn ExecutionPlan>,
    ctx: Arc<TaskContext>,
    embedding: Arc<dyn PhysicalExpr>,
    surface: Surface,
    cache: Arc<KnnIndexCache>,
    in_memory: bool,
    cacheable: bool,
    out_schema: SchemaRef,
) -> DFResult<SendableRecordBatchStream> {
    if in_memory {
        run_held(input, ctx, embedding, surface, cache, cacheable, out_schema).await
    } else {
        run_spilled(input, ctx, embedding, surface, out_schema).await
    }
}

async fn run_held(
    input: Arc<dyn ExecutionPlan>,
    ctx: Arc<TaskContext>,
    embedding: Arc<dyn PhysicalExpr>,
    surface: Surface,
    cache: Arc<KnnIndexCache>,
    cacheable: bool,
    out_schema: SchemaRef,
) -> DFResult<SendableRecordBatchStream> {
    let ctx_label = surface.ctx_label();
    // Execute the input ONCE and hold its batches; the SAME Vec drives build/probe/emit (no re-exec).
    let held: Vec<RecordBatch> = input.execute(0, ctx.clone())?.try_collect().await?;
    let n: usize = held.iter().map(|b| b.num_rows()).sum();
    if n == 0 {
        return Ok(empty_stream(out_schema));
    }
    // Evaluate the embedding once per held batch (a column → a shared view, ~free); reused build+probe.
    let embs: Vec<ArrayRef> = held
        .iter()
        .map(|b| embedding.evaluate(b)?.into_array(b.num_rows()))
        .collect::<DFResult<Vec<_>>>()?;

    // Cache only verified pointer-stable inputs. Held-but-copying inputs build without
    // caching because each run’s new buffers would pin a never-hit entry.
    let built = match cacheable
        .then(|| fingerprint_embedding(&embedding, &embs))
        .flatten()
    {
        Some((key, pin)) => {
            let idx = cache.get_or_build(key, pin, || {
                let built = build_index(&embs, ctx_label)?;
                let shared = built.shared().ok_or_else(|| {
                    DataFusionError::Execution(format!("{ctx_label} empty index"))
                })?;
                Ok((shared, built.estimate_bytes()))
            })?;
            BuiltIndex::from_cached(idx, n)
        }
        None => build_index(&embs, ctx_label)?,
    };

    // PROBE + EMIT — the shared tail. The embeddings are already evaluated (`embs`, reused so a computed
    // `embed(...)` runs once); pair each with its held batch for `neighbors`' carried-column gather. Both
    // held batches and embeddings are pointer-stable in RAM, so the pairing is cheap `Arc` clones.
    let probe = embs
        .iter()
        .zip(held.iter())
        .map(|(emb, batch)| Ok((emb.clone(), batch.clone(), batch.num_rows())));
    let appender = probe_and_appender(&built, &surface, probe, CarriedResidency::Hold)?;
    let base = futures::stream::iter(held.into_iter().map(Ok));
    Ok(emit_appended(base, out_schema, appender))
}

/// The internal column into which the SPILLED evaluated embedding is stashed (computed-embedding path).
const SPILL_EMB: &str = "__knn_emb";

/// Append the evaluated embedding to `batch` as `SPILL_EMB` — spilled so the probe pass re-READS it
/// instead of re-computing a costly `embed(...)`.
fn append_emb(batch: &RecordBatch, emb: ArrayRef) -> DFResult<RecordBatch> {
    let schema = append_column(&batch.schema(), SPILL_EMB, emb.data_type().clone());
    let mut cols = batch.columns().to_vec();
    cols.push(emb);
    RecordBatch::try_new(schema, cols).map_err(DataFusionError::from)
}

/// Project a re-read source stream back to the INPUT columns (dropping the spilled `__knn_emb` helper
/// when present, so the echo matches `out_schema` = input + result). A no-op-shaped rebuild when there's
/// no helper column (cheap `Arc` clones).
fn project_to_input<S>(
    base: S,
    input_schema: SchemaRef,
    n_input: usize,
) -> impl futures::Stream<Item = DFResult<RecordBatch>> + Send
where
    S: futures::Stream<Item = DFResult<RecordBatch>> + Send + 'static,
{
    base.map(move |r| {
        r.and_then(|b| {
            RecordBatch::try_new(input_schema.clone(), b.columns()[..n_input].to_vec())
                .map_err(DataFusionError::from)
        })
    })
}

// Spill input once during index build, then reread through the OS page cache for
// probe/emit; never re-execute a one-shot input. neighbors gathers carried columns
// through mmap.
// Capture computed embeddings in __knn_emb so expensive expressions run once;
// pure columns can be reprojected. Hide the helper from emitted rows.
async fn run_spilled(
    input: Arc<dyn ExecutionPlan>,
    ctx: Arc<TaskContext>,
    embedding: Arc<dyn PhysicalExpr>,
    surface: Surface,
    out_schema: SchemaRef,
) -> DFResult<SendableRecordBatchStream> {
    let ctx_label = surface.ctx_label();
    let input_schema = input.schema();
    let n_input = input_schema.fields().len();
    // A computed (non-pure-column) embedding is expensive to re-derive → capture its evaluated result.
    let spill_emb = !is_pure_column_ref(&embedding);

    // PASS 1 — BUILD the index while streaming every input batch straight to the spill. The spill schema
    // is known up front (the materialized form): input columns, plus the evaluated embedding as `__knn_emb`
    // when it's computed (`spill_emb`), so the writer is created once before the loop.
    let spill_schema = if spill_emb {
        append_column(
            &input_schema,
            SPILL_EMB,
            embedding.data_type(&input_schema)?,
        )
    } else {
        input_schema.clone()
    };
    let (built, writer) = {
        let mut stream = input.execute(0, ctx.clone())?;
        let mut builder = StreamIndexBuilder::new();
        let mut writer = BatchSpill::create(&spill_schema, &ctx)?;
        while let Some(batch) = stream.try_next().await? {
            let emb = embedding.evaluate(&batch)?.into_array(batch.num_rows())?;
            builder.add_batch(&emb, ctx_label)?;
            let out = if spill_emb {
                append_emb(&batch, emb)?
            } else {
                batch
            };
            writer.write(&out)?;
        }
        (builder.finish(), writer)
    };
    let n = built.n();
    if n == 0 {
        return Ok(empty_stream(out_schema));
    }
    let spill = Arc::new(writer.finish()?);

    // The embedding for a re-read batch: the appended `__knn_emb` (computed) or a free re-project.
    let probe_emb = |batch: &RecordBatch| -> DFResult<ArrayRef> {
        if spill_emb {
            Ok(batch.column(n_input).clone())
        } else {
            Ok(embedding.evaluate(batch)?.into_array(batch.num_rows())?)
        }
    };

    // PASS 2 — PROBE (re-read the spill, deriving each batch's embedding via `probe_emb`) + PASS 3 — EMIT
    // (re-read again for the row echo). The surface tail is shared with `run_held`; the input always
    // spilled, so `neighbors`' carried gather is always MMAP-backed off the spill (never re-materialized
    // to heap).
    let probe = spill.read()?.map(|b| {
        let batch = b?;
        let nr = batch.num_rows();
        Ok((probe_emb(&batch)?, batch, nr))
    });
    let appender = probe_and_appender(
        &built,
        &surface,
        probe,
        CarriedResidency::Spill(ctx.clone()),
    )?;
    let base = project_to_input(spill_stream(Arc::clone(&spill))?, input_schema, n_input);
    Ok(emit_appended(base, out_schema, appender))
}

#[cfg(test)]
mod udf_identity_tests {
    use super::*;

    use datafusion::config::ConfigOptions;
    use datafusion::logical_expr::{create_udf, Volatility};

    #[test]
    fn pure_column_recognition_rejects_same_named_get_field_udf() {
        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int64,
            false,
        )]));
        let udf = create_udf(
            "get_field",
            vec![DataType::Int64],
            DataType::Int64,
            Volatility::Immutable,
            Arc::new(|args| Ok(args[0].clone())),
        );
        let expression = Arc::new(
            ScalarFunctionExpr::try_new(
                Arc::new(udf),
                vec![Arc::new(Column::new("value", 0))],
                &schema,
                Arc::new(ConfigOptions::new()),
            )
            .unwrap(),
        ) as Arc<dyn PhysicalExpr>;

        assert!(!is_pure_column_ref(&expression));
    }
}
