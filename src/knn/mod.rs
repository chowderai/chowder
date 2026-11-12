//! The k-nearest-neighbor graph engine behind `neighbors()` and `clusterize()` (see
//! `src/knn/mod.rs`).
//!
//! Given the embedding column of a materialized relation, compute — for every row — its `k` nearest
//! OTHER rows by cosine distance (a SELF-kNN graph, each row self-excluded), as an edge set, then
//! format that into either the `neighbors()` nested struct or a `clusterize()` `Int64` cluster_id.
//! This module is the transport-neutral core; the operator (`src/operators/knn.rs`) drives it.
//!
//! The kNN itself runs on **usearch** (HNSW + SIMD, `MetricKind::Cos`): the index is built once over
//! the whole relation (concurrent rayon adds after a single `reserve`), then every row queries it in
//! parallel (`Index` is `Send + Sync`). Vectors are fed zero-copy off the Arrow `FixedSizeList`
//! buffer. HNSW is approximate with the configured default expansion. See the design doc.

mod cache;
pub(crate) use cache::{fingerprint_arrays, IndexKey, KnnIndexCache};

mod plan;
mod prune;
pub(crate) use plan::{lower_self_knn, KnnGraphPlanner};
pub(crate) use prune::PruneUnusedKnnGraphRule;

use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use datafusion::arrow::array::{
    Array, ArrayRef, FixedSizeListArray, Float32Array, Int64Array, ListArray, StructArray,
};
use datafusion::arrow::buffer::OffsetBuffer;
use datafusion::arrow::compute::interleave;
use datafusion::arrow::datatypes::{DataType, Field, FieldRef, Fields};
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use datafusion::logical_expr::{
    ColumnarValue, ReturnFieldArgs, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use rayon::prelude::*;
use usearch::{Index, IndexOptions, MetricKind, ScalarKind};

/// One row's neighbor list after the kNN query: `(dst_row_id, similarity)`, nearest first (HIGHEST
/// similarity first). `similarity` is a bounded score — cosine similarity for the vector scorer
/// (`1 − cosine_distance`), IDF-cosine for the text scorer — so `neighbors`/`clusterize` share one
/// edge contract regardless of column type. Conventionally in `[0, 1]`; a metric that can go negative
/// (raw cosine) is harmless since any threshold is positive.
pub(crate) type NeighborList = Vec<(u64, f32)>;

/// A fresh, empty cosine usearch index sized for `dim`-wide vectors. The ONE place the index options
/// live (used by the streaming [`StreamIndexBuilder`]).
fn new_cos_index(dim: usize) -> DFResult<Index> {
    Index::new(&IndexOptions {
        dimensions: dim,
        metric: MetricKind::Cos,
        // bf16 storage (usearch down-casts our f32 input): half the bytes → less memory bandwidth,
        // the bottleneck for a 1024-dim HNSW build. usearch recommends bf16 for modern CPUs; it keeps
        // f32's exponent range so cosine recall loss is negligible.
        quantization: ScalarKind::BF16,
        ..Default::default()
    })
    .map_err(|e| exec_datafusion_err!("usearch index init: {e}"))
}

/// Rayon-parallel add of one contiguous vector slab into `index` at keys `id_offset..id_offset+n`
/// (skipping NULL rows). `index` must already have capacity reserved for those keys — a resize racing
/// a concurrent add is the one unsafe case (`add(&self)` is otherwise thread-safe). The vector is a
/// zero-copy slice off the Arrow `FixedSizeList` child buffer; usearch COPIES it in, so the source
/// batch can be dropped after. Used by [`StreamIndexBuilder::add_batch`].
fn add_vectors(
    index: &Index,
    values: &[f32],
    n: usize,
    valid: &[bool],
    dim: usize,
    id_offset: usize,
) -> DFResult<()> {
    (0..n)
        .into_par_iter()
        .filter(|&i| valid[i] && !is_zero_vector(&values[i * dim..(i + 1) * dim]))
        .try_for_each(|i| {
            index
                .add((id_offset + i) as u64, &values[i * dim..(i + 1) * dim])
                .map_err(|e| exec_datafusion_err!("usearch add: {e}"))
        })
}

/// Zero-magnitude guard: cosine of a zero vector is UNDEFINED, and chowder defines the rule ONCE —
/// `sim()` returns NULL for a zero norm — so a zero-magnitude vector behaves like a NULL row at
/// every consumer. Enforced HERE, the shared usearch boundary (`add_vectors` skips it as corpus,
/// `probe_index` returns no neighbors for it as query), so the index arms inherit the exact
/// brute-force arm's semantics instead of feeding usearch an undefined cosine whose result then
/// depends on which side of the auto-mode threshold the data lands.
fn is_zero_vector(v: &[f32]) -> bool {
    v.iter().all(|&x| x == 0.0)
}

/// PROBE `n` rows (a whole relation OR one streamed batch) against `index` for each row's `k` nearest
/// OTHER rows by cosine. `search(&self)` is read-only → fully rayon-parallel. Row `i` of THIS slab has
/// GLOBAL ordinal `id_offset + i` (0 for a single-shot build; the batch's stream offset when probing a
/// batch against a whole-relation index) — self is excluded by that global KEY, not distance
/// (quantization means self isn't exactly `0.0`). `usearch` returns ≤ index size, so a small relation
/// yields `< k`.
///
/// `self_base`: `Some(id_offset)` for a SELF-kNN (over-fetch `k+1`, drop each row's own global key
/// `id_offset + i`); `None` for a CROSS probe (query vs a DIFFERENT corpus — fetch exactly `k`, keep
/// every hit, no self-exclusion).
fn probe_index(
    index: &Index,
    values: &[f32],
    n: usize,
    valid: &[bool],
    dim: usize,
    k: usize,
    self_base: Option<usize>,
) -> DFResult<Vec<NeighborList>> {
    let fetch = if self_base.is_some() { k + 1 } else { k };
    (0..n)
        .into_par_iter()
        .map(|i| -> DFResult<NeighborList> {
            if !valid[i] || is_zero_vector(&values[i * dim..(i + 1) * dim]) {
                return Ok(Vec::new());
            }
            let m = index
                .search(&values[i * dim..(i + 1) * dim], fetch)
                .map_err(|e| exec_datafusion_err!("usearch search: {e}"))?;
            let self_key = self_base.map(|b| (b + i) as u64);
            let mut out = Vec::with_capacity(k);
            for (key, dist) in m.keys.iter().zip(m.distances.iter()) {
                if Some(*key) == self_key {
                    continue;
                }
                // Check before push so k=0 cannot emit a neighbor on the k+1 self-search path.
                if out.len() >= k {
                    break;
                }
                // usearch `MetricKind::Cos` returns cosine DISTANCE (`1 − cos_sim`); the edge contract
                // is SIMILARITY, so flip it here. Ascending distance ⟺ descending similarity, so
                // usearch's nearest-first order is preserved (highest similarity first).
                out.push((*key, 1.0 - *dist));
            }
            Ok(out)
        })
        .collect()
}

/// Rough footprint of a built index for the cache's byte budget: bf16 vectors (`n·dim·2`) + HNSW graph
/// overhead (~`n·128`). An estimate, not exact accounting — the budget is a memory safety rail.
pub(crate) fn estimate_index_bytes(n: usize, dim: usize) -> usize {
    n.saturating_mul(dim.saturating_mul(2).saturating_add(128))
}

/// Incremental cosine-index build: feed the embedding column ONE batch at a time via [`add_batch`],
/// each row keyed by its GLOBAL stream ordinal, then [`finish`]. Only the growing index (+ the current
/// batch) is resident — the embedding column is NEVER materialized as one fused array, so a
/// bigger-than-RAM relation streams past into a `~index`-sized footprint (no `concat`). Capacity grows
/// GEOMETRICALLY (double-or-need) so re-`reserve` is amortized, not O(n²); a reserve happens BETWEEN
/// batches (never during a batch's concurrent adds), keeping the one unsafe resize-vs-add case out.
pub(crate) struct StreamIndexBuilder {
    index: Option<Index>,
    dim: usize,
    ordinal: usize,
    reserved: usize,
}

impl StreamIndexBuilder {
    pub(crate) fn new() -> Self {
        Self {
            index: None,
            dim: 0,
            ordinal: 0,
            reserved: 0,
        }
    }

    /// Add one batch's embedding column at global ordinals `ordinal..ordinal+n`. The index is created
    /// lazily on the first non-empty batch (its `dim` fixes the width); a later dim change is a clear
    /// error. `ctx` prefixes the downcast error (`"neighbors():"` / `"clusterize():"`).
    pub(crate) fn add_batch(&mut self, emb: &ArrayRef, ctx: &str) -> DFResult<()> {
        let fsl = downcast_fsl(emb, ctx)?;
        let n = fsl.len();
        if n == 0 {
            return Ok(());
        }
        let (values, dim, valid) = extract_vectors(fsl)?;
        let index = match &self.index {
            Some(idx) => {
                if dim != self.dim {
                    return Err(exec_datafusion_err!(
                        "{ctx} embedding width changed across batches ({} vs {})",
                        self.dim,
                        dim
                    ));
                }
                idx
            }
            None => {
                self.dim = dim;
                self.index.insert(new_cos_index(dim)?)
            }
        };
        // Grow capacity geometrically BEFORE the concurrent adds (never during — resize-vs-add races).
        if self.ordinal + n > self.reserved {
            self.reserved = (self.ordinal + n)
                .max(self.reserved.saturating_mul(2))
                .max(1024);
            index
                .reserve(self.reserved)
                .map_err(|e| exec_datafusion_err!("usearch reserve: {e}"))?;
        }
        add_vectors(index, values, n, &valid, dim, self.ordinal)?;
        self.ordinal += n;
        Ok(())
    }

    /// Freeze into a shareable [`BuiltIndex`]. An empty input yields a `None` index.
    pub(crate) fn finish(self) -> BuiltIndex {
        BuiltIndex {
            index: self.index.map(Arc::new),
            n: self.ordinal,
            dim: self.dim,
        }
    }
}

/// A finished index + its `(n, dim)`, shareable across the probe pass (`Arc<Index>`). Also
/// reconstructable around a cache-HIT `Arc<Index>` (the operator knows `n` from the held batches),
/// so ONE probe path serves both a fresh build and a cached one.
pub(crate) struct BuiltIndex {
    index: Option<Arc<Index>>,
    n: usize,
    /// Vector width — used ONLY by `estimate_bytes` (the cache-store byte budget), which is only ever
    /// called on a FRESH build; `probe_batch` re-derives `dim` per batch. A `from_cached` index leaves
    /// it `0` (never read), so the caller doesn't have to recompute a width nothing on that path uses.
    dim: usize,
}

impl BuiltIndex {
    /// Wrap a cache-hit `Arc<Index>` with the `n` the caller already knows. `dim` is left `0` — a cached
    /// index is only probed (which re-derives `dim`), never byte-estimated.
    pub(crate) fn from_cached(index: Arc<Index>, n: usize) -> Self {
        Self {
            index: Some(index),
            n,
            dim: 0,
        }
    }
    /// Total rows indexed (the whole relation) — the spill path's `n` for `parent`/edge sizing.
    pub(crate) fn n(&self) -> usize {
        self.n
    }
    /// The shared `Arc<Index>` to store in the session cache (`None` = empty input, don't cache).
    pub(crate) fn shared(&self) -> Option<Arc<Index>> {
        self.index.clone()
    }
    pub(crate) fn estimate_bytes(&self) -> usize {
        estimate_index_bytes(self.n, self.dim)
    }
    /// Probe ONE batch's embedding column against this index → per-row neighbor lists, self excluded by
    /// GLOBAL ordinal (`id_offset` = the batch's stream offset). An empty index → empty lists.
    pub(crate) fn probe_batch(
        &self,
        emb: &ArrayRef,
        k: usize,
        id_offset: usize,
        ctx: &str,
    ) -> DFResult<Vec<NeighborList>> {
        let fsl = downcast_fsl(emb, ctx)?;
        let n = fsl.len();
        let Some(index) = &self.index else {
            return Ok(vec![Vec::new(); n]);
        };
        // Clamp k before allocating probe/output capacity; usearch’s result-count clamp
        // happens too late to protect against an enormous user literal.
        let k = k.min(self.n);
        let (values, dim, valid) = extract_vectors(fsl)?;
        probe_index(index, values, n, &valid, dim, k, Some(id_offset))
    }

    /// CROSS-table probe: for each row of `emb` (the QUERY relation), its `k` nearest rows in THIS index
    /// (the CORPUS) by cosine — **no self-exclusion** (query and corpus are different relations), nearest
    /// first. Returned keys are corpus GLOBAL ordinals (the build/add order, so they equal the corpus's
    /// row position when it was fed in order). A null query row → an empty list; an empty index → empty
    /// lists. Used by the cross-table `KnnJoinExec` (the semantic-JOIN operator).
    pub(crate) fn probe_batch_cross(
        &self,
        emb: &ArrayRef,
        k: usize,
        ctx: &str,
    ) -> DFResult<Vec<NeighborList>> {
        let fsl = downcast_fsl(emb, ctx)?;
        let n = fsl.len();
        let Some(index) = &self.index else {
            return Ok(vec![Vec::new(); n]);
        };
        let k = k.min(self.n);
        let (values, dim, valid) = extract_vectors(fsl)?;
        probe_index(index, values, n, &valid, dim, k, None)
    }
}

/// Build a cosine usearch index from the (already-evaluated) per-batch embedding arrays — incremental
/// `add`, no `concat`. The single-shot build BOTH the self-kNN operator and the cross-table join call
/// once the batches are in hand (global ordinals follow the add order).
pub(crate) fn build_index(embs: &[ArrayRef], ctx: &str) -> DFResult<BuiltIndex> {
    let mut b = StreamIndexBuilder::new();
    for e in embs {
        b.add_batch(e, ctx)?;
    }
    Ok(b.finish())
}

/// Map a GLOBAL row ordinal to `(batch, local_offset)` against prefix-sum `boundaries` (len =
/// n_batches+1, `boundaries[0]=0`, last = n). The address `interleave` uses to gather a neighbor's
/// carried values across the held batches — no fused array (see `interleave_gather_equals_take_over_concat`).
pub(crate) fn global_to_batch_local(g: usize, boundaries: &[usize]) -> (usize, usize) {
    let b = boundaries.partition_point(|&x| x <= g) - 1;
    (b, g - boundaries[b])
}

/// Downcast an embedding column to `FixedSizeListArray`, or a clear error prefixed with
/// `ctx` (the caller — `"neighbors():"` / `"clusterize():"`). Borrows — no Arc clone.
fn downcast_fsl<'a>(a: &'a ArrayRef, ctx: &str) -> DFResult<&'a FixedSizeListArray> {
    a.as_any()
        .downcast_ref::<FixedSizeListArray>()
        .ok_or_else(|| {
            exec_datafusion_err!("{ctx} embedding must be a FixedSizeList<Float32, N> column")
        })
}

/// Borrow the embedding column as a flat `&[f32]` + `dim` + per-row validity. The `FixedSizeList`
/// child is a contiguous `Float32Array`; row `i`'s vector is `values[i*dim..(i+1)*dim]` (accounting
/// for the parent's slice offset). A row is invalid if the list slot is null.
fn extract_vectors(fsl: &FixedSizeListArray) -> DFResult<(&[f32], usize, Vec<bool>)> {
    let n = fsl.len();
    let dim = fsl.value_length() as usize;
    let child = fsl
        .values()
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or_else(|| {
            exec_datafusion_err!(
                "embedding must be a FixedSizeList<Float32, N> (non-Float32 child)"
            )
        })?;
    // Slice offset: the parent may be a zero-copy slice of a larger array.
    let base = fsl.offset() * dim;
    // Borrow the child buffer directly — no copy. usearch's add/search each take a `&[f32]` row
    // slice, so the whole embedding column never needs materializing a second time.
    let values: &[f32] = &child.values()[base..base + n * dim];
    let valid: Vec<bool> = (0..n).map(|i| fsl.is_valid(i)).collect();
    Ok((values, dim, valid))
}

/// The nested `neighbors()` output type — `ARRAY<STRUCT<similarity FLOAT, …carried columns…>>`,
/// **ordered nearest-first** (so the list position IS the rank — no explicit `rank` field). The
/// leading `similarity` is the bounded edge score (cosine for vectors, IDF-cosine for text), so vector
/// and text neighbors report the same kind of `[0,1]`-ish number.
/// `carried_fields` are the projection's columns, nested verbatim (forced nullable inside the struct).
/// The SINGLE source of the shape for both the plan-time return type ([`nested_neighbors_type`]) and
/// the runtime builder ([`build_nested_neighbors`]).
fn nested_neighbors_fields(carried_fields: &Fields) -> (FieldRef, Fields) {
    let mut inner: Vec<Field> = Vec::with_capacity(carried_fields.len() + 1);
    inner.push(Field::new("similarity", DataType::Float32, false));
    for f in carried_fields {
        // Nest each carried column nullable — `take` may pull a null, and an absent neighbor slot
        // (fewer than k) simply isn't emitted, so per-field nullability is the safe declaration.
        inner.push(Field::new(f.name(), f.data_type().clone(), true));
    }
    let inner_fields = Fields::from(inner);
    let list_field = Arc::new(Field::new_list_field(
        DataType::Struct(inner_fields.clone()),
        true,
    ));
    (list_field, inner_fields)
}

/// The `ARRAY<STRUCT<similarity, *carried>>` type for the carried columns — used at plan time to type the
/// appended column (the operator has the carried columns' fields; args alone don't carry them).
pub(crate) fn nested_neighbors_type(carried_fields: &Fields) -> DataType {
    DataType::List(nested_neighbors_fields(carried_fields).0)
}

/// Build the nested column (length `n_rows`) from each row's neighbor list + the carried columns held
/// AS BATCHES. Each list is a row's `k` nearest OTHER rows **nearest-first** as structs of `(similarity,
/// carried columns)`; carried values are gathered by neighbor GLOBAL ordinal via arrow `interleave`
/// ACROSS the per-batch columns — the multi-array `take`, so NO fused/`concat` array is needed (proven
/// equivalent in `interleave_gather_equals_take_over_concat`). `carried_by_batch[b]` = batch `b`'s
/// carried column arrays (one per `carried_fields`, in field order); `boundaries` = prefix-sum row
/// offsets (len n_batches+1) mapping a global ordinal to `(batch, local)`.
pub(crate) fn build_nested_neighbors(
    n_rows: usize,
    per_row: &[NeighborList],
    carried_by_batch: &[Vec<ArrayRef>],
    boundaries: &[usize],
    carried_fields: &Fields,
) -> DFResult<ArrayRef> {
    let (list_field, inner_fields) = nested_neighbors_fields(carried_fields);

    let n_edges: usize = per_row.iter().map(|l| l.len()).sum();
    let mut offsets: Vec<i32> = Vec::with_capacity(n_rows + 1);
    offsets.push(0);
    // Each edge's neighbor resolved to (batch, local) — the address `interleave` gathers from.
    let mut pairs: Vec<(usize, usize)> = Vec::with_capacity(n_edges);
    let mut sim: Vec<f32> = Vec::with_capacity(n_edges);
    for list in per_row {
        for &(key, s) in list {
            pairs.push(global_to_batch_local(key as usize, boundaries));
            sim.push(s);
        }
        offsets.push(pairs.len() as i32);
    }

    // Inner struct columns, in declared order: similarity, then every carried column gathered across
    // the held batches by the neighbor (batch, local). One `interleave` per carried column (like the
    // one `take` per column before), preserving each column's type — matching `nested_neighbors_fields`.
    let n_carried = carried_fields.len();
    let mut inner_cols: Vec<ArrayRef> = Vec::with_capacity(n_carried + 1);
    inner_cols.push(Arc::new(Float32Array::from(sim)) as ArrayRef);
    for c in 0..n_carried {
        let arrays: Vec<&dyn Array> = carried_by_batch
            .iter()
            .map(|cols| cols[c].as_ref())
            .collect();
        inner_cols.push(interleave(&arrays, &pairs)?);
    }
    let inner_struct = StructArray::new(inner_fields, inner_cols, None);
    Ok(Arc::new(ListArray::new(
        list_field,
        OffsetBuffer::new(offsets.into()),
        Arc::new(inner_struct),
        None,
    )) as ArrayRef)
}

/// `neighbors(embedding, k, <projection>)` — registered so the planner knows its signature and a
/// placeholder return type, but it is **operator-only**: logical lowering replaces the call with
/// `KnnGraphNode` before optimization, or `invoke_with_args` errors. No row-at-a-time fallback (kNN is relation-aware).
/// See `src/knn/mod.rs`.
pub(crate) struct NeighborsUdf {
    signature: Signature,
}

impl NeighborsUdf {
    pub(crate) fn new() -> Self {
        // Variadic: `embedding, k, <carried cols…>` (the projection is expanded to columns by the
        // dialect pass). Constant-k + arity are validated in the rule.
        Self {
            signature: Signature::variadic_any(Volatility::Immutable),
        }
    }
}

impl fmt::Debug for NeighborsUdf {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "NeighborsUdf")
    }
}
impl PartialEq for NeighborsUdf {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}
impl Eq for NeighborsUdf {}
impl Hash for NeighborsUdf {
    fn hash<H: Hasher>(&self, state: &mut H) {
        "neighbors".hash(state);
    }
}

impl ScalarUDFImpl for NeighborsUdf {
    fn name(&self) -> &str {
        "neighbors"
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn return_type(&self, _arg_types: &[DataType]) -> DFResult<DataType> {
        // Fallback only — the real type comes from `return_field_from_args` (which has the arg
        // FIELDS, incl. names). A bare placeholder for callers that ignore the field API.
        Ok(nested_neighbors_type(&Fields::empty()))
    }
    fn return_field_from_args(&self, args: ReturnFieldArgs) -> DFResult<FieldRef> {
        // Resolve the concrete nested output from carried arg fields during planning.
        // Projection expansion re-resolves the type, which must match KnnGraphExec.
        // Use get(2..) so short arity reaches normal validation instead of panicking.
        let carried: Fields = args
            .arg_fields
            .get(2..)
            .unwrap_or(&[])
            .iter()
            .cloned()
            .collect();
        Ok(Arc::new(Field::new(
            self.name(),
            nested_neighbors_type(&carried),
            true,
        )))
    }
    fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> DFResult<ColumnarValue> {
        Err(exec_datafusion_err!(
            "neighbors(embedding, k, <projection>) is relation-aware and must be a projection over a \
             table — e.g. `SELECT neighbors(embedding, 10, *) FROM docs` (each row's 10 nearest \
             others); it has no row-at-a-time form. For pairwise/cross-table similarity use the \
             scalar `sim(a, b)` (e.g. `ORDER BY sim(q, c) DESC LIMIT k`)"
        ))
    }
}

/// `clusterize(embedding [, min_similarity [, k]])` — relation-aware clustering (connected components
/// of the kNN graph thresholded at `min_similarity`) → an `Int64` cluster_id per row. Like
/// [`NeighborsUdf`] it's a UDF **stub**: logical lowering creates a graph node, `invoke` errors
/// (operator-only, no fallback).
pub(crate) struct ClusterizeUdf {
    signature: Signature,
    aliases: Vec<String>,
}

impl ClusterizeUdf {
    pub(crate) fn new() -> Self {
        Self {
            signature: Signature::variadic_any(Volatility::Immutable),
            // `clus` is a terse alias (avg-style shorthand) — the registry resolves it to this same
            // UDF, so `clus(...)` and `clusterize(...)` are interchangeable and both report the
            // canonical name `clusterize` to logical lowering.
            aliases: vec!["clus".to_string()],
        }
    }
}

impl fmt::Debug for ClusterizeUdf {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "ClusterizeUdf")
    }
}
impl PartialEq for ClusterizeUdf {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}
impl Eq for ClusterizeUdf {}
impl Hash for ClusterizeUdf {
    fn hash<H: Hasher>(&self, state: &mut H) {
        "clusterize".hash(state);
    }
}

impl ScalarUDFImpl for ClusterizeUdf {
    fn name(&self) -> &str {
        "clusterize"
    }
    fn aliases(&self) -> &[String] {
        &self.aliases
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn return_type(&self, _arg_types: &[DataType]) -> DFResult<DataType> {
        Ok(DataType::Int64)
    }
    fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> DFResult<ColumnarValue> {
        Err(exec_datafusion_err!(
            "clusterize() is relation-aware and must be used as a projection over a table \
             (e.g. `SELECT clusterize(embedding) FROM docs`); it has no row-at-a-time form"
        ))
    }
}

/// Iterative find with full path compression on a disjoint-set forest.
fn uf_find(parent: &mut [usize], x: usize) -> usize {
    let mut root = x;
    while parent[root] != root {
        root = parent[root];
    }
    let mut cur = x;
    while parent[cur] != root {
        let next = parent[cur];
        parent[cur] = root;
        cur = next;
    }
    root
}

/// Union the edges of ONE probed slab into `parent`: link each `src` row (GLOBAL ordinal
/// `src_offset + local`) to every neighbor `dst` at similarity `≥ min_similarity`. Online
/// single-linkage — callable once per STREAMED batch, so the whole-relation union-find is built
/// incrementally holding only `parent[n]` (never an edge list). `src_offset` = 0 for a single-shot
/// relation, the batch's stream offset when streaming.
pub(crate) fn union_edges(
    parent: &mut [usize],
    src_offset: usize,
    edges: &[NeighborList],
    min_similarity: f32,
) {
    for (local, list) in edges.iter().enumerate() {
        let src = src_offset + local;
        for &(dst, sim) in list {
            if sim >= min_similarity {
                let a = uf_find(parent, src);
                let b = uf_find(parent, dst as usize);
                if a != b {
                    parent[a] = b;
                }
            }
        }
    }
}

/// Collapse the disjoint-set forest into dense `0..C` cluster ids in first-seen row order
/// (deterministic given the edge set). Returns an `Int64` column of length `n`.
pub(crate) fn dense_labels(parent: &mut [usize], n: usize) -> ArrayRef {
    let mut label_of: HashMap<usize, i64> = HashMap::new();
    let mut ids: Vec<i64> = Vec::with_capacity(n);
    for i in 0..n {
        let root = uf_find(parent, i);
        let next = label_of.len() as i64;
        ids.push(*label_of.entry(root).or_insert(next));
    }
    Arc::new(Int64Array::from(ids)) as ArrayRef
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fsl(vecs: &[[f32; 3]]) -> ArrayRef {
        let flat: Vec<f32> = vecs.iter().flatten().copied().collect();
        Arc::new(FixedSizeListArray::new(
            Arc::new(Field::new_list_field(DataType::Float32, true)),
            3,
            Arc::new(Float32Array::from(flat)),
            None,
        )) as ArrayRef
    }

    /// Build a `BuiltIndex` from ONE `emb` array (a single streamed batch) — a test convenience.
    fn build_one(emb: &ArrayRef, ctx: &str) -> BuiltIndex {
        let mut b = StreamIndexBuilder::new();
        b.add_batch(emb, ctx).unwrap();
        b.finish()
    }

    /// `neighbors(emb, k, (id))`: a≈b, c/d orthogonal → each row's nearest is its parallel partner,
    /// NEVER itself, ordered nearest-first (highest similarity first), and k clamps to the available others.
    #[test]
    fn self_nested_excludes_self_orders_and_clamps() {
        use datafusion::arrow::array::StringArray;
        let emb = fsl(&[
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]);
        let ids = Arc::new(StringArray::from(vec!["a", "b", "c", "d"])) as ArrayRef;
        let fields = Fields::from(vec![Field::new("id", DataType::Utf8, true)]);
        let built = build_one(&emb, "neighbors():");
        let carried = vec![vec![ids]];
        let boundaries = [0usize, 4];

        let edges = built.probe_batch(&emb, 1, 0, "neighbors():").unwrap();
        let col = build_nested_neighbors(4, &edges, &carried, &boundaries, &fields).unwrap();
        let list = col.as_any().downcast_ref::<ListArray>().unwrap();
        let row0 = list.value(0);
        let s = row0.as_any().downcast_ref::<StructArray>().unwrap();
        assert_eq!(s.len(), 1);
        let id = s.column(1).as_any().downcast_ref::<StringArray>().unwrap();
        assert_eq!(id.value(0), "b", "a's nearest is b, self excluded");

        let edges = built.probe_batch(&emb, 10, 0, "neighbors():").unwrap();
        let col = build_nested_neighbors(4, &edges, &carried, &boundaries, &fields).unwrap();
        let list = col.as_any().downcast_ref::<ListArray>().unwrap();
        assert_eq!(list.value(0).len(), 3, "k clamps to available others");
    }

    /// THE streaming-correctness proof: building the index over TWO batches (global ordinals 0,1 then
    /// 2,3), probing each batch against the whole-relation index at its stream offset, and gathering
    /// via `interleave` across the two held batches must yield the IDENTICAL neighbors column to a
    /// single-batch build. This is the whole no-concat path in miniature — global-ordinal keying +
    /// per-batch probe offset + multi-batch interleave gather.
    #[test]
    fn streaming_multibatch_equals_single_batch() {
        use datafusion::arrow::array::StringArray;
        // Distinct angles on a circle → ALL pairwise cosine distances distinct, so each row's k-NN is
        // UNAMBIGUOUS (no ties whose break depends on HNSW insertion order). Then a one-shot build and a
        // two-batch build must agree exactly — isolating the ordinal/offset/gather logic under test.
        let pts = [
            [1.0, 0.0, 0.0],
            [0.94, 0.34, 0.0],
            [0.57, 0.82, 0.0],
            [-0.17, 0.98, 0.0],
        ];
        let all = fsl(&pts);
        let b0 = fsl(&pts[0..2]);
        let b1 = fsl(&pts[2..4]);
        let ids_all = Arc::new(StringArray::from(vec!["a", "b", "c", "d"])) as ArrayRef;
        let ids0 = Arc::new(StringArray::from(vec!["a", "b"])) as ArrayRef;
        let ids1 = Arc::new(StringArray::from(vec!["c", "d"])) as ArrayRef;
        let fields = Fields::from(vec![Field::new("id", DataType::Utf8, true)]);

        let single = build_one(&all, "neighbors():");
        let e_ref = single.probe_batch(&all, 2, 0, "neighbors():").unwrap();
        let ref_col =
            build_nested_neighbors(4, &e_ref, &[vec![ids_all]], &[0, 4], &fields).unwrap();

        // Streamed: two batches at global ordinals 0.. and 2.., probed per batch, gathered by interleave.
        let mut mb = StreamIndexBuilder::new();
        mb.add_batch(&b0, "neighbors():").unwrap();
        mb.add_batch(&b1, "neighbors():").unwrap();
        let multi = mb.finish();
        let mut edges = multi.probe_batch(&b0, 2, 0, "neighbors():").unwrap();
        edges.extend(multi.probe_batch(&b1, 2, 2, "neighbors():").unwrap());
        let stream_col =
            build_nested_neighbors(4, &edges, &[vec![ids0], vec![ids1]], &[0, 2, 4], &fields)
                .unwrap();

        assert_eq!(
            &ref_col, &stream_col,
            "multi-batch streamed build+probe+gather must equal the single-batch result"
        );
    }

    /// PROOF that `concat` is not load-bearing for the neighbor gather: resolving a global row
    /// ordinal against the HELD batches via `interleave` (the multi-array `take`) yields the IDENTICAL
    /// result to `take` over the `concat`-fused array. This is the invariant the no-concat streaming
    /// build relies on — the probe returns a global ordinal, and interleave over `(batch, offset)`
    /// fetches the same row `take` would from the fused array.
    #[test]
    fn interleave_gather_equals_take_over_concat() {
        use datafusion::arrow::array::{StringArray, UInt64Array};
        use datafusion::arrow::compute::{concat, take};
        // Three "batches" of a carried column in row order → global ordinals 0..11.
        let b0 = Arc::new(StringArray::from(vec!["a", "b", "c", "d"])) as ArrayRef;
        let b1 = Arc::new(StringArray::from(vec!["e", "f", "g", "h"])) as ArrayRef;
        let b2 = Arc::new(StringArray::from(vec!["i", "j", "k", "l"])) as ArrayRef;
        let lens = [b0.len(), b1.len(), b2.len()];
        // Global neighbor ordinals a probe might hand back (arbitrary, unsorted, spanning batches).
        let global: Vec<u64> = vec![7, 10, 0, 5, 11, 3];

        let fused = concat(&[b0.as_ref(), b1.as_ref(), b2.as_ref()]).unwrap();
        let via_take = take(fused.as_ref(), &UInt64Array::from(global.clone()), None).unwrap();

        // METHOD B — NO CONCAT: map each global ordinal → (batch, offset) by prefix-sum boundaries,
        // then `interleave` across the HELD batches. No fused copy is ever built.
        let mut boundaries = vec![0usize];
        for l in lens {
            boundaries.push(boundaries.last().unwrap() + l);
        }
        let pairs: Vec<(usize, usize)> = global
            .iter()
            .map(|&g| {
                let g = g as usize;
                let batch = (0..lens.len()).find(|&i| g < boundaries[i + 1]).unwrap();
                (batch, g - boundaries[batch])
            })
            .collect();
        let via_interleave = interleave(&[b0.as_ref(), b1.as_ref(), b2.as_ref()], &pairs).unwrap();

        assert_eq!(
            &via_take, &via_interleave,
            "interleave over held batches must equal take over the concat-fused array"
        );
    }

    /// clusterize(): close rows merge into one component; far rows stay separate singletons.
    #[test]
    fn cluster_merges_close_and_isolates_far() {
        let emb = fsl(&[
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0], // ≈ row 0 (cosine sim ~0.994)
            [0.0, 1.0, 0.0], // orthogonal to 0/1 (sim 0.0)
            [0.0, 0.0, 1.0], // orthogonal to all (sim 0.0)
        ]);
        let built = build_one(&emb, "clusterize():");
        let edges = built.probe_batch(&emb, 5, 0, "clusterize():").unwrap();
        let mut parent: Vec<usize> = (0..4).collect();
        union_edges(&mut parent, 0, &edges, 0.9);
        let col = dense_labels(&mut parent, 4);
        let ids = col.as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(ids.value(0), ids.value(1));
        assert_ne!(ids.value(0), ids.value(2));
        assert_ne!(ids.value(2), ids.value(3));
        let n_clusters = (0..4)
            .map(|i| ids.value(i))
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(n_clusters.len(), 3);
    }
}
