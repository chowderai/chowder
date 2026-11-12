//! `KnnJoinNode` — the custom logical operator a cross-table kNN LATERAL join lowers to.
//!
//! The canonical semantic-join idiom
//! ```sql
//! SELECT a.id, nn.id, nn.sim_score
//! FROM a CROSS JOIN LATERAL (
//!   SELECT b.id, sim(a.vector, b.vector) AS sim_score
//!   FROM b ORDER BY sim_score DESC LIMIT k
//! ) nn
//! ```
//! is left by DataFusion 54 as an UN-decorrelated correlated subquery (its own
//! `decorrelate_lateral_join` deliberately declines a result-affecting top-k), which then FAILS
//! physical planning — the surviving `OuterReferenceColumn` is unsupported. [`super::rule`] (a
//! sibling logical `OptimizerRule`, spliced right after `decorrelate_lateral_join`) rewrites the
//! correlated top-k into this node, stripping the `outer_ref` into an ordinary column over the query
//! input. [`super::exec::KnnJoinPlanner`] (an `ExtensionPlanner`, carried by
//! [`super::exec::KnnQueryPlanner`]) lowers it to `KnnJoinExec`. See src/knn/mod.rs.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};

use datafusion::common::{DFSchemaRef, Result as DFResult};
use datafusion::logical_expr::{Expr, LogicalPlan, UserDefinedLogicalNodeCore};

/// One correlated top-k LATERAL kNN join: for each row of `query` ("a"), its `k` nearest rows of
/// `corpus` ("b") by cosine of (`query_vec`, `corpus_vec`), carrying the `carried` corpus columns and
/// appending the cosine as a trailing score column. Output schema = `query.*` ++ `nn.(carried.., score)`.
#[derive(PartialEq, Eq, Debug)]
pub(crate) struct KnnJoinNode {
    /// The probe side ("a") — carried through in full, one output row per (query row, neighbor).
    pub(crate) query: LogicalPlan,
    /// The build/index side ("b") — the plan BELOW the subquery's (unplannable) projection.
    pub(crate) corpus: LogicalPlan,
    /// Query-side vector expr — the `outer_ref` stripped, so it is a plain column over `query`'s schema.
    pub(crate) query_vec: Expr,
    /// Corpus-side vector expr — a plain column over `corpus`'s schema.
    pub(crate) corpus_vec: Expr,
    /// The `nn` columns before the trailing score — the corpus-only projection expressions, in
    /// order. The logical recognizer requires `sim(...)` as the last projection item.
    pub(crate) carried: Vec<Expr>,
    pub(crate) k: usize,
    /// LEFT JOIN LATERAL vs CROSS/INNER: when true, a query row with NO neighbors (empty corpus, `k=0`,
    /// or a null query vector) is still emitted once with NULL `nn.*` columns (row preservation). When
    /// false (CROSS/INNER), such a query row produces no output rows. Drives the `nn.*` schema
    /// nullability too (nullable under LEFT).
    pub(crate) preserve_unmatched: bool,
    /// The `JOIN … ON <pred>` residual predicate — `None` for `CROSS JOIN LATERAL` / `… ON true`. Applied
    /// by the exec to the (query, neighbor) pairs AFTER the top-k are chosen (SQL `ON` semantics), coupled
    /// to LEFT null-padding (a query row whose neighbors are all filtered out is preserved under LEFT).
    /// Kept as opaque node state — NOT exposed via `expressions()` — because it's over the joined OUTPUT
    /// schema (`query.*` ++ `nn.*`, resolved against `node.schema()`), which a flat single-input
    /// `expressions()` list can't represent; the planner resolves it via `create_physical_expr(&node.schema)`
    /// (unlike `carried`, which is over the corpus child schema).
    pub(crate) filter: Option<Expr>,
    /// Precomputed output schema (`query.*` ++ `nn.(carried.., score)`). Held so parents' `a.*` / `nn.*`
    /// by-name refs resolve. Safe to hold across `with_exprs_and_inputs`: we expose no expressions and
    /// default `necessary_children_exprs` (None), so no rule prunes our inputs' columns out from under it.
    pub(crate) schema: DFSchemaRef,
}

// DFSchema isn't `Hash` (only `PartialEq`/`Eq`), so hash the remaining fields. Equal nodes still
// hash equally; schema differences remain distinguished by the derived equality check.
impl Hash for KnnJoinNode {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.query.hash(state);
        self.corpus.hash(state);
        self.query_vec.hash(state);
        self.corpus_vec.hash(state);
        self.carried.hash(state);
        self.k.hash(state);
        self.preserve_unmatched.hash(state);
        self.filter.hash(state);
    }
}

impl PartialOrd for KnnJoinNode {
    // A schema+plans bag has no meaningful total order; a cheap stable key (`k`) satisfies the
    // `dyn_ord` contract without claiming an order over the plans. Mirrors DataFusion's own
    // `NoOpExtensionNode`.
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.k.partial_cmp(&other.k)
    }
}

impl UserDefinedLogicalNodeCore for KnnJoinNode {
    fn name(&self) -> &str {
        "KnnJoin"
    }

    fn inputs(&self) -> Vec<&LogicalPlan> {
        // ORDER is load-bearing: `with_exprs_and_inputs` receives inputs in THIS order.
        vec![&self.query, &self.corpus]
    }

    fn schema(&self) -> &DFSchemaRef {
        &self.schema
    }

    fn expressions(&self) -> Vec<Expr> {
        // Expose NONE: our vector/carried refs are plain columns over two DIFFERENT child schemas, so
        // handing them to the optimizer as one flat list (which assumes a single input schema) is the
        // hazard. With no exposed exprs, default `necessary_children_exprs` (None) makes the optimizer
        // keep ALL child columns — so the stored column refs (and the precomputed schema) stay valid.
        vec![]
    }

    fn fmt_for_explain(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "KnnJoin: k={}, metric=cosine", self.k)
    }

    fn with_exprs_and_inputs(&self, _exprs: Vec<Expr>, inputs: Vec<LogicalPlan>) -> DFResult<Self> {
        // `_exprs` is empty (see `expressions`); rebuild from the stored exprs + the (possibly rewritten)
        // inputs. Cloning the schema is correct: we block column pruning, so the inputs' schemas — and
        // thus our column refs' positions — can't change under us.
        Ok(Self {
            query: inputs[0].clone(),
            corpus: inputs[1].clone(),
            query_vec: self.query_vec.clone(),
            corpus_vec: self.corpus_vec.clone(),
            carried: self.carried.clone(),
            k: self.k,
            preserve_unmatched: self.preserve_unmatched,
            filter: self.filter.clone(),
            schema: self.schema.clone(),
        })
    }
}
