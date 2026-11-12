//! Cross-table kNN JOIN: the canonical `CROSS JOIN LATERAL (… ORDER BY sim(a,b) DESC LIMIT k)` idiom,
//! optimized to a first-class operator — chowder's first custom LOGICAL operator.
//!
//! DataFusion 54 leaves that idiom as an un-decorrelated correlated subquery (its `decorrelate_lateral_join`
//! deliberately declines a result-affecting top-k) which then can't be physically planned. We fill the
//! gap the canonical DataFusion way, with the same three seams DataFusion documents for a new relational
//! operator:
//!   - [`rule::KnnLateralJoinRule`] — a logical `OptimizerRule` (sibling of `decorrelate_lateral_join`)
//!     that rewrites the correlated top-k into [`node::KnnJoinNode`], eliminating the `outer_ref`.
//!   - [`node::KnnJoinNode`] — a `UserDefinedLogicalNode`.
//!   - [`exec::KnnQueryPlanner`] — a `QueryPlanner` carrying the `ExtensionPlanner` that lowers the
//!     node to `exec::KnnJoinExec`.
//!
//! Distinct from the SELF-kNN engine (`crate::knn` / `neighbors()` / `clusterize()`): this is a
//! cross-table (a → b) join. See src/knn/mod.rs.

mod coalesce;
mod exec;
mod node;
mod prune;
mod rule;

pub(crate) use coalesce::KnnJoinOrderedCoalesceRule;
pub(crate) use exec::{KnnJoinExec, KnnJoinMode, KnnQueryPlanner};
pub(crate) use prune::PruneKnnJoinCarriedRule;
pub(crate) use rule::KnnLateralJoinRule;
