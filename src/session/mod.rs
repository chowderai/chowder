//! DataFusion session, source registry and native AI planning/execution.
//!
//! Python supplies source factories and cold model-resolution callbacks. Model residency,
//! leases and inference transport are native; AI execution is shared across SQL positions.

mod ai_leaf_guard;
mod ai_udf;
mod discovery;
mod error;
mod execution;
mod lifecycle;
mod media_flight;
mod optimizer;
mod python;
mod source_tvf;
pub(crate) use discovery::{CtasPlanner, TabularDiscovery, TabularSource};
mod stream;

pub(crate) use ai_udf::{
    ai_udf_metadata, is_ai_udf, planned_infer_schema, scalar_value_utf8, AiUdfKind, PreparedAiFn,
};
pub(crate) use error::{
    remote_status_of, remote_status_pyerr, QueryCancelledError, SQLError, SQLExecutionError,
    SQLPlanningError, SqlErrorPhase,
};
pub(crate) use execution::{prepare_query_state, ChowderSession};
pub(crate) use lifecycle::{QueryExecution, QueryPlan};
pub(crate) use media_flight::{
    DocumentLane, MediaFlightExchange, MediaFlightTransport, NativeFlightConnection,
};
pub(crate) use source_tvf::NATIVE_TVFS;
pub(crate) use stream::QueryStream;
