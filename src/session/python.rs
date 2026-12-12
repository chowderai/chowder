//! Python-facing ChowderSession API.

use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion::catalog::{view::ViewTable, MemorySchemaProvider, TableProvider};
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use datafusion::execution::context::SessionContext;
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::execution::session_state::SessionStateBuilder;
use datafusion::logical_expr::registry::FunctionRegistry;
use datafusion::prelude::SessionConfig;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyAny;
use pyo3_arrow::{PyRecordBatch, PyRecordBatchReader, PySchema};
use url::Url;

use crate::udf_progress::UdfProgress;
use crate::PyGenProvider;

use super::ai_udf::{
    prepare_ai_fn, register_ai_udfs, AiFunctionSpec, AiUdfServices, PlanInferCalls, PreparedAiFn,
};
use super::error::{map_query_error, SqlErrorPhase};
use super::execution::{
    block_on_interruptible, build_physical_plan_string, require_sync_runtime_boundary,
    split_balanced, ChowderSession,
};
use super::lifecycle::{ActiveQueries, QueryExecution, QueryPlan, SafeRuntime};
use super::optimizer::{build_logical_rules, build_physical_rules, register_builtin_udfs};
use super::source_tvf::{
    native_file_format, GlobSchemaProvider, PyProviderTableFn, SourceBuilder, NATIVE_TVFS,
};
use super::stream::QueryStream;

type StartedQuery = (
    QueryStream,
    bool,
    bool,
    Py<crate::source_progress::QuerySourceProgress>,
);
type InitiallyPlannedQuery = (
    QueryStream,
    bool,
    bool,
    Py<crate::source_progress::QuerySourceProgress>,
    Option<Py<QueryPlan>>,
);

#[pymethods]
impl ChowderSession {
    /// Build the session: register the source table functions (`read_documents`/`read_images`) +
    /// every AI scalar function in `ai_functions`. Each `AiFunction` spec contains its SQL shape,
    /// named routes, pins, and concurrency windows; all are marked AI so `AiFilterRule` recognizes
    /// them intrinsically.
    /// `source_registry` is the injected Python source registry (`make(kind, glob, window_s=None) -> PyGenProvider`
    /// + `resolve_kind(name)`) shared by every source table function AND the bare-path router.
    /// `budget_factory` is the next injected Python callable (alongside the source registry +
    /// the AI predicates): a zero-arg `() -> RowBudget` the AI-filter rule calls to mint the shared
    /// growable parse budget under a WHERE-blocked LIMIT (page-grain flow control).
    /// Each local route pin returns `(url, lease, model, model_hash, api_key, concurrency)`; an optional seventh element carries a route-specific contract/geometry; remote routes use the
    /// shared Flight compute endpoint instead. `embed` additionally carries its plan-time dimension
    /// resolver so its output is a config-driven `FixedSizeList<f32, N>`.
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (source_registry, ai_functions, budget_factory, result_cache, progress_enabled=true, embed_normalize=true, compute_endpoint=None, compute_token=None, source_concurrency=None, num_gpus=None))]
    fn new(
        source_registry: Py<PyAny>,
        ai_functions: Vec<AiFunctionSpec>,
        budget_factory: Py<PyAny>,
        result_cache: PyRef<'_, crate::result_cache::ResultCache>,
        progress_enabled: bool,
        // The `EmbedConfig` normalize knob — engine-wide, not per function, so it stays a parameter.
        embed_normalize: bool,
        compute_endpoint: Option<String>,
        compute_token: Option<String>,
        source_concurrency: Option<usize>,
        // GPUs for each GPU stage of a remote query (`Engine(num_gpus=…)`); `None` defers to the
        // server's default. A session's `SET chowder.num_gpus` takes precedence.
        num_gpus: Option<u64>,
    ) -> PyResult<Self> {
        let mut reader_config = crate::reader_config::ReaderConfig::default();
        if let Some(width) = source_concurrency {
            reader_config.source_concurrency =
                std::num::NonZeroUsize::new(width).ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err(
                        "reader.source_concurrency must be positive",
                    )
                })?;
        }
        // Keep DataFusion’s core-count partitioning for analytical SQL: GROUP BY/JOIN/SORT
        // over partitioned parquet/CSV sources historically measured ~3–9x scaling.
        // AI operators require SinglePartition for fused LIMIT and per-stream counters;
        // projection executes partition 0 only. Their internal windows bound concurrency.
        // StripStreamingRepartitionRule removes pull-ahead round-robin above PyGenExec
        // so LIMIT can stop parsing; in-memory sources retain parallelism.
        // See src/session/python.rs, "Streaming islands".
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
        let target_partitions = crate::config::env_usize("CHOWDER_TARGET_PARTITIONS", cores);
        // Share each spec’s pin Arc between operator rules and bare UDFs. Resolve compute
        // authority first: local routes need launch-plan concurrency; remote routes use
        // negotiated resident/reservation capacity.
        let remote_config =
            crate::flight::RemoteConfig::resolve(compute_endpoint, compute_token)
                .map_err(|error| pyo3::exceptions::PyValueError::new_err(error.to_string()))?;
        let remote_config = match (remote_config, num_gpus) {
            (Some(config), Some(n)) => Some(config.with_num_gpus(
                datafusion::sql::chowder::parse_num_gpus(&n.to_string()).map_err(|_| {
                    pyo3::exceptions::PyValueError::new_err(format!(
                        "num_gpus must be an integer from 1 to {}, got {n}",
                        datafusion::sql::chowder::MAX_NUM_GPUS
                    ))
                })?,
            )),
            (None, Some(_)) => {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "num_gpus applies to a remote location",
                ))
            }
            (config, None) => config,
        };
        let mut config = SessionConfig::new()
            .with_target_partitions(target_partitions)
            .with_extension(Arc::new(reader_config))
            // `SET chowder.sql.name_resolution_extensions = false`: stock DataFusion name
            // resolution. `SET chowder.num_gpus`: GPUs per GPU stage, on a remote location only.
            .with_option_extension(datafusion::sql::chowder::ChowderSqlOptions::for_session(
                remote_config.is_some(),
            ));
        config
            .options_mut()
            .optimizer
            .enable_round_robin_repartition = true;
        let ai_functions: Vec<PreparedAiFn> = ai_functions
            .into_iter()
            .map(|function| prepare_ai_fn(function, remote_config.is_some()))
            .collect::<PyResult<Vec<_>>>()?;
        // Resolve one compute endpoint/token for every SQL position, with explicit values
        // preceding environment fallbacks. Share the session memo across rules and bare UDFs.
        let memo = Arc::new(crate::ai::memo::InferMemo::with_cache(Arc::clone(
            &result_cache.inner,
        )));
        // One session-scoped kNN index cache shared by graph and join planners → a re-run of the same
        // neighbors()/clusterize() query over an immutable in-memory column reuses the built usearch
        // index. Byte-budgeted (default 512 MiB; `CHOWDER_KNN_INDEX_CACHE_MB` overrides).
        let knn_cache_mb = crate::config::env_usize("CHOWDER_KNN_INDEX_CACHE_MB", 512);
        let knn_cache = Arc::new(crate::knn::KnnIndexCache::new(knn_cache_mb << 20));
        // Session counter fallback wiring shared by rules/operators and scalar UDFs.
        // Active queries resolve execution-owned progress counters through ConfigOptions.
        let udf_progress = Arc::new(UdfProgress::new(progress_enabled));
        let ai_retirements = Arc::new(crate::operators::AiTaskRetirements::default());
        // Place a file-scoped AI projection rule before ProjectionPushdown can inline
        // AI into a scan and remove the scheduler seam. Other sources stay with late
        // rules so filters can claim aliased AI calls after LIMIT fusion.
        // Share one AiModelSet across all instances.
        let ai_models = crate::operators::ai_rules::AiModelSet::new(
            &ai_functions,
            remote_config.clone(),
            embed_normalize,
        );
        let physical_rules = build_physical_rules(
            &ai_models,
            &memo,
            &udf_progress,
            &ai_retirements,
            budget_factory,
        )
        .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
        let logical_rules = build_logical_rules()
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
        // Auto selects exact/index from actual cardinalities; explicit modes force a path.
        // The session cache reuses indexes over immutable corpora.
        let knn_join_mode = crate::config::env_nonblank("CHOWDER_KNN_JOIN_MODE")
            .map(|v| match v.trim().to_ascii_lowercase().as_str() {
                "exact" => crate::knn_join::KnnJoinMode::Exact,
                "approx" => crate::knn_join::KnnJoinMode::Approx,
                "auto" => crate::knn_join::KnnJoinMode::Auto,
                _ => {
                    // A typo (e.g. `aprox`) would otherwise SILENTLY run Auto, so a user
                    // benchmarking the HNSW path concludes it gives no speedup. Warn, then Auto.
                    crate::config::warn_ignored(
                        "CHOWDER_KNN_JOIN_MODE",
                        &v,
                        "want exact|approx|auto",
                        "auto",
                    );
                    crate::knn_join::KnnJoinMode::Auto
                }
            })
            .unwrap_or(crate::knn_join::KnnJoinMode::Auto);
        let runtime_env = RuntimeEnvBuilder::new()
            .with_object_store_registry(Arc::new(
                crate::object_store_env::SourceStoreRegistry::default(),
            ))
            .build_arc()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let state = SessionStateBuilder::new()
            .with_config(config)
            .with_runtime_env(runtime_env)
            .with_default_features()
            // One canonical Chowder SQL type vocabulary drives both Relation display and
            // DESCRIBE. DataFusion's official TypePlanner seam makes its Arrow-only spellings
            // legal CAST targets instead of display-only prose.
            .with_type_planner(Arc::new(crate::sql_types::ChowderTypePlanner))
            .with_optimizer_rules(logical_rules)
            .with_physical_optimizer_rules(physical_rules)
            // The ONLY DF54 seam that can plan our custom `Extension` node: a QueryPlanner carrying the
            // KnnJoin ExtensionPlanner (the default query planner has none).
            .with_query_planner(Arc::new(crate::knn_join::KnnQueryPlanner::new(
                knn_cache.clone(),
                knn_join_mode,
            )))
            .build();
        let mut ctx = SessionContext::new_with_state(state);

        // Install once in the existing session registry, shared by scan and
        // schema-inference states. Preserve DataFusion's local File payloads.
        let local_url = Url::parse("file:///").expect("static local source URL");
        ctx.register_object_store(&local_url, crate::source_io::local_source_store());

        register_builtin_udfs(&ctx, &udf_progress);
        // SourceBuilder serves both read_* TVFs and bare-path sources; sources are client-read in
        // every execution mode, so it needs no remote configuration.

        // The query runtime (drives `block_on`) + the dedicated INFERENCE runtime (the bare-UDF
        // sync→async bridge spawns onto it + blocks on a channel — see `PyScalarUdf::invoke_rust`;
        // `read_json`'s schema inference rides the same bridge). Two runtimes so a UDF's / an
        // inference's blocking `recv` can never starve the query runtime's workers. Built HERE
        // (before the source builder) so `read_json`'s native `ListingTable` provider can capture
        // the inference handle.
        let rt = SafeRuntime::shared()?;
        let infer_rt = SafeRuntime::shared()?;

        let source = Arc::new(SourceBuilder {
            registry: Arc::new(crate::DeferredPy::decref_only(source_registry)),
            // `read_json` is DataFusion-native (a JsonFormat `ListingTable`), so it needs to infer
            // the JSON schema at plan time — an async op that must NOT nest a `block_on` on the
            // query runtime (`call` runs inside it). It spawns onto the inference runtime + blocks a
            // channel, exactly like the bare AI UDF. `runtime_env` (the ctx's) carries the
            // registered object stores so inference reads through the same stores a scan would.
            infer_handle: infer_rt.handle().clone(),
            runtime_env: ctx.runtime_env(),
            parquet_schemas: Default::default(),
        });
        // Every reader uses the same registration seam. SourceBuilder owns the distinction
        // between modality processing and DataFusion/native file providers.
        for &(kind, name) in [
            ("document", "read_documents"),
            ("image", "read_images"),
            ("video", "read_videos"),
            ("audio", "read_audio"),
        ]
        .iter()
        .chain(NATIVE_TVFS)
        {
            ctx.register_udtf(
                name,
                Arc::new(PyProviderTableFn {
                    source: source.clone(),
                    kind,
                    name,
                }),
            );
        }

        // Replace the default schema with a fresh provider that resolves path-shaped names.
        // Install it before any user tables are registered, since replacement discards
        // the old provider. Subsequent registrations live in the new inner provider.
        // Derive catalog/schema names from config rather than hardcoding them.
        let (catalog_name, schema_name) = {
            let config = ctx.copied_config();
            let opts = &config.options().catalog;
            (opts.default_catalog.clone(), opts.default_schema.clone())
        };
        let glob_schema = Arc::new(GlobSchemaProvider {
            inner: Arc::new(MemorySchemaProvider::new()),
            source,
        });
        ctx.catalog(&catalog_name)
            .ok_or_else(|| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "default catalog {catalog_name:?} not present"
                ))
            })?
            .register_schema(&schema_name, glob_schema)
            .map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "installing bare-path SchemaProvider failed: {e}"
                ))
            })?;

        register_ai_udfs(
            &ctx,
            ai_functions,
            embed_normalize,
            remote_config.clone(),
            AiUdfServices {
                memo: memo.clone(),
                progress: udf_progress.clone(),
                infer_handle: infer_rt.handle().clone(),
                retirements: ai_retirements.clone(),
            },
        )?;
        ctx.register_function_rewrite(Arc::new(PlanInferCalls))
            .map_err(|e| {
                pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "registering infer planner specialization failed: {e}"
                ))
            })?;

        Ok(Self {
            ctx,
            rt,
            active_queries: Arc::new(ActiveQueries::default()),
            progress_enabled,
            _infer_rt: infer_rt,
            ai_retirements,
            knn_cache,
            target_partitions,
            remote_config,
        })
    }

    /// Number of usearch index builds this session has run (cache misses). A re-run of the same
    /// neighbors()/clusterize() query over an immutable in-memory column should NOT increment it — the
    /// index is reused. An introspection hook for the cache re-use test.
    fn knn_index_builds(&self) -> u64 {
        self.knn_cache.builds()
    }

    /// The resolved query-parallelism (`target_partitions`) this session runs with — the core count
    /// by default, or `CHOWDER_TARGET_PARTITIONS`. Read by `Engine.status()`.
    fn target_partitions(&self) -> usize {
        self.target_partitions
    }

    /// The already-negotiated remote semantic/transport contract as JSON. This never dials the
    /// network: a fresh remote session returns `{"state":"not_negotiated"}`, and a local session
    /// returns `None`.
    fn remote_capabilities(&self) -> Option<String> {
        self.remote_config
            .as_ref()
            .map(crate::flight::RemoteConfig::capability_status_json)
    }

    /// The media reader borrows this session's pooled channel/runtime, never an
    /// independently resolved endpoint or a per-source TLS connection.
    fn media_flight_transport(&self) -> Option<super::MediaFlightTransport> {
        self.remote_config
            .as_ref()
            .map(|config| super::MediaFlightTransport::new(config.clone(), self.rt.clone()))
    }

    /// Cooperatively stop every query currently planning or draining on this Engine. This is
    /// thread-safe and idempotent; already-complete and merely-created lazy results are untouched.
    /// Returns the number of active executions signalled (primarily useful for diagnostics/tests).
    fn interrupt(&self) -> usize {
        self.active_queries.cancel_all()
    }

    /// Permanently seal this session and cancel work already planning or draining. Unlike
    /// `interrupt()`, this also prevents a dormant reader whose Arrow C stream has left its
    /// `Relation` from registering and starting after Engine teardown.
    fn close(&self) -> usize {
        let closed = self.active_queries.close_all();
        if let Some(config) = &self.remote_config {
            config.release_data_lease();
        }
        closed
    }

    /// Start the public execution before Python-side source/credential/autocapture preflight. The
    /// returned Event-shaped token is passed back to `sql()` exactly once after preflight.
    fn begin_query(&self) -> PyResult<QueryExecution> {
        QueryExecution::new(&self.active_queries, self.progress_enabled)
    }

    /// Plan `query`, returning a dormant **streaming** `QueryStream` (which also implements the
    /// Arrow C-stream interface, so pyarrow/polars consume it natively). Logical and physical
    /// planning finish here; DataFusion's `execute_stream()` waits for the reader's first poll so
    /// operators that spawn from `execute()` cannot run behind an untouched lazy result.
    /// Nothing is materialized; a `LIMIT` short-circuits the parse as the reader drains.
    #[pyo3(signature = (query, execution=None, on_eager_execution=None))]
    fn sql(
        &self,
        py: Python<'_>,
        query: String,
        execution: Option<PyRef<'_, QueryExecution>>,
        on_eager_execution: Option<Py<PyAny>>,
    ) -> PyResult<InitiallyPlannedQuery> {
        // `Runtime::block_on` panics when a Python-backed source calls back into Chowder while the
        // outer DataFusion plan is already being polled on this runtime. Same-engine Relations
        // take the native logical-view path below; this guard keeps any other re-entrant Arrow
        // producer from escalating a usage error into a raw Rust PanicException.
        require_sync_runtime_boundary("start a nested Chowder query")?;
        // Backstop for every deferred Python reference. A direct C-stream export has no Python
        // drain hook, so its suspended generator or other deferred Python reference waits until the
        // next sql() call (or the process-exit hook). Python-owned drains also flush through
        // `reclaim_generators` below for prompt release. Both entry points are GIL-held and outside
        // a GC clear phase. Cheap no-op when nothing was deferred.
        self.reclaim_deferred_python(py);
        let (cancellation, planning) = self.take_execution(py, execution)?;
        let result = (|| {
            // Logical planning and eager statements use the real session so DDL and SET/RESET keep
            // their ordinary persistent semantics. Read-only results retain the already-bound plan
            // for reruns and relation composition; statement results expose only this pending run.
            let planned = block_on_interruptible(py, &self.rt, &cancellation, async {
                crate::dialect::plan_query(&self.ctx, &query, &cancellation, || {
                    if let Some(callback) = on_eager_execution {
                        Python::attach(|py| callback.call0(py)).map_err(|error| {
                            datafusion::common::DataFusionError::External(Box::new(error))
                        })?;
                    }
                    Ok(())
                })
                .await
            })?
            .ok_or_else(|| cancellation.take_pyerr())?
            .map_err(|error| map_query_error(&error, &cancellation, SqlErrorPhase::Planning))?;
            let read_only = planned.read_only;
            let composable = planned.composable;
            let (query_state, logical_plan) = planned.dataframe.into_parts();
            let query_plan = read_only.then(|| QueryPlan {
                logical_plan: logical_plan.clone(),
                composable,
                display_schema: crate::sql_types::format_sql_schema(
                    logical_plan.schema().as_arrow(),
                ),
            });
            let (reader, used_counted, used_native_source, source_progress) =
                self.execute_logical_plan(py, query_state, logical_plan, read_only, &cancellation)?;
            Ok((
                reader,
                used_counted,
                used_native_source,
                source_progress,
                query_plan.map(|plan| Py::new(py, plan)).transpose()?,
            ))
        })();
        drop(planning);
        result
    }

    /// Execute a read-only plan captured by an existing `Relation`. The logical relation is
    /// immutable; each call still builds a fresh physical plan and TaskContext, so execution is
    /// independent, cancellation-scoped, and eligible for current optimizer/runtime settings.
    #[pyo3(signature = (plan, execution=None))]
    fn execute_plan(
        &self,
        py: Python<'_>,
        plan: PyRef<'_, QueryPlan>,
        execution: Option<PyRef<'_, QueryExecution>>,
    ) -> PyResult<StartedQuery> {
        require_sync_runtime_boundary("execute a nested Chowder query")?;
        self.reclaim_deferred_python(py);
        let logical_plan = plan.logical_plan.clone();
        let (cancellation, planning) = self.take_execution(py, execution)?;
        let result =
            self.execute_logical_plan(py, self.ctx.state(), logical_plan, true, &cancellation);
        drop(planning);
        result
    }

    /// Reclaim abandoned native AI executions and deferred Python references at drain exit — the
    /// SAME path as the `sql()` head. It first awaits retired task cancellation with the GIL
    /// detached, which releases native model leases, then flushes suspended generators, pin
    /// callables, factories, probes, and budgets with the GIL held. A `LIMIT` short-circuit / early
    /// break leaves a SUSPENDED generator whose deferred close (`gen_close` -> the producer's
    /// `finally` -> tearing the parse pipeline down) MUST run promptly: the parse short-circuit
    /// depends on it (else the producer's prefetch over-runs the budget). This reclaim context is
    /// INDEPENDENT of the progress feature — GC-safety reclaim is never coupled to progress.
    fn reclaim_generators(&self, py: Python<'_>) {
        self.reclaim_deferred_python(py);
    }

    /// The base-table names `query` references, parsed WITHOUT resolving them (so an
    /// unknown name doesn't error). Lets the Python layer auto-register matching
    /// in-scope DataFrames before running — DuckDB-style replacement scans.
    fn table_references(&self, py: Python<'_>, query: String) -> PyResult<Vec<String>> {
        let names: DFResult<Vec<String>> = py.detach(|| {
            let state = self.ctx.state();
            let opts = state.config_options();
            // Match plan_query: apply the same pre-parse (bare infer type transport) so this
            // table-autocapture pre-parse doesn't trip on it either.
            let query = crate::dialect::desugar_infer_schema(
                &query,
                crate::dialect::session_dialect(&opts.sql_parser.dialect)?.as_ref(),
            )?;
            let stmt = state.sql_to_statement(query.as_ref(), &opts.sql_parser.dialect)?;
            let refs = state.resolve_table_references(&stmt)?;
            Ok(refs.iter().map(|r| r.table().to_string()).collect())
        });
        names.map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("table_references: {e}"))
        })
    }

    /// Plan SQL by name for internal diagnostics and structural tests. Public Relation
    /// inspection uses `physical_plan_string_for` below so it cannot replay a statement or rebind a
    /// relation. This diagnostic path is still active, signal-aware planning rather than a raw
    /// nested `Runtime::block_on`.
    fn physical_plan_string(&self, py: Python<'_>, query: String) -> PyResult<String> {
        require_sync_runtime_boundary("plan a nested Chowder query")?;
        let (cancellation, planning) = self.take_execution(py, None)?;
        let result = (|| {
            let built = block_on_interruptible(py, &self.rt, &cancellation, async {
                let planned =
                    crate::dialect::plan_query(&self.ctx, &query, &cancellation, || Ok(())).await?;
                let (query_state, logical_plan) = planned.dataframe.into_parts();
                build_physical_plan_string(query_state, logical_plan, &cancellation).await
            })?
            .ok_or_else(|| cancellation.take_pyerr())?;
            built.map_err(|error| map_query_error(&error, &cancellation, SqlErrorPhase::Planning))
        })();
        drop(planning);
        result
    }

    /// The physical plan for a captured read-only relation. Unlike the by-name diagnostic above,
    /// this cannot drift by reparsing SQL against newer catalog bindings. Plan inspection registers as
    /// active work and uses the same cancellation-aware state as execution, so `interrupt()` and
    /// Ctrl-C remain effective during an expensive physical-planning pass.
    #[pyo3(signature = (plan, execution=None))]
    fn physical_plan_string_for(
        &self,
        py: Python<'_>,
        plan: PyRef<'_, QueryPlan>,
        execution: Option<PyRef<'_, QueryExecution>>,
    ) -> PyResult<String> {
        require_sync_runtime_boundary("plan a nested Chowder query")?;
        let logical_plan = plan.logical_plan.clone();
        let (cancellation, planning) = self.take_execution(py, execution)?;
        let result = (|| {
            let built = block_on_interruptible(
                py,
                &self.rt,
                &cancellation,
                build_physical_plan_string(self.ctx.state(), logical_plan, &cancellation),
            )?
            .ok_or_else(|| cancellation.take_pyerr())?;
            built.map_err(|error| map_query_error(&error, &cancellation, SqlErrorPhase::Planning))
        })();
        drop(planning);
        result
    }

    /// Register a `PyGenProvider` under `name` — the seam the infer add-column path and
    /// the in-memory in-scope table auto-capture both use to wrap an Arrow input as a
    /// streaming table. (File-backed Parquet auto-capture uses `register_parquet` instead.)
    fn register_table(&self, name: String, provider: Py<PyAny>) -> PyResult<()> {
        Python::attach(|py| -> PyResult<()> {
            let p = provider.bind(py).cast::<PyGenProvider>()?.borrow().clone();
            self.ctx
                .register_table(&name, Arc::new(p))
                .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{e}")))?;
            Ok(())
        })
    }

    /// Register a same-session `Relation` plan as a native DataFusion logical view.
    ///
    /// The generic Arrow C-stream path is correct for external frames, but using it for a Chowder
    /// result would start a second synchronous query while the outer plan is already running on
    /// this runtime. DataFusion's `ViewTable` instead exposes the inner logical plan directly: the
    /// outer optimizer sees one tree, pushes projection/filter/LIMIT through it, and creates the
    /// physical plan with the outer query's TaskContext and cancellation token.
    fn register_view(
        &self,
        name: String,
        plan: PyRef<'_, QueryPlan>,
        replace: bool,
    ) -> PyResult<()> {
        if !plan.composable {
            return Err(PyTypeError::new_err(format!(
                "in-scope Relation {name:?} is not a composable relation"
            )));
        }
        let provider = Arc::new(ViewTable::new(plan.logical_plan.clone(), None));
        let previous = if replace {
            self.ctx.deregister_table(&name).map_err(|error| {
                PyRuntimeError::new_err(format!("replace Relation view {name:?}: {error}"))
            })?
        } else {
            None
        };
        if let Err(error) = self.ctx.register_table(&name, provider) {
            // The new provider was fully planned before replacement. Registration itself should
            // therefore only fail on a catalog race; restore the previous entry so a failed
            // replacement never corrupts older live Relations or their lease bookkeeping.
            if let Some(previous) = previous {
                self.ctx
                    .register_table(&name, previous)
                    .map_err(|restore| {
                        PyRuntimeError::new_err(format!(
                            "register Relation view {name:?}: {error}; restoring the previous view \
                         also failed: {restore}"
                    ))
                    })?;
            }
            return Err(PyRuntimeError::new_err(format!(
                "register Relation view {name:?}: {error}"
            )));
        }
        Ok(())
    }

    /// Register an already-materialized Arrow frame (a `pa.Table` / re-scannable Arrow-C-stream
    /// object) as a NATIVE DataFusion `MemTable` split into `target_partitions` balanced row-
    /// partitions — so an in-memory GROUP BY / JOIN / SORT over it parallelizes across cores: the
    /// scan is N independent partition streams in pure Rust (no Python generator, no GIL), the way a
    /// multi-file parquet `ListingTable` parallelizes by file-group. The data is imported zero-copy
    /// (the MemTable's batches reference the frame's Arrow buffers). The single-partition
    /// `PyGenProvider` path (`register_table`) stays for the LAZY inputs — a one-shot reader, a
    /// re-exported C-stream capsule — where streaming / a fresh export per scan matters; a
    /// `pa.Table` is already in memory, so a MemTable is strictly better.
    fn register_memtable(
        &self,
        py: Python<'_>,
        name: String,
        reader: PyRecordBatchReader,
    ) -> PyResult<()> {
        let reader = reader.into_reader().map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("register_memtable: {e}"))
        })?;
        let schema = reader.schema();
        let res: DFResult<()> = py.detach(move || {
            // Already-materialized Arrow frames can share buffers cheaply. General C-stream exporters
            // own get_next callbacks and may do conversion/work; C-stream reads run with the GIL released.
            let batches = reader
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| exec_datafusion_err!("register_memtable read: {e}"))?;
            let config = self.ctx.copied_config();
            let exec = &config.options().execution;
            let n = exec.target_partitions.max(1);
            // Floor on partition size: default ≈ 10 vectorized batches (DuckDB's parallel-scan
            // morsel is its row group, ~123K rows; 10×`batch_size` lands in that band), so a
            // small/medium frame isn't fragmented into sub-batch slivers behind a repartition
            // shuffle for no gain. `CHOWDER_MIN_PARTITION_ROWS` overrides for tuning/tests.
            let min_rows = crate::config::env_usize(
                "CHOWDER_MIN_PARTITION_ROWS",
                exec.batch_size.saturating_mul(10),
            );
            let partitions = split_balanced(batches, n, min_rows);
            let table = datafusion::datasource::MemTable::try_new(schema, partitions)?;
            self.ctx.register_table(&name, Arc::new(table))?;
            Ok(())
        });
        res.map_err(|e| {
            pyo3::exceptions::PyRuntimeError::new_err(format!("register_memtable: {e}"))
        })
    }

    /// Register `paths` under `name` via DataFusion's NATIVE `ListingTable` for `format`
    /// (`parquet` / `csv` / `json` / `arrow`) — projection + predicate pushdown (row-group
    /// pruning for Parquet, any `Expr`), `LIMIT` short-circuit, streaming, and **partition
    /// pruning** when filtering on a partition column.
    ///
    /// One method for every shape (the Python router picks `paths`/`file_extension`):
    /// - a **single file** or an **explicit file list** (whole directory OR a curated subset
    ///   — `ds.dataset([f1, f2])`): the URLs point straight at files, so pass
    ///   `file_extension=""` (nothing to filter);
    /// - an **explicit partitioned file list**: add a `partition_values` row per file with
    ///   the typed partition columns. Partition filters can prune before any file access;
    /// - a **hive-partitioned root**: `paths=[dir]` + a non-empty `partition_schema` whose
    ///   fields become the path-derived partition columns, with `file_extension` filtering the
    ///   directory scan.
    ///
    /// `file_schema` is the physical (in-file) Arrow schema. Going through `ListingTable`
    /// directly (rather than the `register_{parquet,csv,json,arrow}` convenience wrappers,
    /// which build one internally anyway) means `file_extension` is honored for **every**
    /// format — including Arrow/Feather, whose `ArrowReadOptions` had no extension knob — so
    /// a non-`.arrow` Feather set needs no special-casing.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (name, paths, format, file_extension, file_schema, partition_schema, execution=None, *, partition_values=None))]
    fn register_listing(
        &self,
        py: Python<'_>,
        name: String,
        paths: Vec<String>,
        format: String,
        file_extension: String,
        file_schema: PySchema,
        partition_schema: PySchema,
        execution: Option<PyRef<'_, QueryExecution>>,
        partition_values: Option<PyRecordBatch>,
    ) -> PyResult<()> {
        require_sync_runtime_boundary("register a file-backed table")?;
        use datafusion::datasource::listing::{
            ListingOptions, ListingTable, ListingTableConfig, ListingTableUrl,
        };

        let fs = file_schema.into_inner();
        let partition_values = partition_values.map(PyRecordBatch::into_inner);
        let part_cols: Vec<(String, DataType)> = partition_schema
            .into_inner()
            .fields()
            .iter()
            .map(|f| (f.name().clone(), f.data_type().clone()))
            .collect();
        // Public SQL preflight lends its existing authority; standalone registration owns an
        // ordinary active scope. Do not consume the preflight token before sql() receives it.
        let standalone = if execution.is_none() {
            Some(self.take_execution(py, None)?)
        } else {
            None
        };
        let cancellation = execution.as_ref().map_or_else(
            || {
                standalone
                    .as_ref()
                    .expect("standalone registration scope")
                    .0
                    .clone()
            },
            |execution| execution.cancellation(),
        );
        let res: DFResult<()> = block_on_interruptible(py, &self.rt, &cancellation, async {
            let urls = paths
                .iter()
                .map(ListingTableUrl::parse)
                .collect::<DFResult<Vec<ListingTableUrl>>>()?;
            // The shared format authority — same construction (incl. CSV `has_header`) the native
            // read_json/read_csv TVF uses, so the two can't drift.
            let file_format = native_file_format(&format)?;
            let table: Arc<dyn TableProvider> = if let Some(partitions) = partition_values {
                Arc::new(crate::tabular_source::PartitionedFileTable::try_new(
                    fs,
                    urls,
                    partitions,
                    file_format,
                )?)
            } else {
                let options = ListingOptions::new(file_format)
                    .with_file_extension(file_extension)
                    .with_table_partition_cols(part_cols);
                let base =
                    ListingTableConfig::new_with_multi_paths(urls).with_listing_options(options);
                // An empty file schema requests inference (e.g. for Hugging Face shard URLs).
                let config = if fs.fields().is_empty() {
                    let state = self.ctx.state();
                    base.infer_schema(&state).await?
                } else {
                    base.with_schema(fs)
                };
                Arc::new(ListingTable::try_new(config)?)
            };
            if cancellation.is_cancelled() {
                return Ok(());
            }
            self.ctx.register_table(&name, table)?;
            Ok(())
        })?
        .ok_or_else(|| cancellation.take_pyerr())?;
        res.map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("register_listing: {e}")))
    }

    /// Register an object-store backend for a remote `url` (`s3://bucket/key`,
    /// `gs://…`, `az://…`, `http(s)://host/…`) so a subsequent `register_listing/native source registration`
    /// under that authority reads THROUGH datafusion's native reader (pushdown + LIMIT
    /// short-circuit) instead of pyarrow materializing the object. chowder is the **single
    /// URL authority**: the full URL is parsed ONCE here (the Python side only prefixes the
    /// scheme), and the store is keyed by `scheme://authority`, so the object key is ignored
    /// for registration. Credentials come from the **standard environment chain**
    /// (`AWS_ACCESS_KEY_ID`/IAM, `GOOGLE_*`/ADC, `AZURE_*`) via each builder's `from_env()`, plus
    /// any explicit `config` (resolved credential keys the Python side passes — e.g. botocore's
    /// chain for s3, so a `~/.aws` profile reaches object_store). The accepted schemes mirror what
    /// the Python router emits (`_REMOTE_SCHEMES`): the shared store builder, including its Azure aliases, plus http(s).
    #[pyo3(signature = (url, config=None))]
    fn register_object_store(
        &self,
        py: Python<'_>,
        url: String,
        config: Option<std::collections::HashMap<String, String>>,
    ) -> PyResult<()> {
        use url::Position;

        let config = config.unwrap_or_default();
        py.detach(move || -> PyResult<()> {
            let parsed = Url::parse(&url).map_err(|e| {
                pyo3::exceptions::PyValueError::new_err(format!(
                    "register_object_store: bad url {url:?}: {e}"
                ))
            })?;
            // scheme://authority — what both the builder and datafusion register the store under;
            // the trailing object key is irrelevant to which backend owns the bucket.
            let authority = &parsed[..Position::BeforePath];
            let store =
                crate::object_store_env::build_object_store(parsed.scheme(), authority, &config)?;
            self.ctx.register_object_store(
                &parsed,
                crate::source_io::source_store(parsed.scheme(), store),
            );
            Ok(())
        })
    }

    /// Snapshot the client while Python still owns the registration lock.
    fn bind_object_store(&self, url: &str, execution: &QueryExecution) -> PyResult<()> {
        use datafusion::execution::object_store::ObjectStoreUrl;
        let parsed = Url::parse(url).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let origin = ObjectStoreUrl::parse(&parsed[..url::Position::BeforePath])
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        execution
            .cancellation()
            .stores
            .resolve(&self.ctx.runtime_env(), &origin)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(())
    }

    fn deregister_table(&self, name: String) -> PyResult<()> {
        self.ctx
            .deregister_table(&name)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("{e}")))?;
        Ok(())
    }
}
