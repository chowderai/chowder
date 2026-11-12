// CHOWDER PATCH: lateral column alias — planning-time gate for the binder.
//
// Resolving SELECT aliases must cost about what binding the same query with each alias's
// expression written in place costs with the extensions off (stock): within a small constant
// factor, and linear in the query's size. Binder only (`statement_to_plan` on a parsed
// statement); the best of a few runs; deterministic sizes N and 2N.

use std::sync::Arc;
use std::time::{Duration, Instant};

use datafusion_functions::core::planner::CoreFunctionPlanner;
use datafusion_functions_nested::planner::{FieldAccessPlanner, NestedFunctionPlanner};
use datafusion_sql::parser::{DFParserBuilder, Statement};
use datafusion_sql::planner::{ParserOptions, SqlToRel};
use sqlparser::dialect::GenericDialect;

use crate::common::{MockContextProvider, MockSessionState};

const RUNS: usize = 3;
const FACTOR: f64 = 3.0;
const SLACK: Duration = Duration::from_millis(5);
/// Time at 2N vs N for shapes whose plan grows linearly: at most 2.5x, or 1.25x stock's own
/// ratio where DataFusion itself scales worse.
const SCALING: f64 = 2.5;
const SCALING_VS_STOCK: f64 = 1.25;

fn bind_time(sql: &str, enabled: bool) -> Duration {
    let mut state = MockSessionState::default()
        .with_scalar_function(datafusion_functions::core::named_struct())
        .with_scalar_function(datafusion_functions::core::get_field())
        .with_scalar_function(datafusion_functions_nested::make_array::make_array_udf())
        .with_expr_planner(Arc::new(CoreFunctionPlanner::default()))
        .with_expr_planner(Arc::new(NestedFunctionPlanner))
        .with_expr_planner(Arc::new(FieldAccessPlanner));
    state.config_options.extensions.insert({
        let mut options = datafusion_sql::chowder::ChowderSqlOptions::default();
        options.name_resolution_extensions = enabled;
        options
    });
    let context = MockContextProvider { state };
    let planner = SqlToRel::new_with_options(&context, ParserOptions::default());
    let statement: Statement = DFParserBuilder::new(sql)
        .with_dialect(&GenericDialect {})
        .with_recursion_limit(100_000)
        .build()
        .unwrap()
        .parse_statements()
        .unwrap()
        .pop_front()
        .unwrap();
    (0..RUNS)
        .map(|_| {
            let statement = statement.clone();
            let started = Instant::now();
            planner
                .statement_to_plan(statement)
                .unwrap_or_else(|e| panic!("{e}: {}", &sql[..sql.len().min(200)]));
            started.elapsed()
        })
        .min()
        .unwrap()
}

/// (query with aliases, the same query with every alias written in place)
type Shape = fn(usize) -> (String, String);

fn array_no_reference(n: usize) -> (String, String) {
    let items: Vec<String> = (0..n).map(|i| i.to_string()).collect();
    let q = format!("SELECT [{}] AS a FROM person", items.join(", "));
    (q.clone(), q)
}

fn array_of_references(n: usize) -> (String, String) {
    (
        format!("SELECT age + 1 AS v, [{}] AS a FROM person", vec!["v"; n].join(", ")),
        format!("SELECT age + 1 AS v, [{}] AS a FROM person", vec!["(age + 1)"; n].join(", ")),
    )
}

fn wide_select(n: usize) -> (String, String) {
    let items: Vec<String> = std::iter::once("age AS a0".to_string())
        .chain((1..n).map(|i| format!("a0 + {i} AS a{i}")))
        .collect();
    let inlined: Vec<String> = std::iter::once("age AS a0".to_string())
        .chain((1..n).map(|i| format!("age + {i} AS a{i}")))
        .collect();
    let refs: Vec<String> = (0..n).step_by(10).map(|i| format!("a{i}")).collect();
    let refs_inlined: Vec<String> = (0..n)
        .step_by(10)
        .map(|i| if i == 0 { "age".into() } else { format!("(age + {i})") })
        .collect();
    (
        format!("SELECT {} FROM person WHERE {} > 0", items.join(", "), refs.join(" + ")),
        format!(
            "SELECT {} FROM person WHERE {} > 0",
            inlined.join(", "),
            refs_inlined.join(" + ")
        ),
    )
}

fn nested_arrays(n: usize) -> (String, String) {
    let row = format!("[{}]", vec!["v"; 100].join(", "));
    let arrays = format!("[{}]", vec![row; n / 100].join(", "));
    (
        format!("SELECT age + 1 AS v, {arrays} AS a FROM person"),
        format!("SELECT age + 1 AS v, {} AS a FROM person", arrays.replace('v', "(age + 1)")),
    )
}

fn wide_struct(n: usize) -> (String, String) {
    let fields: Vec<String> = (0..n).map(|i| format!("'f{i}', v")).collect();
    let fields = fields.join(", ");
    (
        format!("SELECT age + 1 AS v, named_struct({fields}) AS a FROM person"),
        format!(
            "SELECT age + 1 AS v, named_struct({}) AS a FROM person",
            fields.replace(", v", ", (age + 1)")
        ),
    )
}

fn chain(n: usize) -> (String, String) {
    let mut items = vec!["age AS a0".to_string()];
    let mut inlined = vec!["age AS a0".to_string()];
    let mut expr = "age".to_string();
    for i in 1..n {
        items.push(format!("a{} + 1 AS a{i}", i - 1));
        expr.push_str(" + 1"); // left-associative: the alias chain's tree, without parentheses
        inlined.push(format!("{expr} AS a{i}"));
    }
    (
        format!("SELECT {} FROM person WHERE a{} > 0", items.join(", "), n - 1),
        format!("SELECT {} FROM person WHERE {expr} > 0", inlined.join(", ")),
    )
}

/// Runs the gate on a thread with a large stack: deep expressions recurse in the binder
/// (stock and Chowder alike), beyond a test thread's default stack.
fn gate(name: &'static str, shape: Shape, n: usize, linear: bool) {
    std::thread::Builder::new()
        .stack_size(512 << 20)
        .spawn(move || gate_on_this_thread(name, shape, n, linear))
        .unwrap()
        .join()
        .unwrap();
}

fn gate_on_this_thread(name: &str, shape: Shape, n: usize, linear: bool) {
    let mut times = vec![];
    let mut stocks = vec![];
    for size in [n, 2 * n] {
        let (aliased, inlined) = shape(size);
        let mine = bind_time(&aliased, true);
        let stock = bind_time(&inlined, false);
        eprintln!("{name} n={size}: aliases {mine:?}, stock (inlined) {stock:?}");
        assert!(
            mine <= stock.mul_f64(FACTOR) + SLACK,
            "{name} n={size}: {mine:?} vs stock {stock:?}"
        );
        times.push(mine);
        stocks.push(stock);
    }
    if linear {
        let allowed = SCALING.max(SCALING_VS_STOCK * stocks[1].as_secs_f64() / stocks[0].as_secs_f64());
        assert!(
            times[1] <= times[0].mul_f64(allowed) + SLACK,
            "{name}: {:?} at {n}, {:?} at {}",
            times[0],
            times[1],
            2 * n
        );
    }
}

#[test]
fn planning_an_array_literal_is_linear() {
    gate("array_no_reference", array_no_reference, 10_000, true);
    gate("array_of_references", array_of_references, 10_000, true);
}

#[test]
fn planning_a_wide_select_list_is_linear() {
    gate("wide_select", wide_select, 1_000, true);
}

#[test]
fn planning_wide_nested_arrays_and_structs_is_linear() {
    gate("nested_arrays", nested_arrays, 10_000, true);
    gate("wide_struct", wide_struct, 1_000, true);
}

#[test]
fn planning_an_alias_chain_stays_close_to_stock() {
    // Every alias of a chain contains the whole chain before it, so the plan (and stock's
    // binding of the inlined query) grows quadratically: compared against stock only.
    gate("chain", chain, 200, false);
}
