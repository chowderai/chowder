// CHOWDER PATCH: lateral column alias — tests for the binder fallback.
//
// The core property: a query that references a SELECT alias plans exactly like the same
// query with the alias's expression written in place of the reference; and a query that
// DataFusion resolves without the fallback plans exactly as stock DataFusion plans it.

use std::sync::Arc;

use datafusion_common::Result;
use datafusion_expr::LogicalPlan;
use datafusion_functions::core::planner::CoreFunctionPlanner;
use datafusion_functions_aggregate::{count::count_udaf, sum::sum_udaf};
use datafusion_functions_nested::planner::{FieldAccessPlanner, NestedFunctionPlanner};
use datafusion_functions_window::row_number::row_number_udwf;
use datafusion_sql::parser::DFParser;
use datafusion_sql::planner::{ParserOptions, SqlToRel};
use sqlparser::dialect::GenericDialect;

use crate::common::{MockContextProvider, MockSessionState};

fn plan(sql: &str) -> Result<LogicalPlan> {
    let state = MockSessionState::default()
        .with_aggregate_function(sum_udaf())
        .with_aggregate_function(count_udaf())
        .with_window_function(row_number_udwf())
        .with_scalar_function(datafusion_functions::core::named_struct())
        .with_scalar_function(datafusion_functions::core::get_field())
        .with_expr_planner(Arc::new(CoreFunctionPlanner::default()))
        .with_expr_planner(Arc::new(FieldAccessPlanner))
        .with_expr_planner(Arc::new(NestedFunctionPlanner));
    let context = MockContextProvider { state };
    let planner = SqlToRel::new_with_options(&context, ParserOptions::default());
    let mut ast = DFParser::parse_sql_with_dialect(sql, &GenericDialect {})?;
    planner.statement_to_plan(ast.pop_front().unwrap())
}

fn shown(sql: &str) -> String {
    format!("{}", plan(sql).unwrap_or_else(|e| panic!("{sql}: {e}")))
}

fn error(sql: &str) -> String {
    match plan(sql) {
        Ok(p) => panic!("{sql} planned:\n{p}"),
        Err(e) => e.to_string(),
    }
}

/// `with_alias` plans exactly as `inlined` (the alias expression written in place).
#[track_caller]
fn same_plan(with_alias: &str, inlined: &str) {
    assert_eq!(shown(with_alias), shown(inlined), "{with_alias}\n vs {inlined}");
}

#[test]
fn an_alias_in_where_plans_as_its_expression() {
    same_plan(
        "SELECT first_name AS x FROM person WHERE x = 'A'",
        "SELECT first_name AS x FROM person WHERE first_name = 'A'",
    );
    same_plan(
        "SELECT age + 1 AS a FROM person WHERE a > 10 AND a < 20",
        "SELECT age + 1 AS a FROM person WHERE age + 1 > 10 AND age + 1 < 20",
    );
}

#[test]
fn a_later_select_item_sees_an_earlier_alias() {
    same_plan(
        "SELECT age + 1 AS a, a * 2 AS b FROM person",
        "SELECT age + 1 AS a, (age + 1) * 2 AS b FROM person",
    );
    // Chains: an alias's own expression sees the aliases before it.
    same_plan(
        "SELECT age AS a, a + 1 AS b, b + 1 AS c FROM person WHERE c > 3",
        "SELECT age AS a, age + 1 AS b, age + 1 + 1 AS c FROM person WHERE age + 1 + 1 > 3",
    );
    same_plan("SELECT 1 AS k, k + 1 AS z", "SELECT 1 AS k, 1 + 1 AS z");
}

#[test]
fn a_column_wins_over_a_same_named_alias() {
    // Stock-valid: `age` is the column in WHERE and in the later item.
    same_plan(
        "SELECT age + 1 AS age, age * 2 AS d FROM person WHERE age > 10",
        "SELECT age + 1 AS age, person.age * 2 AS d FROM person WHERE person.age > 10",
    );
    // Self and forward references are not lateral references.
    same_plan(
        "SELECT age + 1 AS age FROM person",
        "SELECT person.age + 1 AS age FROM person",
    );
    assert!(error("SELECT a * 2 AS b, age AS a FROM person").contains("a"));
}

#[test]
fn an_outer_column_wins_over_an_alias() {
    same_plan(
        "SELECT id FROM person p WHERE EXISTS \
         (SELECT 1 AS age FROM orders o WHERE age > 1)",
        "SELECT id FROM person p WHERE EXISTS \
         (SELECT 1 AS age FROM orders o WHERE p.age > 1)",
    );
}

#[test]
fn an_ambiguous_column_keeps_the_stock_error() {
    let sql = "SELECT 1 AS id FROM person p JOIN person q ON p.id = q.id WHERE id > 1";
    let err = error(sql);
    assert!(err.to_lowercase().contains("ambiguous"), "{err}");
}

#[test]
fn an_alias_is_not_visible_in_a_nested_query() {
    let err = error(
        "SELECT age AS a FROM person WHERE EXISTS (SELECT 1 FROM orders WHERE a > 1)",
    );
    assert!(err.contains("a"), "{err}");
}

#[test]
fn an_aggregate_alias_in_where_gives_the_stock_message() {
    assert_eq!(
        error("SELECT sum(age) AS s FROM person WHERE s > 1"),
        error("SELECT sum(age) AS s FROM person WHERE sum(age) > 1"),
    );
    // In a later SELECT item, the aggregate pipeline handles it.
    same_plan(
        "SELECT count(*) AS n, n + 1 AS m FROM person",
        "SELECT count(*) AS n, count(*) + 1 AS m FROM person",
    );
}

#[test]
fn a_window_alias_in_where_errors_as_the_expression_does() {
    let with_alias = plan("SELECT row_number() OVER () AS r FROM person WHERE r = 1");
    let inlined = plan("SELECT row_number() OVER () AS r FROM person WHERE row_number() OVER () = 1");
    assert_eq!(
        with_alias.map(|p| p.to_string()).map_err(|e| e.to_string()),
        inlined.map(|p| p.to_string()).map_err(|e| e.to_string()),
    );
}

#[test]
fn a_dotted_path_on_an_alias_at_every_depth() {
    let s = "named_struct('a', named_struct('b', named_struct('c', named_struct('d', \
             named_struct('e', named_struct('f', 7))))))";
    let keys = ["a", "b", "c", "d", "e", "f"];
    for depth in 1..=6 {
        let dotted = keys[..depth].join(".");
        let bracketed: String = keys[..depth].iter().map(|k| format!("['{k}']")).collect();
        same_plan(
            &format!("SELECT {s} AS hit, hit.{dotted} AS x"),
            &format!("SELECT {s} AS hit, ({s}){bracketed} AS x"),
        );
        same_plan(
            &format!("SELECT {s} AS hit FROM person WHERE hit.{dotted} IS NOT NULL"),
            &format!("SELECT {s} AS hit FROM person WHERE ({s}){bracketed} IS NOT NULL"),
        );
    }
}

#[test]
fn identifier_case_follows_the_normalizer() {
    // Unquoted parts fold to lower case; quoted parts are kept.
    same_plan(
        "SELECT named_struct('d', 7) AS Hit, HIT.D AS x",
        "SELECT named_struct('d', 7) AS hit, (named_struct('d', 7))['d'] AS x",
    );
    same_plan(
        "SELECT named_struct('D', 7) AS hit, hit.\"D\" AS x",
        "SELECT named_struct('D', 7) AS hit, (named_struct('D', 7))['D'] AS x",
    );
}

#[test]
fn a_relation_qualifier_wins_over_an_alias() {
    // `unnest_table.struct_col` is the table's column even with an alias named
    // `unnest_table`.
    same_plan(
        "SELECT 1 AS unnest_table, unnest_table.struct_col.field1 AS x FROM unnest_table",
        "SELECT 1 AS unnest_table, unnest_table.struct_col['field1'] AS x FROM unnest_table",
    );
}

#[test]
fn a_real_column_path_is_unchanged_next_to_a_lateral_alias() {
    same_plan(
        "SELECT 1 AS k, k + 1 AS z, struct_col.field1 AS v FROM unnest_table",
        "SELECT 1 AS k, 1 + 1 AS z, struct_col.field1 AS v FROM unnest_table",
    );
}

#[test]
fn a_duplicate_alias_referenced_is_an_error() {
    let err = error("SELECT age AS a, id AS a FROM person WHERE a > 1");
    assert!(err.contains("ambiguous"), "{err}");
}

#[test]
fn queries_without_alias_references_plan_as_stock() {
    // No alias reference reaches the fallback; these are ordinary stock plans.
    for sql in [
        "SELECT id, first_name FROM person WHERE age > 21",
        "SELECT p.id FROM person p JOIN orders o ON p.id = o.customer_id",
        "SELECT age AS a FROM person ORDER BY a",
        "SELECT state AS s, count(*) FROM person GROUP BY s HAVING count(*) > 1",
    ] {
        plan(sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
}

// CHOWDER PATCH: nested outer references — a path on an outer column plans exactly as the
// subscript form `outer.col['field']` (OuterReferenceColumn followed by get_field).
#[test]
fn a_nested_path_on_an_outer_column_plans_as_its_subscript_form() {
    same_plan(
        "SELECT u.array_col FROM unnest_table u WHERE EXISTS \
         (SELECT 1 FROM person WHERE u.struct_col.field1 > person.age)",
        "SELECT u.array_col FROM unnest_table u WHERE EXISTS \
         (SELECT 1 FROM person WHERE u.struct_col['field1'] > person.age)",
    );
}

#[test]
fn a_local_column_wins_over_an_outer_one_of_the_same_path() {
    // `struct_col` exists locally and in the outer query: the local column wins, as stock.
    same_plan(
        "SELECT u.array_col FROM unnest_table u WHERE EXISTS \
         (SELECT 1 FROM unnest_table WHERE struct_col.field1 > 0)",
        "SELECT u.array_col FROM unnest_table u WHERE EXISTS \
         (SELECT 1 FROM unnest_table WHERE unnest_table.struct_col['field1'] > 0)",
    );
}

#[test]
fn an_outer_column_wins_over_a_select_alias() {
    // `u` is an outer relation: `u.struct_col.field1` is its column, not an alias `u`'s field.
    same_plan(
        "SELECT u.array_col FROM unnest_table u WHERE EXISTS \
         (SELECT named_struct('struct_col', 1) AS u FROM person WHERE u.struct_col.field1 > 0)",
        "SELECT u.array_col FROM unnest_table u WHERE EXISTS \
         (SELECT named_struct('struct_col', 1) AS u FROM person WHERE u.struct_col['field1'] > 0)",
    );
}

// CHOWDER PATCH: dot field access on expressions — `expr.field` plans as `expr['field']`, the key
// normalized like an identifier.
#[test]
fn a_dot_field_on_an_expression_plans_as_its_subscript_form() {
    same_plan(
        "SELECT (named_struct('a', named_struct('b', 1))).a.b AS x",
        "SELECT (named_struct('a', named_struct('b', 1)))['a']['b'] AS x",
    );
    same_plan(
        "SELECT (named_struct('a', 1)).A AS x",
        "SELECT (named_struct('a', 1))['a'] AS x",
    );
    same_plan(
        "SELECT (named_struct('A', 1)).\"A\" AS x",
        "SELECT (named_struct('A', 1))['A'] AS x",
    );
}

// Chowder's fallbacks never resolve an ambiguous path: an ambiguous local struct column with
// an outer column of the same name stays an error (stock: not_impl), never the outer column.
#[test]
fn an_ambiguous_local_path_never_binds_the_outer_column() {
    let sql = "SELECT u.array_col FROM unnest_table u WHERE EXISTS \
               (SELECT 1 FROM unnest_table a CROSS JOIN unnest_table b WHERE struct_col.field1 > 0)";
    plan(sql).expect_err("ambiguous struct_col must not bind u.struct_col");
    // Nor a SELECT alias of the same name.
    let sql = "SELECT u.array_col FROM unnest_table u WHERE EXISTS \
               (SELECT named_struct('field1', 1) AS struct_col FROM unnest_table a \
                CROSS JOIN unnest_table b WHERE struct_col.field1 > 0)";
    plan(sql).expect_err("ambiguous struct_col must not bind the alias");
}

// CHOWDER PATCH: name-resolution switch — `chowder.sql.name_resolution_extensions = false` is stock.
fn plan_with_switch(sql: &str, enabled: bool) -> Result<LogicalPlan> {
    let mut state = MockSessionState::default()
        .with_scalar_function(datafusion_functions::core::named_struct())
        .with_scalar_function(datafusion_functions::core::get_field())
        .with_expr_planner(Arc::new(CoreFunctionPlanner::default()))
        .with_expr_planner(Arc::new(FieldAccessPlanner));
    state
        .config_options
        .extensions
        .insert({
            let mut options = datafusion_sql::chowder::ChowderSqlOptions::default();
            options.name_resolution_extensions = enabled;
            options
        });
    let context = MockContextProvider { state };
    let planner = SqlToRel::new_with_options(&context, ParserOptions::default());
    let mut ast = DFParser::parse_sql_with_dialect(sql, &GenericDialect {})?;
    planner.statement_to_plan(ast.pop_front().unwrap())
}

#[test]
fn the_switch_off_resolves_exactly_as_stock() {
    for sql in [
        "SELECT first_name AS x FROM person WHERE x = 'A'",
        "SELECT age + 1 AS a, a * 2 AS b FROM person",
        "SELECT (named_struct('a', 1)).a AS x",
        "SELECT u.array_col FROM unnest_table u WHERE EXISTS \
         (SELECT 1 FROM person WHERE u.struct_col.field1 > person.age)",
    ] {
        assert!(plan_with_switch(sql, true).is_ok(), "{sql}");
        assert!(plan_with_switch(sql, false).is_err(), "{sql} must be stock's error");
    }
    // Stock-valid queries are unaffected either way.
    let sql = "SELECT age + 1 AS age FROM person WHERE age > 1";
    assert_eq!(
        plan_with_switch(sql, true).unwrap().to_string(),
        plan_with_switch(sql, false).unwrap().to_string()
    );
}

// CHOWDER PATCH: lateral column alias — array literal elements are planned in a fresh context by
// stock; they still belong to the SELECT item or WHERE clause, so its aliases stay visible.
#[test]
fn an_alias_inside_an_array_literal_plans_as_its_expression() {
    same_plan(
        "SELECT age + 1 AS a, [a, a + 1] AS b FROM person",
        "SELECT age + 1 AS a, [age + 1, age + 1 + 1] AS b FROM person",
    );
    same_plan(
        "SELECT age + 1 AS a FROM person WHERE [[a], [1]] IS NOT NULL",
        "SELECT age + 1 AS a FROM person WHERE [[age + 1], [1]] IS NOT NULL",
    );
    // An enclosing query's column still wins over the alias (R3): stock's array literal
    // cannot see enclosing columns, so this is stock's error, not the alias.
    assert!(
        error(
            "SELECT o.order_id FROM orders AS o WHERE EXISTS \
             (SELECT 1 AS qty FROM person WHERE [qty] IS NOT NULL)"
        )
        .contains("No field named qty"),
    );
}
