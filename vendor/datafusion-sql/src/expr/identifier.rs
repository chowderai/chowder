// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

use arrow::datatypes::FieldRef;
use datafusion_common::datatype::DataTypeExt;
use datafusion_common::{
    Column, DFSchema, Result, Span, TableReference, assert_or_internal_err,
    exec_datafusion_err, internal_err, not_impl_err, plan_datafusion_err, plan_err,
};
use datafusion_expr::expr::LambdaVariable;
use datafusion_expr::planner::PlannerResult;
use datafusion_expr::planner::RawFieldAccessExpr; // CHOWDER PATCH: lateral column alias
use datafusion_expr::GetFieldAccess; // CHOWDER PATCH: lateral column alias
use datafusion_common::ScalarValue; // CHOWDER PATCH: lateral column alias
use crate::planner::LateralAlias; // CHOWDER PATCH: lateral column alias
use datafusion_expr::{Case, Expr};
use sqlparser::ast::{CaseWhen, Expr as SQLExpr, Ident};
use std::sync::Arc;

use crate::planner::{ContextProvider, PlannerContext, SqlToRel};
use datafusion_expr::UNNAMED_TABLE;

impl<S: ContextProvider> SqlToRel<'_, S> {
    pub(super) fn sql_identifier_to_expr(
        &self,
        id: Ident,
        schema: &DFSchema,
        planner_context: &mut PlannerContext,
    ) -> Result<Expr> {
        let id_span = id.span;
        if id.value.starts_with('@') && id.quote_style.is_none() {
            // TODO: figure out if ScalarVariables should be insensitive.
            let var_names = vec![id.value];
            let field = self
                .context_provider
                .get_variable_field(&var_names)
                .or_else(|| {
                    self.context_provider
                        .get_variable_type(&var_names)
                        .map(|ty| ty.into_nullable_field_ref())
                })
                .ok_or_else(|| {
                    plan_datafusion_err!("variable {var_names:?} has no type information")
                })?;
            Ok(Expr::ScalarVariable(field, var_names))
        } else {
            // Don't use `col()` here because it will try to
            // interpret names with '.' as if they were
            // compound identifiers, but this is not a compound
            // identifier. (e.g. it is "foo.bar" not foo.bar)
            let normalize_ident = self.ident_normalizer.normalize(id);

            // lambdas parameters have higher precedence
            if let Some(field) = planner_context.lambda_parameters().get(&normalize_ident)
            {
                let mut lambda_var =
                    LambdaVariable::new(normalize_ident, Some(Arc::clone(field)));
                if self.options.collect_spans
                    && let Some(span) = Span::try_from_sqlparser_span(id_span)
                {
                    lambda_var.spans_mut().add_span(span);
                }
                return Ok(Expr::LambdaVariable(lambda_var));
            }

            // Check for qualified field with unqualified name
            if let Ok((qualifier, _)) =
                schema.qualified_field_with_unqualified_name(normalize_ident.as_str())
            {
                let mut column = Column::new(
                    qualifier.filter(|q| q.table() != UNNAMED_TABLE).cloned(),
                    normalize_ident,
                );
                if self.options.collect_spans
                    && let Some(span) = Span::try_from_sqlparser_span(id_span)
                {
                    column.spans_mut().add_span(span);
                }
                return Ok(Expr::Column(column));
            }

            // Check the outer query schema
            for outer in planner_context.outer_schemas_iter() {
                if let Ok((qualifier, field)) =
                    outer.qualified_field_with_unqualified_name(normalize_ident.as_str())
                {
                    // Found an exact match on a qualified name in the outer plan schema, so this is an outer reference column
                    return Ok(Expr::OuterReferenceColumn(
                        Arc::clone(field),
                        Column::from((qualifier, field)),
                    ));
                }
            }

            // CHOWDER PATCH: lateral column alias (begin)
            // Only when neither this scope nor an outer one has a column of this name.
            if let Some(expr) =
                self.lateral_alias_fallback(&normalize_ident, &[], schema, planner_context)?
            {
                return Ok(expr);
            }
            // CHOWDER PATCH: lateral column alias (end)

            // Default case
            let mut column = Column::new_unqualified(normalize_ident);
            if self.options.collect_spans
                && let Some(span) = Span::try_from_sqlparser_span(id_span)
            {
                column.spans_mut().add_span(span);
            }
            Ok(Expr::Column(column))
        }
    }

    // CHOWDER PATCH: lateral column alias (begin)
    /// The SELECT alias `name` (normalized), followed by struct field accesses `fields`,
    /// when DataFusion's own lookup found nothing: neither `schema` nor any outer query
    /// schema has a column named `name`, nor (for a dotted path) a relation whose table,
    /// schema or catalog is `name`. The alias must be visible in the SELECT planned
    /// against `schema`: all of its aliases in WHERE, earlier ones in a SELECT item.
    /// The alias expression is planned in this same scope, so the result is the plan of
    /// the expression written in place of the reference.
    fn lateral_alias_fallback(
        &self,
        name: &str,
        fields: &[String],
        schema: &DFSchema,
        planner_context: &mut PlannerContext,
    ) -> Result<Option<Expr>> {
        if !crate::chowder::enabled(self.context_provider.options()) {
            return Ok(None);
        }
        // Fires only where the classification is Missing in this scope and in every outer
        // scope, for the name itself and (for a path) the whole path — see `lookup`.
        let path: Vec<String> = std::iter::once(name.to_string())
            .chain(fields.iter().cloned())
            .collect();
        let free = |s: &DFSchema| {
            lookup(std::slice::from_ref(&path[0]), s).is_missing()
                && lookup(&path, s).is_missing()
                && (fields.is_empty() || !names_relation(name, s))
        };
        if !free(schema) || !planner_context.lateral_alias_shadowing().all(|s| free(s)) {
            return Ok(None);
        }
        // A dotted path starting with the session's catalog or schema name is a relation
        // path, never an alias path.
        let catalog = &self.context_provider.options().catalog;
        if !fields.is_empty()
            && (name == catalog.default_catalog || name == catalog.default_schema)
        {
            return Ok(None);
        }
        let index = match planner_context.lateral_alias(schema, name) {
            None => return Ok(None),
            Some(LateralAlias::Ambiguous) => {
                return plan_err!(
                    "ambiguous reference {name:?}: more than one SELECT alias has this name"
                );
            }
            Some(LateralAlias::Found(index)) => index,
        };
        let expr = match planner_context.lateral_alias_expr(index) {
            Ok(planned) => planned,
            Err(sql) => {
                let sql = sql.clone();
                // The alias sees only the aliases before it, and no lambda parameters
                // of the reference's surroundings.
                let visible = planner_context.set_lateral_alias_visible(schema, index);
                let lambdas = planner_context.take_lambda_parameters();
                let planned = self.sql_expr_to_logical_expr(sql, schema, planner_context);
                planner_context.restore_lambda_parameters(lambdas);
                if let Some(visible) = visible {
                    planner_context.set_lateral_alias_visible(schema, visible);
                }
                let planned = planned?;
                planner_context.set_lateral_alias_planned(index, planned.clone());
                planned
            }
        };
        self.fold_named_fields(expr, fields, schema).map(Some)
    }

    /// `expr` followed by a named struct field access per entry of `fields`, planned by the
    /// expression planners exactly as `expr['f1']['f2']…` is.
    fn fold_named_fields(&self, expr: Expr, fields: &[String], schema: &DFSchema) -> Result<Expr> {
        fields.iter().try_fold(expr, |expr, field| {
            let mut access = RawFieldAccessExpr {
                expr,
                field_access: GetFieldAccess::NamedStructField {
                    name: ScalarValue::from(field.as_str()),
                },
            };
            for planner in self.context_provider.get_expr_planners() {
                match planner.plan_field_access(access, schema)? {
                    PlannerResult::Planned(expr) => return Ok(expr),
                    PlannerResult::Original(original) => access = original,
                }
            }
            not_impl_err!("GetFieldAccess not supported by ExprPlanner: {access:?}")
        })
    }
    // CHOWDER PATCH: lateral column alias (end)

    pub(crate) fn sql_compound_identifier_to_expr(
        &self,
        ids: Vec<Ident>,
        schema: &DFSchema,
        planner_context: &mut PlannerContext,
    ) -> Result<Expr> {
        assert_or_internal_err!(ids.len() >= 2, "Not a compound identifier: {ids:?}");

        let ids_span = Span::union_iter(
            ids.iter()
                .filter_map(|id| Span::try_from_sqlparser_span(id.span)),
        );

        if ids[0].value.starts_with('@') && ids[0].quote_style.is_none() {
            let var_names: Vec<_> = ids
                .into_iter()
                .map(|id| self.ident_normalizer.normalize(id))
                .collect();
            let field = self
                .context_provider
                .get_variable_field(&var_names)
                .or_else(|| {
                    self.context_provider
                        .get_variable_type(&var_names)
                        .map(|ty| ty.into_nullable_field_ref())
                })
                .ok_or_else(|| {
                    exec_datafusion_err!("variable {var_names:?} has no type information")
                })?;
            Ok(Expr::ScalarVariable(field, var_names))
        } else {
            let ids = ids
                .into_iter()
                .map(|id| self.ident_normalizer.normalize(id))
                .collect::<Vec<_>>();

            let search_result = search_dfschema(&ids, schema);
            match search_result {
                // Found matching field with spare identifier(s) for nested field(s) in structure
                Some((field, qualifier, nested_names)) if !nested_names.is_empty() => {
                    // Found matching field with spare identifier(s) for nested field(s) in structure
                    for planner in self.context_provider.get_expr_planners() {
                        if let Ok(planner_result) = planner.plan_compound_identifier(
                            field,
                            qualifier,
                            nested_names,
                        ) {
                            match planner_result {
                                PlannerResult::Planned(expr) => {
                                    return Ok(expr);
                                }
                                PlannerResult::Original(_args) => {}
                            }
                        }
                    }
                    plan_err!("could not parse compound identifier from {ids:?}")
                }
                // Found matching field with no spare identifier(s)
                Some((field, qualifier, _nested_names)) => {
                    let mut column = Column::from((qualifier, field));
                    if self.options.collect_spans
                        && let Some(span) = ids_span
                    {
                        column.spans_mut().add_span(span);
                    }
                    Ok(Expr::Column(column))
                }
                None => {
                    // CHOWDER PATCH: nested outer references (begin)
                    // A path on an outer (correlated or LATERAL) column, at any length: the
                    // outer reference column followed by the same get_field chain a local
                    // struct column gets. Outer columns take precedence over SELECT aliases;
                    // the innermost scope with a match decides. Chowder's fallbacks never
                    // resolve a name that is ambiguous in this scope or in an enclosing scope
                    // searched before a match: those fall through to the stock code below.
                    // Fires only when the path is Missing here and the innermost outer scope
                    // that is not Missing classifies it Unique; Ambiguous anywhere on the way
                    // leaves the stock code below to decide.
                    if crate::chowder::enabled(self.context_provider.options())
                        && lookup(&ids, schema).is_missing()
                    {
                        for outer in planner_context.outer_schemas_iter() {
                            match lookup(&ids, outer) {
                                Lookup::Missing => continue,
                                Lookup::Ambiguous => break,
                                Lookup::Unique(field, qualifier, nested_names) => {
                                    let outer_ref = Expr::OuterReferenceColumn(
                                        Arc::clone(field),
                                        Column::from((qualifier, field)),
                                    );
                                    return self.fold_named_fields(
                                        outer_ref,
                                        nested_names,
                                        schema,
                                    );
                                }
                            }
                        }
                    }
                    // CHOWDER PATCH: nested outer references (end)

                    // CHOWDER PATCH: lateral column alias (begin)
                    // `alias.field…`: no column or relation qualifier named like the first
                    // part exists in this scope or an outer one.
                    if let Some(expr) = self.lateral_alias_fallback(
                            &ids[0],
                            &ids[1..],
                            schema,
                        planner_context,
                    )? {
                        return Ok(expr);
                    }
                    // CHOWDER PATCH: lateral column alias (end)

                    // Return default where use all identifiers to not have a nested field
                    // this len check is because at 5 or more identifiers will have to have a nested field
                    if ids.len() >= 5 {
                        not_impl_err!("compound identifier: {ids:?}")
                    } else {
                        // Check the outer_query_schema and try to find a match
                        for outer in planner_context.outer_schemas_iter() {
                            let search_result = search_dfschema(&ids, outer);
                            let result = match search_result {
                                // Found matching field with spare identifier(s) for nested field(s) in structure
                                Some((field, qualifier, nested_names))
                                    if !nested_names.is_empty() =>
                                {
                                    // TODO: remove this when we have support for nested identifiers for OuterReferenceColumn
                                    not_impl_err!(
                                        "Nested identifiers are not yet supported for OuterReferenceColumn {}",
                                        Column::from((qualifier, field))
                                            .quoted_flat_name()
                                    )
                                }
                                // Found matching field with no spare identifier(s)
                                Some((field, qualifier, _nested_names)) => {
                                    // Found an exact match on a qualified name in the outer plan schema, so this is an outer reference column
                                    Ok(Expr::OuterReferenceColumn(
                                        Arc::clone(field),
                                        Column::from((qualifier, field)),
                                    ))
                                }
                                // Found no matching field, will return a default
                                None => continue,
                            };
                            return result;
                        }
                        // Safe unwrap as column name can never be empty or exceed the bounds
                        let (relation, column_name) =
                            form_identifier(&ids[0..ids.len()]).unwrap();
                        let mut column = Column::new(relation, column_name);
                        if self.options.collect_spans
                            && let Some(span) = ids_span
                        {
                            column.spans_mut().add_span(span);
                        }
                        Ok(Expr::Column(column))
                    }
                }
            }
        }
    }

    pub(super) fn sql_case_identifier_to_expr(
        &self,
        operand: Option<Box<SQLExpr>>,
        conditions: Vec<CaseWhen>,
        else_result: Option<Box<SQLExpr>>,
        schema: &DFSchema,
        planner_context: &mut PlannerContext,
    ) -> Result<Expr> {
        let expr = if let Some(e) = operand {
            Some(Box::new(self.sql_expr_to_logical_expr(
                *e,
                schema,
                planner_context,
            )?))
        } else {
            None
        };
        let when_then_expr = conditions
            .into_iter()
            .map(|e| {
                Ok((
                    Box::new(self.sql_expr_to_logical_expr(
                        e.condition,
                        schema,
                        planner_context,
                    )?),
                    Box::new(self.sql_expr_to_logical_expr(
                        e.result,
                        schema,
                        planner_context,
                    )?),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let else_expr = if let Some(e) = else_result {
            Some(Box::new(self.sql_expr_to_logical_expr(
                *e,
                schema,
                planner_context,
            )?))
        } else {
            None
        };

        Ok(Expr::Case(Case::new(expr, when_then_expr, else_expr)))
    }
}

// (relation, column name)
fn form_identifier(idents: &[String]) -> Result<(Option<TableReference>, &String)> {
    match idents.len() {
        1 => Ok((None, &idents[0])),
        2 => Ok((
            Some(TableReference::Bare {
                table: idents[0].clone().into(),
            }),
            &idents[1],
        )),
        3 => Ok((
            Some(TableReference::Partial {
                schema: idents[0].clone().into(),
                table: idents[1].clone().into(),
            }),
            &idents[2],
        )),
        4 => Ok((
            Some(TableReference::Full {
                catalog: idents[0].clone().into(),
                schema: idents[1].clone().into(),
                table: idents[2].clone().into(),
            }),
            &idents[3],
        )),
        _ => internal_err!("Incorrect number of identifiers: {}", idents.len()),
    }
}

// CHOWDER PATCH: name classification (begin)
/// How DataFusion's own field lookup classifies a name or path in one scope. Every Chowder
/// fallback asks this, never a bare "not found": `search_dfschema` returns `None` for a
/// missing AND for an ambiguous name.
///
/// | This scope | Outer scopes (innermost first) | Bare name / bracket root | Dotted path (any length) |
/// |---|---|---|---|
/// | Unique | — | stock: the local column | stock: the local column (+ fields) |
/// | Ambiguous | — | stock (unchanged) | stock decides (unchanged) |
/// | Missing | first non-Missing is Unique | stock: the outer column | outer column + fields |
/// | Missing | first non-Missing is Ambiguous | stock decides (unchanged) | stock decides (unchanged) |
/// | Missing | all Missing | a visible SELECT alias, else stock error | a visible alias (+ fields) unless a relation is named like the first part, else stock |
///
/// Chowder's code runs only in the Missing rows; Ambiguous anywhere on the way hands the
/// reference to the unpatched stock code.
pub(crate) enum Lookup<'s, 'ids> {
    /// DataFusion resolves one reading: the first in `search_dfschema`'s order.
    Unique(&'s FieldRef, Option<&'s TableReference>, &'ids [String]),
    /// No reading resolves, and DataFusion reports at least one as ambiguous.
    Ambiguous,
    /// No reading resolves or is ambiguous.
    Missing,
}

impl Lookup<'_, '_> {
    pub(crate) fn is_missing(&self) -> bool {
        matches!(self, Lookup::Missing)
    }
}

pub(crate) fn lookup<'s, 'ids>(ids: &'ids [String], schema: &'s DFSchema) -> Lookup<'s, 'ids> {
    let mut ambiguous = false;
    for (qualifier, column, nested) in generate_schema_search_terms(ids) {
        match schema.qualified_field_with_name(qualifier.as_ref(), column) {
            Ok((qualifier, field)) => return Lookup::Unique(field, qualifier, nested),
            Err(datafusion_common::DataFusionError::SchemaError(e, _))
                if matches!(*e, datafusion_common::SchemaError::AmbiguousReference { .. }) =>
            {
                ambiguous = true
            }
            Err(_) => {}
        }
    }
    if ambiguous { Lookup::Ambiguous } else { Lookup::Missing }
}

/// Whether some relation of `schema` has `name` as its table, schema or catalog part.
fn names_relation(name: &str, schema: &DFSchema) -> bool {
    schema.iter().any(|(qualifier, _)| {
        qualifier.is_some_and(|q| {
            q.table() == name || q.schema() == Some(name) || q.catalog() == Some(name)
        })
    })
}
// CHOWDER PATCH: name classification (end)

fn search_dfschema<'ids, 'schema>(
    ids: &'ids [String],
    schema: &'schema DFSchema,
) -> Option<(
    &'schema FieldRef,
    Option<&'schema TableReference>,
    &'ids [String],
)> {
    generate_schema_search_terms(ids).find_map(|(qualifier, column, nested_names)| {
        let qualifier_and_field = schema
            .qualified_field_with_name(qualifier.as_ref(), column)
            .ok();
        qualifier_and_field.map(|(qualifier, field)| (field, qualifier, nested_names))
    })
}

// Possibilities we search with, in order from top to bottom for each len:
//
// len = 2:
// 1. (table.column)
// 2. (column).nested
//
// len = 3:
// 1. (schema.table.column)
// 2. (table.column).nested
// 3. (column).nested1.nested2
//
// len = 4:
// 1. (catalog.schema.table.column)
// 2. (schema.table.column).nested1
// 3. (table.column).nested1.nested2
// 4. (column).nested1.nested2.nested3
//
// len = 5:
// 1. (catalog.schema.table.column).nested
// 2. (schema.table.column).nested1.nested2
// 3. (table.column).nested1.nested2.nested3
// 4. (column).nested1.nested2.nested3.nested4
//
// len > 5:
// 1. (catalog.schema.table.column).nested[.nestedN]+
// 2. (schema.table.column).nested1.nested2[.nestedN]+
// 3. (table.column).nested1.nested2.nested3[.nestedN]+
// 4. (column).nested1.nested2.nested3.nested4[.nestedN]+
fn generate_schema_search_terms(
    ids: &[String],
) -> impl Iterator<Item = (Option<TableReference>, &String, &[String])> {
    // Take at most 4 identifiers to form a Column to search with
    // - 1 for the column name
    // - 0 to 3 for the TableReference
    let bound = ids.len().min(4);
    // Search terms from most specific to least specific
    (0..bound).rev().map(|i| {
        let nested_names_index = i + 1;
        let qualifier_and_column = &ids[0..nested_names_index];
        // Safe unwrap as qualifier_and_column can never be empty or exceed the bounds
        let (relation, column_name) = form_identifier(qualifier_and_column).unwrap();
        (relation, column_name, &ids[nested_names_index..])
    })
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    // testing according to documentation of generate_schema_search_terms function
    // where it ensures generated search terms are in correct order with correct values
    fn test_generate_schema_search_terms() -> Result<()> {
        type ExpectedItem = (
            Option<TableReference>,
            &'static str,
            &'static [&'static str],
        );
        fn assert_vec_eq(
            expected: Vec<ExpectedItem>,
            actual: Vec<(Option<TableReference>, &String, &[String])>,
        ) {
            for (expected, actual) in expected.into_iter().zip(actual) {
                assert_eq!(expected.0, actual.0, "qualifier");
                assert_eq!(expected.1, actual.1, "column name");
                assert_eq!(expected.2, actual.2, "nested names");
            }
        }

        let actual = generate_schema_search_terms(&[]).collect::<Vec<_>>();
        assert!(actual.is_empty());

        let ids = vec!["a".to_string()];
        let actual = generate_schema_search_terms(&ids).collect::<Vec<_>>();
        let expected: Vec<ExpectedItem> = vec![(None, "a", &[])];
        assert_vec_eq(expected, actual);

        let ids = vec!["a".to_string(), "b".to_string()];
        let actual = generate_schema_search_terms(&ids).collect::<Vec<_>>();
        let expected: Vec<ExpectedItem> = vec![
            (Some(TableReference::bare("a")), "b", &[]),
            (None, "a", &["b"]),
        ];
        assert_vec_eq(expected, actual);

        let ids = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let actual = generate_schema_search_terms(&ids).collect::<Vec<_>>();
        let expected: Vec<ExpectedItem> = vec![
            (Some(TableReference::partial("a", "b")), "c", &[]),
            (Some(TableReference::bare("a")), "b", &["c"]),
            (None, "a", &["b", "c"]),
        ];
        assert_vec_eq(expected, actual);

        let ids = vec![
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "d".to_string(),
        ];
        let actual = generate_schema_search_terms(&ids).collect::<Vec<_>>();
        let expected: Vec<ExpectedItem> = vec![
            (Some(TableReference::full("a", "b", "c")), "d", &[]),
            (Some(TableReference::partial("a", "b")), "c", &["d"]),
            (Some(TableReference::bare("a")), "b", &["c", "d"]),
            (None, "a", &["b", "c", "d"]),
        ];
        assert_vec_eq(expected, actual);

        let ids = vec![
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "d".to_string(),
            "e".to_string(),
        ];
        let actual = generate_schema_search_terms(&ids).collect::<Vec<_>>();
        let expected: Vec<ExpectedItem> = vec![
            (Some(TableReference::full("a", "b", "c")), "d", &["e"]),
            (Some(TableReference::partial("a", "b")), "c", &["d", "e"]),
            (Some(TableReference::bare("a")), "b", &["c", "d", "e"]),
            (None, "a", &["b", "c", "d", "e"]),
        ];
        assert_vec_eq(expected, actual);

        let ids = vec![
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "d".to_string(),
            "e".to_string(),
            "f".to_string(),
        ];
        let actual = generate_schema_search_terms(&ids).collect::<Vec<_>>();
        let expected: Vec<ExpectedItem> = vec![
            (Some(TableReference::full("a", "b", "c")), "d", &["e", "f"]),
            (
                Some(TableReference::partial("a", "b")),
                "c",
                &["d", "e", "f"],
            ),
            (Some(TableReference::bare("a")), "b", &["c", "d", "e", "f"]),
            (None, "a", &["b", "c", "d", "e", "f"]),
        ];
        assert_vec_eq(expected, actual);

        Ok(())
    }

    #[test]
    fn test_form_identifier() -> Result<()> {
        let err = form_identifier(&[]).expect_err("empty identifiers didn't fail");
        let expected = "Internal error: Incorrect number of identifiers: 0.\n\
         This issue was likely caused by a bug in DataFusion's code. Please help us to resolve this \
         by filing a bug report in our issue tracker: https://github.com/apache/datafusion/issues";
        assert!(expected.starts_with(&err.strip_backtrace()));

        let ids = vec!["a".to_string()];
        let (qualifier, column) = form_identifier(&ids)?;
        assert_eq!(qualifier, None);
        assert_eq!(column, "a");

        let ids = vec!["a".to_string(), "b".to_string()];
        let (qualifier, column) = form_identifier(&ids)?;
        assert_eq!(qualifier, Some(TableReference::bare("a")));
        assert_eq!(column, "b");

        let ids = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let (qualifier, column) = form_identifier(&ids)?;
        assert_eq!(qualifier, Some(TableReference::partial("a", "b")));
        assert_eq!(column, "c");

        let ids = vec![
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "d".to_string(),
        ];
        let (qualifier, column) = form_identifier(&ids)?;
        assert_eq!(qualifier, Some(TableReference::full("a", "b", "c")));
        assert_eq!(column, "d");

        let err = form_identifier(&[
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "d".to_string(),
            "e".to_string(),
        ])
        .expect_err("too many identifiers didn't fail");
        let expected = "Internal error: Incorrect number of identifiers: 5.\n\
         This issue was likely caused by a bug in DataFusion's code. Please help us to resolve this \
         by filing a bug report in our issue tracker: https://github.com/apache/datafusion/issues";
        assert!(expected.starts_with(&err.strip_backtrace()));

        Ok(())
    }
}
