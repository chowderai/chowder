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

//! Semantic, representation, planning, ownership and complexity contracts for ANY/SOME.

use super::*;

// Count only this implementation's comparator work in unit tests. Production
// uses Arrow directly; the regression gate has no wall-clock timing threshold.
thread_local! { static COMPARISON_COUNT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

pub(super) fn make_comparator(
    left: &dyn Array,
    right: &dyn Array,
    options: SortOptions,
) -> std::result::Result<arrow_ord::ord::DynComparator, arrow::error::ArrowError> {
    let compare = arrow_ord::ord::make_comparator(left, right, options)?;
    Ok(Box::new(move |left, right| {
        COMPARISON_COUNT.with(|count| count.set(count.get() + 1));
        compare(left, right)
    }))
}

use arrow::datatypes::{Field, Schema};
use arrow::record_batch::{RecordBatch, RecordBatchOptions};
use datafusion_common::DFSchema;
use datafusion_expr::execution_props::ExecutionProps;
use datafusion_physical_expr::create_physical_expr;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Debug)]
struct CountedOperand {
    list: bool,
    calls: Arc<AtomicUsize>,
    signature: Signature,
}
// The two test functions are distinguished by operand type. Counters are
// observation state, not function identity.
impl PartialEq for CountedOperand {
    fn eq(&self, other: &Self) -> bool {
        self.list == other.list
    }
}
impl Eq for CountedOperand {}
impl Hash for CountedOperand {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.list.hash(state);
    }
}
impl ScalarUDFImpl for CountedOperand {
    fn name(&self) -> &str {
        if self.list {
            "counted_array"
        } else {
            "counted_needle"
        }
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(if self.list {
            DataType::List(Arc::new(Field::new("item", DataType::Int64, true)))
        } else {
            DataType::Int64
        })
    }
    fn invoke_with_args(&self, _: ScalarFunctionArgs) -> Result<ColumnarValue> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let value = ScalarValue::Int64(Some(1));
        Ok(ColumnarValue::Scalar(if self.list {
            ScalarValue::List(ScalarValue::new_list(&[value], &DataType::Int64, true))
        } else {
            value
        }))
    }
}

#[test]
fn volatile_operands_are_each_evaluated_once() -> Result<()> {
    for op in [
        BinaryOperator::Eq,
        BinaryOperator::NotEq,
        BinaryOperator::Lt,
        BinaryOperator::LtEq,
        BinaryOperator::Gt,
        BinaryOperator::GtEq,
    ] {
        let left_calls = Arc::new(AtomicUsize::new(0));
        let right_calls = Arc::new(AtomicUsize::new(0));
        let operand = |list, calls| {
            ScalarUDF::new_from_impl(CountedOperand {
                list,
                calls,
                signature: Signature::exact(vec![], Volatility::Volatile),
            })
            .call(vec![])
        };
        let logical = plan(
            operand(false, Arc::clone(&left_calls)),
            operand(true, Arc::clone(&right_calls)),
            &op,
        )?;
        let physical = create_physical_expr(&logical, &DFSchema::empty(), &ExecutionProps::new())?;
        let batch = RecordBatch::try_new_with_options(
            Arc::new(Schema::empty()),
            vec![],
            &RecordBatchOptions::new().with_row_count(Some(4)),
        )?;
        let result = physical.evaluate(&batch)?.into_array(4)?;
        let expected = matches!(
            op,
            BinaryOperator::Eq | BinaryOperator::LtEq | BinaryOperator::GtEq
        );
        assert_eq!(result.as_boolean(), &BooleanArray::from(vec![expected; 4]));
        assert_eq!(left_calls.load(Ordering::SeqCst), 1, "needle: {op}");
        assert_eq!(right_calls.load(Ordering::SeqCst), 1, "haystack: {op}");
    }
    Ok(())
}

#[test]
fn sliced_and_fixed_size_lists_use_outer_slots_and_validity() -> Result<()> {
    use arrow::array::{FixedSizeListArray, Int64Array, LargeListArray, ListArray};
    use arrow::buffer::NullBuffer;
    use arrow::datatypes::Int64Type;
    let function = ArrayAny {
        op: Operator::Eq,
        signature: Signature::user_defined(Volatility::Immutable),
    };
    let needle: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), Some(1), None, Some(1)]));
    let rows = vec![
        Some(vec![Some(99), Some(99)]),
        Some(vec![Some(1), None]),
        Some(vec![Some(2), None]),
        Some(vec![Some(1), Some(2)]),
        None,
    ];
    let expected = BooleanArray::from(vec![Some(true), None, None, None]);
    let list = ListArray::from_iter_primitive::<Int64Type, _, _>(rows.clone()).slice(1, 4);
    assert_eq!(function.evaluate(&needle, false, list.iter())?, expected);
    let large = LargeListArray::from_iter_primitive::<Int64Type, _, _>(rows).slice(1, 4);
    assert_eq!(function.evaluate(&needle, false, large.iter())?, expected);
    let fixed = FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Int64, true)),
        2,
        Arc::new(Int64Array::from(vec![
            Some(1),
            None,
            Some(2),
            None,
            Some(1),
            Some(2),
            None,
            None,
        ])),
        Some(NullBuffer::from(vec![true, true, true, false])),
    )?;
    assert_eq!(function.evaluate(&needle, false, fixed.iter())?, expected);
    for array in [Arc::new(list) as ArrayRef, Arc::new(large), Arc::new(fixed)] {
        let actual = invoke(
            &function,
            vec![
                ColumnarValue::Array(Arc::clone(&needle)),
                ColumnarValue::Array(Arc::clone(&array)),
            ],
            4,
        )?
        .into_array(4)?;
        assert_eq!(actual.as_boolean(), &expected);
        let scalar_needle = ScalarValue::Int64(Some(1));
        let actual = invoke(
            &function,
            vec![
                ColumnarValue::Scalar(scalar_needle),
                ColumnarValue::Array(array),
            ],
            4,
        )?
        .into_array(4)?;
        assert_eq!(
            actual.as_boolean(),
            &BooleanArray::from(vec![Some(true), None, Some(true), None])
        );
    }

    Ok(())
}

#[test]
fn logical_null_needles_are_unknown_except_for_empty_sets() -> Result<()> {
    use arrow::array::{Int64Array, NullArray};
    let function = ArrayAny {
        op: Operator::Eq,
        signature: Signature::user_defined(Volatility::Immutable),
    };
    let needle: ArrayRef = Arc::new(NullArray::new(3));
    let rows = vec![
        Some(Arc::new(Int64Array::from(vec![1])) as ArrayRef),
        Some(Arc::new(Int64Array::from(Vec::<i64>::new())) as ArrayRef),
        None,
    ];
    assert_eq!(
        function.evaluate(&needle, false, rows.into_iter())?,
        BooleanArray::from(vec![None, Some(false), None])
    );
    Ok(())
}

#[cfg(feature = "unparser")]
#[test]
fn comparisons_unparse_as_standard_any() -> Result<()> {
    use crate::unparser::{Unparser, dialect::PostgreSqlDialect};
    use datafusion_expr::{col, lit};
    for op in [
        BinaryOperator::Eq,
        BinaryOperator::NotEq,
        BinaryOperator::Lt,
        BinaryOperator::LtEq,
        BinaryOperator::Gt,
        BinaryOperator::GtEq,
    ] {
        let expr = plan(lit(1i64), col("items"), &op)?;
        let sql = Unparser::new(&PostgreSqlDialect {}).expr_to_sql(&expr)?;
        assert_eq!(sql.to_string(), format!("1 {op} ANY(\"items\")"));
    }
    Ok(())
}

#[test]
fn coercion_matches_scalar_comparisons_and_preserves_list_layouts() -> Result<()> {
    use arrow::datatypes::TimeUnit;
    use std::collections::HashMap;
    let pairs = [
        (DataType::Decimal128(10, 1), DataType::Decimal128(10, 2)),
        (DataType::Int64, DataType::Decimal128(10, 2)),
        (DataType::Int64, DataType::UInt64),
        (DataType::Int8, DataType::UInt8),
        (DataType::UInt32, DataType::Decimal128(10, 2)),
        (DataType::Decimal128(38, 1), DataType::Decimal256(40, 2)),
        (
            DataType::Date32,
            DataType::Timestamp(TimeUnit::Nanosecond, None),
        ),
    ];
    for op in [
        Operator::Eq,
        Operator::NotEq,
        Operator::Lt,
        Operator::LtEq,
        Operator::Gt,
        Operator::GtEq,
    ] {
        let function = ArrayAny {
            op,
            signature: Signature::user_defined(Volatility::Immutable),
        };
        for (left, right) in &pairs {
            for (left, right) in [(left, right), (right, left)] {
                let (expected_left, expected_element) =
                    BinaryTypeCoercer::new(left, &op, right).get_input_types()?;
                let metadata = HashMap::from([("source".to_owned(), "coercion-test".to_owned())]);
                let field = Arc::new(
                    Field::new("custom_item", right.clone(), false).with_metadata(metadata),
                );
                let expected_field =
                    Arc::new(field.as_ref().clone().with_data_type(expected_element));
                for (input, expected) in [
                    (
                        DataType::List(Arc::clone(&field)),
                        DataType::List(Arc::clone(&expected_field)),
                    ),
                    (
                        DataType::LargeList(Arc::clone(&field)),
                        DataType::LargeList(Arc::clone(&expected_field)),
                    ),
                    (
                        DataType::ListView(Arc::clone(&field)),
                        DataType::List(Arc::clone(&expected_field)),
                    ),
                    (
                        DataType::LargeListView(Arc::clone(&field)),
                        DataType::LargeList(Arc::clone(&expected_field)),
                    ),
                    (
                        DataType::FixedSizeList(Arc::clone(&field), 3),
                        DataType::FixedSizeList(Arc::clone(&expected_field), 3),
                    ),
                ] {
                    assert_eq!(
                        function.coerce_types(&[left.clone(), input])?,
                        vec![expected_left.clone(), expected]
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn view_normalization_preserves_slices_overlap_and_null_empty_rows() -> Result<()> {
    use arrow::array::{Int64Array, LargeListViewArray, ListViewArray};
    use arrow::buffer::{NullBuffer, ScalarBuffer};
    let function = ArrayAny {
        op: Operator::Eq,
        signature: Signature::user_defined(Volatility::Immutable),
    };
    let field = Arc::new(Field::new("item", DataType::Int64, true));
    let values: ArrayRef = Arc::new(Int64Array::from(vec![Some(99), Some(1), None, Some(2)]));
    let offsets = vec![1, 3, 1, 0, 3, 1];
    let sizes = vec![2, 1, 2, 0, 1, 2];
    let nulls = Some(NullBuffer::from(vec![true, true, true, true, false, true]));
    let small: ArrayRef = Arc::new(
        ListViewArray::try_new(
            Arc::clone(&field),
            ScalarBuffer::from(offsets.clone()),
            ScalarBuffer::from(sizes.clone()),
            Arc::clone(&values),
            nulls.clone(),
        )?
        .slice(1, 5),
    );
    let large: ArrayRef = Arc::new(
        LargeListViewArray::try_new(
            field,
            ScalarBuffer::from(offsets.into_iter().map(i64::from).collect::<Vec<_>>()),
            ScalarBuffer::from(sizes.into_iter().map(i64::from).collect::<Vec<_>>()),
            values,
            nulls,
        )?
        .slice(1, 5),
    );
    let needle: ArrayRef = Arc::new(Int64Array::from(vec![
        Some(1),
        Some(1),
        None,
        Some(1),
        Some(1),
    ]));
    let expected = BooleanArray::from(vec![Some(false), Some(true), Some(false), None, Some(true)]);
    for view in [small, large] {
        let types = function.coerce_types(&[DataType::Int64, view.data_type().clone()])?;
        let normalized = arrow::compute::cast(&view, &types[1])?;
        let actual = match normalized.data_type() {
            DataType::List(_) => {
                function.evaluate(&needle, false, normalized.as_list::<i32>().iter())?
            }
            DataType::LargeList(_) => {
                function.evaluate(&needle, false, normalized.as_list::<i64>().iter())?
            }
            other => panic!("view was not normalized: {other}"),
        };
        assert_eq!(actual, expected);
    }
    Ok(())
}

fn invoke(function: &ArrayAny, args: Vec<ColumnarValue>, rows: usize) -> Result<ColumnarValue> {
    use datafusion_common::config::ConfigOptions;
    let arg_fields = args
        .iter()
        .map(|arg| Arc::new(Field::new("arg", arg.data_type(), true)))
        .collect();
    function.invoke_with_args(ScalarFunctionArgs {
        args,
        arg_fields,
        number_rows: rows,
        return_field: Arc::new(Field::new("result", DataType::Boolean, true)),
        config_options: Arc::new(ConfigOptions::default()),
    })
}

#[test]
fn scalar_candidate_storage_is_shared_at_batch_scale() -> Result<()> {
    use arrow::array::Int64Array;
    let function = ArrayAny {
        op: Operator::Eq,
        signature: Signature::user_defined(Volatility::Immutable),
    };
    let needle: ArrayRef = Arc::new(Int64Array::from_iter_values(10000..18192));
    let values = (1..2049)
        .map(|value| ScalarValue::Int64(Some(value)))
        .collect::<Vec<_>>();
    let list: ArrayRef = ScalarValue::new_list(&values, &DataType::Int64, true);
    let field = Arc::new(Field::new("item", DataType::Int64, true));
    for dtype in [
        DataType::List(Arc::clone(&field)),
        DataType::LargeList(Arc::clone(&field)),
        DataType::FixedSizeList(field, 2048),
    ] {
        let source = arrow::compute::cast(&list, &dtype)?;
        let scalar = ScalarValue::try_from_array(&source, 0)?;
        let original = scalar.to_array()?;
        let args = vec![
            ColumnarValue::Array(Arc::clone(&needle)),
            ColumnarValue::Scalar(scalar),
        ];
        let prepared = AnyOperands::new(&args)?;
        assert_eq!(prepared.rows, 8192);
        assert_eq!(prepared.haystack.len(), 1);
        assert!(
            Arc::ptr_eq(&prepared.haystack, &original),
            "scalar candidate storage was copied"
        );
        assert!(Arc::ptr_eq(&prepared.needle, &needle));
        assert!(
            prepared.haystack.get_buffer_memory_size() < 65536,
            "candidate storage must be independent of the 8192-row batch"
        );
        let actual = invoke(&function, args, 8192)?.into_array(8192)?;
        assert_eq!(actual.as_boolean(), &BooleanArray::from(vec![false; 8192]));
    }
    Ok(())
}

#[test]
fn scalar_and_column_shapes_preserve_null_empty_and_zero_row_results() -> Result<()> {
    use arrow::array::{Int64Array, ListArray};
    use arrow::datatypes::Int64Type;
    let function = ArrayAny {
        op: Operator::Eq,
        signature: Signature::user_defined(Volatility::Immutable),
    };
    let haystack: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(vec![
        None,
        Some(vec![]),
        Some(vec![Some(1)]),
        Some(vec![Some(2), None]),
    ]));
    let actual = invoke(
        &function,
        vec![
            ColumnarValue::Scalar(ScalarValue::Int64(Some(1))),
            ColumnarValue::Array(Arc::clone(&haystack)),
        ],
        4,
    )?
    .into_array(4)?;
    assert_eq!(
        actual.as_boolean(),
        &BooleanArray::from(vec![None, Some(false), Some(true), None])
    );
    let null_needle = invoke(
        &function,
        vec![
            ColumnarValue::Scalar(ScalarValue::Int64(None)),
            ColumnarValue::Array(Arc::clone(&haystack)),
        ],
        4,
    )?
    .into_array(4)?;
    assert_eq!(
        null_needle.as_boolean(),
        &BooleanArray::from(vec![None, Some(false), None, None])
    );
    let null_set = invoke(
        &function,
        vec![
            ColumnarValue::Array(Arc::new(Int64Array::from(vec![1, 2, 3, 4]))),
            ColumnarValue::Scalar(ScalarValue::Null),
        ],
        4,
    )?
    .into_array(4)?;
    assert_eq!(null_set.as_boolean(), &BooleanArray::new_null(4));
    let scalar = ScalarValue::List(ScalarValue::new_list(
        &[ScalarValue::Int64(Some(1))],
        &DataType::Int64,
        true,
    ));
    let both = invoke(
        &function,
        vec![
            ColumnarValue::Scalar(ScalarValue::Int64(Some(1))),
            ColumnarValue::Scalar(scalar.clone()),
        ],
        4,
    )?;
    assert!(matches!(
        both,
        ColumnarValue::Scalar(ScalarValue::Boolean(Some(true)))
    ));
    for args in [
        vec![
            ColumnarValue::Array(Arc::new(Int64Array::from(Vec::<i64>::new()))),
            ColumnarValue::Scalar(scalar),
        ],
        vec![
            ColumnarValue::Scalar(ScalarValue::Int64(Some(1))),
            ColumnarValue::Array(haystack.slice(0, 0)),
        ],
    ] {
        assert_eq!(invoke(&function, args, 0)?.into_array(0)?.len(), 0);
    }
    let error = AnyOperands::new(&[
        ColumnarValue::Array(Arc::new(Int64Array::from(vec![1, 2]))),
        ColumnarValue::Array(haystack.slice(0, 1)),
    ])
    .err()
    .expect("mismatched columns must be rejected");
    assert!(error.to_string().contains("column lengths differ"));
    Ok(())
}

#[test]
fn constant_plans_use_native_membership_or_bounded_candidates() -> Result<()> {
    use arrow::array::Int64Array;
    use datafusion_common::utils::SingleRowListArrayBuilder;
    use datafusion_expr::{col, lit};
    let values: ArrayRef = Arc::new(Int64Array::from_iter((0..2048).map(Some).chain([None])));
    let scalar = SingleRowListArrayBuilder::new(values).build_list_scalar();
    let context = SimplifyContext::builder().build();
    for op in [
        Operator::Eq,
        Operator::NotEq,
        Operator::Lt,
        Operator::LtEq,
        Operator::Gt,
        Operator::GtEq,
    ] {
        let function = ArrayAny {
            op,
            signature: Signature::user_defined(Volatility::Immutable),
        };
        let result = function.simplify(vec![col("needle"), lit(scalar.clone())], &context)?;
        match (op, result) {
            (Operator::Eq, ExprSimplifyResult::Simplified(Expr::InList(list))) => {
                assert_eq!(list.list.len(), 2049);
                assert_eq!(*list.expr, col("needle"));
            }
            (_, ExprSimplifyResult::Simplified(Expr::ScalarFunction(call))) => {
                assert_eq!(call.args[0], col("needle"));
                let Expr::Literal(scalar, _) = &call.args[1] else {
                    panic!("expected prepared bounds")
                };
                let candidates = candidate_values(&scalar.to_array()?)?.expect("non-null set");
                assert!(candidates.len() <= if op == Operator::NotEq { 3 } else { 2 });
                assert_eq!(candidates.logical_null_count(), 1);
            }
            other => panic!("constant set did not receive a prepared strategy: {other:?}"),
        }
    }
    let counter = Arc::new(AtomicUsize::new(0));
    let needle = ScalarUDF::new_from_impl(CountedOperand {
        list: false,
        calls: counter,
        signature: Signature::exact(vec![], Volatility::Volatile),
    })
    .call(vec![]);
    let function = ArrayAny {
        op: Operator::Eq,
        signature: Signature::user_defined(Volatility::Immutable),
    };
    assert!(
        matches!(
            function.simplify(vec![needle, lit(scalar)], &context)?,
            ExprSimplifyResult::Original(_)
        ),
        "volatile needles must retain the single-evaluation boundary"
    );
    Ok(())
}

#[test]
fn primitive_column_sets_keep_vector_execution() -> Result<()> {
    use arrow::array::{Int64Array, ListArray};
    use arrow::datatypes::Int64Type;
    let rows = 8192;
    let candidates: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(
        (0..rows).map(|_| Some((0..128).map(Some))),
    ));
    for op in [
        Operator::Eq,
        Operator::NotEq,
        Operator::Lt,
        Operator::LtEq,
        Operator::Gt,
        Operator::GtEq,
    ] {
        let function = ArrayAny {
            op,
            signature: Signature::user_defined(Volatility::Immutable),
        };
        for needle in [
            ColumnarValue::Scalar(ScalarValue::Int64(Some(999))),
            ColumnarValue::Array(Arc::new(Int64Array::from(vec![999; rows]))),
        ] {
            COMPARISON_COUNT.with(|count| count.set(0));
            let actual = invoke(
                &function,
                vec![needle, ColumnarValue::Array(Arc::clone(&candidates))],
                rows,
            )?
            .into_array(rows)?;
            let expected = matches!(op, Operator::NotEq | Operator::Gt | Operator::GtEq);
            assert_eq!(
                actual.as_boolean(),
                &BooleanArray::from(vec![expected; rows])
            );
            assert_eq!(
                COMPARISON_COUNT.with(|count| count.get()),
                0,
                "primitive columns must retain typed vector kernels: {op}"
            );
        }
    }
    Ok(())
}

fn assert_prepared_paths(values: ArrayRef) -> Result<()> {
    use datafusion_common::utils::SingleRowListArrayBuilder;
    use datafusion_expr::{col, lit};
    // Include hits, misses, duplicates, nulls and empty sets. The unchanged
    // row-varying kernel is the differential reference for both optimized paths.
    let nulls = values.logical_nulls();
    let valid = (0..values.len())
        .filter(|&i| nulls.as_ref().is_none_or(|n| n.is_valid(i)))
        .collect::<Vec<_>>();
    let null = (0..values.len()).find(|&i| nulls.as_ref().is_some_and(|n| n.is_null(i)));
    let mut selections = vec![vec![], (0..values.len()).collect::<Vec<_>>()];
    if let Some(&first) = valid.first() {
        selections.push(vec![first, first]);
        if let Some(null) = null {
            selections.push(vec![first, null]);
        }
    }
    if let Some(null) = null {
        selections.push(vec![null]);
    }
    for indices in selections {
        let candidates = arrow::compute::take(
            &values,
            &arrow::array::UInt64Array::from(
                indices.into_iter().map(|i| i as u64).collect::<Vec<_>>(),
            ),
            None,
        )?;
        let scalar = SingleRowListArrayBuilder::new(Arc::clone(&candidates)).build_list_scalar();
        for op in [
            Operator::Eq,
            Operator::NotEq,
            Operator::Lt,
            Operator::LtEq,
            Operator::Gt,
            Operator::GtEq,
        ] {
            let function = ArrayAny {
                op,
                signature: Signature::user_defined(Volatility::Immutable),
            };
            let expected = function.evaluate(
                &values,
                false,
                std::iter::repeat_n(Some(Arc::clone(&candidates)), values.len()),
            )?;
            let actual = invoke(
                &function,
                vec![
                    ColumnarValue::Array(Arc::clone(&values)),
                    ColumnarValue::Scalar(scalar.clone()),
                ],
                values.len(),
            )?
            .into_array(values.len())?;
            assert_eq!(
                actual.as_boolean(),
                &expected,
                "runtime scalar: {} {op}",
                values.data_type()
            );
            // Exercise physical column sets independently of scalar preparation.
            // The total-comparator row scan above remains the semantic oracle.
            let column = scalar.to_array_of_size(values.len())?;
            let actual_column = invoke(
                &function,
                vec![
                    ColumnarValue::Array(Arc::clone(&values)),
                    ColumnarValue::Array(Arc::clone(&column)),
                ],
                values.len(),
            )?
            .into_array(values.len())?;
            assert_eq!(
                actual_column.as_boolean(),
                &expected,
                "column set: {} {op}",
                values.data_type()
            );
            for row in 0..values.len() {
                let scalar_needle = ScalarValue::try_from_array(&values, row)?;
                let needle_array = scalar_needle.to_array()?;
                let expected_scalar = function.evaluate(
                    &needle_array,
                    true,
                    std::iter::repeat_n(Some(Arc::clone(&candidates)), values.len()),
                )?;
                let actual_scalar = invoke(
                    &function,
                    vec![
                        ColumnarValue::Scalar(scalar_needle),
                        ColumnarValue::Array(Arc::clone(&column)),
                    ],
                    values.len(),
                )?
                .into_array(values.len())?;
                assert_eq!(
                    actual_scalar.as_boolean(),
                    &expected_scalar,
                    "scalar needle/column set: {} {op}",
                    values.data_type()
                );
            }
            let args = vec![col("needle"), lit(scalar.clone())];
            let expression = match function.simplify(args, &SimplifyContext::builder().build())? {
                ExprSimplifyResult::Simplified(expr) => expr,
                ExprSimplifyResult::Original(args) => ScalarUDF::new_from_impl(function).call(args),
            };
            let schema = Arc::new(Schema::new(vec![Field::new(
                "needle",
                values.data_type().clone(),
                true,
            )]));
            let physical = create_physical_expr(
                &expression,
                &DFSchema::try_from(schema.as_ref().clone())?,
                &ExecutionProps::new(),
            )?;
            let batch = RecordBatch::try_new(schema, vec![Arc::clone(&values)])?;
            let literal = physical.evaluate(&batch)?.into_array(values.len())?;
            assert_eq!(
                literal.as_boolean(),
                &expected,
                "literal prepared: {} {op}",
                values.data_type()
            );
        }
    }
    Ok(())
}

#[test]
fn prepared_scalar_and_literal_paths_match_row_kernel_across_types() -> Result<()> {
    use arrow::array::*;
    use arrow::buffer::{NullBuffer, ScalarBuffer};
    use arrow::datatypes::{Int8Type, Int32Type, Int64Type, UnionFields};
    let integers: ArrayRef = Arc::new(Int64Array::from(vec![
        Some(-1),
        Some(0),
        None,
        Some(1),
        Some(2),
        Some(42),
    ]));
    assert_prepared_paths(Arc::clone(&integers))?;
    assert_prepared_paths(Arc::new(Float64Array::from(vec![
        Some(-0.0),
        Some(0.0),
        None,
        Some(f64::NAN),
        Some(f64::from_bits(0x7ff8000000000001)),
        Some(f64::INFINITY),
        Some(f64::NEG_INFINITY),
    ])))?;
    let strings: ArrayRef = Arc::new(StringArray::from(vec![
        Some(""),
        Some("a"),
        None,
        Some("b"),
        Some("a"),
        Some("z"),
    ]));
    for dtype in [DataType::Utf8, DataType::LargeUtf8, DataType::Utf8View] {
        assert_prepared_paths(arrow::compute::cast(&strings, &dtype)?)?;
    }
    assert_prepared_paths(Arc::new(
        Decimal128Array::from(vec![Some(-123), Some(0), None, Some(123), Some(456)])
            .with_precision_and_scale(10, 2)?,
    ))?;
    assert_prepared_paths(Arc::new(
        TimestampNanosecondArray::from(vec![Some(-1), Some(0), None, Some(1), Some(1000)])
            .with_timezone("UTC"),
    ))?;
    let fields = vec![
        Arc::new(Field::new("number", DataType::Int64, true)),
        Arc::new(Field::new("text", DataType::Utf8, true)),
    ];
    assert_prepared_paths(Arc::new(StructArray::new(
        fields.into(),
        vec![integers, strings],
        Some(NullBuffer::from(vec![true, true, true, false, true, true])),
    )))?;
    let lists: ArrayRef = Arc::new(ListArray::from_iter_primitive::<Int64Type, _, _>(vec![
        Some(vec![]),
        None,
        Some(vec![Some(1), None]),
        Some(vec![Some(2)]),
        Some(vec![Some(1), None]),
    ]));
    let field = Arc::new(Field::new("item", DataType::Int64, true));
    for dtype in [
        DataType::List(Arc::clone(&field)),
        DataType::LargeList(Arc::clone(&field)),
        DataType::ListView(Arc::clone(&field)),
        DataType::LargeListView(field),
    ] {
        assert_prepared_paths(arrow::compute::cast(&lists, &dtype)?)?;
    }
    assert_prepared_paths(Arc::new(DictionaryArray::<Int8Type>::try_new(
        Int8Array::from(vec![Some(0), Some(1), Some(2), None, Some(0), Some(2)]),
        Arc::new(StringArray::from(vec![Some("a"), None, Some("b")])),
    )?))?;
    assert_prepared_paths(Arc::new(RunArray::<Int32Type>::try_new(
        &Int32Array::from(vec![2, 3, 5, 6]),
        &Int64Array::from(vec![Some(1), None, Some(2), Some(1)]),
    )?))?;
    let mut map = MapBuilder::new(None, StringBuilder::new(), Int64Builder::new());
    map.append(true)?;
    map.keys().append_value("a");
    map.values().append_value(1);
    map.append(true)?;
    map.append(false)?;
    map.keys().append_value("a");
    map.values().append_null();
    map.append(true)?;
    map.keys().append_value("b");
    map.values().append_value(2);
    map.append(true)?;
    assert_prepared_paths(Arc::new(map.finish()))?;
    let fields = UnionFields::try_new(
        [0, 1],
        [
            Field::new("number", DataType::Int64, true),
            Field::new("text", DataType::Utf8, true),
        ],
    )?;
    assert_prepared_paths(Arc::new(UnionArray::try_new(
        fields,
        ScalarBuffer::from(vec![0, 1, 0, 1, 0, 1]),
        Some(ScalarBuffer::from(vec![0, 0, 1, 1, 2, 2])),
        vec![
            Arc::new(Int64Array::from(vec![Some(1), None, Some(2)])),
            Arc::new(StringArray::from(vec![Some("a"), Some("b"), None])),
        ],
    )?))?;
    Ok(())
}

#[test]
fn runtime_scalar_preparation_has_linear_comparison_work() -> Result<()> {
    use arrow::array::Int64Array;
    use datafusion_common::utils::SingleRowListArrayBuilder;
    let rows = 8192;
    for size in [128, 2048, 8192] {
        for op in [
            Operator::Eq,
            Operator::NotEq,
            Operator::Lt,
            Operator::LtEq,
            Operator::Gt,
            Operator::GtEq,
        ] {
            let value = match op {
                Operator::Gt | Operator::GtEq => -1000000,
                Operator::NotEq => 1,
                _ => 1000000,
            };
            let needle: ArrayRef = Arc::new(Int64Array::from(vec![value; rows]));
            let candidates: ArrayRef = Arc::new(if op == Operator::NotEq {
                Int64Array::from(vec![1; size])
            } else {
                Int64Array::from_iter_values(1..=size as i64)
            });
            let scalar = SingleRowListArrayBuilder::new(candidates).build_list_scalar();
            let function = ArrayAny {
                op,
                signature: Signature::user_defined(Volatility::Immutable),
            };
            COMPARISON_COUNT.with(|count| count.set(0));
            let actual = invoke(
                &function,
                vec![ColumnarValue::Array(needle), ColumnarValue::Scalar(scalar)],
                rows,
            )?
            .into_array(rows)?;
            let comparisons = COMPARISON_COUNT.with(|count| count.get());
            assert_eq!(actual.as_boolean(), &BooleanArray::from(vec![false; rows]));
            assert!(
                comparisons <= 4 * (size + rows),
                "{op}: {comparisons} comparisons for {rows} rows and {size} candidates; preparation must not move inside the row loop"
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "manual prepared-strategy timing probe; no timing-based CI assertions"]
fn scalar_preparation_scaling_probe() -> Result<()> {
    use arrow::array::Int64Array;
    use datafusion_common::utils::SingleRowListArrayBuilder;
    use datafusion_expr::{col, lit};
    use std::time::Instant;
    println!("operator,candidates,phase,median_ms");
    for size in [128, 2048, 32768] {
        for op in [
            Operator::Eq,
            Operator::NotEq,
            Operator::Lt,
            Operator::LtEq,
            Operator::Gt,
            Operator::GtEq,
        ] {
            let value = match op {
                Operator::Gt | Operator::GtEq => -1000000,
                Operator::NotEq => 1,
                _ => 1000000,
            };
            let needle: ArrayRef = Arc::new(Int64Array::from(vec![value; 8192]));
            let candidates: ArrayRef = Arc::new(if op == Operator::NotEq {
                Int64Array::from(vec![1; size])
            } else {
                Int64Array::from_iter_values(1..=size as i64)
            });
            let scalar = SingleRowListArrayBuilder::new(candidates).build_list_scalar();
            let function = ArrayAny {
                op,
                signature: Signature::user_defined(Volatility::Immutable),
            };
            let args = vec![
                ColumnarValue::Array(Arc::clone(&needle)),
                ColumnarValue::Scalar(scalar.clone()),
            ];
            let mut samples = Vec::new();
            for _ in 0..7 {
                let start = Instant::now();
                let actual = invoke(&function, args.clone(), 8192)?.into_array(8192)?;
                samples.push(start.elapsed().as_secs_f64() * 1000.0);
                assert_eq!(actual.as_boolean().true_count(), 0);
                assert_eq!(actual.null_count(), 0);
            }
            samples.sort_by(f64::total_cmp);
            println!("{op},{size},runtime_scalar,{:.4}", samples[3]);
            let expression = match function.simplify(
                vec![col("needle"), lit(scalar)],
                &SimplifyContext::builder().build(),
            )? {
                ExprSimplifyResult::Simplified(expr) => expr,
                ExprSimplifyResult::Original(args) => ScalarUDF::new_from_impl(function).call(args),
            };
            let schema = Arc::new(Schema::new(vec![Field::new(
                "needle",
                DataType::Int64,
                true,
            )]));
            let physical = create_physical_expr(
                &expression,
                &DFSchema::try_from(schema.as_ref().clone())?,
                &ExecutionProps::new(),
            )?;
            let batch = RecordBatch::try_new(schema, vec![needle])?;
            samples.clear();
            for _ in 0..7 {
                let start = Instant::now();
                let actual = physical.evaluate(&batch)?.into_array(8192)?;
                samples.push(start.elapsed().as_secs_f64() * 1000.0);
                assert_eq!(actual.as_boolean().true_count(), 0);
                assert_eq!(actual.null_count(), 0);
            }
            samples.sort_by(f64::total_cmp);
            println!("{op},{size},literal_physical,{:.4}", samples[3]);
        }
    }
    Ok(())
}
