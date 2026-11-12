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

//! CHOWDER PATCH: strict ANY/SOME null semantics.
//!
//! A scalar function evaluates each operand once. Outer offsets and validity,
//! rather than recursive cardinality or equality against NULL, define the set.

use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, BooleanArray};
use arrow::compute::SortOptions;
use arrow::datatypes::DataType;
#[cfg(not(test))]
use arrow_ord::ord::make_comparator;

#[cfg(test)]
use tests::make_comparator;

use datafusion_common::hash_utils::{RandomState, with_hashes};
use datafusion_common::{HashMap, Result, ScalarValue, internal_err, plan_err};
use datafusion_expr::binary::BinaryTypeCoercer;
use datafusion_expr::simplify::{ExprSimplifyResult, SimplifyContext};
use datafusion_expr::{
    ColumnarValue, Expr, Operator, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature,
    Volatility,
};
use sqlparser::ast::BinaryOperator;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct ArrayAny {
    pub(crate) op: Operator,
    signature: Signature,
}

pub(super) fn plan(left: Expr, right: Expr, op: &BinaryOperator) -> Result<Expr> {
    let op = match op {
        BinaryOperator::Eq => Operator::Eq,
        BinaryOperator::NotEq => Operator::NotEq,
        BinaryOperator::Lt => Operator::Lt,
        BinaryOperator::LtEq => Operator::LtEq,
        BinaryOperator::Gt => Operator::Gt,
        BinaryOperator::GtEq => Operator::GtEq,
        _ => return plan_err!("Unsupported AnyOp: '{op}'"),
    };
    Ok(ScalarUDF::new_from_impl(ArrayAny {
        op,
        signature: Signature::user_defined(Volatility::Immutable),
    })
    .call(vec![left, right]))
}

impl ScalarUDFImpl for ArrayAny {
    fn name(&self) -> &str {
        match self.op {
            Operator::Eq => "__chowder_any_eq",
            Operator::NotEq => "__chowder_any_ne",
            Operator::Lt => "__chowder_any_lt",
            Operator::LtEq => "__chowder_any_le",
            Operator::Gt => "__chowder_any_gt",
            Operator::GtEq => "__chowder_any_ge",
            _ => unreachable!("validated comparison operator"),
        }
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _: &[DataType]) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn coerce_types(&self, arg_types: &[DataType]) -> Result<Vec<DataType>> {
        let [needle, haystack] = arg_types else {
            return plan_err!("ANY requires two operands");
        };
        let field = match haystack {
            DataType::List(field)
            | DataType::ListView(field)
            | DataType::LargeList(field)
            | DataType::LargeListView(field)
            | DataType::FixedSizeList(field, _) => field,
            // A NULL set has no element type and always yields unknown.
            DataType::Null => return Ok(arg_types.to_vec()),
            _ => return plan_err!("ANY requires a list, got {haystack}"),
        };
        // Use exactly the scalar comparison rules, including decimal scale and
        // precision, signed/unsigned promotion, and recursive nested coercion.
        // Array-construction coercion is a different contract and rejects valid
        // comparisons. Normalize view layouts to offset lists; otherwise preserve
        // the outer layout and field metadata while casting the list once.
        let (needle, element) =
            BinaryTypeCoercer::new(needle, &self.op, field.data_type()).get_input_types()?;
        let field = Arc::new(field.as_ref().clone().with_data_type(element));
        let haystack = match haystack {
            DataType::List(_) | DataType::ListView(_) => DataType::List(field),
            DataType::LargeList(_) | DataType::LargeListView(_) => DataType::LargeList(field),
            DataType::FixedSizeList(_, size) => DataType::FixedSizeList(field, *size),
            _ => unreachable!("validated list type"),
        };
        Ok(vec![needle, haystack])
    }

    fn simplify(&self, args: Vec<Expr>, _: &SimplifyContext) -> Result<ExprSimplifyResult> {
        let [needle, haystack] = args.as_slice() else {
            return internal_err!("ANY requires two operands");
        };
        let Expr::Literal(scalar, _) = haystack else {
            return Ok(ExprSimplifyResult::Original(args));
        };
        let Some(values) = candidate_values(&scalar.to_array()?)? else {
            return Ok(ExprSimplifyResult::Original(args));
        };
        // Keep NULL and empty sets in the kernel: an empty set is FALSE even
        // for a NULL needle. Only immutable literal candidates are rewritten.
        if values.is_empty() {
            return Ok(ExprSimplifyResult::Original(args));
        }
        if self.op == Operator::Eq && needle.is_volatile() {
            // Keep the call boundary: downstream IN-list/CASE simplification
            // can duplicate a volatile needle. The runtime set path is prepared
            // once per batch and still evaluates the operand only once.
            return Ok(ExprSimplifyResult::Original(args));
        }
        if self.op == Operator::Eq
            && values
                .logical_nulls()
                .is_some_and(|nulls| nulls.null_count() != values.null_count())
        {
            // Native IN-list candidate null accounting uses physical nulls.
            // Encoded logical nulls must retain our prepared runtime semantics.
            return Ok(ExprSimplifyResult::Original(args));
        }
        if self.op == Operator::Eq {
            // Preserve DataFusion's native prepared set/filter strategy rather
            // than hiding constant membership behind a generic scalar function.
            let list = (0..values.len())
                .map(|index| ScalarValue::try_from_array(&values, index).map(datafusion_expr::lit))
                .collect::<Result<Vec<_>>>()?;
            return Ok(ExprSimplifyResult::Simplified(datafusion_expr::in_list(
                needle.clone(),
                list,
                false,
            )));
        }
        let Some(bounds) = CandidateBounds::new(&values)? else {
            return Ok(ExprSimplifyResult::Original(args));
        };
        let indices = bounds.indices(self.op);
        if indices.len() >= values.len() {
            return Ok(ExprSimplifyResult::Original(args));
        }
        // Constant range predicates need only their decisive bound(s) and one
        // NULL marker. This work happens once during simplification, not per row.
        let selected = arrow::compute::take(
            &values,
            &arrow::array::UInt64Array::from(
                indices
                    .into_iter()
                    .map(|index| index as u64)
                    .collect::<Vec<_>>(),
            ),
            None,
        )?;
        let reduced =
            datafusion_common::utils::SingleRowListArrayBuilder::new(selected).build_list_scalar();
        Ok(ExprSimplifyResult::Simplified(
            ScalarUDF::new_from_impl(self.clone())
                .call(vec![needle.clone(), datafusion_expr::lit(reduced)]),
        ))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let operands = AnyOperands::new(&args.args)?;
        let needle = &operands.needle;
        let haystack = &operands.haystack;
        let result = if operands.haystack_scalar {
            self.evaluate_scalar(&operands, candidate_values(haystack)?)?
        } else if let Some(result) = self.evaluate_vector_column(&operands, &args)? {
            result
        } else {
            // Nested/encoded columns retain Arrow's total-comparator semantics.
            match haystack.data_type() {
                DataType::Null => BooleanArray::new_null(operands.rows),
                DataType::List(_) => self.evaluate(
                    needle,
                    operands.needle_scalar,
                    haystack.as_list::<i32>().iter(),
                )?,
                DataType::LargeList(_) => self.evaluate(
                    needle,
                    operands.needle_scalar,
                    haystack.as_list::<i64>().iter(),
                )?,
                DataType::FixedSizeList(_, _) => self.evaluate(
                    needle,
                    operands.needle_scalar,
                    haystack.as_fixed_size_list().iter(),
                )?,
                _ => return internal_err!("ANY requires a list, got {}", haystack.data_type()),
            }
        };
        if operands.scalar_result {
            Ok(ColumnarValue::Scalar(ScalarValue::try_from_array(
                &result, 0,
            )?))
        } else {
            Ok(ColumnarValue::Array(Arc::new(result)))
        }
    }
}

/// Physical storage stays independent of logical batch length: scalar operands
/// retain one row, and the evaluator broadcasts only their row index.
struct AnyOperands {
    needle: ArrayRef,
    haystack: ArrayRef,
    rows: usize,
    needle_scalar: bool,
    haystack_scalar: bool,
    scalar_result: bool,
}

impl AnyOperands {
    fn new(args: &[ColumnarValue]) -> Result<Self> {
        let [needle, haystack] = args else {
            return internal_err!("ANY requires two operands");
        };
        let rows = match (needle, haystack) {
            (ColumnarValue::Array(left), ColumnarValue::Array(right)) => {
                if left.len() != right.len() {
                    return internal_err!(
                        "ANY operand column lengths differ: {} and {}",
                        left.len(),
                        right.len()
                    );
                }
                left.len()
            }
            (ColumnarValue::Array(array), _) | (_, ColumnarValue::Array(array)) => array.len(),
            _ => 1,
        };
        let needle_scalar = matches!(needle, ColumnarValue::Scalar(_));
        let haystack_scalar = matches!(haystack, ColumnarValue::Scalar(_));
        Ok(Self {
            needle: needle.to_array(1)?,
            haystack: haystack.to_array(1)?,
            rows,
            needle_scalar,
            haystack_scalar,
            scalar_result: needle_scalar && haystack_scalar,
        })
    }
}

/// Extract one shared candidate array without broadcasting its contents.
fn candidate_values(haystack: &ArrayRef) -> Result<Option<ArrayRef>> {
    if haystack.len() != 1 {
        return internal_err!("ANY scalar candidate set must have one physical row");
    }
    if haystack
        .logical_nulls()
        .is_some_and(|nulls| nulls.is_null(0))
    {
        return Ok(None);
    }
    Ok(Some(match haystack.data_type() {
        DataType::List(_) => haystack.as_list::<i32>().value(0),
        DataType::LargeList(_) => haystack.as_list::<i64>().value(0),
        DataType::FixedSizeList(_, _) => haystack.as_fixed_size_list().value(0),
        DataType::ListView(_) => haystack.as_list_view::<i32>().value(0),
        DataType::LargeListView(_) => haystack.as_list_view::<i64>().value(0),
        _ => return internal_err!("ANY requires a list, got {}", haystack.data_type()),
    }))
}

/// A single scan prepares all non-equality comparisons on a scalar set.
struct CandidateBounds {
    min: usize,
    max: usize,
    first_null: Option<usize>,
}

impl CandidateBounds {
    fn new(values: &ArrayRef) -> Result<Option<Self>> {
        let nulls = values.logical_nulls();
        let first_null = nulls
            .as_ref()
            .and_then(|nulls| (0..values.len()).find(|&i| nulls.is_null(i)));
        let mut valid =
            (0..values.len()).filter(|&i| nulls.as_ref().is_none_or(|nulls| nulls.is_valid(i)));
        let Some(first) = valid.next() else {
            return Ok(None);
        };
        let compare = make_comparator(values, values, SortOptions::default())?;
        let mut bounds = Self {
            min: first,
            max: first,
            first_null,
        };
        for index in valid {
            if compare(index, bounds.min).is_lt() {
                bounds.min = index;
            }
            if compare(index, bounds.max).is_gt() {
                bounds.max = index;
            }
        }
        Ok(Some(bounds))
    }

    fn indices(&self, op: Operator) -> Vec<usize> {
        let mut indices = match op {
            Operator::Lt | Operator::LtEq => vec![self.max],
            Operator::Gt | Operator::GtEq => vec![self.min],
            Operator::NotEq if self.min != self.max => vec![self.min, self.max],
            Operator::NotEq => vec![self.min],
            _ => unreachable!("bounds apply to non-equality comparisons"),
        };
        if let Some(index) = self.first_null {
            indices.push(index);
        }
        indices
    }
}

/// Arrow's vector comparison kernels cover these types. Nested/encoded values
/// outside this set retain the total-comparator fallback with prepared bounds.
fn vector_comparable(dtype: &DataType) -> bool {
    match dtype {
        DataType::Dictionary(_, values) => vector_comparable(values),
        _ => {
            dtype.is_primitive()
                || dtype.is_string()
                || matches!(
                    dtype,
                    DataType::Boolean
                        | DataType::Binary
                        | DataType::LargeBinary
                        | DataType::BinaryView
                        | DataType::FixedSizeBinary(_)
                        | DataType::Null
                )
        }
    }
}

impl ArrayAny {
    /// Column sets require work proportional to their actual child slots. Keep
    /// that work in Arrow's typed kernels, including one flattened comparison
    /// when the needle is scalar. Never materialize a repeated needle column.
    fn evaluate_vector_column(
        &self,
        operands: &AnyOperands,
        args: &ScalarFunctionArgs,
    ) -> Result<Option<BooleanArray>> {
        use std::ops::Range;
        let haystack = &operands.haystack;
        let (values, ranges): (&ArrayRef, Box<dyn Iterator<Item = Range<usize>> + '_>) =
            match haystack.data_type() {
                DataType::List(_) => {
                    let list = haystack.as_list::<i32>();
                    (
                        list.values(),
                        Box::new(
                            list.value_offsets()
                                .windows(2)
                                .map(|pair| pair[0] as usize..pair[1] as usize),
                        ),
                    )
                }
                DataType::LargeList(_) => {
                    let list = haystack.as_list::<i64>();
                    (
                        list.values(),
                        Box::new(
                            list.value_offsets()
                                .windows(2)
                                .map(|pair| pair[0] as usize..pair[1] as usize),
                        ),
                    )
                }
                DataType::FixedSizeList(_, size) => {
                    let list = haystack.as_fixed_size_list();
                    let size = *size as usize;
                    (
                        list.values(),
                        Box::new((0..list.len()).map(move |row| {
                            let start = list.value_offset(row) as usize;
                            start..start + size
                        })),
                    )
                }
                _ => return Ok(None),
            };
        if !vector_comparable(values.data_type()) {
            return Ok(None);
        }
        let candidate_nulls = values
            .logical_nulls()
            .filter(|nulls| nulls.null_count() != 0);
        let needle_nulls = operands.needle.logical_nulls();
        // Reuse the engine's column kernels for their qualified types. The
        // wrapper below repairs only outer-empty/NULL/unknown semantics; it
        // does not replace native membership or bound-reduction algorithms.
        let invoke_native = |function: &ScalarUDF, inputs: Vec<ColumnarValue>, dtype: DataType| {
            let fields = inputs
                .iter()
                .map(|input| Arc::new(arrow::datatypes::Field::new("", input.data_type(), true)))
                .collect();
            function
                .invoke_with_args(ScalarFunctionArgs {
                    args: inputs,
                    arg_fields: fields,
                    number_rows: operands.rows,
                    return_field: Arc::new(arrow::datatypes::Field::new("", dtype, true)),
                    config_options: Arc::clone(&args.config_options),
                })?
                .into_array(operands.rows)
        };
        let native = if self.op == Operator::Eq
            && !matches!(
                values.data_type(),
                DataType::Dictionary(_, _) | DataType::Null
            ) {
            Some(invoke_native(
                datafusion_functions_nested::array_has::array_has_udf().as_ref(),
                vec![args.args[1].clone(), args.args[0].clone()],
                DataType::Boolean,
            )?)
        } else if self.op != Operator::Eq && values.data_type().is_primitive() {
            let list = if let DataType::FixedSizeList(field, _) = haystack.data_type() {
                arrow::compute::cast(haystack, &DataType::LargeList(Arc::clone(field)))?
            } else {
                Arc::clone(haystack)
            };
            let bound = |minimum: bool| {
                invoke_native(
                    if minimum {
                        datafusion_functions_nested::min_max::array_min_udf()
                    } else {
                        datafusion_functions_nested::min_max::array_max_udf()
                    }
                    .as_ref(),
                    vec![ColumnarValue::Array(Arc::clone(&list))],
                    values.data_type().clone(),
                )
            };
            let min = matches!(self.op, Operator::Gt | Operator::GtEq | Operator::NotEq);
            let decisive = bound(min)?;
            let compare = |right: &ArrayRef| {
                if operands.needle_scalar {
                    self.compare_vector(
                        &arrow::array::Scalar::new(Arc::clone(&operands.needle)),
                        right,
                    )
                } else {
                    self.compare_vector(&operands.needle, right)
                }
            };
            let result = compare(&decisive)?;
            let result = if self.op == Operator::NotEq {
                arrow::compute::kernels::boolean::or_kleene(&result, &compare(&bound(false)?)?)?
            } else {
                result
            };
            Some(Arc::new(result) as ArrayRef)
        } else {
            None
        };
        // A sliced list can retain a much larger child buffer. Compare only
        // the visible span rather than scanning unrelated retained rows.
        let span = match haystack.data_type() {
            DataType::List(_) => {
                let offsets = haystack.as_list::<i32>().value_offsets();
                offsets[0] as usize..offsets[offsets.len() - 1] as usize
            }
            DataType::LargeList(_) => {
                let offsets = haystack.as_list::<i64>().value_offsets();
                offsets[0] as usize..offsets[offsets.len() - 1] as usize
            }
            DataType::FixedSizeList(_, _) => 0..values.len(),
            _ => unreachable!("validated list layout"),
        };
        let flattened = if native.is_none() && operands.needle_scalar {
            let scalar_needle = arrow::array::Scalar::new(Arc::clone(&operands.needle));
            Some(self.compare_vector(&scalar_needle, &values.slice(span.start, span.len()))?)
        } else {
            None
        };
        let result = ranges
            .enumerate()
            .map(|(row, range)| {
                if haystack.is_null(row) {
                    return Ok(None);
                }
                if range.is_empty() {
                    return Ok(Some(false));
                }
                let needle_row = if operands.needle_scalar { 0 } else { row };
                if needle_nulls
                    .as_ref()
                    .is_some_and(|nulls| nulls.is_null(needle_row))
                {
                    return Ok(None);
                }
                if let Some(native) = &native {
                    let native = native.as_boolean();
                    if native.is_valid(row) && native.value(row) {
                        return Ok(Some(true));
                    }
                    return Ok(
                        if candidate_nulls.as_ref().is_some_and(|nulls| {
                            nulls.slice(range.start, range.len()).null_count() != 0
                        }) {
                            None
                        } else {
                            Some(false)
                        },
                    );
                }
                let comparison = if let Some(flattened) = &flattened {
                    flattened.slice(range.start - span.start, range.len())
                } else {
                    let needle = arrow::array::Scalar::new(operands.needle.slice(row, 1));
                    self.compare_vector(&needle, &values.slice(range.start, range.len()))?
                };
                if comparison.true_count() != 0 {
                    Ok(Some(true))
                } else if candidate_nulls
                    .as_ref()
                    .is_some_and(|nulls| nulls.slice(range.start, range.len()).null_count() != 0)
                {
                    Ok(None)
                } else {
                    Ok(Some(false))
                }
            })
            .collect::<Result<BooleanArray>>()?;
        Ok(Some(result))
    }

    fn compare_vector(
        &self,
        left: &dyn arrow::array::Datum,
        right: &dyn arrow::array::Datum,
    ) -> Result<BooleanArray> {
        use arrow::compute::kernels::cmp;
        Ok(match self.op {
            Operator::Eq => cmp::eq(left, right)?,
            Operator::NotEq => cmp::neq(left, right)?,
            Operator::Lt => cmp::lt(left, right)?,
            Operator::LtEq => cmp::lt_eq(left, right)?,
            Operator::Gt => cmp::gt(left, right)?,
            Operator::GtEq => cmp::gt_eq(left, right)?,
            _ => unreachable!("validated comparison operator"),
        })
    }

    /// A runtime scalar set is prepared once per invocation. Literal equality
    /// uses native IN-list planning; literal ranges were reduced to bounds.
    fn evaluate_scalar(
        &self,
        operands: &AnyOperands,
        values: Option<ArrayRef>,
    ) -> Result<BooleanArray> {
        let Some(values) = values else {
            return Ok(BooleanArray::new_null(operands.rows));
        };
        if values.is_empty() {
            return Ok(BooleanArray::from(vec![false; operands.rows]));
        }
        if operands.rows == 0 {
            return Ok(BooleanArray::from(Vec::<bool>::new()));
        }
        let candidate_nulls = values.logical_nulls();
        if candidate_nulls
            .as_ref()
            .is_some_and(|nulls| nulls.null_count() == values.len())
        {
            return Ok(BooleanArray::new_null(operands.rows));
        }
        let needle_nulls = operands.needle.logical_nulls();
        let compare = make_comparator(&operands.needle, &values, SortOptions::default())?;
        if self.op == Operator::Eq {
            let state = RandomState::default();
            let candidate_compare = make_comparator(&values, &values, SortOptions::default())?;
            // Use DataFusion's hashes and Arrow's equality comparator, as its
            // native IN-list filter does. Resolve collisions and deduplicate.
            let lookup = with_hashes([&values], &state, |hashes| {
                let mut lookup: HashMap<u64, Vec<usize>> = HashMap::default();
                for (index, hash) in hashes.iter().enumerate() {
                    if candidate_nulls
                        .as_ref()
                        .is_some_and(|nulls| nulls.is_null(index))
                    {
                        continue;
                    }
                    let bucket = lookup.entry(*hash).or_default();
                    if !bucket
                        .iter()
                        .any(|&existing| candidate_compare(existing, index).is_eq())
                    {
                        bucket.push(index);
                    }
                }
                Ok(lookup)
            })?;
            return with_hashes([&operands.needle], &state, |hashes| {
                Ok((0..operands.rows)
                    .map(|row| {
                        let row = if operands.needle_scalar { 0 } else { row };
                        if needle_nulls
                            .as_ref()
                            .is_some_and(|nulls| nulls.is_null(row))
                        {
                            return None;
                        }
                        let matched = lookup.get(&hashes[row]).is_some_and(|bucket| {
                            bucket.iter().any(|&index| compare(row, index).is_eq())
                        });
                        if matched {
                            Some(true)
                        } else if candidate_nulls
                            .as_ref()
                            .is_some_and(|nulls| nulls.null_count() != 0)
                        {
                            None
                        } else {
                            Some(false)
                        }
                    })
                    .collect())
            });
        }
        let Some(bounds) = CandidateBounds::new(&values)? else {
            return Ok(BooleanArray::new_null(operands.rows));
        };
        if vector_comparable(values.data_type()) {
            use arrow::array::Scalar;
            use arrow::compute::kernels::{boolean::or_kleene, cmp};
            let min = Scalar::new(values.slice(bounds.min, 1));
            let max = Scalar::new(values.slice(bounds.max, 1));
            let decisive = match self.op {
                Operator::NotEq => {
                    let min_result = cmp::neq(&operands.needle, &min)?;
                    if bounds.min == bounds.max {
                        min_result
                    } else {
                        or_kleene(&min_result, &cmp::neq(&operands.needle, &max)?)?
                    }
                }
                Operator::Lt => cmp::lt(&operands.needle, &max)?,
                Operator::LtEq => cmp::lt_eq(&operands.needle, &max)?,
                Operator::Gt => cmp::gt(&operands.needle, &min)?,
                Operator::GtEq => cmp::gt_eq(&operands.needle, &min)?,
                _ => unreachable!("validated comparison operator"),
            };
            if bounds.first_null.is_none() {
                return Ok(decisive);
            }
            // A NULL candidate changes a false comparison to unknown, while
            // preserving true and already-null needle results.
            let true_values = arrow::buffer::NullBuffer::new(decisive.values().clone());
            let validity = arrow::buffer::NullBuffer::union(decisive.nulls(), Some(&true_values));
            return Ok(BooleanArray::new(decisive.values().clone(), validity));
        }
        Ok((0..operands.rows)
            .map(|row| {
                let row = if operands.needle_scalar { 0 } else { row };
                if needle_nulls
                    .as_ref()
                    .is_some_and(|nulls| nulls.is_null(row))
                {
                    return None;
                }
                let matched = match self.op {
                    Operator::NotEq => {
                        !compare(row, bounds.min).is_eq() || !compare(row, bounds.max).is_eq()
                    }
                    Operator::Lt => compare(row, bounds.max).is_lt(),
                    Operator::LtEq => !compare(row, bounds.max).is_gt(),
                    Operator::Gt => compare(row, bounds.min).is_gt(),
                    Operator::GtEq => !compare(row, bounds.min).is_lt(),
                    _ => unreachable!("validated comparison operator"),
                };
                if matched {
                    Some(true)
                } else if bounds.first_null.is_some() {
                    None
                } else {
                    Some(false)
                }
            })
            .collect())
    }

    fn evaluate(
        &self,
        needle: &ArrayRef,
        needle_scalar: bool,
        rows: impl Iterator<Item = Option<ArrayRef>>,
    ) -> Result<BooleanArray> {
        let needle_nulls = needle.logical_nulls();
        rows.enumerate()
            .map(|(row, values)| {
                let needle_row = if needle_scalar { 0 } else { row };
                let Some(values) = values else {
                    return Ok(None);
                };
                if values.is_empty() {
                    return Ok(Some(false));
                }
                if needle_nulls
                    .as_ref()
                    .is_some_and(|nulls| nulls.is_null(needle_row))
                {
                    return Ok(None);
                }
                // Arrow's total comparator supports nested elements, including empty
                // lists and structs. Top-level NULLs remain SQL unknown; nested
                // children retain the engine's existing Arrow comparison semantics.
                let compare =
                    make_comparator(needle.as_ref(), values.as_ref(), SortOptions::default())?;
                let nulls = values.logical_nulls();
                let mut unknown = false;
                for index in 0..values.len() {
                    if nulls.as_ref().is_some_and(|nulls| nulls.is_null(index)) {
                        unknown = true;
                        continue;
                    }
                    let ordering = compare(needle_row, index);
                    let matched = match self.op {
                        Operator::Eq => ordering.is_eq(),
                        Operator::NotEq => !ordering.is_eq(),
                        Operator::Lt => ordering.is_lt(),
                        Operator::LtEq => !ordering.is_gt(),
                        Operator::Gt => ordering.is_gt(),
                        Operator::GtEq => !ordering.is_lt(),
                        _ => unreachable!("validated comparison operator"),
                    };
                    if matched {
                        return Ok(Some(true));
                    }
                }
                Ok(if unknown { None } else { Some(false) })
            })
            .collect::<Result<BooleanArray>>()
    }
}

#[cfg(test)]
mod tests;
