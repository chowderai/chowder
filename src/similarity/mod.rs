//! Cosine similarity over equal-width FixedSizeList numeric vectors, returning Float64.
//!
//! Reject nonnumeric elements, variable-width lists and width mismatches at planning.
//! Native f32/f64 kernels handle matching floats; other numeric pairs cast once to a
//! common float, using Float64 for wide integers or f64. Binary/Hamming inputs are excluded.
//!
//! Use fixed strides even for null rows and mask nulls after computation. Eight independent
//! accumulators enable vectorization without assuming associative floating-point addition.
//! Rayon distributes sufficiently large workloads; scalar query vectors broadcast with
//! stride zero and a precomputed norm rather than duplicating rows or normalization.

use std::fmt;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, AsArray, FixedSizeListArray, Float64Array};
use arrow::compute::cast;
use arrow::datatypes::{ArrowPrimitiveType, DataType, Float32Type, Float64Type};
use datafusion::common::{exec_datafusion_err, Result as DFResult};
use datafusion::logical_expr::{
    ColumnarValue, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use num_traits::{Float, ToPrimitive, Zero};
use rayon::prelude::*;

/// Fan the per-row cosine across cores only above this many total elements (`rows × N`) — a
/// single-pair call (`sim(:a, :b)`, one row) shouldn't pay the rayon fork/join. Mirrors the
/// byte-gated threshold in [`crate::tokenize`]. ~32K f32s ≈ 128 KB of work.
const PARALLEL_MIN_ELEMS: usize = 32 * 1024;

/// The common accumulation float both args are promoted to. `f32` is the fast path (2× the SIMD lanes
/// of `f64`); `f64` is chosen only when an input is `f64` or a wide integer, so magnitude isn't lost.
#[derive(Clone, Copy)]
enum Target {
    F32,
    F64,
}

impl Target {
    fn data_type(self) -> DataType {
        match self {
            Target::F32 => DataType::Float32,
            Target::F64 => DataType::Float64,
        }
    }
}

/// Any Arrow numeric is a valid vector element (cosine is defined on all reals); every variant listed
/// here casts cleanly to `f32`/`f64` for the kernel. Non-numeric children (`Utf8`, `Binary`,
/// `Boolean`, …) are rejected at plan time. `Decimal*` is deliberately EXCLUDED (not merely omitted):
/// it has no exact `f32`/`f64` promotion and `needs_f64` doesn't classify it, so it must not silently
/// take the `f32` path — which is why we spell out the variants instead of arrow's broader
/// `DataType::is_numeric()` (that one also returns true for decimals).
fn is_numeric(dt: &DataType) -> bool {
    use DataType::*;
    matches!(
        dt,
        Int8 | Int16
            | Int32
            | Int64
            | UInt8
            | UInt16
            | UInt32
            | UInt64
            | Float16
            | Float32
            | Float64
    )
}

/// True if this element type needs an `f64` accumulator to reduce precision loss: `f64` itself,
/// or an integer wider than `f32`'s exact-integer range (2^24). Everything else (`f16`, `f32`, `i8`,
/// `i16`, `u8`, `u16`) fits exactly in `f32`, the faster path. Not every 64-bit integer is exactly
/// representable even in f64.
fn needs_f64(dt: &DataType) -> bool {
    use DataType::*;
    matches!(dt, Float64 | Int32 | Int64 | UInt32 | UInt64)
}

/// Destructure a `FixedSizeList<numeric, N>` type into `(child_element_type, N)`, erroring clearly if
/// the arg isn't a fixed-size list or its element type isn't numeric. The single plan-time gate.
fn fsl_parts(dt: &DataType) -> DFResult<(&DataType, i32)> {
    match dt {
        DataType::FixedSizeList(field, n) => {
            let child = field.data_type();
            if !is_numeric(child) {
                return Err(exec_datafusion_err!(
                    "similarity: vector element type must be numeric, got {child} \
                     (a FixedSizeList<numeric, N>, e.g. embed(text).output). Bit-packed/binary \
                     vectors use Hamming distance, not cosine."
                ));
            }
            Ok((child, *n))
        }
        other => Err(exec_datafusion_err!(
            "similarity expects two FixedSizeList<numeric, N> vectors (e.g. \
             sim(embed(a).output, embed(b).output)), got {other}"
        )),
    }
}

/// Validate the two args share a fixed width and return `(N, common float target)`. Both args are
/// `FixedSizeList<numeric, N>` with equal `N`; the target is `f64` iff either side needs it.
fn resolve_shape(a: &DataType, b: &DataType) -> DFResult<(i32, Target)> {
    let (ca, na) = fsl_parts(a)?;
    let (cb, nb) = fsl_parts(b)?;
    if na != nb {
        return Err(exec_datafusion_err!(
            "similarity: vectors must have the same width, got {na} and {nb}"
        ));
    }
    let target = if needs_f64(ca) || needs_f64(cb) {
        Target::F64
    } else {
        Target::F32
    };
    Ok((na, target))
}

/// Dot product of two equal-length slices with 8 independent accumulators, so the reduction VECTORIZES
/// (a single-accumulator float `fold` won't — float `+` isn't associative and rustc doesn't assume
/// `-ffast-math`). `as_chunks::<8>()` gives static bounds for vectorizable multiply/add operations;
/// instruction count and SIMD lane width depend on ISA and scalar type; the `< 8` tail is scalar.
#[inline]
pub(crate) fn dot<T: Float>(x: &[T], y: &[T]) -> T {
    const LANES: usize = 8;
    let mut acc = [T::zero(); LANES];
    let (xc, xr) = x.as_chunks::<LANES>();
    let (yc, yr) = y.as_chunks::<LANES>();
    for (xs, ys) in xc.iter().zip(yc) {
        // Fixed-size arrays (len known == LANES) → no bounds checks in the inner loop → clean SIMD.
        for l in 0..LANES {
            acc[l] = acc[l] + xs[l] * ys[l];
        }
    }
    let mut sum = T::zero();
    for a in acc {
        sum = sum + a;
    }
    for (x, y) in xr.iter().zip(yr) {
        sum = sum + *x * *y;
    }
    sum
}

/// One argument resolved for the kernel: a target-float child buffer plus how to index it. A column
/// has `stride == dim` and per-row `nulls`; a broadcast scalar has `stride == 0` (every row reads the
/// same `[0..dim]` slice), which the kernel also reads as the "norm this once" signal.
struct Operand {
    /// `FixedSizeListArray`'s child cast to the common float — length `rows × dim` (column) or `dim`
    /// (scalar). Held as an owned `ArrayRef` so the kernel can borrow its `&[T]` values.
    child: ArrayRef,
    /// `dim` for a column, `0` for a broadcast scalar — so i * stride selects successive column rows or always row zero for a scalar, and
    /// `stride == 0` is exactly "this operand is a single broadcast vector" (its norm precomputed once
    /// rather than per row). No separate `is_const` flag: it would be derivable state.
    stride: usize,
    /// Row-level validity for a column; `None` for a scalar (its null case is handled up front).
    nulls: Option<arrow::buffer::NullBuffer>,
}

impl Operand {
    fn has_null_component(&self, row: usize, dim: usize) -> bool {
        self.child.nulls().is_some_and(|nulls| {
            let start = row * self.stride;
            (start..start + dim).any(|index| nulls.is_null(index))
        })
    }
}

/// Prepare one arg: pull out its `FixedSizeListArray`, cast the child to the common float if needed,
/// and record how to index it. A scalar arg stays a single `dim`-wide vector (stride 0) — the query
/// vector in `sim(col, :q)` is never blown up to `rows × N`. `Ok(None)` means "this operand is a null
/// scalar" → the whole result is null.
fn prepare(arg: &ColumnarValue, target: Target) -> DFResult<Option<Operand>> {
    let want = target.data_type();
    let cast_child = |child: &ArrayRef| -> DFResult<ArrayRef> {
        if child.data_type() == &want {
            Ok(child.clone())
        } else {
            cast(child, &want)
                .map_err(|e| exec_datafusion_err!("similarity: vector cast failed: {e}"))
        }
    };
    let downcast = |arr: &ArrayRef| -> DFResult<FixedSizeListArray> {
        arr.as_any()
            .downcast_ref::<FixedSizeListArray>()
            .cloned()
            .ok_or_else(|| exec_datafusion_err!("similarity: expected a FixedSizeList vector"))
    };
    match arg {
        ColumnarValue::Array(arr) => {
            let fsl = downcast(arr)?;
            Ok(Some(Operand {
                child: cast_child(fsl.values())?,
                stride: fsl.value_length() as usize,
                nulls: fsl.nulls().cloned(),
            }))
        }
        ColumnarValue::Scalar(sv) => {
            let arr = sv.to_array()?;
            let fsl = downcast(&arr)?;
            if fsl.is_null(0) {
                return Ok(None);
            }
            Ok(Some(Operand {
                child: cast_child(fsl.values())?,
                stride: 0,
                nulls: None,
            }))
        }
    }
}

/// The typed kernel: read each operand's child as `&[T]`, precompute a scalar operand's norm once, and
/// map every row to `dot(a,b) / (‖a‖·‖b‖)` (clamped to `[-1, 1]` against fp drift), with a zero-norm or
/// null input → `NULL`. Rows fan across cores above the work threshold; order is preserved.
fn run<P>(a: &Operand, b: &Operand, n_rows: usize, dim: usize, parallel: bool) -> Float64Array
where
    P: ArrowPrimitiveType,
    P::Native: Float + Send + Sync,
{
    let av: &[P::Native] = a.child.as_primitive::<P>().values();
    let bv: &[P::Native] = b.child.as_primitive::<P>().values();
    // A broadcast scalar (stride 0) has one fixed magnitude — norm it once, not per row.
    let a_norm = (a.stride == 0).then(|| dot(&av[..dim], &av[..dim]).sqrt());
    let b_norm = (b.stride == 0).then(|| dot(&bv[..dim], &bv[..dim]).sqrt());
    let (a_nulls, b_nulls) = (a.nulls.as_ref(), b.nulls.as_ref());

    let row = |i: usize| -> Option<f64> {
        if a_nulls.is_some_and(|n| n.is_null(i))
            || b_nulls.is_some_and(|n| n.is_null(i))
            || a.has_null_component(i, dim)
            || b.has_null_component(i, dim)
        {
            return None;
        }
        let ai = &av[i * a.stride..i * a.stride + dim];
        let bi = &bv[i * b.stride..i * b.stride + dim];
        let na = a_norm.unwrap_or_else(|| dot(ai, ai).sqrt());
        let nb = b_norm.unwrap_or_else(|| dot(bi, bi).sqrt());
        let denom = na * nb;
        if denom == P::Native::zero() {
            return None; // a zero-magnitude vector → cosine is undefined → NULL
        }
        let cos = (dot(ai, bi) / denom).to_f64().expect("finite float → f64");
        Some(cos.clamp(-1.0, 1.0))
    };

    if parallel {
        Float64Array::from((0..n_rows).into_par_iter().map(row).collect::<Vec<_>>())
    } else {
        Float64Array::from((0..n_rows).map(row).collect::<Vec<_>>())
    }
}

/// Shared entry point (also the unit-test seam): compute `similarity` over already-evaluated args.
fn compute(args: &[ColumnarValue], n_rows: usize) -> DFResult<ArrayRef> {
    let (a_dt, b_dt) = (args[0].data_type(), args[1].data_type());
    let (n, target) = resolve_shape(&a_dt, &b_dt)?;
    let dim = n as usize;
    let (Some(a), Some(b)) = (prepare(&args[0], target)?, prepare(&args[1], target)?) else {
        // Either arg is a null scalar vector → every row is null.
        return Ok(Arc::new(Float64Array::new_null(n_rows)));
    };
    let parallel = n_rows.saturating_mul(dim) >= PARALLEL_MIN_ELEMS;
    let out = match target {
        Target::F32 => run::<Float32Type>(&a, &b, n_rows, dim, parallel),
        Target::F64 => run::<Float64Type>(&a, &b, n_rows, dim, parallel),
    };
    Ok(Arc::new(out))
}

/// `similarity(a, b)` (alias `sim`) — cosine similarity of two `FixedSizeList<numeric, N>` vectors.
pub(crate) struct SimilarityUdf {
    signature: Signature,
    aliases: Vec<String>,
}

impl SimilarityUdf {
    pub(crate) fn new() -> Self {
        Self {
            // Two args of ANY type — the real constraint (FixedSizeList<numeric, N>, equal N) is a
            // parameterized shape a `TypeSignature::Exact` can't express, so it's enforced in
            // `return_type` (plan time) + `compute`. `Immutable`: pure, so CSE/const-fold may dedup.
            signature: Signature::any(2, Volatility::Immutable),
            aliases: vec!["sim".to_string()],
        }
    }
}

impl fmt::Debug for SimilarityUdf {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "SimilarityUdf")
    }
}

// DataFusion requires ScalarUDFImpl: Eq + Hash; identify by the unique function name.
impl PartialEq for SimilarityUdf {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}
impl Eq for SimilarityUdf {}
impl std::hash::Hash for SimilarityUdf {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        "similarity".hash(state);
    }
}

impl ScalarUDFImpl for SimilarityUdf {
    fn name(&self) -> &str {
        "similarity"
    }
    fn aliases(&self) -> &[String] {
        &self.aliases
    }
    fn signature(&self) -> &Signature {
        &self.signature
    }
    fn return_type(&self, arg_types: &[DataType]) -> DFResult<DataType> {
        if arg_types.len() != 2 {
            return Err(exec_datafusion_err!(
                "similarity takes exactly two vector arguments"
            ));
        }
        resolve_shape(&arg_types[0], &arg_types[1])?;
        Ok(DataType::Float64)
    }
    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DFResult<ColumnarValue> {
        Ok(ColumnarValue::Array(compute(&args.args, args.number_rows)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Float64Array, PrimitiveArray};
    use arrow::datatypes::{Field, Int8Type};

    /// Build a `FixedSizeList` column from per-row optional vectors of a given primitive element type.
    fn fsl<P>(rows: Vec<Option<Vec<P::Native>>>, dim: i32) -> ArrayRef
    where
        P: ArrowPrimitiveType,
        PrimitiveArray<P>: From<Vec<Option<P::Native>>>,
    {
        let field = Arc::new(Field::new("item", P::DATA_TYPE, false));
        let mut flat: Vec<Option<P::Native>> = Vec::new();
        let mut validity = Vec::new();
        for r in &rows {
            match r {
                Some(v) => {
                    assert_eq!(v.len(), dim as usize);
                    flat.extend(v.iter().copied().map(Some));
                    validity.push(true);
                }
                None => {
                    flat.extend((0..dim).map(|_| None));
                    validity.push(false);
                }
            }
        }
        let values: PrimitiveArray<P> = flat.into();
        Arc::new(FixedSizeListArray::new(
            field,
            dim,
            Arc::new(values),
            Some(arrow::buffer::NullBuffer::from(validity)),
        ))
    }

    fn col(a: ArrayRef) -> ColumnarValue {
        ColumnarValue::Array(a)
    }

    fn out(args: &[ColumnarValue], n: usize) -> Vec<Option<f64>> {
        compute(args, n)
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap()
            .iter()
            .collect()
    }

    fn approx(got: Option<f64>, want: f64) {
        let g = got.expect("non-null");
        assert!((g - want).abs() < 1e-6, "got {g}, want {want}");
    }

    #[test]
    fn identical_orthogonal_opposite() {
        let a = fsl::<Float32Type>(
            vec![
                Some(vec![1.0, 0.0]),
                Some(vec![1.0, 0.0]),
                Some(vec![1.0, 0.0]),
            ],
            2,
        );
        let b = fsl::<Float32Type>(
            vec![
                Some(vec![1.0, 0.0]),
                Some(vec![0.0, 1.0]),
                Some(vec![-1.0, 0.0]),
            ],
            2,
        );
        let r = out(&[col(a), col(b)], 3);
        approx(r[0], 1.0);
        approx(r[1], 0.0);
        approx(r[2], -1.0);
    }

    #[test]
    fn magnitude_invariant() {
        // cosine ignores magnitude: (3,4) vs (30,40) are the same direction → 1.0.
        let a = fsl::<Float32Type>(vec![Some(vec![3.0, 4.0])], 2);
        let b = fsl::<Float32Type>(vec![Some(vec![30.0, 40.0])], 2);
        approx(out(&[col(a), col(b)], 1)[0], 1.0);
    }

    #[test]
    fn nulls_and_zero_vector_are_null() {
        let a = fsl::<Float32Type>(vec![None, Some(vec![0.0, 0.0]), Some(vec![1.0, 1.0])], 2);
        let b = fsl::<Float32Type>(
            vec![
                Some(vec![1.0, 0.0]),
                Some(vec![1.0, 0.0]),
                Some(vec![1.0, 1.0]),
            ],
            2,
        );
        let r = out(&[col(a), col(b)], 3);
        assert_eq!(r[0], None);
        assert_eq!(r[1], None);
        approx(r[2], 1.0);
    }

    #[test]
    fn f64_path() {
        let a = fsl::<Float64Type>(vec![Some(vec![1.0, 2.0, 2.0])], 3); // ‖·‖ = 3
        let b = fsl::<Float64Type>(vec![Some(vec![2.0, 4.0, 4.0])], 3);
        approx(out(&[col(a), col(b)], 1)[0], 1.0);
    }

    #[test]
    fn integer_vectors_cast_and_match_floats() {
        let ai = fsl::<Int8Type>(vec![Some(vec![1, 0, 0]), Some(vec![1, 1, 0])], 3);
        let bi = fsl::<Int8Type>(vec![Some(vec![1, 0, 0]), Some(vec![0, 1, 0])], 3);
        let r = out(&[col(ai), col(bi)], 2);
        approx(r[0], 1.0);
        approx(r[1], std::f64::consts::FRAC_1_SQRT_2); // (1,1,0)·(0,1,0)/(√2·1) = 1/√2
    }

    #[test]
    fn scalar_query_vector_broadcasts() {
        // sim(column, :q) — q as a 1-row FixedSizeList scalar broadcast to every row.
        let col_a = fsl::<Float32Type>(
            vec![
                Some(vec![1.0, 0.0]),
                Some(vec![0.0, 1.0]),
                Some(vec![1.0, 1.0]),
            ],
            2,
        );
        let q = fsl::<Float32Type>(vec![Some(vec![1.0, 0.0])], 2);
        let q_scalar =
            ColumnarValue::Scalar(datafusion::scalar::ScalarValue::FixedSizeList(Arc::new(
                q.as_any()
                    .downcast_ref::<FixedSizeListArray>()
                    .unwrap()
                    .clone(),
            )));
        let r = out(&[col(col_a), q_scalar], 3);
        approx(r[0], 1.0);
        approx(r[1], 0.0);
        approx(r[2], std::f64::consts::FRAC_1_SQRT_2);
    }

    #[test]
    fn width_mismatch_and_non_fsl_error_at_plan_time() {
        let udf = SimilarityUdf::new();
        let two = |a: DataType, b: DataType| udf.return_type(&[a, b]);
        let fsl_t = |n: i32| {
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, false)), n)
        };
        assert_eq!(two(fsl_t(4), fsl_t(4)).unwrap(), DataType::Float64);
        assert!(two(fsl_t(4), fsl_t(8)).is_err());
        assert!(two(fsl_t(4), DataType::Float32).is_err());
        let strs = DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Utf8, false)), 4);
        assert!(two(fsl_t(4), strs).is_err());
    }

    #[test]
    fn alias_is_sim() {
        assert_eq!(SimilarityUdf::new().aliases(), &["sim".to_string()]);
    }

    #[test]
    fn dot_matches_naive_over_the_tail() {
        // exercise the 8-lane body + a non-multiple-of-8 tail (len 19).
        let x: Vec<f32> = (0..19).map(|i| i as f32 * 0.5).collect();
        let y: Vec<f32> = (0..19).map(|i| (19 - i) as f32).collect();
        let naive: f32 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
        assert!((dot(&x, &y) - naive).abs() < 1e-3);
    }
}
