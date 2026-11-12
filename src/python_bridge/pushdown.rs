//! Structural-filter matching and Python/JSON wire conversion.

use std::collections::HashSet;

use datafusion::common::Column;
use datafusion::logical_expr::{Between, BinaryExpr, Expr, Operator};
use datafusion::scalar::ScalarValue;
use pyo3::prelude::*;
use pyo3::types::PyList;
use pyo3::IntoPyObjectExt;

/// One pushed structural predicate `col <cmp> literal`, column canonicalized to the LEFT — the
/// portable form handed to the Python producer (as `(name, op_str, value)`), which uses it to skip
/// rows it can PROVE fail the predicate (best-effort; the retained `FilterExec` re-checks).
pub(crate) type PushdownFilter = (String, Operator, ScalarValue);

/// Match ONE conjunct into zero or more [`PushdownFilter`]s. Accepts a `col <cmp> literal`
/// comparison (either operand order — the operator is swapped so the column is canonical-left) and a
/// non-negated `col BETWEEN lo AND hi` (→ two tuples `col >= lo`, `col <= hi`). The column must be a
/// BARE column named in `cols` and the literal a faithfully-convertible non-NULL scalar. Anything
/// else (OR, NOT, `col op col`, a cast-wrapped column, an exotic/NULL literal, a nested expr) →
/// empty ⟹ the caller declares it `Unsupported` and DataFusion leaves it in the `FilterExec`.
///
/// GIL-free (a pure `Expr` walk). DataFusion's `PushDownFilter` has already, before this runs: split
/// top-level `AND` into separate conjuncts; partitioned out volatile / scalar-subquery conjuncts;
/// and unwrapped fit-in-range int casts to a bare column. So matching a plain `BinaryExpr`/`Between`
/// is sufficient; both `BETWEEN` shapes (pre-lowered `>=/<=` pair OR a surviving `Expr::Between`) are
/// handled, so we never depend on which optimizer pass ran first.
pub(crate) fn match_structural_filter(expr: &Expr, cols: &HashSet<String>) -> Vec<PushdownFilter> {
    let col_lit = |c: &Column, sv: &ScalarValue, op: Operator| -> Vec<PushdownFilter> {
        if cols.contains(&c.name) && is_convertible_scalar(sv) {
            vec![(c.name.clone(), op, sv.clone())]
        } else {
            vec![]
        }
    };
    match expr {
        Expr::BinaryExpr(BinaryExpr { left, op, right }) if is_cmp_op(*op) => {
            match (left.as_ref(), right.as_ref()) {
                (Expr::Column(c), Expr::Literal(sv, _)) => col_lit(c, sv, *op),
                // `literal op column` → flip the operator so the column is canonical-left.
                (Expr::Literal(sv, _), Expr::Column(c)) => {
                    op.swap().map(|s| col_lit(c, sv, s)).unwrap_or_default()
                }
                _ => vec![],
            }
        }
        Expr::Between(Between {
            expr,
            negated: false,
            low,
            high,
        }) => {
            if let (Expr::Column(c), Expr::Literal(lo, _), Expr::Literal(hi, _)) =
                (expr.as_ref(), low.as_ref(), high.as_ref())
            {
                if cols.contains(&c.name) && is_convertible_scalar(lo) && is_convertible_scalar(hi)
                {
                    return vec![
                        (c.name.clone(), Operator::GtEq, lo.clone()),
                        (c.name.clone(), Operator::LtEq, hi.clone()),
                    ];
                }
            }
            vec![]
        }
        _ => vec![],
    }
}

fn is_cmp_op(op: Operator) -> bool {
    matches!(
        op,
        Operator::Eq
            | Operator::NotEq
            | Operator::Lt
            | Operator::LtEq
            | Operator::Gt
            | Operator::GtEq
    )
}

/// Whether a scalar is a non-NULL primitive the producer can faithfully compare against. Gates
/// pushdown: a NULL literal (`col op NULL`) or an exotic type falls through to `Unsupported`.
fn is_convertible_scalar(sv: &ScalarValue) -> bool {
    matches!(
        sv,
        ScalarValue::Boolean(Some(_))
            | ScalarValue::Int8(Some(_))
            | ScalarValue::Int16(Some(_))
            | ScalarValue::Int32(Some(_))
            | ScalarValue::Int64(Some(_))
            | ScalarValue::UInt32(Some(_))
            | ScalarValue::UInt64(Some(_))
            | ScalarValue::Float32(Some(_))
            | ScalarValue::Float64(Some(_))
            | ScalarValue::Utf8(Some(_))
            | ScalarValue::LargeUtf8(Some(_))
    )
}

/// A convertible scalar → a native Python object (`bool`/`int`/`float`/`str`), so the producer can
/// compare its structural columns directly. `None` for a non-convertible scalar (never reached for a
/// pushed filter — [`is_convertible_scalar`] already gated it). Runs under the GIL in `execute`.
fn scalar_to_py(py: Python, sv: &ScalarValue) -> Option<Py<PyAny>> {
    match sv {
        ScalarValue::Boolean(Some(v)) => v.into_py_any(py).ok(),
        ScalarValue::Int8(Some(v)) => (*v as i64).into_py_any(py).ok(),
        ScalarValue::Int16(Some(v)) => (*v as i64).into_py_any(py).ok(),
        ScalarValue::Int32(Some(v)) => (*v as i64).into_py_any(py).ok(),
        ScalarValue::Int64(Some(v)) => v.into_py_any(py).ok(),
        ScalarValue::UInt32(Some(v)) => (*v as i64).into_py_any(py).ok(),
        ScalarValue::UInt64(Some(v)) => v.into_py_any(py).ok(),
        ScalarValue::Float32(Some(v)) => (*v as f64).into_py_any(py).ok(),
        ScalarValue::Float64(Some(v)) => v.into_py_any(py).ok(),
        ScalarValue::Utf8(Some(s)) | ScalarValue::LargeUtf8(Some(s)) => s.into_py_any(py).ok(),
        _ => None,
    }
}

/// Build the pushed structural predicates as `list[(name, op_str, value)]`, or `None` when nothing
/// was pushed — the `filters` field of [`ScanHints`].
pub(super) fn pushdown_filters_to_py(py: Python, fs: &[PushdownFilter]) -> PyResult<Py<PyAny>> {
    if fs.is_empty() {
        return Ok(py.None());
    }
    let items: Vec<Py<PyAny>> = fs
        .iter()
        .filter_map(|(name, op, sv)| {
            let val = scalar_to_py(py, sv)?;
            (name.clone(), op.to_string(), val).into_py_any(py).ok()
        })
        .collect();
    Ok(PyList::new(py, items)?.into_any().unbind())
}
