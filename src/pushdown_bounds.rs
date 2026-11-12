//! Conservative structural-predicate bounds for media grids and image sizes.
//!
//! [`grid_bounds`] limits audio/video windows; [`size_bounds`] skips image bodies outside
//! the requested byte-size range. These are Inexact: DataFusion rechecks emitted rows.
//! A wider range costs work, but a narrower wrong range loses rows. Unknown columns,
//! non-numeric literals and != therefore impose no bound. Time bounds include a one-window
//! margin for sampled-frame timestamp drift.

use pyo3::prelude::*;

/// How a grid column maps to a grid index, plus its safety margin in windows.
enum GridKind {
    /// A one-based SQL-facing window number; internal grid index is `number - 1`.
    Number,
    /// A start-of-window time in seconds.
    Time,
    /// An END-of-window time: window `k` ends at `(k + 1) * window_s`.
    End,
}

fn grid_col(name: &str) -> Option<(GridKind, i64)> {
    match name {
        "window_number" => Some((GridKind::Number, 0)),
        "frame_timestamp_s" | "start_s" => Some((GridKind::Time, 1)),
        "end_s" => Some((GridKind::End, 1)),
        _ => None,
    }
}

/// Inclusive grid-index range `(k_lo, k_hi)` to emit; `k_hi = None` is unbounded above.
///
/// `(0, None)` when nothing constrains it — including when `window_s` is missing or non-positive,
/// since without a window size a time predicate cannot be mapped to an index at all.
#[pyfunction]
pub(crate) fn grid_bounds(
    filters: Option<Vec<(String, String, Py<PyAny>)>>,
    window_s: f64,
    py: Python<'_>,
) -> (i64, Option<i64>) {
    let Some(filters) = filters else {
        return (0, None);
    };
    if filters.is_empty() || window_s <= 0.0 || !window_s.is_finite() {
        return (0, None);
    }
    let mut k_lo: i64 = 0;
    let mut k_hi: Option<i64> = None;
    for (col, op, val) in filters {
        // An unrecognized column doesn't constrain the range — the FilterExec handles it.
        let Some((kind, margin)) = grid_col(&col) else {
            continue;
        };
        // Use Python's `float()` so numeric strings are accepted alongside ints and floats.
        // A non-numeric literal imposes no bound.
        let Ok(fv) = py
            .import("builtins")
            .and_then(|b| b.getattr("float"))
            .and_then(|f| f.call1((val.bind(py),)))
            .and_then(|v| v.extract::<f64>())
        else {
            continue;
        };
        if !fv.is_finite() {
            continue;
        }
        let k = match kind {
            GridKind::Time => fv / window_s,
            GridKind::End => fv / window_s - 1.0,
            GridKind::Number => fv - 1.0,
        };
        if matches!(op.as_str(), ">" | ">=" | "=") {
            k_lo = k_lo.max((k.floor() as i64).saturating_sub(margin));
        }
        if matches!(op.as_str(), "<" | "<=" | "=") {
            let hi = (k.ceil() as i64).saturating_add(margin);
            k_hi = Some(k_hi.map_or(hi, |cur: i64| cur.min(hi)));
        }
        // `!=` constrains nothing — one excluded window isn't worth pruning.
    }
    (k_lo.max(0), k_hi)
}

/// Inclusive `(lo, hi)` byte range a file's `size_bytes` must fall in to POSSIBLY satisfy the
/// pushed predicates; `hi = None` is unbounded above.
#[pyfunction]
pub(crate) fn size_bounds(
    filters: Option<Vec<(String, String, Py<PyAny>)>>,
    py: Python<'_>,
) -> PyResult<(i64, Option<i64>)> {
    use crate::python_bridge::producer_shared;

    let producer = py.import(producer_shared::MODULE)?;
    let mut lo: i64 = 0;
    let mut hi: Option<i64> = None;
    for (col, op, val) in filters.unwrap_or_default() {
        if col != "size_bytes" {
            continue;
        }
        // Use Python _int_literal as the shared integer-domain authority: reject booleans
        // and non-integral floats rather than truncating them into under-inclusive bounds.
        let Ok(parsed) = producer.call_method1(producer_shared::INT_LITERAL, (val.bind(py),))
        else {
            continue;
        };
        let Ok(v) = parsed.extract::<i64>() else {
            continue;
        };
        match op.as_str() {
            ">" => lo = lo.max(v.saturating_add(1)),
            ">=" | "=" => lo = lo.max(v),
            _ => {}
        }
        match op.as_str() {
            "<" => {
                let upper = v.saturating_sub(1);
                hi = Some(hi.map_or(upper, |cur: i64| cur.min(upper)));
            }
            "<=" | "=" => hi = Some(hi.map_or(v, |cur: i64| cur.min(v))),
            _ => {}
        }
    }
    Ok((lo, hi))
}
