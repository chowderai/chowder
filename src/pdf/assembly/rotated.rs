//! Read rotated text as spatial runs through pdfium bounded text.
//!
//! Ordinary y-then-x segmentation would split a vertical label into one line per glyph.
//! Shared by FAST parsing and page assembly.

use pyo3::prelude::*;

use crate::pdf::parse::page_geometry::{deviation_from_horizontal, run_groups};
use crate::pdf::parse::parse_types::{ContentBlock, TextToken};
use crate::pdf::table::region_text::PageText;

type Bbox = (f64, f64, f64, f64);

/// `_ROTATION_TOLERANCE_RAD`: a char further than this from horizontal is rotated.
pub(crate) const ROTATION_TOLERANCE_RAD: f64 = std::f64::consts::FRAC_PI_4;
/// `_ROTATION_BUCKET_RAD`: rotated angles bucket in ~14° steps so chars at near-identical
/// rotation (π/2 vs π/2 ± noise) merge into one cluster while distinct rotations stay apart.
const ROTATION_BUCKET_RAD: f64 = 0.25;
/// `_ROTATED_RUN_GAP_FACTOR`: within a bucket, split into contiguous runs at gaps larger than this
/// many char-extents. Generous, so a run's own chars stay together while a page-spanning gap
/// between two stamps splits them and neither union bbox re-reads the body text between.
pub(crate) const ROTATED_RUN_GAP_FACTOR: f64 = 4.0;

/// `partition_rotated_chars`: `(horizontal, rotated)` by text-matrix angle.
pub(crate) fn partition_rotated_chars(
    py: Python<'_>,
    chars: &[Py<TextToken>],
    tolerance_rad: f64,
) -> (Vec<Py<TextToken>>, Vec<Py<TextToken>>) {
    let mut horizontal = Vec::new();
    let mut rotated = Vec::new();
    for c in chars {
        let angle = c.bind(py).get().angle;
        if deviation_from_horizontal(angle) > tolerance_rad {
            rotated.push(c.clone_ref(py));
        } else {
            horizontal.push(c.clone_ref(py));
        }
    }
    (horizontal, rotated)
}

/// `_rotated_char_runs`: an angle-bucket cluster split into spatially contiguous runs by
/// single-linkage on bbox proximity.
pub(crate) fn rotated_char_runs(
    py: Python<'_>,
    cluster: &[Py<TextToken>],
    gap_factor: f64,
) -> Vec<Vec<Py<TextToken>>> {
    let boxes: Vec<Bbox> = cluster.iter().map(|c| c.bind(py).get().bbox).collect();
    let groups = py.detach(|| run_groups(&boxes, gap_factor));
    groups
        .into_iter()
        .map(|g| g.into_iter().map(|i| cluster[i].clone_ref(py)).collect())
        .collect()
}

/// Python's `round()`: half to even.
fn round_half_even(x: f64) -> i64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        (r - x.signum()) as i64
    } else {
        r as i64
    }
}

/// The union bbox each rotated run is read through: one per run, never the bucket's span. Two
/// far-apart same-angle runs (a stamp in each margin) must each be read over their own tight bbox,
/// or the page-spanning union would fill with the horizontal body text between them.
pub(crate) fn rotated_run_bboxes(py: Python<'_>, runs: &[Vec<Py<TextToken>>]) -> Vec<Option<Bbox>> {
    runs.iter()
        .map(|run| {
            let bbox = run.iter().map(|c| c.bind(py).get().bbox).reduce(
                |(al, at, ar, ab), (l, t, r, b)| (al.min(l), at.min(t), ar.max(r), ab.max(b)),
            )?;
            if bbox.2 <= bbox.0 || bbox.3 <= bbox.1 {
                None
            } else {
                Some(bbox)
            }
        })
        .collect()
}

/// `build_rotated_text_blocks`: one `text` block per spatially contiguous rotated run, its text
/// read through pdfium's bounded text over the run's own bbox. Cluster boundary: angle bucket,
/// then contiguous run within the bucket.
pub(crate) fn build_rotated_text_blocks(
    py: Python<'_>,
    rotated_chars: &[Py<TextToken>],
    page_text: &PageText<'_>,
) -> PyResult<Vec<Py<ContentBlock>>> {
    if rotated_chars.is_empty() {
        return Ok(Vec::new());
    }
    // Preserve bucket insertion order.
    let mut bucket_keys: Vec<i64> = Vec::new();
    let mut buckets: Vec<Vec<Py<TextToken>>> = Vec::new();
    for tok in rotated_chars {
        let bucket = round_half_even(tok.bind(py).get().angle / ROTATION_BUCKET_RAD);
        match bucket_keys.iter().position(|&k| k == bucket) {
            Some(i) => buckets[i].push(tok.clone_ref(py)),
            None => {
                bucket_keys.push(bucket);
                buckets.push(vec![tok.clone_ref(py)]);
            }
        }
    }
    let mut blocks: Vec<Py<ContentBlock>> = Vec::new();
    for cluster in &buckets {
        let runs = rotated_char_runs(py, cluster, ROTATED_RUN_GAP_FACTOR);
        for bbox_px in rotated_run_bboxes(py, &runs).into_iter().flatten() {
            let text = page_text.region_texts(py, &[(bbox_px, None)])?.remove(0);
            let text = crate::pdf::layout::python_text::py_strip(&text).to_string();
            if text.is_empty() {
                continue;
            }
            blocks.push(Py::new(
                py,
                ContentBlock {
                    kind: "text".to_string(),
                    text,
                    bbox: page_text.coords().convert(bbox_px),
                    bbox_px,
                    source: "text_extract".to_string(),
                    confidence: None,
                    table: None,
                    repeated_boilerplate: false,
                },
            )?);
        }
    }
    Ok(blocks)
}

#[pyfunction]
#[pyo3(name = "partition_rotated_chars", signature = (chars, tolerance_rad = ROTATION_TOLERANCE_RAD))]
pub(crate) fn partition_rotated_chars_py(
    py: Python<'_>,
    chars: Vec<Py<TextToken>>,
    tolerance_rad: f64,
) -> (Vec<Py<TextToken>>, Vec<Py<TextToken>>) {
    partition_rotated_chars(py, &chars, tolerance_rad)
}

#[pyfunction]
#[pyo3(name = "rotated_char_runs", signature = (cluster, gap_factor = ROTATED_RUN_GAP_FACTOR))]
pub(crate) fn rotated_char_runs_py(
    py: Python<'_>,
    cluster: Vec<Py<TextToken>>,
    gap_factor: f64,
) -> Vec<Vec<Py<TextToken>>> {
    rotated_char_runs(py, &cluster, gap_factor)
}

#[pyfunction]
#[pyo3(name = "build_rotated_text_blocks")]
pub(crate) fn build_rotated_text_blocks_py(
    py: Python<'_>,
    rotated_chars: Vec<Py<TextToken>>,
    text_ctx: &Bound<'_, PyAny>,
) -> PyResult<Vec<Py<ContentBlock>>> {
    let page_text = PageText::from_ctx(text_ctx)?;
    build_rotated_text_blocks(py, &rotated_chars, &page_text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bucket_rounding_is_half_to_even_like_python() {
        assert_eq!(round_half_even(0.5), 0);
        assert_eq!(round_half_even(1.5), 2);
        assert_eq!(round_half_even(2.5), 2);
        assert_eq!(round_half_even(-0.5), 0);
        assert_eq!(round_half_even(-1.5), -2);
        assert_eq!(round_half_even(6.27), 6);
        assert_eq!(round_half_even(6.3), 6);
    }

    #[test]
    fn far_apart_runs_get_their_own_bboxes_never_the_span() {
        // Two π/2 stamps, one per margin: their union (10, 100, 588, 218) spans the page. The
        // run split keeps them apart so each is read over its own tight bbox.
        let left: Vec<Bbox> = (0..10)
            .map(|i| (10.0, 100.0 + 12.0 * i as f64, 18.0, 110.0 + 12.0 * i as f64))
            .collect();
        let right: Vec<Bbox> = (0..10)
            .map(|i| {
                (
                    580.0,
                    100.0 + 12.0 * i as f64,
                    588.0,
                    110.0 + 12.0 * i as f64,
                )
            })
            .collect();
        let boxes: Vec<Bbox> = left.iter().chain(right.iter()).copied().collect();
        let groups = run_groups(&boxes, ROTATED_RUN_GAP_FACTOR);
        assert_eq!(groups.len(), 2);
        let unions: Vec<Bbox> = groups
            .iter()
            .map(|g| {
                g.iter()
                    .map(|&i| boxes[i])
                    .reduce(|(al, at, ar, ab), (l, t, r, b)| {
                        (al.min(l), at.min(t), ar.max(r), ab.max(b))
                    })
                    .unwrap()
            })
            .collect();
        assert!(unions.contains(&(10.0, 100.0, 18.0, 218.0)));
        assert!(unions.contains(&(580.0, 100.0, 588.0, 218.0)));
        assert!(!unions.contains(&(10.0, 100.0, 588.0, 218.0)));
    }
}
