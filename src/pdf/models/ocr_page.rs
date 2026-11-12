//! One native OCR call — the Rust peer of `_NativeOCREngine.__call__` in `pdf/stages/ocr.py`.
//!
//! Coordinates bounds-resize, DBNet detection/postprocessing, perspective crops, PP-OCRv5
//! recognition, reading-order sorting, and scale-back to original coordinates.
//! The whole chain is one call: pass
//! the (letterbox-padded) RGB frame down, get axis-aligned text boxes + strings back.
//!
//! `tests/pdf/test_ocr_page_native.py` guards the contract. The box sort is over integer quads, and
//! scale-back reproduces numpy's float32 arithmetic exactly
//! (NEP50: `float32_array * python_float` stays float32 → `(coord as f32) * (ratio as f32)`).

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use crate::onnx_session::{OnnxOutput, OnnxSessionConfig};
use crate::pdf::models::det::{infer as det_infer_impl, resize_bounds};
use crate::pdf::models::ocr_det::{crop_rotate, postprocess, Quad};
use crate::pdf::models::rec::recognize_batch;

// RapidOCR config defaults, matching the `db_postprocess`/`ocr_resize_bounds` pyfunction defaults
// the Python `__call__` relied on.
const RESIZE_MIN_SIDE: f64 = 30.0;
const RESIZE_MAX_SIDE: f64 = 2000.0;
const BOX_THRESH: f32 = 0.5;
const UNCLIP_RATIO: f64 = 1.6;
const USE_DILATION: bool = true;
const TEXT_SCORE: f32 = 0.5;
const BOX_SORT_Y_THRESHOLD: i32 = 10; // RapidOCR ch_ppocr_det/main.py::sorted_boxes

/// RapidOCR reading order (`sorted_boxes`): stable-sort by the first point's y, group into lines
/// wherever the y-gap ≥ 10, then sort within each line by x. Integer quads, so no float subtlety —
/// numpy's float32 view of integer coords compares identically.
pub(crate) fn sort_boxes(boxes: &[Quad]) -> Vec<usize> {
    let n = boxes.len();
    // argsort by first-point y, stable (numpy `argsort(kind="stable")`).
    let mut y_order: Vec<usize> = (0..n).collect();
    y_order.sort_by_key(|&i| boxes[i][0][1]);
    let mut line_ids = vec![0i32; n];
    for k in 1..n {
        let dy = boxes[y_order[k]][0][1] - boxes[y_order[k - 1]][0][1];
        line_ids[k] = line_ids[k - 1] + i32::from(dy >= BOX_SORT_Y_THRESHOLD);
    }
    // lexsort((x, line_ids)): primary line_ids, secondary x, stable (Rust sort_by is stable) — ties
    // keep the y-sorted position order, matching numpy.
    let mut pos: Vec<usize> = (0..n).collect();
    pos.sort_by(|&a, &b| {
        line_ids[a]
            .cmp(&line_ids[b])
            .then_with(|| boxes[y_order[a]][0][0].cmp(&boxes[y_order[b]][0][0]))
    });
    pos.into_iter().map(|p| y_order[p]).collect()
}

pub(crate) type OcrBox = ((f64, f64, f64, f64), String, f64);

struct OcrRuntime<'a> {
    det_path: &'a str,
    rec_path: &'a str,
    dict_path: &'a str,
    config: &'a OnnxSessionConfig,
    config_key: &'a str,
}

fn detector_map_dimensions(shape: &[usize], values: usize) -> Result<(usize, usize), String> {
    match shape {
        [1, 1, height, width]
            if *height > 0 && *width > 0 && height.checked_mul(*width) == Some(values) =>
        {
            Ok((*height, *width))
        }
        _ => Err(format!(
            "ocr_page: expected detector output [1, 1, H, W] with positive dimensions and matching payload, got {shape:?} with {values} values"
        )),
    }
}

fn run(
    runtime: &OcrRuntime<'_>,
    rgb: &[u8],
    ori_w: usize,
    ori_h: usize,
) -> Result<Vec<OcrBox>, String> {
    if rgb.len() != ori_w * ori_h * 3 {
        return Err(format!("ocr_page: rgb len {} != w*h*3", rgb.len()));
    }
    // preprocess_img: bound the whole image to [min_side, max_side] BEFORE detection; boxes are
    // mapped back at the end.
    let (w, h, ratio_h, ratio_w, rgb_bytes) =
        resize_bounds(rgb, ori_w, ori_h, RESIZE_MIN_SIDE, RESIZE_MAX_SIDE);

    let OnnxOutput {
        value: (shape, pred),
        mut evidence,
    } = det_infer_impl(
        runtime.det_path,
        &rgb_bytes,
        w,
        h,
        runtime.config,
        runtime.config_key,
    )?;
    let (ph, pw) = detector_map_dimensions(&shape, pred.len())?;
    let (boxes, _det_scores) =
        postprocess(&pred, ph, pw, w, h, BOX_THRESH, UNCLIP_RATIO, USE_DILATION)?;
    if boxes.is_empty() {
        evidence.record(runtime.config);
        return Ok(Vec::new());
    }
    let order = sort_boxes(&boxes);

    // Perspective-crop each box (in the resized frame), then recognize the batch in reading order.
    let mut crops: Vec<(Vec<u8>, u32, u32)> = Vec::with_capacity(order.len());
    for &i in &order {
        let quad = &boxes[i];
        let quad_f: [[f64; 2]; 4] = std::array::from_fn(|j| [quad[j][0] as f64, quad[j][1] as f64]);
        let (cw, ch, cb) = crop_rotate(&rgb_bytes, w, h, &quad_f)?;
        crops.push((cb, cw as u32, ch as u32));
    }
    let rec_out = recognize_batch(
        runtime.rec_path,
        runtime.dict_path,
        &crops,
        runtime.config,
        runtime.config_key,
    )?
    .ok_or_else(|| "ocr_page: nonempty detections produced no recognizer execution".to_string())?;
    evidence.merge(&rec_out.evidence);

    // Filter (text_score + drop-empty), scale each surviving box back to the ORIGINAL frame in
    // float32 (matching numpy), and collapse to the axis-aligned, clamped bbox (`_polygon_to_bbox`).
    let (rw, rh) = (ratio_w as f32, ratio_h as f32);
    let (ow, oh) = (ori_w as f32, ori_h as f32);
    let mut out = Vec::new();
    for (&i, (text, score)) in order.iter().zip(rec_out.value.iter()) {
        if *score < TEXT_SCORE || text.trim().is_empty() {
            continue;
        }
        let quad = &boxes[i];
        let mut xs = [0f32; 4];
        let mut ys = [0f32; 4];
        for j in 0..4 {
            xs[j] = ((quad[j][0] as f32) * rw).clamp(0.0, ow);
            ys[j] = ((quad[j][1] as f32) * rh).clamp(0.0, oh);
        }
        // _polygon_to_bbox: widen to f64, min/max, clamp to [0, dim]; drop degenerate.
        let l = (xs.iter().copied().fold(f32::INFINITY, f32::min) as f64).max(0.0);
        let t = (ys.iter().copied().fold(f32::INFINITY, f32::min) as f64).max(0.0);
        let r = (xs.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64).min(ori_w as f64);
        let b = (ys.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64).min(ori_h as f64);
        if r <= l || b <= t {
            continue;
        }
        out.push(((l, t, r, b), text.clone(), *score as f64));
    }
    evidence.record(runtime.config);
    Ok(out)
}

/// Python entry: run the whole OCR engine on a (letterbox-padded) RGB frame. Returns, in reading
/// order, `((left, top, right, bottom), text, score)` per kept detection — axis-aligned boxes in the
/// input frame's pixel coords, ready for `_unpad_bbox`. `rgb` = row-major HWC uint8 RGB (`w`×`h`).
#[pyfunction]
#[pyo3(signature = (det_path, rec_path, dict_path, rgb, w, h, onnx_config=None))]
// Seven Python arguments plus PyO3's interpreter token form this stable native boundary; internal
// execution is grouped in `OcrRuntime` above so only the FFI signature needs the lint exception.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ocr_page(
    py: Python<'_>,
    det_path: &str,
    rec_path: &str,
    dict_path: &str,
    rgb: &[u8],
    w: usize,
    h: usize,
    onnx_config: Option<&str>,
) -> PyResult<Vec<OcrBox>> {
    let config = OnnxSessionConfig::parse_for(onnx_config, "document_ocr")
        .map_err(PyRuntimeError::new_err)?;
    let config_key = config.cache_key().map_err(PyRuntimeError::new_err)?;
    let (det_path, rec_path, dict_path) = (
        det_path.to_string(),
        rec_path.to_string(),
        dict_path.to_string(),
    );
    let rgb = rgb.to_vec();
    py.detach(move || {
        let runtime = OcrRuntime {
            det_path: &det_path,
            rec_path: &rec_path,
            dict_path: &dict_path,
            config: &config,
            config_key: &config_key,
        };
        run(&runtime, &rgb, w, h)
    })
    .map_err(PyRuntimeError::new_err)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detector_map_rejects_malformed_shapes_without_indexing() {
        for (shape, values) in [
            (vec![], 0),
            (vec![1, 4, 4], 16),
            (vec![1, 1, 4, 4, 1], 16),
            (vec![2, 1, 4, 4], 32),
            (vec![1, 2, 4, 4], 32),
            (vec![1, 1, 0, 4], 0),
            (vec![1, 1, 4, 0], 0),
            (vec![1, 1, 4, 4], 15),
            (vec![1, 1, usize::MAX, 2], 0),
        ] {
            assert!(
                detector_map_dimensions(&shape, values).is_err(),
                "{shape:?}"
            );
        }
        assert_eq!(detector_map_dimensions(&[1, 1, 3, 5], 15), Ok((3, 5)));
    }

    #[test]
    fn box_sort_matches_rapidocr_line_order() {
        let boxes = vec![
            [[80, 11], [110, 11], [110, 21], [80, 21]],
            [[12, 44], [42, 44], [42, 54], [12, 54]],
            [[10, 10], [40, 10], [40, 20], [10, 20]],
        ];
        assert_eq!(sort_boxes(&boxes), vec![2, 0, 1]);
    }
}
