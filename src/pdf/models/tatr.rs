//! Native TATR (table-structure) model.
//!
//! Owns the `ort::Session` and performs DetrImageProcessor-style preprocessing (aspect-preserving resize,
//! rescale, ImageNet normalize) and the DETR postprocess (softmax → best class → threshold →
//! cxcywh→xyxy → sort) natively, and hands Python finished `TableDetection`s.
//!
//! **Resize.** TATR's Python path resizes with PIL BILINEAR (`DetrImageProcessor` uses Pillow). The
//! preprocess here calls `pil_resize::resize_rgb`, a byte-exact port of Pillow's antialiased BILINEAR
//! resampler (`Resample.c`), so the model input is bit-identical to the Python path — no sub-pixel
//! shift, no bench delta (`overall_mean`/`teds`/`mhs` unchanged).

use std::sync::{Arc, LazyLock, Mutex};

use ort::session::Session;
use ort::value::Tensor;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use std::collections::HashMap;

use crate::model_cache::{model_cache, ModelCache};
use crate::onnx_session::{load_session, OnnxEvidence, OnnxSessionConfig};
use crate::pdf::parse::parse_types::TableDetection;

/// Session pool size. On an accelerator the pool is used round-robin (see `model`) so table
/// crops from concurrently assembled pages run on different sessions: one session's mutex had
/// serialized 163 tables at 247 ms each — 40s of a 552-page corpus's 75s wall — behind four
/// assembly workers, against 91 ms per table when measured alone. Table crops rarely repeat a
/// shape, so keying by shape (as the OCR pools do) would not help; round-robin does. On CPU the
/// pool holds one session per configuration.
const MAX_TATR_MODELS: usize = 4;
static NEXT_SLOT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct TatrModel {
    session: Mutex<Session>,
    evidence: OnnxEvidence,
    input_name: String,
    logits_name: String,
    boxes_name: String,
}

static MODELS: LazyLock<ModelCache<TatrModel>> = LazyLock::new(|| model_cache(MAX_TATR_MODELS));

fn load(path: &str, config: &OnnxSessionConfig) -> Result<TatrModel, String> {
    // `commit_from_file` resolves the external-data `.onnx.data` sidecar relative to the `.onnx`
    // directory, exactly as onnxruntime does under the Python path.
    let (session, evidence) = load_session(path, config).map_err(|e| format!("tatr: {e}"))?;
    let input_name = session
        .inputs
        .first()
        .map(|i| i.name.clone())
        .ok_or_else(|| "tatr: model has no input".to_string())?;
    let logits_name = session
        .outputs
        .first()
        .map(|o| o.name.clone())
        .ok_or_else(|| "tatr: model has no logits output".to_string())?;
    let boxes_name = session
        .outputs
        .get(1)
        .map(|o| o.name.clone())
        .ok_or_else(|| "tatr: model has no boxes output".to_string())?;
    Ok(TatrModel {
        session: Mutex::new(session),
        evidence,
        input_name,
        logits_name,
        boxes_name,
    })
}

fn model(
    path: &str,
    config: &OnnxSessionConfig,
    config_key: &str,
) -> Result<Arc<TatrModel>, String> {
    let accelerated = config
        .providers()
        .iter()
        .any(|p| p != "CPUExecutionProvider");
    let key = if accelerated {
        let slot = NEXT_SLOT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % MAX_TATR_MODELS;
        format!("{path}\u{1}{config_key}\u{1}{slot}")
    } else {
        format!("{path}\u{1}{config_key}")
    };
    MODELS.get_or_insert_with(&key, || load(path, config).map(Arc::new))
}

/// Aspect-preserving target size — byte-for-byte `_resize_for_tatr`: shortest edge → `shortest`,
/// but if the longest would then exceed `longest`, scale by the long edge instead.
fn resize_dims(w: u32, h: u32, shortest: u32, longest: u32) -> (u32, u32) {
    let (short, long) = if w < h { (w, h) } else { (h, w) };
    let mut scale = shortest as f64 / short as f64;
    if long as f64 * scale > longest as f64 {
        scale = longest as f64 / long as f64;
    }
    (
        (w as f64 * scale).round() as u32,
        (h as f64 * scale).round() as u32,
    )
}

/// One kept detection: `(label_id, (x0, y0, x1, y1) in ORIGINAL-crop px, confidence)`.
type RawDetection = (i64, (f64, f64, f64, f64), f64);

/// Preprocess → infer → DETR postprocess, returning kept detections sorted by descending score.
#[allow(clippy::too_many_arguments)]
fn infer(
    model_path: &str,
    rgb: &[u8],
    w: u32,
    h: u32,
    shortest: u32,
    longest: u32,
    mean: [f32; 3],
    std: [f32; 3],
    rescale: f32,
    threshold: f64,
    config: &OnnxSessionConfig,
    config_key: &str,
) -> Result<Vec<RawDetection>, String> {
    let (nw, nh) = resize_dims(w, h, shortest, longest);
    // Bit-exact PIL BILINEAR resize (DetrImageProcessor uses PIL under the hood).
    let (rw, rh) = (nw as usize, nh as usize);
    let resized = crate::pdf::models::pil_resize::resize_rgb(rgb, w as usize, h as usize, rw, rh)?;

    // HWC uint8 → CHW f32, rescale (÷255) + ImageNet normalize, per channel. Matches
    // `arr * rescale_factor` then `(arr - mean) / std` then `transpose(2,0,1)`.
    let mut tensor = vec![0f32; 3 * rw * rh];
    for y in 0..rh {
        for x in 0..rw {
            let p = (y * rw + x) * 3;
            for c in 0..3 {
                let v = resized[p + c] as f32 * rescale;
                tensor[c * rw * rh + y * rw + x] = (v - mean[c]) / std[c];
            }
        }
    }

    let m = model(model_path, config, config_key)?;
    let mut sess = m
        .session
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let t = Tensor::from_array((vec![1usize, 3, rh, rw], tensor))
        .map_err(|e| format!("tatr: tensor: {e}"))?;
    let input = m.input_name.as_str();
    let outputs = sess
        .run(ort::inputs![input => t])
        .map_err(|e| format!("tatr: run: {e}"))?;
    let (lshape, logits) = outputs
        .get(m.logits_name.as_str())
        .ok_or_else(|| format!("tatr: no logits `{}`", m.logits_name))?
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("tatr: extract logits: {e}"))?;
    let (bshape, boxes) = outputs
        .get(m.boxes_name.as_str())
        .ok_or_else(|| format!("tatr: no boxes `{}`", m.boxes_name))?
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("tatr: extract boxes: {e}"))?;

    let kept = postprocess(lshape, logits, bshape, boxes, (w, h), threshold)?;
    m.evidence.record(config);
    Ok(kept)
}

fn postprocess(
    lshape: &[i64],
    logits: &[f32],
    bshape: &[i64],
    boxes: &[f32],
    image_size: (u32, u32),
    threshold: f64,
) -> Result<Vec<RawDetection>, String> {
    // logits: (1, Q, C+1); boxes: (1, Q, 4) cxcywh normalized.
    let [1, queries, classes] = lshape else {
        return Err(format!(
            "tatr: expected logits shape (1, Q, C+1), got {lshape:?}"
        ));
    };
    let q =
        usize::try_from(*queries).map_err(|_| format!("tatr: invalid query count {queries}"))?;
    let cc = usize::try_from(*classes)
        .ok()
        .filter(|&count| count >= 2)
        .ok_or_else(|| format!("tatr: expected object and no-object classes, got {classes}"))?;
    if bshape != [1, *queries, 4]
        || q.checked_mul(cc) != Some(logits.len())
        || q.checked_mul(4) != Some(boxes.len())
    {
        return Err("tatr: logits/boxes shapes and payload lengths disagree".to_string());
    }
    let nobj = cc - 1; // drop the "no object" class
    let (w, h) = image_size;
    let (img_w, img_h) = (w as f64, h as f64);

    let mut kept: Vec<RawDetection> = Vec::new();
    for i in 0..q {
        let row = &logits[i * cc..(i + 1) * cc];
        // softmax over C+1 for numeric stability, but we only need the object classes' probs.
        let maxv = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let denom: f32 = row.iter().map(|&v| (v - maxv).exp()).sum();
        // best OBJECT class (indices 0..nobj) by probability == by logit (softmax is monotone),
        // but compute the actual prob for the score/threshold.
        let mut best_c = 0usize;
        let mut best_logit = f32::NEG_INFINITY;
        for (c, &lg) in row.iter().take(nobj).enumerate() {
            if lg > best_logit {
                best_logit = lg;
                best_c = c;
            }
        }
        let best_score = ((best_logit - maxv).exp() / denom) as f64;
        if best_score < threshold {
            continue;
        }
        let b = &boxes[i * 4..i * 4 + 4];
        let (cx, cy, bw, bh) = (
            b[0] as f64 * img_w,
            b[1] as f64 * img_h,
            b[2] as f64 * img_w,
            b[3] as f64 * img_h,
        );
        kept.push((
            best_c as i64,
            (cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh),
            best_score,
        ));
    }
    // Explicit stable-ascending-then-reverse policy: a stable ascending sort by
    // score then reverse the whole vec. (A stable DESCENDING sort would keep tied scores in input
    // order; a stable argsort followed by reversal yields them in REVERSE input order — the difference that matters if a
    // downstream step is order-sensitive on equal-confidence detections.)
    kept.sort_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal));
    kept.reverse();
    Ok(kept)
}

/// Python entry: run TATR on an RGB crop and return `TableDetection`s (label mapped via `id2label`,
/// unknown ids skipped, ordered by descending confidence). Preprocess/infer/postprocess are all
/// native; Python only wraps the list in a `TableStructureResult`.
#[pyfunction]
#[pyo3(signature = (model_path, rgb, w, h, shortest_edge, longest_edge, image_mean, image_std, rescale_factor, score_threshold, id2label, onnx_config=None))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn tatr_detect(
    py: Python<'_>,
    model_path: &str,
    rgb: &[u8],
    w: u32,
    h: u32,
    shortest_edge: u32,
    longest_edge: u32,
    image_mean: [f32; 3],
    image_std: [f32; 3],
    rescale_factor: f32,
    score_threshold: f64,
    id2label: HashMap<i64, Py<PyAny>>,
    onnx_config: Option<&str>,
) -> PyResult<Vec<Py<TableDetection>>> {
    let config = OnnxSessionConfig::parse_for(onnx_config, "document_table_structure")
        .map_err(PyRuntimeError::new_err)?;
    let config_key = config.cache_key().map_err(PyRuntimeError::new_err)?;
    let model_path = model_path.to_string();
    let rgb = rgb.to_vec();
    let kept = py
        .detach(move || {
            infer(
                &model_path,
                &rgb,
                w,
                h,
                shortest_edge,
                longest_edge,
                image_mean,
                image_std,
                rescale_factor,
                score_threshold,
                &config,
                &config_key,
            )
        })
        .map_err(PyRuntimeError::new_err)?;

    let mut out = Vec::with_capacity(kept.len());
    for (label_id, bbox, confidence) in kept {
        let Some(label) = id2label.get(&label_id) else {
            continue;
        };
        out.push(Py::new(
            py,
            TableDetection {
                label: label.clone_ref(py),
                bbox,
                confidence,
            },
        )?);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_detections_return_errors() {
        for shape in [
            vec![],
            vec![1],
            vec![1, 1],
            vec![2, 1, 2],
            vec![1, -1, 2],
            vec![1, 1, 0],
            vec![1, 1, 1],
        ] {
            assert!(postprocess(&shape, &[0.; 2], &[1, 1, 4], &[0.; 4], (10, 10), 0.).is_err());
        }
        for (shape, len) in [(vec![1, 2, 4], 4), (vec![1, 1, 4], 3), (vec![1, 1, 4], 5)] {
            assert!(
                postprocess(&[1, 1, 2], &[0.; 2], &shape, &vec![0.; len], (10, 10), 0.).is_err()
            );
        }
        assert!(postprocess(&[1, 1, 2], &[0.], &[1, 1, 4], &[0.; 4], (10, 10), 0.).is_err());
    }

    #[test]
    fn native_detections_preserve_geometry_threshold_and_ties() {
        let logits = [2., 0., 0., 2., 0., 0.];
        let boxes = [0.5, 0.5, 0.5, 0.5, 0.25, 0.25, 0.5, 0.5];
        let result = postprocess(&[1, 2, 3], &logits, &[1, 2, 4], &boxes, (100, 200), 0.5).unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result[0].0, 0);
        assert_eq!(result[0].1, (0., 0., 50., 100.));
        assert_eq!(result[1].1, (25., 50., 75., 150.));
        assert!(
            postprocess(&[1, 2, 3], &logits, &[1, 2, 4], &boxes, (100, 200), 0.9)
                .unwrap()
                .is_empty()
        );
        assert!(
            postprocess(&[1, 0, 3], &[], &[1, 0, 4], &[], (100, 200), 0.5)
                .unwrap()
                .is_empty()
        );
    }
}
