//! PP-OCRv5 DBNet text-detection preprocessing and ONNX inference.
//!
//! The fused `ocr_page` path calls [`infer`] directly; Python-visible crop rotation and DBNet
//! postprocessing live in `ocr_det`. This module owns only the shared resize/inference core.

use std::sync::{Arc, LazyLock, Mutex};

use ort::session::Session;
use ort::value::Tensor;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::model_cache::{count_cache, model_cache, ModelCache, SessionPool, SessionSlot};
use crate::onnx_session::{load_session, OnnxEvidence, OnnxOutput, OnnxSessionConfig};
use crate::pdf::models::rec::resize_bilinear_cv2;

/// Sessions pinned to one recurring input shape each, per configuration (see `slot`): this bounds
/// how many shapes stay warm at once — and how much GPU memory the pool holds: every session owns
/// an arena, small now that CUDA sessions skip memory-pattern planning (see `session_builder`; with
/// it, each was ~4-5 GB). Pins are first-come and never evicted (see `SessionPool`).
const MAX_DET_PINNED_SHAPES: usize = 8;
/// Shared sessions for first-seen and unpinned shapes when the OCR plan asks for more than one
/// (the CUDA profile): identical copies taken round-robin, so those runs do not queue on one lock.
/// CPU plans keep one.
const MAX_DET_SHARED_SESSIONS: usize = 4;
/// Configurations with resident pools. A configuration past this evicts a whole pool — its sessions
/// and pins together — bounding cache-resident pools to this many times `8 + 4` detector sessions.
/// Active Arc owners can keep evicted pools alive.
const MAX_DET_CONFIGURATIONS: usize = 2;
const LIMIT_SIDE_LEN: f64 = 736.0; // limit_type = "min": upscale the shorter side to this

struct DetModel {
    session: Mutex<Session>,
    evidence: OnnxEvidence,
    input_name: String,
    output_name: String,
}

type DetPool = SessionPool<(usize, usize), DetModel>;
static POOLS: LazyLock<ModelCache<DetPool>> = LazyLock::new(|| model_cache(MAX_DET_CONFIGURATIONS));
/// Recent shape membership, not lifetime counters. This hint only chooses a warm
/// session bucket, so forgetting an old shape affects reuse, never OCR semantics.
type SeenShapes = quick_cache::sync::Cache<(usize, usize), ()>;
static SHAPES_SEEN: LazyLock<SeenShapes> = LazyLock::new(|| count_cache(4096));

fn shape_recurs(seen: &SeenShapes, shape: (usize, usize)) -> bool {
    let mut first = false;
    seen.get_or_insert_with(&shape, || {
        first = true;
        Ok::<_, std::convert::Infallible>(())
    })
    .expect("shape membership cannot fail");
    !first
}

fn load(path: &str, config: &OnnxSessionConfig) -> Result<DetModel, String> {
    let (session, evidence) = load_session(path, config).map_err(|e| format!("det: {e}"))?;
    let input_name = session
        .inputs
        .first()
        .map(|i| i.name.clone())
        .ok_or_else(|| "det: model has no input".to_string())?;
    let output_name = session
        .outputs
        .first()
        .map(|o| o.name.clone())
        .ok_or_else(|| "det: model has no output".to_string())?;
    Ok(DetModel {
        session: Mutex::new(session),
        evidence,
        input_name,
        output_name,
    })
}

/// The configuration pool; slot/get selects a shared or shape-pinned session. ONNX Runtime's
/// CUDA `Conv` keeps its cuDNN descriptors and plan for the LAST input shape only, per session: a
/// run whose `(h, w)` differs from that session's previous run rebuilds them for every conv in the
/// graph, measured at ~70 ms against ~6 ms for a repeat on an RTX A6000 (and ~80 ms to build a
/// fresh session). Page crops rarely repeat back to back but do recur — a scanned deck's full-page
/// crops share a handful of shapes — so pinning a session per shape keeps each recurring shape
/// warm. Same graph, same input, same output. On CPU there is no per-shape state, so one session
/// serves every shape.
///
/// Pins avoid capacity eviction within a pool: rebuilding one costs more than the cuDNN plan it keeps warm
/// and takes the CUDA context's process-wide lock, so a pool that evicted under a working set
/// larger than its pins rebuilt a session on nearly every crop. Failure recovery can replace
/// sessions, and configuration eviction removes the cache's pool owner.
fn pool(path: &str, config_key: &str) -> Result<Arc<DetPool>, String> {
    POOLS.get_or_insert_with(&format!("{path}\u{1}{config_key}"), || {
        Ok(Arc::new(SessionPool::new(
            MAX_DET_PINNED_SHAPES,
            MAX_DET_SHARED_SESSIONS,
        )))
    })
}

/// The slot for one run: the shape's pin when it recurs and a pin is available, otherwise a shared
/// session. First-seen and unpinned crops share so a long tail of shapes cannot churn hot sessions
/// and their arenas.
fn slot(
    pool: &DetPool,
    config: &OnnxSessionConfig,
    shape: (usize, usize),
) -> SessionSlot<(usize, usize)> {
    let accelerated = config
        .providers()
        .iter()
        .any(|p| p != "CPUExecutionProvider");
    let pinnable = accelerated && shape_recurs(&SHAPES_SEEN, shape);
    pool.slot(pinnable.then_some(shape), config.shared_sessions())
}

/// Network input size: shorter side upscaled to 736 (aspect preserved, or 1.0 if already >= 736),
/// each side snapped to the nearest multiple of 32. Faithful to `DetPreProcess.resize`, INCLUDING
/// its two-step rounding — the scaled side is TRUNCATED to an int first (`int(h * ratio)`) and only
/// then divided by 32 and rounded (Python `round` = ties-to-even). Folding the two steps into one
/// `round(x / 32)` picks a different multiple of 32 whenever the truncation crosses a .5 boundary,
/// which feeds the detector a differently-sized image and changes every box on the page.
fn det_resize_dims(w: usize, h: usize) -> (usize, usize) {
    let (wf, hf) = (w as f64, h as f64);
    let ratio = if wf.min(hf) < LIMIT_SIDE_LEN {
        if hf < wf {
            LIMIT_SIDE_LEN / hf
        } else {
            LIMIT_SIDE_LEN / wf
        }
    } else {
        1.0
    };
    let snap = |x: f64| -> usize {
        let n = x as usize;
        (((n as f64) / 32.0).round_ties_even() as usize).max(1) * 32
    };
    (snap(wf * ratio), snap(hf * ratio))
}

/// Preprocess an RGB crop/page to the DBNet input tensor `(1,3,dh,dw)` + the (dw,dh) it used.
pub(crate) fn preprocess(rgb: &[u8], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let (dw, dh) = det_resize_dims(w, h);
    let resized = resize_bilinear_cv2(rgb, w, h, dw, dh);
    // `DetPreProcess.normalize` is `(px * (1/255) - mean) / std` with mean = std = 0.5. The
    // MULTIPLY by the f32 reciprocal is load-bearing: `px / 127.5 - 1` is algebraically the same
    // number but a different f32 for 111 of the 256 byte values, and the detector is a CNN — one
    // differing input value makes the whole probability map differ.
    const INV_255: f32 = 1.0 / 255.0;
    let mut chw = vec![0f32; 3 * dh * dw];
    for y in 0..dh {
        for x in 0..dw {
            for c in 0..3 {
                let v = resized[(y * dw + x) * 3 + c] as f32 * INV_255;
                chw[c * dh * dw + y * dw + x] = (v - 0.5) / 0.5;
            }
        }
    }
    (chw, dw, dh)
}

pub(crate) type DetectorOutput = OnnxOutput<(Vec<usize>, Vec<f32>)>;

/// Run DBNet and return the probability map plus evidence from the successful session.
pub(crate) fn infer(
    model_path: &str,
    rgb: &[u8],
    w: usize,
    h: usize,
    config: &OnnxSessionConfig,
    config_key: &str,
) -> Result<DetectorOutput, String> {
    if rgb.len() != w * h * 3 {
        return Err(format!("det: rgb len {} != w*h*3", rgb.len()));
    }
    let (chw, dw, dh) = preprocess(rgb, w, h);
    let pool = pool(model_path, config_key)?;
    let slot = slot(&pool, config, (dh, dw));
    let m = pool.get(&slot, || load(model_path, config))?;
    match run_once(&m, &chw, dw, dh) {
        Ok(value) => Ok(OnnxOutput {
            value,
            evidence: m.evidence.clone(),
        }),
        Err(e) => {
            // On failure, drop the configuration's sessions to release arenas and discard
            // poisoned accelerator state, then retry once with a fresh session.
            drop(m);
            pool.clear();
            let m2 = pool.get(&slot, || load(model_path, config))?;
            run_once(&m2, &chw, dw, dh)
                .map_err(|e2| format!("{e} (retry on a fresh session: {e2})"))
                .map(|value| OnnxOutput {
                    value,
                    evidence: m2.evidence.clone(),
                })
        }
    }
}

/// One detector run over the preprocessed CHW input; holds the session lock only for the call.
fn run_once(
    m: &DetModel,
    chw: &[f32],
    dw: usize,
    dh: usize,
) -> Result<(Vec<usize>, Vec<f32>), String> {
    let mut sess = m
        .session
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let t = Tensor::from_array((vec![1usize, 3, dh, dw], chw.to_vec()))
        .map_err(|e| format!("det: tensor: {e}"))?;
    let input = m.input_name.as_str();
    let outputs = sess
        .run(ort::inputs![input => t])
        .map_err(|e| format!("det: run: {e}"))?;
    let (oshape, odata) = outputs
        .get(m.output_name.as_str())
        .ok_or_else(|| format!("det: no output `{}`", m.output_name))?
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("det: extract: {e}"))?;
    Ok((oshape.iter().map(|&d| d as usize).collect(), odata.to_vec()))
}

pub(crate) fn resize_bounds(
    rgb: &[u8],
    w: usize,
    h: usize,
    min_side: f64,
    max_side: f64,
) -> (usize, usize, f64, f64, Vec<u8>) {
    // `int(side * ratio)` then `int(round(side / 32) * 32)` — the same two-step as `det_resize_dims`.
    let snap = |x: f64| -> usize { (((x as usize) as f64 / 32.0).round_ties_even() as usize) * 32 };
    let (mut cw, mut ch) = (w, h);
    let (mut ratio_h, mut ratio_w) = (1.0f64, 1.0f64);
    let step = |cw: &mut usize, ch: &mut usize, ratio: f64, rh: &mut f64, rw: &mut f64| {
        let (nw, nh) = (snap(*cw as f64 * ratio), snap(*ch as f64 * ratio));
        if nw == 0 || nh == 0 {
            return false;
        }
        *rh = *ch as f64 / nh as f64;
        *rw = *cw as f64 / nw as f64;
        *cw = nw;
        *ch = nh;
        true
    };
    let mut out = rgb.to_vec();
    let mut resized_any = false;
    if ch.max(cw) as f64 > max_side {
        let ratio = if ch > cw {
            max_side / ch as f64
        } else {
            max_side / cw as f64
        };
        let (pw, ph) = (cw, ch);
        if step(&mut cw, &mut ch, ratio, &mut ratio_h, &mut ratio_w) {
            out = resize_bilinear_cv2(&out, pw, ph, cw, ch);
            resized_any = true;
        }
    }
    if (ch.min(cw) as f64) < min_side {
        let ratio = if ch < cw {
            min_side / ch as f64
        } else {
            min_side / cw as f64
        };
        let (pw, ph) = (cw, ch);
        if step(&mut cw, &mut ch, ratio, &mut ratio_h, &mut ratio_w) {
            out = resize_bilinear_cv2(&out, pw, ph, cw, ch);
            resized_any = true;
        }
    }
    if !resized_any {
        return (w, h, 1.0, 1.0, out);
    }
    (cw, ch, ratio_h, ratio_w, out)
}

/// Python entry point for [`resize_bounds`]. Returns `(new_w, new_h, ratio_h, ratio_w, rgb_bytes)`.
#[pyfunction]
#[pyo3(signature = (rgb, w, h, min_side=30.0, max_side=2000.0))]
pub(crate) fn ocr_resize_bounds<'py>(
    py: Python<'py>,
    rgb: &[u8],
    w: usize,
    h: usize,
    min_side: f64,
    max_side: f64,
) -> PyResult<(usize, usize, f64, f64, Bound<'py, PyBytes>)> {
    if rgb.len() != w * h * 3 {
        return Err(PyValueError::new_err(format!(
            "ocr_resize_bounds: rgb len {} != w*h*3 {}",
            rgb.len(),
            w * h * 3
        )));
    }
    let owned = rgb.to_vec();
    let (nw, nh, rh, rw, out) = py.detach(move || resize_bounds(&owned, w, h, min_side, max_side));
    Ok((nw, nh, rh, rw, PyBytes::new(py, &out)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recurring_shape_hint_uses_bounded_shared_cache() {
        let seen = count_cache(4);
        assert!(!shape_recurs(&seen, (736, 960)));
        assert!(shape_recurs(&seen, (736, 960)));
        for width in 1..1000 {
            shape_recurs(&seen, (736, width * 32));
        }
        assert!(seen.len() <= 4);
    }
}
