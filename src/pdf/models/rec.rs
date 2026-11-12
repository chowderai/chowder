//! Native PP-OCRv5 recognition: shared crop preprocessing, bounded ONNX session
//! pooling, aspect-sorted microbatches and dictionary-owned CTC decoding.
//!
//! Faithful to RapidOCR (`rapidocr/ch_ppocr_rec`): height 48, aspect-preserving width, `cv2`-style
//! bilinear resize (half-pixel-center, NO antialiasing on downscale — matches `cv2.INTER_LINEAR`,
//! not the `image` crate's antialiasing `Triangle`), normalize `(px/255 - 0.5)/0.5` in [-1,1],
//! HWC->CHW, right zero-pad; RGB (chowder feeds RGB, no BGR swap); the model output is POST-SOFTMAX.
//! CTC: argmax per timestep, collapse consecutive duplicates, THEN drop blank (index 0); char table
//! = ["blank"] + 436 dict chars + [" "] (space at 437).
//!
//! [`recognize_batch`] sorts crops by aspect and uses bounded groups with a shared
//! padded width. Width buckets and fixed batch padding keep accelerator session
//! shapes stable; they are part of the current recognizer contract.

use std::sync::{Arc, LazyLock, Mutex};

use crate::model_cache::{model_cache, ModelCache, SessionPool, SessionSlot};
use crate::onnx_session::{load_session, OnnxEvidence, OnnxOutput, OnnxSessionConfig};
use ort::session::Session;
use ort::value::Tensor;

/// Sessions pinned to one padded-width bucket each, per configuration (see `slot`): this bounds how
/// many buckets stay warm at once. Pins are first-come and never evicted (see `SessionPool`).
const MAX_REC_PINNED_BUCKETS: usize = 8;
/// Shared sessions for unpinned buckets, and CPU, when the OCR plan asks for more than one (the
/// CUDA profile): identical copies taken round-robin. CPU plans keep one.
const MAX_REC_SHARED_SESSIONS: usize = 4;
/// Configurations with resident pools. A configuration past this evicts a whole pool — its sessions
/// and pins together — bounding cache-resident pools to this many times `8 + 4` recognizer sessions.
/// Active Arc owners can keep evicted pools alive.
const MAX_REC_CONFIGURATIONS: usize = 2;
pub(crate) const REC_H: usize = 48;
const REC_BASE_W: f32 = 320.0; // the floor width; max_wh_ratio floor = 320/48
pub(crate) const REC_BATCH: usize = 6;
/// Padded-width bucket. ONNX Runtime's CUDA `Conv` keeps its cuDNN descriptors and plan for the
/// LAST input shape only, so every run whose `(batch, width)` differs from the previous run rebuilds
/// them for every conv in the graph: measured ~55 ms per shape change against ~4 ms for a repeat on
/// an RTX A6000, and RapidOCR's exact per-group widths made nearly every run a change. Group widths
/// are rounded up to a multiple of this (RapidOCR's own 320 floor stays the floor: padding narrow
/// crops much wider made the recognizer hallucinate glyphs from the padding), every group is padded
/// to `REC_BATCH` samples, and (on an accelerator) up to eight buckets pin their own session. Overflow buckets use shared sessions
/// and may change shape between runs. Extra columns are the same
/// mid-gray zero padding RapidOCR already applies to every crop narrower than its group's widest;
/// extra samples are all-padding and their outputs are discarded.
const REC_WIDTH_BUCKET: usize = 320;

struct RecModel {
    session: Mutex<Session>,
    evidence: OnnxEvidence,
    /// index -> char string. [0]="blank" (removed), [1..=436]=dict, [437]=" ".
    chars: Vec<String>,
    input_name: String,
    output_name: String,
}

type RecPool = SessionPool<usize, RecModel>;
static POOLS: LazyLock<ModelCache<RecPool>> = LazyLock::new(|| model_cache(MAX_REC_CONFIGURATIONS));

pub(crate) fn load_chars(dict_path: &str) -> Result<Vec<String>, String> {
    let dict =
        std::fs::read_to_string(dict_path).map_err(|e| format!("rec: dict {dict_path}: {e}"))?;
    // Each line is one char; strip only the line terminator (a line may itself be a space char).
    let dict_chars = dict
        .split('\n')
        .map(|line| line.strip_suffix('\r').unwrap_or(line).to_string())
        .enumerate()
        .filter(|(index, character)| !(*index > 0 && character.is_empty()))
        .map(|(_, character)| character);
    let mut chars = vec!["blank".to_string()];
    chars.extend(dict_chars);
    chars.push(" ".to_string());
    Ok(chars)
}

fn load(model_path: &str, dict_path: &str, config: &OnnxSessionConfig) -> Result<RecModel, String> {
    let (session, evidence) = load_session(model_path, config).map_err(|e| format!("rec: {e}"))?;
    let input_name = session
        .inputs
        .first()
        .map(|i| i.name.clone())
        .ok_or_else(|| "rec: model has no input".to_string())?;
    let output_name = session
        .outputs
        .first()
        .map(|o| o.name.clone())
        .ok_or_else(|| "rec: model has no output".to_string())?;
    let chars = load_chars(dict_path)?;
    Ok(RecModel {
        session: Mutex::new(session),
        evidence,
        chars,
        input_name,
        output_name,
    })
}

/// One recognizer run over a padded batch; holds the session lock only for the call. Returns
/// `(steps, classes, logits)` by value so the caller can evict the session on failure.
fn run_group(m: &RecModel, data: &[f32], pad_w: usize) -> Result<(usize, usize, Vec<f32>), String> {
    let mut sess = m
        .session
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let t = Tensor::from_array((vec![REC_BATCH, 3, REC_H, pad_w], data.to_vec()))
        .map_err(|e| format!("rec: tensor: {e}"))?;
    let input = m.input_name.as_str();
    let outputs = sess
        .run(ort::inputs![input => t])
        .map_err(|e| format!("rec: run: {e}"))?;
    let (oshape, odata) = outputs
        .get(m.output_name.as_str())
        .ok_or_else(|| format!("rec: no output `{}`", m.output_name))?
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("rec: extract: {e}"))?;
    Ok((oshape[1] as usize, oshape[2] as usize, odata.to_vec()))
}

/// Model, dictionary and runtime configuration jointly identify a pool of sessions.
fn pool_key(model_path: &str, dict_path: &str, config_key: &str) -> String {
    // The character table belongs to the session result, not to its caller.
    // Structured encoding prevents source-path separators from aliasing entries.
    serde_json::to_string(&(model_path, dict_path, config_key))
        .expect("recognizer key contains only strings")
}

fn pool(model_path: &str, dict_path: &str, config_key: &str) -> Result<Arc<RecPool>, String> {
    POOLS.get_or_insert_with(&pool_key(model_path, dict_path, config_key), || {
        Ok(Arc::new(SessionPool::new(
            MAX_REC_PINNED_BUCKETS,
            MAX_REC_SHARED_SESSIONS,
        )))
    })
}

/// The slot for one group: on an accelerator its padded-width bucket's pin while pins remain,
/// otherwise — and on CPU, where widths share one session — a shared session.
fn slot(pool: &RecPool, config: &OnnxSessionConfig, pad_w: usize) -> SessionSlot<usize> {
    let accelerated = config
        .providers()
        .iter()
        .any(|p| p != "CPUExecutionProvider");
    pool.slot(accelerated.then_some(pad_w), config.shared_sessions())
}

/// Bit-exact `cv2.resize(..., INTER_LINEAR)` of an HWC RGB `u8` image `sw`x`sh` -> `dw`x`dh`.
/// Reproduces OpenCV's 8U path exactly — validated bit-for-bit against `cv2.resize` on the whole
/// bench OCR corpus (both the detector's upscale and the recognizer's downscale) plus a random-size
/// fuzz. Three details are required for byte parity:
///
///  1. **The two axes clamp DIFFERENTLY.** OpenCV's setup loop pins the X coefficients at the
///     borders (`sx<0` or `sx>=sw-1` => `fx=0`, `sx` clamped) so the horizontal taps never leave the
///     row, but leaves the Y coefficients completely alone — only the fetched ROW INDEX is clipped.
///     A border output row therefore blends the SAME source row with two non-trivial weights, which
///     is not the same as one weight of 2048 under the truncating fixed-point cast below.
///  2. **Both coefficients are rounded independently** (`cvRound((1-f)*2048)` and `cvRound(f*2048)`),
///     not derived as `2048 - a1`.
///  3. **The vertical cast is the `>>4` / `>>16` chain**, not `(acc + 1<<21) >> 22`. OpenCV's uchar
///     `VResizeLinear` specialization narrows each row product to 16 bits first —
///     `((b*(H>>4))>>16)` — and the two truncations there are visible in the output byte.
///
/// NOT antialiased on downscale — matching cv2, unlike the `image` crate's `Triangle` (which merges
/// glyphs and flips argmax-boundary characters). `pub(crate)` so `det.rs` reuses it.
pub(crate) fn resize_bilinear_cv2(
    src: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> Vec<u8> {
    const BITS: i32 = 11; // INTER_RESIZE_COEF_BITS
    const SCALE: f32 = (1 << BITS) as f32; // INTER_RESIZE_COEF_SCALE = 2048
                                           // `cv::resize` short-circuits an identity resize to a plain copy.
    if dw == sw && dh == sh {
        return src.to_vec();
    }
    // Per-axis coefficient setup. `clamp_coef` is the X-vs-Y asymmetry from (1) above.
    let axis = |dst_n: usize, src_n: usize, clamp_coef: bool| -> (Vec<isize>, Vec<[i32; 2]>) {
        let scale = src_n as f64 / dst_n as f64;
        let mut ofs = vec![0isize; dst_n];
        let mut w = vec![[0i32; 2]; dst_n];
        for d in 0..dst_n {
            let mut f = ((d as f64 + 0.5) * scale - 0.5) as f32;
            let mut s = f.floor() as isize;
            f -= s as f32;
            if clamp_coef {
                if s < 0 {
                    s = 0;
                    f = 0.0;
                }
                if s >= src_n as isize - 1 {
                    s = src_n as isize - 1;
                    f = 0.0;
                }
            }
            ofs[d] = s;
            // `saturate_cast<short>(cbuf[k] * INTER_RESIZE_COEF_SCALE)`, i.e. cvRound =
            // ties-to-even, applied to each coefficient on its own.
            w[d] = [
                ((1.0f32 - f) * SCALE).round_ties_even() as i32,
                (f * SCALE).round_ties_even() as i32,
            ];
        }
        (ofs, w)
    };
    let (xofs, xw) = axis(dw, sw, true);
    let (yofs, yw) = axis(dh, sh, false);

    // Horizontal pass into an i32 row buffer at the 2048 scale (OpenCV's `HResizeLinear`), then the
    // vertical pass (`VResizeLinear`). `y0` is non-decreasing, so a two-row rolling cache reproduces
    // OpenCV's row reuse and keeps the horizontal work at O(sh * dw) instead of O(dh * dw).
    let row_len = dw * 3;
    let hresize = |sy: usize, dst: &mut [i32]| {
        let base = sy * sw * 3;
        for dx in 0..dw {
            let sx = xofs[dx] as usize;
            let sx1 = (sx + 1).min(sw - 1);
            let [a0, a1] = xw[dx];
            for c in 0..3 {
                dst[dx * 3 + c] =
                    src[base + sx * 3 + c] as i32 * a0 + src[base + sx1 * 3 + c] as i32 * a1;
            }
        }
    };
    let mut buf0 = vec![0i32; row_len];
    let mut buf1 = vec![0i32; row_len];
    let (mut have0, mut have1) = (usize::MAX, usize::MAX);
    let mut out = vec![0u8; row_len * dh];
    let last = sh as isize - 1;
    for dy in 0..dh {
        let y0 = yofs[dy].clamp(0, last) as usize;
        let y1 = (yofs[dy] + 1).clamp(0, last) as usize;
        if have1 == y0 && have0 != y0 {
            std::mem::swap(&mut buf0, &mut buf1);
            std::mem::swap(&mut have0, &mut have1);
        }
        if have0 != y0 {
            hresize(y0, &mut buf0);
            have0 = y0;
        }
        if have1 != y1 {
            hresize(y1, &mut buf1);
            have1 = y1;
        }
        let [b0, b1] = yw[dy];
        let orow = &mut out[dy * row_len..(dy + 1) * row_len];
        for i in 0..row_len {
            let v = (((b0 * (buf0[i] >> 4)) >> 16) + ((b1 * (buf1[i] >> 4)) >> 16) + 2) >> 2;
            orow[i] = v.clamp(0, 255) as u8;
        }
    }
    out
}

/// Preprocess one RGB crop to the normalized CHW `(3, 48, pad_w)` tensor: aspect-preserving
/// bilinear resize to height 48, `(px/255 - 0.5)/0.5`, right zero-pad to `pad_w`. Width math is in
/// f64 to match Python's `math.ceil(48 * w/h)` exactly (an f32 off-by-one pixel changes the padding
/// and can flip an argmax-boundary character).
pub(crate) fn preprocess_crop(crop: &[u8], w: usize, h: usize, pad_w: usize) -> Vec<f32> {
    let ratio = w as f64 / h as f64;
    let resized_w = ((REC_H as f64 * ratio).ceil() as usize).min(pad_w).max(1);
    let resized = resize_bilinear_cv2(crop, w, h, resized_w, REC_H);
    let mut chw = vec![0f32; 3 * REC_H * pad_w]; // zeros == normalized mid-gray padding
    for y in 0..REC_H {
        for x in 0..resized_w {
            for c in 0..3 {
                let v = resized[(y * resized_w + x) * 3 + c] as f32 / 255.0;
                chw[c * REC_H * pad_w + y * pad_w + x] = (v - 0.5) / 0.5;
            }
        }
    }
    chw
}

/// CTC greedy decode of one sample's `(steps, nc)` post-softmax logits: argmax per timestep,
/// collapse consecutive duplicates, then drop blank (index 0).
pub(crate) fn ctc_decode(
    logits: &[f32],
    steps: usize,
    nc: usize,
    chars: &[String],
) -> (String, f32) {
    let mut text = String::new();
    let mut conf_sum = 0.0f32;
    let mut conf_n = 0usize;
    let mut prev: isize = -1;
    for s in 0..steps {
        let base = s * nc;
        let mut bi = 0usize;
        let mut bp = logits[base];
        for c in 1..nc {
            if logits[base + c] > bp {
                bp = logits[base + c];
                bi = c;
            }
        }
        let is_dup = bi as isize == prev;
        prev = bi as isize;
        if is_dup || bi == 0 {
            continue; // collapse a run of equal indices; drop blank
        }
        if let Some(ch) = chars.get(bi) {
            text.push_str(ch);
        }
        conf_sum += bp;
        conf_n += 1;
    }
    let score = if conf_n == 0 {
        0.0
    } else {
        conf_sum / conf_n as f32
    };
    (text, score)
}

pub(crate) fn pad_width_for(max_ratio: f64) -> usize {
    // f64 to match RapidOCR's `int(imgH * max_wh_ratio)` (Python floats are f64).
    let exact = (REC_H as f64 * (REC_BASE_W as f64 / REC_H as f64).max(max_ratio)) as usize;
    exact.div_ceil(REC_WIDTH_BUCKET) * REC_WIDTH_BUCKET
}

pub(crate) type RecognitionOutput = OnnxOutput<Vec<(String, f32)>>;

/// Recognize aspect-sorted microbatches, returning results in original input order with
/// evidence from every successful session. Empty input returns None without loading a model.
pub(crate) fn recognize_batch(
    model_path: &str,
    dict_path: &str,
    crops: &[(Vec<u8>, u32, u32)],
    config: &OnnxSessionConfig,
    config_key: &str,
) -> Result<Option<RecognitionOutput>, String> {
    for (c, w, h) in crops {
        if c.len() != (*w as usize) * (*h as usize) * 3 {
            return Err(format!("rec: crop len {} != w*h*3", c.len()));
        }
    }
    let ratio = |i: usize| crops[i].1 as f64 / crops[i].2 as f64;
    let mut order: Vec<usize> = (0..crops.len()).collect();
    order.sort_by(|&a, &b| {
        ratio(a)
            .partial_cmp(&ratio(b))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut out = vec![(String::new(), 0.0f32); crops.len()];
    let mut evidence: Option<OnnxEvidence> = None;
    for group in order.chunks(REC_BATCH) {
        let max_ratio = group.iter().copied().map(ratio).fold(0.0f64, f64::max);
        let pad_w = pad_width_for(max_ratio);
        let mut data: Vec<f32> = Vec::with_capacity(REC_BATCH * 3 * REC_H * pad_w);
        for &i in group {
            let (c, w, h) = &crops[i];
            data.extend(preprocess_crop(c, *w as usize, *h as usize, pad_w));
        }
        // Pad the batch to `REC_BATCH` with all-padding samples (see `REC_WIDTH_BUCKET`).
        data.resize(REC_BATCH * 3 * REC_H * pad_w, 0.0);
        let pool = pool(model_path, dict_path, config_key)?;
        let slot = slot(&pool, config, pad_w);
        let mut m = pool.get(&slot, || load(model_path, dict_path, config))?;
        let (steps, nc, odata) = match run_group(&m, &data, pad_w) {
            Ok(v) => v,
            Err(e) => {
                // Discard a failed session’s accelerator state and retry the group once.
                // Reusing a poisoned cuDNN session would fail every subsequent page.
                // Discard only the session that failed: a concurrent caller may already have
                // reloaded the slot, and that session must survive.
                pool.discard(&slot, &m);
                drop(m);
                m = pool.get(&slot, || load(model_path, dict_path, config))?;
                run_group(&m, &data, pad_w)
                    .map_err(|e2| format!("{e} (retry on a fresh session: {e2})"))?
            }
        };
        // Keep the exact model that produced these logits alive through decoding. Another
        // cache lookup could rebuild an evicted session or select a different dictionary.
        let chars = &m.chars;
        match &mut evidence {
            Some(prior) => prior.merge(&m.evidence),
            None => evidence = Some(m.evidence.clone()),
        }
        for (k, &i) in group.iter().enumerate() {
            let sample = &odata[k * steps * nc..(k + 1) * steps * nc];
            out[i] = ctc_decode(sample, steps, nc, chars);
        }
    }
    Ok(evidence.map(|evidence| OnnxOutput {
        value: out,
        evidence,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognizer_cache_identity_includes_dictionary_without_path_collisions() {
        assert_ne!(
            pool_key("rec.onnx", "latin.txt", "cpu"),
            pool_key("rec.onnx", "other.txt", "cpu")
        );
        assert_ne!(
            pool_key("a\u{1}b", "c", "cpu"),
            pool_key("a", "b\u{1}c", "cpu")
        );
        assert_ne!(
            pool_key("rec.onnx", "latin.txt", "cpu"),
            pool_key("rec.onnx", "latin.txt", "cuda")
        );
    }

    #[test]
    fn buckets_pin_on_an_accelerator_and_share_on_cpu() {
        let accelerator =
            OnnxSessionConfig::parse(Some(r#"{"providers":["CUDAExecutionProvider"]}"#)).unwrap();
        let cpu = OnnxSessionConfig::default();
        let pool = RecPool::new(MAX_REC_PINNED_BUCKETS, MAX_REC_SHARED_SESSIONS);
        assert_eq!(slot(&pool, &accelerator, 320), SessionSlot::Pinned(320));
        assert_eq!(slot(&pool, &accelerator, 640), SessionSlot::Pinned(640));
        assert_eq!(slot(&pool, &cpu, 320), SessionSlot::Shared(0));
        assert_eq!(slot(&pool, &cpu, 640), SessionSlot::Shared(0));
    }

    #[test]
    fn recognizer_widths_use_bounded_320_pixel_buckets() {
        assert_eq!(pad_width_for(1.0), 320);
        assert_eq!(pad_width_for(7.0), 640);
        assert_eq!(pad_width_for(13.5), 960);
    }

    #[test]
    fn ctc_decode_collapses_duplicates_and_accumulates_f32() {
        let logits = [
            0.1, 0.8, 0.1, // A
            0.1, 0.7, 0.2, // duplicate A
            0.9, 0.05, 0.05, // blank
            0.1, 0.2, 0.7, // B
        ];
        let chars = vec!["blank".to_string(), "A".to_string(), "B".to_string()];
        let (text, score) = ctc_decode(&logits, 4, 3, &chars);
        assert_eq!(text, "AB");
        assert_eq!(score, (0.8f32 + 0.7f32) / 2.0f32);
    }
}
