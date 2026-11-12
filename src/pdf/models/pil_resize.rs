//! Bit-exact Pillow `Image.resize(..., BILINEAR)` — the resampler heron/TATR preprocess with.
//!
//! The `image` crate's `Triangle` filter is an antialiased bilinear but NOT byte-identical to
//! Pillow's, which shifts model inputs by sub-pixel amounts and moved the bench by ~1e-5. This is a
//! faithful port of Pillow `src/libImaging/Resample.c` (the `ImagingResampleInner` two-pass
//! separable convolution): `precompute_coeffs` → horizontal pass → vertical pass, with the same
//! fixed-point coefficients (`PRECISION_BITS`), the same bounds/rounding, and the same `clip8`. The
//! peer of `rec.rs::resize_bilinear_cv2`, which did the analogous job for OpenCV's `INTER_LINEAR`.
//!
//! Verified byte-for-byte against `PIL.Image.resize` in `tests/pdf/test_pil_resize.py`.

use pyo3::prelude::*;
use pyo3::types::PyBytes;

// Pillow: `#define PRECISION_BITS (32 - 8 - 2)`. Coefficients are stored as `coeff * (1<<22)`,
// rounded; the per-pixel accumulator adds `1<<(PB-1)` for round-to-nearest before the `>>PB`.
const PRECISION_BITS: u32 = 32 - 8 - 2;

/// Pillow's `bilinear_filter`; support radius 1.0.
fn bilinear_filter(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        1.0 - x
    } else {
        0.0
    }
}

/// `precompute_coeffs` for the range `[0, in_size)` → `out_size`. Returns per-output `(xmin, xsize)`
/// bounds and the fixed-point coefficient rows (`ksize` per output). Mirrors Resample.c exactly.
fn precompute_coeffs(in_size: usize, out_size: usize) -> (Vec<(usize, usize)>, Vec<i32>, usize) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = filterscale; // filter support (1.0) × filterscale
    let ksize = (support.ceil() as usize) * 2 + 1;

    let mut bounds = Vec::with_capacity(out_size);
    let mut kk = vec![0f64; out_size * ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let mut xmin = (center - support + 0.5) as i64;
        if xmin < 0 {
            xmin = 0;
        }
        let mut xmax = (center + support + 0.5) as i64;
        if xmax > in_size as i64 {
            xmax = in_size as i64;
        }
        let xmin = xmin as usize;
        let xsize = (xmax as usize) - xmin;

        let row = &mut kk[xx * ksize..xx * ksize + ksize];
        let mut ww = 0.0;
        for (x, slot) in row.iter_mut().enumerate().take(xsize) {
            let w = bilinear_filter(((x + xmin) as f64 - center + 0.5) * ss);
            *slot = w;
            ww += w;
        }
        if ww != 0.0 {
            for slot in row.iter_mut().take(xsize) {
                *slot /= ww;
            }
        }
        bounds.push((xmin, xsize));
    }

    // normalize_coeffs_8bpc: double → fixed-point i32 with Pillow's rounding.
    let scale_fp = (1i64 << PRECISION_BITS) as f64;
    let kk_fp: Vec<i32> = kk
        .iter()
        .map(|&c| {
            if c < 0.0 {
                (-0.5 + c * scale_fp) as i32
            } else {
                (0.5 + c * scale_fp) as i32
            }
        })
        .collect();
    (bounds, kk_fp, ksize)
}

/// Pillow's `clip8`: round-shift an accumulator down `PRECISION_BITS` and clamp to `[0, 255]`.
fn clip8(acc: i32) -> u8 {
    let v = acc >> PRECISION_BITS;
    v.clamp(0, 255) as u8
}

const ROUND: i32 = 1 << (PRECISION_BITS - 1);

/// Resize an interleaved RGB (`3` channels) image `sw×sh` → `dw×dh` byte-for-byte like
/// `PIL.Image.resize((dw, dh), Resampling.BILINEAR)`: horizontal pass then vertical, each a
/// fixed-point 1-D convolution.
pub(crate) fn resize_rgb(
    src: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> Result<Vec<u8>, String> {
    let rgb_len = |w: usize, h: usize| {
        if w == 0 || h == 0 {
            return Err("RGB dimensions must be positive".to_string());
        }
        w.checked_mul(h)
            .and_then(|pixels| pixels.checked_mul(3))
            .filter(|&bytes| bytes <= isize::MAX as usize)
            .ok_or_else(|| "RGB dimensions exceed addressable buffer size".to_string())
    };
    if src.len() != rgb_len(sw, sh)? {
        return Err("RGB buffer length does not match source dimensions".to_string());
    }
    let output_len = rgb_len(dw, dh)?;
    let horizontal_len = rgb_len(dw, sh)?;
    // Pillow short-circuits an identity resize with a plain copy.
    if sw == dw && sh == dh {
        return Ok(src.to_vec());
    }
    let (hb, hk, hksize) = precompute_coeffs(sw, dw);
    let mut horiz = vec![0u8; horizontal_len];
    for y in 0..sh {
        let srow = &src[y * sw * 3..(y + 1) * sw * 3];
        for x in 0..dw {
            let (xmin, xsize) = hb[x];
            let k = &hk[x * hksize..x * hksize + xsize];
            let mut acc = [ROUND, ROUND, ROUND];
            for (t, &kt) in k.iter().enumerate() {
                let p = (xmin + t) * 3;
                acc[0] += srow[p] as i32 * kt;
                acc[1] += srow[p + 1] as i32 * kt;
                acc[2] += srow[p + 2] as i32 * kt;
            }
            let o = (y * dw + x) * 3;
            horiz[o] = clip8(acc[0]);
            horiz[o + 1] = clip8(acc[1]);
            horiz[o + 2] = clip8(acc[2]);
        }
    }
    let (vb, vk, vksize) = precompute_coeffs(sh, dh);
    let mut out = vec![0u8; output_len];
    for y in 0..dh {
        let (ymin, ysize) = vb[y];
        let k = &vk[y * vksize..y * vksize + ysize];
        for x in 0..dw {
            let mut acc = [ROUND, ROUND, ROUND];
            for (t, &kt) in k.iter().enumerate() {
                let p = ((ymin + t) * dw + x) * 3;
                acc[0] += horiz[p] as i32 * kt;
                acc[1] += horiz[p + 1] as i32 * kt;
                acc[2] += horiz[p + 2] as i32 * kt;
            }
            let o = (y * dw + x) * 3;
            out[o] = clip8(acc[0]);
            out[o + 1] = clip8(acc[1]);
            out[o + 2] = clip8(acc[2]);
        }
    }
    Ok(out)
}

/// Test-only Python entry: resize RGB bytes bit-exactly like PIL, for the differential in
/// `tests/pdf/test_pil_resize.py`.
#[pyfunction]
pub(crate) fn pil_resize_bilinear<'py>(
    py: Python<'py>,
    rgb: &[u8],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let out = resize_rgb(rgb, sw, sh, dw, dh).map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(PyBytes::new(py, &out))
}
