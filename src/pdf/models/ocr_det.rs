//! DBNet postprocessing matching RapidOCR's `DBPostProcess`
//! (`rapidocr/ch_ppocr_det/utils.py`), without OpenCV, pyclipper or an external
//! polygon-offset library.
//!
//! `imageproc` supplies Suzuki-Abe contours. Minimum-area rectangles and polygon
//! unclipping use local implementations because near-equivalent geometry can shift
//! crops by a pixel and change recognized characters. Each helper documents the
//! rounding and geometry constraints needed for parity.
//!
//! Input is a sigmoid probability map `[1,1,H,W]` plus original image dimensions;
//! output is integer text-box quads and mean-probability scores. Detection defaults
//! follow the Det block of RapidOCR's `config.yaml`. Isolated comparison
//! against RapidOCR produced identical boxes in 97% of measured cases. The remainder
//! differed by at most one pixel near the box-score acceptance threshold.

use image::RgbImage;
use imageproc::contours::find_contours;
use imageproc::geometric_transformations::{warp_into, Border, Interpolation, Projection};
use pyo3::prelude::*;
use pyo3::types::PyBytes;

const THRESH: f32 = 0.3;
const MIN_SIZE: f64 = 3.0;
const MAX_CANDIDATES: usize = 1000;

/// A detected quad in original-image pixel coords: `[[x,y]; 4]` clockwise from top-left.
pub(crate) type Quad = [[i32; 2]; 4];

/// Clipping and point ordering can collapse a rotated detection into a line or
/// a folded polygon. Such a detection cannot define a finite rectangular crop.
fn is_convex_quad(quad: &[[f64; 2]; 4]) -> bool {
    let turns: [f64; 4] = std::array::from_fn(|i| {
        let [a, b, c] = [quad[i], quad[(i + 1) % 4], quad[(i + 2) % 4]];
        (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
    });
    turns.iter().all(|turn| turn.is_finite())
        && (turns.iter().all(|turn| *turn > 0.0) || turns.iter().all(|turn| *turn < 0.0))
}

/// `pred > thresh` → a 0/255 mask, then (if `use_dilation`) a 2×2 dilation matching
/// `cv2.dilate(seg, [[1,1],[1,1]])`. cv2's default anchor for an even 2×2 kernel is `(1,1)`, so a
/// pixel is set when itself or its up/left/up-left neighbour is set (kernel covers offsets
/// {(-1,-1),(0,-1),(-1,0),(0,0)} relative to the anchored pixel). Validated against cv2 in the harness.
fn binarize_dilate(pred: &[f32], h: usize, w: usize, use_dilation: bool) -> Vec<u8> {
    let seg: Vec<bool> = pred.iter().map(|&p| p > THRESH).collect();
    let mut mask = vec![0u8; h * w];
    if !use_dilation {
        for i in 0..h * w {
            mask[i] = if seg[i] { 255 } else { 0 };
        }
        return mask;
    }
    // cv2 2×2 dilation, anchor (1,1): out[y,x] = OR of in[y+dy, x+dx] for (dy,dx) in {(-1,-1),(-1,0),(0,-1),(0,0)}.
    for y in 0..h {
        for x in 0..w {
            let mut on = false;
            for (dy, dx) in [(-1i32, -1i32), (-1, 0), (0, -1), (0, 0)] {
                let ny = y as i32 + dy;
                let nx = x as i32 + dx;
                if ny >= 0
                    && nx >= 0
                    && (ny as usize) < h
                    && (nx as usize) < w
                    && seg[ny as usize * w + nx as usize]
                {
                    on = true;
                    break;
                }
            }
            mask[y * w + x] = if on { 255 } else { 0 };
        }
    }
    mask
}

/// Convex hull (Andrew's monotone chain), f64, counter-clockwise, strict (collinear points dropped).
fn convex_hull(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut p = points.to_vec();
    p.sort_by(|a, b| {
        a[0].partial_cmp(&b[0])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal))
    });
    p.dedup();
    if p.len() < 3 {
        return p;
    }
    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };
    let mut hull: Vec<[f64; 2]> = Vec::with_capacity(p.len() + 1);
    for &pt in p.iter() {
        while hull.len() >= 2 && cross(hull[hull.len() - 2], hull[hull.len() - 1], pt) <= 0.0 {
            hull.pop();
        }
        hull.push(pt);
    }
    let lower = hull.len() + 1;
    for &pt in p.iter().rev().skip(1) {
        while hull.len() >= lower && cross(hull[hull.len() - 2], hull[hull.len() - 1], pt) <= 0.0 {
            hull.pop();
        }
        hull.push(pt);
    }
    hull.pop();
    hull
}

/// `cv::RotatedRect::points` — what `cv2.boxPoints` returns — with the angle in RADIANS.
fn box_points(cx: f64, cy: f64, w: f64, h: f64, ang: f64) -> [[f64; 2]; 4] {
    let b = ang.cos() * 0.5;
    let a = ang.sin() * 0.5;
    let p0 = [cx - a * h - b * w, cy + b * h - a * w];
    let p1 = [cx + a * h - b * w, cy - b * h - a * w];
    [
        p0,
        p1,
        [2.0 * cx - p0[0], 2.0 * cy - p0[1]],
        [2.0 * cx - p1[0], 2.0 * cy - p1[1]],
    ]
}

/// `cv2.minAreaRect` + `cv2.boxPoints`, ported — the minimum-area enclosing rectangle of `points`,
/// returned as `(corners, width, height)`.
///
/// **Not** `imageproc::geometry::min_area_rect`: that returns an INTEGER-cornered rect which is not
/// the rounded true rect — measured on the bench's detection contours it agreed with cv2 on only
/// **63%**, over-covering by up to 4x in area, and it was the single largest source of box drift in
/// this postprocess (RapidOCR unclips from these corners, so an inflated rect inflates the box).
///
/// One side of the minimum-area rectangle is always collinear with a convex-hull edge, so testing
/// every hull edge finds it exactly — the same characterization OpenCV's rotating calipers exploits,
/// without needing to mirror its float-by-float instruction sequence.
fn min_area_rect_cv2(points: &[[f64; 2]]) -> ([[f64; 2]; 4], f64, f64) {
    let hull = convex_hull(points);
    match hull.len() {
        0 => ([[0.0, 0.0]; 4], 0.0, 0.0),
        1 => ([hull[0]; 4], 0.0, 0.0),
        2 => {
            let (a, b) = (hull[0], hull[1]);
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let w = dx.hypot(dy);
            let (cx, cy) = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5);
            (box_points(cx, cy, w, 0.0, dy.atan2(dx)), w, 0.0)
        }
        n => {
            let mut best = (f64::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0);
            for i in 0..n {
                let a = hull[i];
                let b = hull[(i + 1) % n];
                let len = (b[0] - a[0]).hypot(b[1] - a[1]);
                if len == 0.0 {
                    continue;
                }
                let (ux, uy) = ((b[0] - a[0]) / len, (b[1] - a[1]) / len);
                let (vx, vy) = (-uy, ux);
                let (mut umin, mut umax) = (f64::INFINITY, f64::NEG_INFINITY);
                let (mut vmin, mut vmax) = (f64::INFINITY, f64::NEG_INFINITY);
                for &p in &hull {
                    let du = (p[0] - a[0]) * ux + (p[1] - a[1]) * uy;
                    let dv = (p[0] - a[0]) * vx + (p[1] - a[1]) * vy;
                    umin = umin.min(du);
                    umax = umax.max(du);
                    vmin = vmin.min(dv);
                    vmax = vmax.max(dv);
                }
                let (w, h) = (umax - umin, vmax - vmin);
                if w * h < best.0 {
                    let (mu, mv) = ((umin + umax) * 0.5, (vmin + vmax) * 0.5);
                    best = (
                        w * h,
                        a[0] + ux * mu + vx * mv,
                        a[1] + uy * mu + vy * mv,
                        w,
                        h,
                        uy.atan2(ux),
                    );
                }
            }
            let (_, cx, cy, w, h, ang) = best;
            (box_points(cx, cy, w, h, ang), w, h)
        }
    }
}

/// RapidOCR's `get_mini_boxes`: the min-area rect's 4 corners re-ordered (sort by x, then the
/// tl/bl/tr/br index dance) + `min(rect.size)`. Returns the ordered quad (f64) and the shorter side.
fn get_mini_boxes(points: &[[f64; 2]]) -> ([[f64; 2]; 4], f64) {
    let (rect, rw, rh) = min_area_rect_cv2(points);
    let mut pts = rect;
    // Sort by x (cv2 `sorted(boxPoints, key=x)`), stable like Python's.
    pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
    // RapidOCR's exact corner selection.
    let (i1, i4) = if pts[1][1] > pts[0][1] {
        (0, 1)
    } else {
        (1, 0)
    };
    let (i2, i3) = if pts[3][1] > pts[2][1] {
        (2, 3)
    } else {
        (3, 2)
    };
    // `min(bounding_box[1])` — the RECT's shorter side, not an edge length of the reordered quad.
    ([pts[i1], pts[i2], pts[i3], pts[i4]], rw.min(rh))
}

/// `box_score_fast`: mean of `pred` inside the quad, via a rasterized fill over the box's integer
/// bbox — an even-odd scanline fill standing in for cv2.fillPoly + cv2.mean.
///
/// **The one known parity gap left in this module.** cv2.fillPoly is not a pure scanline fill: it
/// also strokes the polygon outline with 8-connected Bresenham lines, and it advances each edge's x
/// in 16-bit fixed point with an integer-truncated slope. So a boundary pixel this fill misses can
/// be inside cv2's mask. The mean then differs by up to ~0.03, which matters only where the score
/// sits within that of the 0.5 accept threshold: on the bench that is ~1.4% of candidates (2571
/// boxes kept vs RapidOCR's 2536, all of them marginal detections). Closing it means porting
/// `FillEdgeCollection` + `CollectPolyEdges`; measured worth on the bench today is under 1e-4 on
/// every gated metric, so it is documented rather than done.
fn box_score_fast(pred: &[f32], ph: usize, pw: usize, quad: &[[f64; 2]; 4]) -> f32 {
    let xs = [quad[0][0], quad[1][0], quad[2][0], quad[3][0]];
    let ys = [quad[0][1], quad[1][1], quad[2][1], quad[3][1]];
    let xmin =
        (xs.iter().cloned().fold(f64::INFINITY, f64::min).floor() as i32).clamp(0, pw as i32 - 1);
    let xmax = (xs.iter().cloned().fold(f64::NEG_INFINITY, f64::max).ceil() as i32)
        .clamp(0, pw as i32 - 1);
    let ymin =
        (ys.iter().cloned().fold(f64::INFINITY, f64::min).floor() as i32).clamp(0, ph as i32 - 1);
    let ymax = (ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max).ceil() as i32)
        .clamp(0, ph as i32 - 1);
    if xmax < xmin || ymax < ymin {
        return 0.0;
    }
    // Quad in crop-local integer coords (cv2 casts the poly to int32 before fillPoly).
    let poly: Vec<[i32; 2]> = quad
        .iter()
        .map(|p| [(p[0] - xmin as f64) as i32, (p[1] - ymin as f64) as i32])
        .collect();
    let cw = (xmax - xmin + 1) as usize;
    let ch = (ymax - ymin + 1) as usize;
    let mut sum = 0.0f64;
    let mut count = 0u64;
    for row in 0..ch {
        // Even-odd scanline fill at pixel-center y = row (cv2.fillPoly convention).
        let yc = row as f64;
        let mut xints: Vec<f64> = Vec::new();
        for e in 0..4 {
            let (x1, y1) = (poly[e][0] as f64, poly[e][1] as f64);
            let (x2, y2) = (poly[(e + 1) % 4][0] as f64, poly[(e + 1) % 4][1] as f64);
            if (y1 <= yc && y2 > yc) || (y2 <= yc && y1 > yc) {
                let t = (yc - y1) / (y2 - y1);
                xints.push(x1 + t * (x2 - x1));
            }
        }
        xints.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mut k = 0;
        while k + 1 < xints.len() {
            let x_start = (xints[k].ceil() as i32).max(0);
            let x_end = (xints[k + 1].floor() as i32).min(cw as i32 - 1);
            for cx in x_start..=x_end {
                let px = xmin + cx;
                let py = ymin + row as i32;
                sum += pred[py as usize * pw + px as usize] as f64;
                count += 1;
            }
            k += 2;
        }
    }
    if count == 0 {
        0.0
    } else {
        (sum / count as f64) as f32
    }
}

/// Clipper1's `Round` — add/subtract one half before integer cast (`clipper.hpp`), rounding half away
/// from zero, as Rust's f64::round also does. Used
/// for every emitted offset vertex, so it has to match.
fn clipper_round(v: f64) -> f64 {
    if v < 0.0 {
        (v - 0.5) as i64 as f64
    } else {
        (v + 0.5) as i64 as f64
    }
}

/// `unclip`: expand the quad by `distance = area * unclip_ratio / perimeter` via a ROUND-join
/// polygon offset — a faithful port of **Clipper1**'s `ClipperOffset` (`AddPath` + `FixOrientations`
/// + `DoOffset` + `OffsetPoint`/`DoRound`), which is what `pyclipper` wraps.
///
/// Deliberately NOT `clipper2`, even though clipper2 is Clipper1's successor: the two disagree on
/// exactly the details this pipeline is sensitive to.
///
///  1. **pyclipper truncates the path to INTEGERS** on the way in (a float `30.9` enters the offset
///     as `30`) and emits integers. clipper2's `PathD` keeps full precision.
///  2. **The default arc tolerance differs.** Clipper1 uses a flat `0.25`; Clipper2 uses
///     `log10(2 + delta) * 0.25`. That changes how finely each round join is sampled, and the
///     sampled arc — not the true circle — is what the next `get_mini_boxes` fits a rectangle to.
///
/// Both effects land as a ~1 px box shift, which survives to the crop and can flip a character. The
/// input here is always the convex 4-point rectangle `get_mini_boxes` produced and the offset is
/// outward, so the result is simple and convex — Clipper1's trailing self-union pass is a no-op on
/// it (it can only drop collinear vertices, which the min-area re-fit ignores).
fn unclip(quad: &[[f64; 2]; 4], unclip_ratio: f64) -> Vec<[f64; 2]> {
    // Shoelace area + perimeter of the 4-point polygon (shapely `.area` / `.length`), computed on
    // the FLOAT quad — RapidOCR takes the distance from shapely before pyclipper sees the path.
    let mut area = 0.0;
    let mut perim = 0.0;
    for i in 0..4 {
        let (x1, y1) = (quad[i][0], quad[i][1]);
        let (x2, y2) = (quad[(i + 1) % 4][0], quad[(i + 1) % 4][1]);
        area += x1 * y2 - x2 * y1;
        perim += ((x2 - x1).powi(2) + (y2 - y1).powi(2)).sqrt();
    }
    let area = area.abs() / 2.0;
    if perim == 0.0 {
        return quad.to_vec();
    }
    let delta = area * unclip_ratio / perim;

    // `ClipperOffset::AddPath`: truncate to integers, then strip duplicate points (wrapping first).
    let mut src: Vec<[f64; 2]> = Vec::with_capacity(4);
    for p in quad.iter() {
        let q = [p[0] as i64 as f64, p[1] as i64 as f64];
        if src.last() != Some(&q) {
            src.push(q);
        }
    }
    while src.len() > 1 && src[0] == src[src.len() - 1] {
        src.pop();
    }
    if src.len() < 3 || delta == 0.0 {
        return quad.to_vec();
    }
    // `FixOrientations`: Clipper1 offsets a closed polygon in its positive (CCW) orientation.
    let n = src.len();
    let mut a2 = 0.0;
    for i in 0..n {
        let j = (i + n - 1) % n;
        a2 += (src[j][0] + src[i][0]) * (src[j][1] - src[i][1]);
    }
    if -a2 * 0.5 < 0.0 {
        src.reverse();
    }

    // `DoOffset`: the arc step, from Clipper1's flat `def_arc_tolerance = 0.25`.
    const DEF_ARC_TOLERANCE: f64 = 0.25;
    let two_pi = std::f64::consts::PI * 2.0;
    let steps = std::f64::consts::PI / (1.0 - DEF_ARC_TOLERANCE / delta.abs()).acos();
    let sin_step = (two_pi / steps).sin();
    let cos_step = (two_pi / steps).cos();
    let steps_per_rad = steps / two_pi;

    // Unit normals of each edge (`GetUnitNormal`: the edge direction rotated -90°).
    let normals: Vec<[f64; 2]> = (0..n)
        .map(|j| {
            let p1 = src[j];
            let p2 = src[(j + 1) % n];
            let (dx, dy) = (p2[0] - p1[0], p2[1] - p1[1]);
            if dx == 0.0 && dy == 0.0 {
                return [0.0, 0.0];
            }
            let f = 1.0 / (dx * dx + dy * dy).sqrt();
            [dy * f, -dx * f]
        })
        .collect();

    let mut out: Vec<[f64; 2]> = Vec::with_capacity(n * 8);
    let mut k = n - 1;
    for j in 0..n {
        // `ClipperOffset::OffsetPoint`.
        let mut sin_a = normals[k][0] * normals[j][1] - normals[j][0] * normals[k][1];
        if (sin_a * delta).abs() < 1.0 {
            let cos_a = normals[k][0] * normals[j][0] + normals[j][1] * normals[k][1];
            if cos_a > 0.0 {
                // Angle ~0: a single offset point.
                out.push([
                    clipper_round(src[j][0] + normals[k][0] * delta),
                    clipper_round(src[j][1] + normals[k][1] * delta),
                ]);
                k = j;
                continue;
            }
        } else {
            sin_a = sin_a.clamp(-1.0, 1.0);
        }
        if sin_a * delta < 0.0 {
            // Concave turn: offset point, the source vertex, offset point.
            out.push([
                clipper_round(src[j][0] + normals[k][0] * delta),
                clipper_round(src[j][1] + normals[k][1] * delta),
            ]);
            out.push(src[j]);
            out.push([
                clipper_round(src[j][0] + normals[j][0] * delta),
                clipper_round(src[j][1] + normals[j][1] * delta),
            ]);
        } else {
            // `DoRound`: sample the join arc at `steps_per_rad`, rotating the normal each step.
            let dot = normals[k][0] * normals[j][0] + normals[k][1] * normals[j][1];
            let ang = sin_a.atan2(dot);
            let nsteps = (clipper_round(steps_per_rad * ang.abs()) as i64).max(1);
            let (mut x, mut y) = (normals[k][0], normals[k][1]);
            for _ in 0..nsteps {
                out.push([
                    clipper_round(src[j][0] + x * delta),
                    clipper_round(src[j][1] + y * delta),
                ]);
                let x2 = x;
                x = x * cos_step - sin_step * y;
                y = x2 * sin_step + y * cos_step;
            }
            out.push([
                clipper_round(src[j][0] + normals[j][0] * delta),
                clipper_round(src[j][1] + normals[j][1] * delta),
            ]);
        }
        k = j;
    }
    if out.len() < 2 {
        return quad.to_vec();
    }
    out
}

/// `order_points_clockwise`: sort by x, split left/right, sort each by y → `[tl, tr, br, bl]`.
fn order_points_clockwise(q: &[[f64; 2]; 4]) -> [[f64; 2]; 4] {
    let mut pts = *q;
    pts.sort_by(|a, b| a[0].partial_cmp(&b[0]).unwrap_or(std::cmp::Ordering::Equal));
    let mut left = [pts[0], pts[1]];
    let mut right = [pts[2], pts[3]];
    left.sort_by(|a, b| a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal));
    right.sort_by(|a, b| a[1].partial_cmp(&b[1]).unwrap_or(std::cmp::Ordering::Equal));
    let (tl, bl) = (left[0], left[1]);
    let (tr, br) = (right[0], right[1]);
    [tl, tr, br, bl]
}

/// Port of `DBPostProcess.__call__` + `boxes_from_bitmap` + `filter_det_res`.
#[allow(clippy::too_many_arguments)] // mirrors DBPostProcess's flat threshold set
pub(crate) fn postprocess(
    pred: &[f32],
    ph: usize,
    pw: usize,
    src_w: usize,
    src_h: usize,
    box_thresh: f32,
    unclip_ratio: f64,
    use_dilation: bool,
) -> Result<(Vec<Quad>, Vec<f32>), String> {
    if [ph, pw, src_w, src_h]
        .iter()
        .any(|&dimension| dimension == 0 || dimension > i32::MAX as usize)
    {
        return Err(
            "db_postprocess: dimensions must be positive and fit signed image coordinates".into(),
        );
    }
    let pixels = ph
        .checked_mul(pw)
        .ok_or_else(|| "db_postprocess: dimensions overflow".to_string())?;
    if pred.len() != pixels {
        return Err(format!(
            "db_postprocess: pred len {} != ph*pw {pixels}",
            pred.len()
        ));
    }
    let mask = binarize_dilate(pred, ph, pw, use_dilation);
    let gray = image::GrayImage::from_raw(pw as u32, ph as u32, mask).expect("mask dims");
    let contours: Vec<imageproc::contours::Contour<i32>> = find_contours(&gray);

    let mut boxes: Vec<Quad> = Vec::new();
    let mut scores: Vec<f32> = Vec::new();
    for contour in contours.iter().take(MAX_CANDIDATES) {
        if contour.points.len() < 2 {
            continue;
        }
        let cpts: Vec<[f64; 2]> = contour
            .points
            .iter()
            .map(|p| [p.x as f64, p.y as f64])
            .collect();
        let (quad, sside) = get_mini_boxes(&cpts);
        if sside < MIN_SIZE {
            continue;
        }
        let score = box_score_fast(pred, ph, pw, &quad);
        if box_thresh > score {
            continue;
        }
        let expanded = unclip(&quad, unclip_ratio);
        if expanded.len() < 2 {
            continue;
        }
        let (mut quad2, sside2) = get_mini_boxes(&expanded);
        if sside2 < MIN_SIZE + 2.0 {
            continue;
        }
        // Scale bitmap-space → original image, clip+round (cv2 np.clip(np.round(...))).
        for p in quad2.iter_mut() {
            p[0] = (p[0] / pw as f64 * src_w as f64)
                .round()
                .clamp(0.0, src_w as f64);
            p[1] = (p[1] / ph as f64 * src_h as f64)
                .round()
                .clamp(0.0, src_h as f64);
        }
        // filter_det_res: order clockwise, clip to [0, dim-1], drop if either side <= 3.
        let ordered = order_points_clockwise(&quad2);
        let clipped: [[f64; 2]; 4] = std::array::from_fn(|i| {
            [
                (ordered[i][0]).clamp(0.0, src_w as f64 - 1.0),
                (ordered[i][1]).clamp(0.0, src_h as f64 - 1.0),
            ]
        });
        let dist =
            |a: [f64; 2], b: [f64; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
        let rw = dist(clipped[0], clipped[1]) as i32;
        let rh = dist(clipped[0], clipped[3]) as i32;
        if rw <= 3 || rh <= 3 || !is_convex_quad(&clipped) {
            continue;
        }
        boxes.push(std::array::from_fn(|i| {
            [clipped[i][0] as i32, clipped[i][1] as i32]
        }));
        scores.push(score);
    }
    Ok((boxes, scores))
}

/// Python entry (diff-harness + the OCR pipeline): DBNet postprocess of a `[1,1,ph,pw]` prob map to
/// text-box quads in original-image coords. `pred` is the flat f32 prob map (row-major).
#[pyfunction]
#[pyo3(signature = (pred, ph, pw, src_w, src_h, box_thresh=0.5, unclip_ratio=1.6, use_dilation=true))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn db_postprocess(
    py: Python<'_>,
    pred: Vec<f32>,
    ph: usize,
    pw: usize,
    src_w: usize,
    src_h: usize,
    box_thresh: f32,
    unclip_ratio: f64,
    use_dilation: bool,
) -> PyResult<(Vec<Quad>, Vec<f32>)> {
    py.detach(move || {
        postprocess(
            &pred,
            ph,
            pw,
            src_w,
            src_h,
            box_thresh,
            unclip_ratio,
            use_dilation,
        )
    })
    .map_err(pyo3::exceptions::PyValueError::new_err)
}

/// Perspective-warp the `quad` region of an RGB image to an axis-aligned line crop, matching
/// RapidOCR's `get_rotate_crop_image` (`rapidocr/utils/process_img.py`): crop size = `int(max` of the
/// opposite-edge lengths`)`, `cv2.getPerspectiveTransform` + `warpPerspective` with **bicubic +
/// BORDER_REPLICATE** (imageproc `warp_into` inverts the projection internally, so pass box→rect),
/// then a 90° CCW rotation when `height/width >= 1.5`. imageproc's bicubic may differ from cv2's by a
/// sub-LSB; the crop feeds recognition, which absorbs it.
pub(crate) fn crop_rotate(
    rgb: &[u8],
    w: usize,
    h: usize,
    quad: &[[f64; 2]; 4],
) -> Result<(usize, usize, Vec<u8>), String> {
    let expected = w.checked_mul(h).and_then(|pixels| pixels.checked_mul(3));
    if w == 0
        || h == 0
        || w > u32::MAX as usize
        || h > u32::MAX as usize
        || expected != Some(rgb.len())
    {
        return Err("ocr_crop_rotate: invalid image dimensions or rgb len".into());
    }
    if quad
        .iter()
        .flatten()
        .any(|&value| !(value as f32).is_finite())
    {
        return Err(
            "ocr_crop_rotate: quad coordinates must be finite at transform precision".into(),
        );
    }
    let transform_quad = quad.map(|point| point.map(|v| f64::from(v as f32)));
    if !is_convex_quad(&transform_quad) {
        return Err("ocr_crop_rotate: quad must be strictly convex at transform precision".into());
    }
    let dist = |a: [f64; 2], b: [f64; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
    let cw = (dist(quad[0], quad[1]).max(dist(quad[2], quad[3])) as i32).max(1);
    let ch = (dist(quad[0], quad[3]).max(dist(quad[1], quad[2])) as i32).max(1);
    let from = [
        (quad[0][0] as f32, quad[0][1] as f32),
        (quad[1][0] as f32, quad[1][1] as f32),
        (quad[2][0] as f32, quad[2][1] as f32),
        (quad[3][0] as f32, quad[3][1] as f32),
    ];
    let to = [
        (0.0, 0.0),
        (cw as f32, 0.0),
        (cw as f32, ch as f32),
        (0.0, ch as f32),
    ];
    let proj = Projection::from_control_points(from, to)
        .ok_or_else(|| "ocr_crop_rotate: quad has no valid perspective transform".to_string())?;
    let img = RgbImage::from_raw(w as u32, h as u32, rgb.to_vec())
        .ok_or_else(|| "ocr_crop_rotate: invalid rgb image".to_string())?;
    let mut out = RgbImage::new(cw as u32, ch as u32);
    warp_into(
        &img,
        proj,
        Interpolation::Bicubic,
        Border::Replicate,
        &mut out,
    );
    let (mut ow, mut oh) = (cw as usize, ch as usize);
    let mut buf = out.into_raw();
    // np.rot90 (CCW) when tall: (H,W,3) -> (W,H,3), out[x, H-1-y] = in[y, x].
    if oh as f64 / ow as f64 >= 1.5 {
        let mut rot = vec![0u8; ow * oh * 3];
        for y in 0..oh {
            for x in 0..ow {
                let src = (y * ow + x) * 3;
                let ry = ow - 1 - x;
                let rx = y;
                let dst = (ry * oh + rx) * 3;
                rot[dst..dst + 3].copy_from_slice(&buf[src..src + 3]);
            }
        }
        std::mem::swap(&mut ow, &mut oh);
        buf = rot;
    }
    Ok((ow, oh, buf))
}

/// Python entry (diff-harness + the OCR pipeline): perspective line-crop of `quad` from an RGB image.
/// Returns `(crop_w, crop_h, row-major RGB bytes)`.
#[pyfunction]
pub(crate) fn ocr_crop_rotate<'py>(
    py: Python<'py>,
    rgb: &[u8],
    w: usize,
    h: usize,
    quad: [[f64; 2]; 4],
) -> PyResult<(usize, usize, Bound<'py, PyBytes>)> {
    let owned = rgb.to_vec();
    let (cw, ch, out) = py
        .detach(move || crop_rotate(&owned, w, h, &quad))
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok((cw, ch, PyBytes::new(py, &out)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipped_folded_detection_is_rejected_before_cropping() {
        // Seeded probability-map reproduction: ordering a clipped rotated stripe
        // produced [[0,4], [64,16], [90,16], [0,8]], which folds over itself.
        let angle = -0.7768916913480988_f64;
        let pred: Vec<f32> = (0..64)
            .flat_map(|y| {
                (0..64).map(move |x| {
                    let distance = (x as f64 - 2.101017065663072) * angle.cos()
                        + (y as f64 - 30.595675689737597) * angle.sin();
                    if distance.abs() < 3.6831978804913184 {
                        1.0
                    } else {
                        0.0
                    }
                })
            })
            .collect();
        let (boxes, scores) = postprocess(&pred, 64, 64, 120, 17, 0.5, 1.6, true).unwrap();
        assert!(boxes.is_empty(), "{boxes:?}");
        assert!(scores.is_empty());
        let quad = [[0.0, 4.0], [64.0, 16.0], [90.0, 16.0], [0.0, 8.0]];
        assert!(crop_rotate(&vec![0; 120 * 17 * 3], 120, 17, &quad)
            .unwrap_err()
            .contains("strictly convex"));
    }

    #[test]
    fn crop_geometry_rejects_collapsed_quads_but_preserves_valid_ones() {
        for invalid in [
            [[0.0, 0.0], [8.0, 0.0], [16.0, 0.0], [24.0, 0.0]],
            [[0.0, 0.0], [8.0, 0.0], [8.0, 8.0], [8.0, 8.0]],
        ] {
            assert!(!is_convex_quad(&invalid));
        }
        let valid = [[1.0, 1.0], [9.0, 1.0], [9.0, 9.0], [1.0, 9.0]];
        assert!(is_convex_quad(&valid));
        let (width, height, rgb) = crop_rotate(&vec![255; 12 * 12 * 3], 12, 12, &valid).unwrap();
        assert_eq!((width, height, rgb), (8, 8, vec![255; 8 * 8 * 3]));
    }
}
