//! Merge OCR-target rectangles into non-overlapping connected components.
//!
//! Preserve scipy's 4-connectivity: corner-touching targets stay separate. Label and emit
//! components by first raster appearance. Their rectangular crops may overlap even when the
//! pixel components do not. Merge overlapping crop bounds to a fixed point, retaining the
//! earliest component's position, so OCR never processes the same pixels twice.

use pyo3::prelude::*;

/// Disjoint-set over provisional labels, with path halving + union by size.
struct DisjointSet {
    parent: Vec<u32>,
    size: Vec<u32>,
}

impl DisjointSet {
    fn new() -> Self {
        // Index 0 is the background sentinel and is never unioned.
        DisjointSet {
            parent: vec![0],
            size: vec![0],
        }
    }

    fn make(&mut self) -> u32 {
        let id = self.parent.len() as u32;
        self.parent.push(id);
        self.size.push(1);
        id
    }

    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let grand = self.parent[self.parent[x as usize] as usize];
            self.parent[x as usize] = grand;
            x = grand;
        }
        x
    }

    fn union(&mut self, a: u32, b: u32) {
        let (mut ra, mut rb) = (self.find(a), self.find(b));
        if ra == rb {
            return;
        }
        if self.size[ra as usize] < self.size[rb as usize] {
            std::mem::swap(&mut ra, &mut rb);
        }
        self.parent[rb as usize] = ra;
        self.size[ra as usize] += self.size[rb as usize];
    }
}

/// Rasterize `rects` onto a `page_h` x `page_w` mask, 4-connect-label it, and return each
/// component's bounding box as `(left, top, right, bottom)` in the half-open pixel convention
/// `find_objects` uses (`slice.start` / `slice.stop`). Overlapping crop boxes are coalesced;
/// disjoint boxes retain scipy's label order, and a merge keeps its earliest member's slot.
///
/// Rects are clamped and rounded exactly as the Python did (`round`, clamp to the page, skip
/// degenerate) before being painted, so the mask is identical before labeling even begins.
#[pyfunction]
pub(crate) fn ocr_target_components(
    py: Python<'_>,
    rects: Vec<(f64, f64, f64, f64)>,
    page_w: i64,
    page_h: i64,
) -> Vec<(f64, f64, f64, f64)> {
    if page_w <= 0 || page_h <= 0 || rects.is_empty() {
        return Vec::new();
    }
    py.detach(move || {
        let (w, h) = (page_w as usize, page_h as usize);
        let mut mask = vec![false; w * h];
        for (l, t, r, b) in rects {
            // `round` matches Python's round-half-to-EVEN, which is what the mask was built with.
            let il = l.round_ties_even().max(0.0) as usize;
            let it = t.round_ties_even().max(0.0) as usize;
            let ir = r.round_ties_even().min(page_w as f64).max(0.0) as usize;
            let ib = b.round_ties_even().min(page_h as f64).max(0.0) as usize;
            if ir <= il || ib <= it {
                continue;
            }
            for row in it..ib {
                mask[row * w + il..row * w + ir].fill(true);
            }
        }

        // Pass 1: provisional labels in raster order, unioning with the WEST and NORTH neighbours
        // only — that is the 4-neighborhood, and it is the whole reason a corner touch stays two
        // components.
        let mut labels = vec![0u32; w * h];
        let mut ds = DisjointSet::new();
        for row in 0..h {
            for col in 0..w {
                let i = row * w + col;
                if !mask[i] {
                    continue;
                }
                let west = if col > 0 { labels[i - 1] } else { 0 };
                let north = if row > 0 { labels[i - w] } else { 0 };
                labels[i] = match (west, north) {
                    (0, 0) => ds.make(),
                    (a, 0) | (0, a) => a,
                    (a, b) => {
                        ds.union(a, b);
                        a
                    }
                };
            }
        }

        // Pass 2: resolve to roots, renumber by FIRST APPEARANCE in raster order (scipy's
        // numbering), and accumulate each component's bounds in one sweep.
        let mut renumber: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        let mut bounds: Vec<(usize, usize, usize, usize)> = Vec::new(); // (l, t, r, b) half-open
        for row in 0..h {
            for col in 0..w {
                let lab = labels[row * w + col];
                if lab == 0 {
                    continue;
                }
                let root = ds.find(lab);
                let idx = *renumber.entry(root).or_insert_with(|| {
                    bounds.push((col, row, col + 1, row + 1));
                    bounds.len() - 1
                });
                let e = &mut bounds[idx];
                e.0 = e.0.min(col);
                e.1 = e.1.min(row);
                e.2 = e.2.max(col + 1);
                e.3 = e.3.max(row + 1);
            }
        }
        merge_crop_bounds(&mut bounds);
        bounds
            .into_iter()
            .map(|(l, t, r, b)| (l as f64, t as f64, r as f64, b as f64))
            .collect()
    })
}

type CropBounds = (usize, usize, usize, usize);

/// Coalesce positive-area intersections, not corner/edge contact. Restart after expanding a
/// crop: its new bounding box can intersect a previously disjoint component. Every merge
/// removes one crop. Incremental insertion costs O(n²) comparisons/shifts and O(n) storage:
/// there are at most n insertions and n merges, each restarting a scan of at most n crops.
fn merge_crop_bounds(bounds: &mut Vec<CropBounds>) {
    let input = std::mem::take(bounds);
    for mut crop in input {
        let mut position = bounds.len();
        let mut i = 0;
        while i < bounds.len() {
            let other = bounds[i];
            if crop.0 < other.2 && other.0 < crop.2 && crop.1 < other.3 && other.1 < crop.3 {
                crop = (
                    crop.0.min(other.0),
                    crop.1.min(other.1),
                    crop.2.max(other.2),
                    crop.3.max(other.3),
                );
                bounds.remove(i);
                position = position.min(i);
                i = 0;
            } else {
                i += 1;
            }
        }
        bounds.insert(position.min(bounds.len()), crop);
    }
}

#[cfg(test)]
mod tests {
    use super::merge_crop_bounds;

    #[test]
    fn nested_crop_is_processed_once() {
        let mut bounds = vec![(0, 0, 10, 10), (5, 4, 7, 6)];
        merge_crop_bounds(&mut bounds);
        assert_eq!(bounds, vec![(0, 0, 10, 10)]);
    }

    #[test]
    fn expansion_rechecks_previously_disjoint_crops() {
        let mut bounds = vec![(0, 0, 4, 8), (6, 0, 8, 2), (2, 4, 8, 6)];
        merge_crop_bounds(&mut bounds);
        assert_eq!(bounds, vec![(0, 0, 8, 8)]);
    }

    #[test]
    fn disjoint_and_touching_crops_preserve_order() {
        let mut bounds = vec![(0, 0, 2, 2), (2, 2, 4, 4), (4, 2, 6, 4)];
        let original = bounds.clone();
        merge_crop_bounds(&mut bounds);
        assert_eq!(bounds, original);
    }
}
