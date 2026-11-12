//! TATR-row-band table row merging for OCR and pdfium paths. Confidence filter + greedy IoU-NMS
//! over TATR row detections, then each text-line assigned to the row band containing its
//! y-centroid, with a per-band typography subgroup. Pure geometry + font signals.
//!
//! Inputs are the line bboxes + precomputed dominant `(weight, name)`, the row bboxes +
//! confidences, and the thresholds; the output is the row GROUPS as line-index lists in the
//! pre-final-sort order (an EMPTY result is the "no surviving rows" sentinel: the caller keeps the
//! lines unchanged). `pipeline.rs` builds the union `TextLine`s and does the final top-sort.

use std::collections::HashMap;

use super::table_lines::typography_distinct;

fn iou(a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)) -> f64 {
    let ox = (a.2.min(b.2) - a.0.max(b.0)).max(0.0);
    let oy = (a.3.min(b.3) - a.1.max(b.1)).max(0.0);
    let inter = ox * oy;
    if inter <= 0.0 {
        return 0.0;
    }
    let union = (a.2 - a.0) * (a.3 - a.1) + (b.2 - b.0) * (b.3 - b.1) - inter;
    if union > 0.0 {
        inter / union
    } else {
        0.0
    }
}

pub(crate) fn merge(
    line_bboxes: &[(f64, f64, f64, f64)],
    dom_weight: &[Option<i64>],
    dom_name: &[Option<String>],
    row_bboxes: &[(f64, f64, f64, f64)],
    row_confs: &[f64],
    row_confidence_threshold: f64,
    nms_iou_threshold: f64,
) -> Vec<Vec<usize>> {
    // Filter by confidence, then sort by confidence DESC (stable → ties keep original order).
    let mut kept: Vec<usize> = (0..row_bboxes.len())
        .filter(|&i| row_confs[i] >= row_confidence_threshold)
        .collect();
    kept.sort_by(|&a, &b| {
        row_confs[b]
            .partial_cmp(&row_confs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut nms_kept: Vec<usize> = Vec::new();
    for &d in &kept {
        if nms_kept
            .iter()
            .all(|&k| iou(row_bboxes[d], row_bboxes[k]) < nms_iou_threshold)
        {
            nms_kept.push(d);
        }
    }
    if nms_kept.is_empty() {
        return Vec::new();
    }
    nms_kept.sort_by(|&a, &b| {
        row_bboxes[a]
            .1
            .partial_cmp(&row_bboxes[b].1)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    // Assign each line to the first row band whose y-range contains its y-centroid.
    let mut group_order: Vec<usize> = Vec::new();
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut unmatched: Vec<usize> = Vec::new();
    for (li, &lb) in line_bboxes.iter().enumerate() {
        let ycy = (lb.1 + lb.3) / 2.0;
        let mut match_idx: i64 = -1;
        for (i, &r) in nms_kept.iter().enumerate() {
            if row_bboxes[r].1 <= ycy && ycy <= row_bboxes[r].3 {
                match_idx = i as i64;
                break;
            }
        }
        if match_idx == -1 {
            unmatched.push(li);
        } else {
            let key = match_idx as usize;
            if !groups.contains_key(&key) {
                group_order.push(key);
            }
            groups.entry(key).or_default().push(li);
        }
    }

    // Emit groups (insertion order), sub-grouping multi-line bands by dominant font.
    let mut out: Vec<Vec<usize>> = Vec::new();
    for key in group_order {
        let group = &groups[&key];
        if group.len() == 1 {
            out.push(group.clone());
            continue;
        }
        let mut ordered = group.clone();
        ordered.sort_by(|&a, &b| {
            line_bboxes[a]
                .1
                .partial_cmp(&line_bboxes[b].1)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut subgroups: Vec<Vec<usize>> = vec![vec![ordered[0]]];
        for &li in &ordered[1..] {
            let last = *subgroups.last().unwrap().last().unwrap();
            if typography_distinct(dom_weight, dom_name, last, li) {
                subgroups.push(vec![li]);
            } else {
                subgroups.last_mut().unwrap().push(li);
            }
        }
        out.extend(subgroups);
    }
    for u in unmatched {
        out.push(vec![u]);
    }
    out
}
