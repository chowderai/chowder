//! Python-independent grid arithmetic shared by metadata probes and decoders.

pub fn window_count(duration_s: f64, window_s: f64) -> i64 {
    if window_s <= 0.0 || !window_s.is_finite() || !duration_s.is_finite() {
        return 0;
    }
    let n = (duration_s / window_s - 1e-6).ceil();
    if n <= 0.0 {
        0
    } else {
        n as i64
    }
}

pub fn grid_index_span(n: i64, grid_range: (i64, Option<i64>)) -> (i64, i64) {
    let (low, high) = grid_range;
    let stop = high.map_or(n, |high| n.min(high.saturating_add(1)));
    (low.max(0), stop.max(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_and_ranges_are_bounded() {
        assert_eq!(window_count(10.0 + 1e-12, 5.0), 2);
        assert_eq!(window_count(f64::INFINITY, 5.0), 0);
        assert_eq!(window_count(10.0, 0.0), 0);
        assert_eq!(grid_index_span(2, (0, Some(i64::MAX))), (0, 2));
        assert_eq!(grid_index_span(2, (0, Some(-1))), (0, 0));
        assert_eq!(grid_index_span(2, (5, None)), (5, 2));
    }
}
