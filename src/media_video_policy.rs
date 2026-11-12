//! Native video sampling and encoding policy. Not user-facing tuning knobs.
pub(crate) const JPEG_QUALITY: i32 = 85;
pub(crate) const JPEG_SUBSAMPLING: (&str, turbojpeg::Subsamp) = ("420", turbojpeg::Subsamp::Sub2x2);
pub(crate) const SEEK_DECODE_BUDGET_FRACTION: f64 = 0.25;
pub(crate) const SAME_START_LIMIT: usize = 3;
pub(crate) const TIME_EPSILON: f64 = 1e-9;
/// Decoder lanes split a video into chunks of about this much media...
pub(crate) const LANE_CHUNK_SPAN_S: f64 = 60.0;
/// ...and at least this many rows, so a chunk's first seek is amortized.
pub(crate) const LANE_CHUNK_ROWS: i64 = 8;
/// Total encoded frames queued per video, including the current head chunk. One larger frame is still admitted alone.
pub(crate) const LANE_BUFFER_BYTES: usize = 32 << 20;
