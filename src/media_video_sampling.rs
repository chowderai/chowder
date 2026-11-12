//! Pull-based native implementation of the existing sequential frame grid.
//! One retained decoder frame, no queue, executor, source pool or eager encoding.

use crate::media_decoder::{Error, Result};
use crate::media_grid_core::{grid_index_span, window_count};
use crate::media_video_decoder::VideoDecoder;
use crate::media_video_policy::{SAME_START_LIMIT, SEEK_DECODE_BUDGET_FRACTION, TIME_EPSILON};
use crate::source_io::RangeHints;

/// Seeking advises the byte spans of this many upcoming rows, refreshed when
/// fewer than `HINT_REFRESH` advised rows remain.
const HINT_AHEAD: i64 = 16;
const HINT_REFRESH: i64 = 8;
/// Advised spans run at least this far past each row's start, covering the
/// container's interleaving of other streams; the decoder extends it to the
/// frames its threading and B-frame reordering hold back.
const HINT_MARGIN_S: f64 = 1.0;

#[derive(Clone)]
pub struct SamplingOptions {
    pub window_s: f64,
    pub duration_s: Option<f64>,
    pub grid_range: (i64, Option<i64>),
    pub content: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{self, Cursor, Read, Seek, SeekFrom};
    use std::ops::Range;
    use std::sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    };
    use tokio_util::sync::CancellationToken;

    struct Counted {
        bytes: Cursor<Vec<u8>>,
        probe: Arc<Probe>,
    }

    #[derive(Default)]
    struct Probe {
        reads: AtomicUsize,
        fail: AtomicBool,
        drops: AtomicUsize,
    }

    impl Drop for Counted {
        fn drop(&mut self) {
            self.probe.drops.fetch_add(1, Ordering::Relaxed);
        }
    }

    impl Probe {
        fn load(&self, ordering: Ordering) -> usize {
            self.reads.load(ordering)
        }
    }

    impl Read for Counted {
        fn read(&mut self, target: &mut [u8]) -> io::Result<usize> {
            if self.probe.fail.load(Ordering::Relaxed) {
                return Err(io::Error::other("changed video source"));
            }
            let n = self.bytes.read(target)?;
            self.probe.reads.fetch_add(n, Ordering::Relaxed);
            Ok(n)
        }
    }

    impl Seek for Counted {
        fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
            self.bytes.seek(from)
        }
    }

    fn sampler(
        options: SamplingOptions,
        stop: CancellationToken,
    ) -> (VideoSampler, Arc<Probe>, usize) {
        let mut frame = b"P6\n16 16\n255\n".to_vec();
        frame.resize(frame.len() + 16 * 16 * 3, 31);
        let bytes = frame.repeat(10000);
        let size = bytes.len();
        let reads = Arc::new(Probe::default());
        let decoder = VideoDecoder::open(
            Counted {
                bytes: Cursor::new(bytes),
                probe: reads.clone(),
            },
            1,
            stop,
        )
        .unwrap()
        .unwrap();
        (VideoSampler::new(decoder, options).unwrap(), reads, size)
    }

    fn options(content: bool) -> SamplingOptions {
        SamplingOptions {
            window_s: 0.1,
            duration_s: Some(400.0),
            grid_range: (0, None),
            content,
        }
    }

    /// The MP4 fixture's stream with what trips index-based advice: a
    /// timecode data track (one sample, at the start), audio that ends after
    /// 3 s, a subtitle track with two cues (at 0 and 11 s), a second video
    /// track, and fragments indexed only as they are read; plus a 2 fps
    /// B-pyramid encode (keyframes at 0, 7, 15 and 26 s of 40 s), whose
    /// reordering delay is seconds, not frames.
    const ADVERSARIAL: [(&str, &[u8]); 6] = [
        (
            "tmcd",
            include_bytes!("../tests/data/gops_h264_96x64_tmcd.mp4"),
        ),
        (
            "short audio",
            include_bytes!("../tests/data/gops_h264_96x64_shortaudio.mp4"),
        ),
        (
            "subtitle",
            include_bytes!("../tests/data/gops_h264_96x64_subtitle.mp4"),
        ),
        (
            "two video",
            include_bytes!("../tests/data/gops_h264_96x64_twovideo.mp4"),
        ),
        (
            "fragmented",
            include_bytes!("../tests/data/gops_h264_96x64_frag.mp4"),
        ),
        (
            "2 fps",
            include_bytes!("../tests/data/gops_h264_96x64_2fps.mp4"),
        ),
    ];

    type Spans = Arc<std::sync::Mutex<Vec<(u64, u64)>>>;

    type Advised = (Vec<Row>, Vec<(u64, u64)>, Vec<(u64, u64)>);

    /// Rows from the seek strategy (kept seeking), with or without advice,
    /// plus the advised spans and the packets read once advice had started.
    fn sample_advised(
        bytes: &'static [u8],
        window_s: f64,
        threads: usize,
        advise: bool,
    ) -> Advised {
        let open = move || {
            VideoDecoder::open(
                Cursor::new(bytes.to_vec()),
                threads,
                CancellationToken::new(),
            )
            .map(Option::unwrap)
        };
        let decoder = open().unwrap();
        let duration_s = decoder.info.duration_s;
        let spans: Spans = Arc::default();
        let advised = spans.clone();
        let hints: RangeHints = Arc::new(move |ranges: Option<&[(u64, u64)]>| {
            if let Some(ranges) = ranges {
                advised.lock().unwrap().extend_from_slice(ranges);
            }
        });
        let mut sampler = VideoSampler::new(
            decoder,
            SamplingOptions {
                window_s,
                duration_s,
                grid_range: (0, None),
                content: true,
            },
        )
        .unwrap()
        .with_seek_fallback(None, open)
        .with_range_hints(None, advise.then_some(hints));
        // A long video: seeking never stops paying for itself here.
        sampler.seeking.as_mut().unwrap().decode_budget = Some(usize::MAX);
        let mut rows = Vec::new();
        let mut packets = Vec::new();
        while let Some(row) = sampler.next_sample().unwrap() {
            // A hash of the row's frame, so a span that changed which frame
            // decodes is caught.
            let frame = row.has_frame.then(|| picture(sampler.frame()));
            rows.push((row.index, row.count, row.timestamp_s, frame));
            // Advice precedes each seek's reads; only header reads come earlier.
            let read = std::mem::take(&mut sampler.decoder.packets);
            if !spans.lock().unwrap().is_empty() {
                packets.extend(read);
            }
        }
        let spans = spans.lock().unwrap().clone();
        (rows, spans, packets)
    }

    #[test]
    fn advised_spans_cover_every_packet_seeking_reads_and_never_change_rows() {
        for ((format, bytes), threads) in GOPS
            .iter()
            .chain(&ADVERSARIAL)
            .flat_map(|fixture| [(fixture, 1), (fixture, 8)])
        {
            let (format, bytes) = (*format, *bytes);
            for window_s in [0.5, 2.0, 3.0, 5.0, 9.0] {
                let case = format!("{format} @ {window_s}s, {threads} threads");
                let (plain, none, _) = sample_advised(bytes, window_s, threads, false);
                assert!(none.is_empty());
                let (rows, spans, packets) = sample_advised(bytes, window_s, threads, true);
                assert_eq!(rows, plain, "{case}");
                // Bounded by the index: no span runs past the last packet the
                // index places (Matroska's last cue marks only where its last
                // cluster starts, so a span past it runs to the end).
                assert!(
                    spans.iter().all(|&(_, end)| end <= bytes.len() as u64
                        || (format == "mkv" && end == u64::MAX)),
                    "{case}: {spans:?}"
                );
                if format == "ts" {
                    // Its index holds probe points, not a map: nothing is advised.
                    assert!(spans.is_empty(), "{case} advised {spans:?}");
                    continue;
                }
                assert!(!packets.is_empty(), "{case} read nothing");
                let outside: Vec<_> = packets
                    .iter()
                    .filter(|(a, b)| !spans.iter().any(|(start, end)| start <= a && b <= end))
                    .collect();
                assert!(
                    outside.is_empty(),
                    "{case}: packets {outside:?} outside {spans:?}"
                );
                if ["mp4", "tmcd", "short audio", "subtitle", "two video"].contains(&format)
                    && window_s >= 5.0
                {
                    // Sparse rows advise a fraction of the file. (Matroska cues
                    // mark keyframe clusters only, so its spans run to the next
                    // cue: on this fixture's long GOPs, most of the file.)
                    let mut covered = spans.clone();
                    covered.sort_unstable();
                    let (mut total, mut reach) = (0, 0);
                    for (start, end) in covered {
                        let end = end.min(bytes.len() as u64);
                        total += end.saturating_sub(start.max(reach));
                        reach = reach.max(end);
                    }
                    assert!(total < bytes.len() as u64 / 2, "{case}: {total}");
                }
            }
        }
    }

    #[test]
    fn metadata_grid_never_pulls_frames_and_remains_cancellable() {
        let stop = CancellationToken::new();
        let (mut sampler, reads, _) = sampler(options(false), stop.clone());
        assert!(!sampler.decoder.decoder_started());
        let opened = reads.load(Ordering::Relaxed);
        for k in 0..1000 {
            let row = sampler.next_sample().unwrap().unwrap();
            assert_eq!(row.index, k);
            assert_eq!(row.count, Some(4000));
            assert!(!row.has_frame);
        }
        assert_eq!(reads.load(Ordering::Relaxed), opened);
        assert!(!sampler.decoder.decoder_started());
        stop.cancel();
        assert!(matches!(sampler.next_sample(), Err(Error::Cancelled)));
    }

    #[test]
    fn first_sample_does_not_consume_whole_source_and_drop_does_no_more_work() {
        let (mut sampler, reads, size) = sampler(options(true), CancellationToken::new());
        assert!(sampler.next_sample().unwrap().unwrap().has_frame);
        assert!(sampler.decoder.decoder_started());
        let consumed = reads.load(Ordering::Relaxed);
        assert!(consumed < size / 2);
        drop(sampler);
        assert_eq!(reads.load(Ordering::Relaxed), consumed);
    }

    #[test]
    fn empty_range_does_not_decode() {
        let mut config = options(true);
        config.grid_range = (0, Some(-1));
        let (mut sampler, reads, _) = sampler(config, CancellationToken::new());
        let opened = reads.load(Ordering::Relaxed);
        assert!(sampler.next_sample().unwrap().is_none());
        assert!(sampler.next_sample().unwrap().is_none());
        assert_eq!(reads.load(Ordering::Relaxed), opened);
    }

    #[test]
    fn a_source_failure_after_output_never_becomes_placeholder_success() {
        let (mut sampler, probe, _) = sampler(options(true), CancellationToken::new());
        assert!(sampler.next_sample().unwrap().unwrap().has_frame);
        probe.fail.store(true, Ordering::Relaxed);
        // Frames already buffered by FFmpeg may finish before the next read.
        // The first failed read must retain its source identity at this boundary.
        for _ in 0..4000 {
            match sampler.next_sample() {
                Ok(Some(row)) => assert!(row.has_frame),
                Err(Error::Source(error)) => {
                    assert_eq!(error.to_string(), "changed video source");
                    assert!(matches!(sampler.next_sample(), Err(Error::Source(_))));
                    return;
                }
                result => panic!("source failure became {result:?}"),
            }
        }
        panic!("sampler never surfaced the failed read");
    }

    /// Synthetic `testsrc2` H.264, 12 s at 25 fps, with a B-pyramid and
    /// irregular GOPs: keyframes at 0, 1.2, 4.0, 4.4 and 8.6 s. The same
    /// stream in MP4 (sample-table index), Matroska (cues at cluster starts)
    /// and MPEG-TS (no index; seeks bisect, indexing only probe points).
    const GOPS: [(&str, &[u8]); 3] = [
        ("mp4", include_bytes!("../tests/data/gops_h264_96x64.mp4")),
        ("mkv", include_bytes!("../tests/data/gops_h264_96x64.mkv")),
        ("ts", include_bytes!("../tests/data/gops_h264_96x64.ts")),
    ];

    fn gops_decoder(bytes: &'static [u8]) -> VideoDecoder {
        VideoDecoder::open(Cursor::new(bytes.to_vec()), 1, CancellationToken::new())
            .unwrap()
            .unwrap()
    }

    /// Exact decoded pixels: the visible bytes of every plane, without padding.
    fn picture(frame: &ffmpeg_next::frame::Video) -> u64 {
        use std::hash::{DefaultHasher, Hasher};
        let mut hash = DefaultHasher::new();
        for plane in 0..frame.planes() {
            let (stride, data) = (frame.stride(plane), frame.data(plane));
            let width = frame.plane_width(plane) as usize;
            for row in 0..frame.plane_height(plane) as usize {
                hash.write(&data[row * stride..row * stride + width]);
            }
        }
        hash.finish()
    }

    type Row = (i64, Option<i64>, f64, Option<u64>);

    /// Rows as (index, count, timestamp, picture), the pictures decoded and
    /// the number of reopens.
    struct Sampled {
        rows: Vec<Row>,
        decoded: usize,
        reopened: usize,
    }

    /// `long` models a long video: the whole-file decode budget is out of reach.
    fn gops_sampler(
        bytes: &'static [u8],
        window_s: f64,
        grid_range: (i64, Option<i64>),
        limit: Option<usize>,
        long: bool,
    ) -> (VideoSampler, Arc<AtomicUsize>) {
        let decoder = gops_decoder(bytes);
        let duration_s = decoder.info.duration_s;
        let options = SamplingOptions {
            window_s,
            duration_s,
            grid_range,
            content: true,
        };
        let reopened = Arc::new(AtomicUsize::new(0));
        let counter = reopened.clone();
        let mut sampler = VideoSampler::new(decoder, options)
            .unwrap()
            .with_seek_fallback(limit, move || {
                counter.fetch_add(1, Ordering::Relaxed);
                Ok(gops_decoder(bytes))
            });
        if let (true, Some(seeking)) = (long, sampler.seeking.as_mut()) {
            seeking.decode_budget = Some(usize::MAX);
        }
        (sampler, reopened)
    }

    fn drain(sampler: &mut VideoSampler) -> Vec<Row> {
        let mut rows = Vec::new();
        while let Some(row) = sampler.next_sample().unwrap() {
            assert!(sampler.take_decode_error().is_none());
            let picture = row.has_frame.then(|| picture(sampler.frame()));
            rows.push((row.index, row.count, row.timestamp_s, picture));
        }
        rows
    }

    /// Rows and the decode diagnostics drained after them.
    fn drain_corrupt(sampler: &mut VideoSampler) -> (Vec<Row>, Vec<String>) {
        let (mut rows, mut warnings) = (Vec::new(), Vec::new());
        while let Some(row) = sampler.next_sample().unwrap() {
            warnings.extend(sampler.take_decode_error().map(|error| error.to_string()));
            let picture = row.has_frame.then(|| picture(sampler.frame()));
            rows.push((row.index, row.count, row.timestamp_s, picture));
        }
        (rows, warnings)
    }

    fn sample_gops(
        bytes: &'static [u8],
        window_s: f64,
        grid_range: (i64, Option<i64>),
        limit: Option<usize>,
        long: bool,
    ) -> Sampled {
        let (mut sampler, reopened) = gops_sampler(bytes, window_s, grid_range, limit, long);
        Sampled {
            rows: drain(&mut sampler),
            decoded: sampler.decoder.emitted,
            reopened: reopened.load(Ordering::Relaxed),
        }
    }

    /// Every frame of one full decode, as (timestamp, picture).
    fn full_decode(bytes: &'static [u8]) -> (f64, Vec<(f64, u64)>) {
        let mut decoder = gops_decoder(bytes);
        let duration = decoder.info.duration_s.unwrap();
        let mut frames = Vec::new();
        while decoder.next_frame().unwrap() {
            frames.push((decoder.timestamp_s().unwrap(), picture(decoder.frame())));
        }
        assert_eq!(frames.len(), 300);
        (duration, frames)
    }

    /// The definition, from one full decode: row k is the first frame at or
    /// after k*w and before min((k+1)*w, duration), or a placeholder.
    fn definition(frames: &[(f64, u64)], duration: f64, window: f64, rows: Range<i64>) -> Vec<Row> {
        let count = window_count(duration, window);
        rows.map(|k| {
            let start = k as f64 * window;
            let end = (start + window).min(duration);
            match frames.iter().find(|(t, _)| *t >= start) {
                Some(&(t, picture)) if t < end => (k, Some(count), t, Some(picture)),
                _ => (k, Some(count), start, None),
            }
        })
        .collect()
    }

    const WINDOWS: [f64; 10] = [0.04, 0.1, 0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 20.0];
    const RANGES: [(i64, Option<i64>); 5] =
        [(0, None), (1, None), (3, Some(7)), (10, None), (2, Some(2))];

    #[test]
    fn every_window_selects_the_first_frame_of_each_cell() {
        for (format, bytes) in GOPS {
            let (duration, frames) = full_decode(bytes);
            for window in WINDOWS {
                let count = window_count(duration, window);
                for range in RANGES {
                    let (first, stop) = grid_index_span(count, range);
                    let expected = definition(&frames, duration, window, first..stop);
                    for limit in [None, Some(1), Some(3)] {
                        for long in [false, true] {
                            let shape = format!(
                                "{format} window {window} range {range:?} limit {limit:?} long {long}"
                            );
                            let sampled = sample_gops(bytes, window, range, limit, long);
                            // #409: a TS grid starting after the last keyframe
                            // (8.6 s) finds no frame; main does the same.
                            if format == "ts" && first as f64 * window > 8.6 {
                                continue;
                            }
                            assert!(sampled.rows == expected, "{shape}");
                            if format == "ts" {
                                // Seeks bisect, so landings may be untrusted.
                                continue;
                            }
                            // No GOP is decoded twice, however long the video,
                            // and decoding forward never needed a reopen.
                            assert_eq!(sampled.reopened, 0, "{shape}");
                            assert!(
                                sampled.decoded <= frames.len(),
                                "{shape}: {}",
                                sampled.decoded
                            );
                        }
                        if window >= 3.0 && range == (0, None) && limit.is_none() {
                            // A sparse grid still seeks past the frames it skips.
                            let sampled = sample_gops(bytes, window, range, limit, true);
                            assert!(
                                sampled.reopened > 0 || sampled.decoded < frames.len() / 4,
                                "{format} window {window} did not seek: {}",
                                sampled.decoded
                            );
                        }
                    }
                }
            }
        }
    }

    /// Contiguous chunks covering `rows`: one chunk, single rows, then cuts at
    /// seeded pseudo-random points, about `4 * seed` chunks.
    fn partition(rows: Range<i64>, seed: u64) -> Vec<Range<i64>> {
        let longest = 1 + (rows.end - rows.start) as u64 / (2 * seed.max(1));
        let mut state = seed;
        let mut chunks = Vec::new();
        let mut start = rows.start;
        while start < rows.end {
            let length = match seed {
                0 => rows.end - start,
                1 => 1,
                _ => {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    1 + ((state >> 33) % longest) as i64
                }
            };
            chunks.push(start..(start + length).min(rows.end));
            start += length;
        }
        chunks
    }

    /// Any contiguous partition of the rows owed into chunks, each run as one
    /// sampler, returns the full-decode rows. Each chunk runs on a fresh
    /// sampler; then each lane of 1 or 3 reuses one sampler over its chunks in
    /// order, and one sampler goes back through them.
    fn partitions_match_the_full_decode(format: &str, bytes: &'static [u8]) {
        let (duration, frames) = full_decode(bytes);
        for window in WINDOWS {
            let count = window_count(duration, window);
            for range in RANGES {
                let (first, stop) = grid_index_span(count, range);
                for limit in [None, Some(3)] {
                    // Chunks cover the rows owed after the range and LIMIT.
                    let end = limit.map_or(stop, |limit| stop.min(first + limit as i64));
                    for seed in [0, 1, 2, 4] {
                        if seed == 1 && end - first > 32 {
                            // Bounded run time; random cuts cover the rest.
                            continue;
                        }
                        let chunks = partition(first..end, seed);
                        let n = chunks.len();
                        let mut lanes = vec![(0..n).collect::<Vec<_>>()];
                        lanes.extend((0..3).map(|j| (j..n).step_by(3).collect()));
                        lanes.push((0..n).rev().collect());
                        for long in [false, true] {
                            let shape = format!(
                                "{format} window {window} range {range:?} limit {limit:?} \
                                 long {long} chunks {chunks:?}"
                            );
                            let check = |chunk: &Range<i64>, rows: &[Row], how: &str| {
                                // #409, for each chunk's first seek: a TS seek
                                // to or after the last keyframe.
                                if format == "ts" && chunk.start as f64 * window >= 8.6 {
                                    return;
                                }
                                let expected = definition(&frames, duration, window, chunk.clone());
                                assert!(rows == expected, "{shape} {how} {chunk:?}");
                            };
                            let alone = |chunk: &Range<i64>| {
                                let grid = (chunk.start, Some(chunk.end - 1));
                                gops_sampler(bytes, window, grid, limit, long).0
                            };
                            for chunk in &chunks {
                                check(chunk, &drain(&mut alone(chunk)), "fresh");
                            }
                            for lane in &lanes {
                                let (mut sampler, _) =
                                    gops_sampler(bytes, window, range, limit, long);
                                let seekable = sampler.seeking.is_some();
                                for chunk in lane.iter().map(|&i| &chunks[i]) {
                                    let restarted = sampler.restart(chunk.clone());
                                    if format != "ts" && long {
                                        // No fallback ever stops a reuse.
                                        assert_eq!(restarted, seekable, "{shape} {lane:?}");
                                    }
                                    if !restarted {
                                        // A lane replaces a sampler that cannot
                                        // seek. Only a single-row query has no
                                        // seek strategy from the start.
                                        sampler = gops_sampler(bytes, window, range, limit, long).0;
                                        if !sampler.restart(chunk.clone()) {
                                            assert_eq!(n, 1, "{shape}");
                                            sampler = alone(chunk);
                                        }
                                    }
                                    check(chunk, &drain(&mut sampler), "reused");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn any_mp4_partition_into_chunks_matches_the_full_decode() {
        partitions_match_the_full_decode(GOPS[0].0, GOPS[0].1);
    }

    #[test]
    fn any_mkv_partition_into_chunks_matches_the_full_decode() {
        partitions_match_the_full_decode(GOPS[1].0, GOPS[1].1);
    }

    #[test]
    fn any_ts_partition_into_chunks_matches_the_full_decode() {
        partitions_match_the_full_decode(GOPS[2].0, GOPS[2].1);
    }

    #[test]
    fn restarting_without_a_decode_budget_keeps_seeking() {
        // Without an average rate there is no budget, so only the pattern
        // decides; a chunk start whose keyframe lies windows back is not one.
        for (format, bytes) in &GOPS[..2] {
            let (duration, frames) = full_decode(bytes);
            for window in [0.3, 0.5, 1.0] {
                let count = window_count(duration, window);
                let (mut sampler, reopened) = gops_sampler(bytes, window, (0, None), None, false);
                sampler.seeking.as_mut().unwrap().decode_budget = None;
                for chunk in partition(0..count, 4) {
                    let shape = format!("{format} window {window} {chunk:?}");
                    assert!(sampler.restart(chunk.clone()), "{shape}");
                    let expected = definition(&frames, duration, window, chunk);
                    assert!(drain(&mut sampler) == expected, "{shape}");
                }
                assert_eq!(
                    reopened.load(Ordering::Relaxed),
                    0,
                    "{format} window {window}"
                );
            }
        }
    }

    #[test]
    fn restarting_forgets_what_an_earlier_run_learned_about_the_index() {
        let (mut sampler, _) = gops_sampler(GOPS[0].1, 0.5, (0, None), None, false);
        let seeking = sampler.seeking.as_mut().unwrap();
        seeking.index_predicts = false;
        seeking.same_start_count = 2;
        assert!(sampler.restart(4..9));
        let seeking = sampler.seeking.as_ref().unwrap();
        assert!(seeking.index_predicts && seeking.same_start_count == 0);
        // The query's first row is kept: a chunk start is not a pushed start.
        assert_eq!(seeking.first, 0);
    }

    #[test]
    fn a_restarted_sampler_on_corrupt_input_matches_a_new_one() {
        // Corrupt pictures decode differently by where decoding starts, so
        // there is no full-decode definition; a reused sampler must still
        // return what a new sampler restarted at the same chunk does.
        for (format, bytes) in &GOPS[..2] {
            for offset in [9_000, 15_000, 22_000] {
                let mut corrupt = bytes.to_vec();
                for byte in &mut corrupt[offset..offset + 600] {
                    *byte ^= 0x5a;
                }
                let corrupt: &'static [u8] = Box::leak(corrupt.into_boxed_slice());
                for window in [0.04, 0.5] {
                    let count =
                        window_count(gops_decoder(corrupt).info.duration_s.unwrap(), window);
                    let chunks = partition(0..count, 4);
                    let new = |chunk: &Range<i64>| {
                        let (mut sampler, _) =
                            gops_sampler(corrupt, window, (0, None), None, false);
                        assert!(sampler.restart(chunk.clone()));
                        drain_corrupt(&mut sampler)
                    };
                    let expected: Vec<_> = chunks.iter().map(new).collect();
                    for order in [
                        (0..chunks.len()).collect::<Vec<_>>(),
                        (0..chunks.len()).rev().collect(),
                    ] {
                        let (mut sampler, _) =
                            gops_sampler(corrupt, window, (0, None), None, false);
                        for i in order {
                            let shape =
                                format!("{format} offset {offset} window {window} {:?}", chunks[i]);
                            let rows = if sampler.restart(chunks[i].clone()) {
                                drain_corrupt(&mut sampler)
                            } else {
                                // It fell back to sequential decoding: a lane
                                // takes a new sampler.
                                let (replacement, _) =
                                    gops_sampler(corrupt, window, (0, None), None, false);
                                sampler = replacement;
                                assert!(sampler.restart(chunks[i].clone()), "{shape}");
                                drain_corrupt(&mut sampler)
                            };
                            assert!(rows == expected[i], "{shape}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn extending_the_stop_continues_one_run_of_rows() {
        for (format, bytes) in GOPS {
            let (duration, frames) = full_decode(bytes);
            for window in [0.04, 0.5, 2.0] {
                let count = window_count(duration, window);
                for long in [false, true] {
                    let (mut sampler, reopened) =
                        gops_sampler(bytes, window, (0, None), None, long);
                    // Extended runs continue sequentially after a fallback.
                    assert!(sampler.restart(0..0));
                    let mut rows = Vec::new();
                    let mut stop = 0;
                    while stop < count {
                        stop = (stop + 3).min(count);
                        sampler.extend_stop(stop);
                        rows.extend(drain(&mut sampler));
                    }
                    // Extending never shrinks nor passes the query's range.
                    sampler.extend_stop(1);
                    sampler.extend_stop(count + 5);
                    assert!(sampler.next_sample().unwrap().is_none());
                    let shape = format!("{format} window {window} long {long}");
                    assert!(
                        rows == definition(&frames, duration, window, 0..count),
                        "{shape}"
                    );
                    if format != "ts" {
                        assert_eq!(reopened.load(Ordering::Relaxed), 0, "{shape}");
                    }
                }
            }
        }
    }

    #[test]
    fn repeated_gop_seeks_require_both_the_pattern_and_decode_budget() {
        let mut seek = Seeking {
            reopen: Box::new(|| panic!("budget decision must not reopen a source")),
            index_predicts: true,
            first: 0,
            previous_start: None,
            same_start_count: 0,
            same_start_frames: 0,
            decode_budget: Some(10),
        };
        assert!(!seek.finish_seek(0, 0.0, 1.0, Some(0.0), 1));
        assert!(!seek.finish_seek(1, 1.0, 1.0, Some(0.0), 3));
        assert!(!seek.finish_seek(2, 2.0, 1.0, Some(0.0), 4));
        assert!(seek.finish_seek(3, 3.0, 1.0, Some(0.0), 5));
        assert!(!seek.finish_seek(4, 4.0, 1.0, Some(4.0), 1));
        assert_eq!(seek.same_start_frames, 1);
        seek.first = 9;
        assert!(seek.finish_seek(9, 9.0, 1.0, Some(4.0), 10));
    }

    #[test]
    fn seek_retry_keeps_the_grid_and_reopens_only_once() {
        let stop = CancellationToken::new();
        let (mut original, _, _) = sampler(options(true), stop.clone());
        // A shifted timeline makes the native demuxer reject this seek. Recovery
        // must reopen once and retain the same output grid, not drop rows.
        original.decoder.info.origin_s = -1.0;
        assert!(matches!(original.decoder.seek(0.0), Err(Error::Codec(_))));
        let reopened = Arc::new(AtomicUsize::new(0));
        let observed = reopened.clone();
        let mut original = original.with_seek_fallback(None, move || {
            observed.fetch_add(1, Ordering::Relaxed);
            let (replacement, _, _) = sampler(options(true), stop.clone());
            Ok(replacement.decoder)
        });
        for index in 0..4 {
            let sample = original.next_sample().unwrap().unwrap();
            assert_eq!(sample.index, index);
            assert!(sample.has_frame);
        }
        assert_eq!(reopened.load(Ordering::Relaxed), 1);
        assert!(original.seeking.is_none());
    }

    #[test]
    fn retry_descriptor_exhaustion_retains_owner_and_reports_diagnostic() {
        for errno in [ffmpeg_next::error::EMFILE, ffmpeg_next::error::ENFILE] {
            let (mut original, probe, _) = sampler(options(true), CancellationToken::new());
            original.decoder.info.origin_s = -1.0;
            let observed = probe.clone();
            let mut original = original.with_seek_fallback(None, move || {
                assert_eq!(observed.drops.load(Ordering::Relaxed), 0);
                Err(Error::Source(io::Error::from_raw_os_error(errno).into()))
            });
            let row = original.next_sample().unwrap().unwrap();
            assert_eq!(row.index, 0);
            assert!(!row.has_frame);
            assert!(matches!(
                original.take_decode_error(),
                Some(Error::Source(error)) if error.raw_os_error() == Some(errno)
            ));
            assert_eq!(probe.drops.load(Ordering::Relaxed), 0);
            drop(original);
            assert_eq!(probe.drops.load(Ordering::Relaxed), 1);
        }
    }

    #[test]
    fn retry_source_failure_and_cancellation_are_not_placeholder_success() {
        for cancelled in [false, true] {
            let (mut original, probe, _) = sampler(options(true), CancellationToken::new());
            original.decoder.info.origin_s = -1.0;
            let mut original = original.with_seek_fallback(None, move || {
                Err(if cancelled {
                    Error::Cancelled
                } else {
                    Error::Source(io::Error::other("pinned source changed").into())
                })
            });
            match original.next_sample() {
                Err(Error::Cancelled) => assert!(cancelled),
                Err(Error::Source(error)) => {
                    assert!(!cancelled);
                    assert_eq!(error.to_string(), "pinned source changed");
                }
                result => panic!("fatal retry error became {result:?}"),
            }
            drop(original);
            assert_eq!(probe.drops.load(Ordering::Relaxed), 1);
        }
    }
}

#[derive(Debug, PartialEq)]
pub struct Sample {
    pub index: i64,
    pub count: Option<i64>,
    pub timestamp_s: f64,
    /// The decoder's current frame belongs to this row; otherwise a placeholder.
    pub has_frame: bool,
}

pub struct VideoSampler {
    decoder: VideoDecoder,
    options: SamplingOptions,
    count: Option<i64>,
    next: i64,
    stop: i64,
    pending: Option<f64>,
    exhausted: bool,
    decode_error: Option<Error>,
    seeking: Option<Seeking>,
    hints: Option<Hints>,
}

/// Prefetch advice for the source while seeking: the rows advised so far and
/// the last row that may be read (grid range and LIMIT).
struct Hints {
    advise: RangeHints,
    through: i64,
    stop: i64,
}

/// Existing local/Cloud pipeline policy: strict samples, then one sequential
/// continuation when repeated long-GOP seeks stop paying for themselves. A
/// sample whose seek would restart from the keyframe already decoded instead
/// continues decoding forward, so dense grids do not re-decode each GOP.
struct Seeking {
    reopen: Box<dyn FnMut() -> Result<VideoDecoder> + Send>,
    /// Cleared once decoding forward crosses a keyframe the index did not
    /// predict; every later sample of this file then seeks.
    index_predicts: bool,
    first: i64,
    previous_start: Option<f64>,
    same_start_count: usize,
    same_start_frames: usize,
    decode_budget: Option<usize>,
}

enum SeekStep {
    Row {
        sample: Sample,
        continue_seeking: bool,
    },
    Retry,
}

impl VideoSampler {
    pub fn new(decoder: VideoDecoder, options: SamplingOptions) -> Result<Self> {
        if !options.window_s.is_finite() || options.window_s <= 0.0 {
            return Err(Error::Invalid(
                "sampling window must be finite and positive",
            ));
        }
        let count = options
            .duration_s
            .map(|d| window_count(d, options.window_s));
        let (next, stop) = grid_index_span(count.unwrap_or(i64::MAX), options.grid_range);
        Ok(Self {
            decoder,
            options,
            count,
            next: if count.is_some() { next } else { 0 },
            stop,
            pending: None,
            exhausted: false,
            decode_error: None,
            seeking: None,
            hints: None,
        })
    }

    /// Advise the source of the byte spans upcoming seeks will read, so a
    /// transport can carry only those. It never changes which frame a row
    /// selects; without the seek strategy there is nothing to advise.
    pub fn with_range_hints(mut self, limit: Option<usize>, advise: Option<RangeHints>) -> Self {
        let Some(advise) = advise else {
            return self;
        };
        if self.seeking.is_none() {
            // Sequential decoding reads everything: say no advice will come.
            advise(None);
            return self;
        }
        self.decoder.seek_directly();
        let rows = limit.map_or(i64::MAX, |limit| i64::try_from(limit).unwrap_or(i64::MAX));
        self.hints = Some(Hints {
            advise,
            through: self.next,
            stop: self.stop.min(self.next.saturating_add(rows)),
        });
        self
    }

    fn advise_ahead(&mut self, k: i64) {
        let Some(hints) = &mut self.hints else {
            return;
        };
        if hints.through - k >= HINT_REFRESH {
            return;
        }
        let from = hints.through.max(k);
        let to = k.saturating_add(HINT_AHEAD).min(hints.stop);
        let spans: Vec<_> = (from..to)
            .filter_map(|row| {
                self.decoder
                    .index_span(row as f64 * self.options.window_s, HINT_MARGIN_S)
            })
            .collect();
        hints.through = to.max(hints.through);
        if !spans.is_empty() {
            (hints.advise)(Some(&spans));
        }
    }

    /// Sequential decoding reads everything from here on: end the advice.
    fn end_hints(&mut self) {
        if let Some(hints) = self.hints.take() {
            (hints.advise)(None);
        }
    }

    /// Enable the existing sparse-seek optimization. The retry factory must
    /// open the same pinned source, not resolve a mutable pathname or URL again.
    /// LIMIT is a hint for choosing the strategy; the outer consumer still owns
    /// row admission/closure and this sampler never prefetches another row.
    pub fn with_seek_fallback(
        mut self,
        limit: Option<usize>,
        reopen: impl FnMut() -> Result<VideoDecoder> + Send + 'static,
    ) -> Self {
        let rows = self.stop.saturating_sub(self.next).max(0) as usize;
        let rows = limit.map_or(rows, |limit| rows.min(limit));
        if self.options.content && self.count.is_some() && rows > 0 && (self.next > 0 || rows > 1) {
            self.seeking = Some(Seeking {
                reopen: Box::new(reopen),
                index_predicts: true,
                first: self.next,
                previous_start: None,
                same_start_count: 0,
                same_start_frames: 0,
                decode_budget: self
                    .options
                    .duration_s
                    .zip(self.decoder.info.average_rate)
                    .map(|(duration, rate)| {
                        ((duration * rate * SEEK_DECODE_BUDGET_FRACTION) as usize).max(1)
                    }),
            });
        }
        self
    }

    /// Sample `range` of the grid next, keeping the decoder. The first sample
    /// seeks, and the strategy is as a new sampler over the query's range has
    /// it after the same restart, so rows never depend on what ran before.
    /// False, with nothing changed, when this sampler cannot seek: no strategy
    /// was enabled or it already continued sequentially.
    #[must_use]
    pub fn restart(&mut self, range: std::ops::Range<i64>) -> bool {
        // Rows stay within the query's grid range, whatever sub-range runs.
        let (first, stop) =
            grid_index_span(self.count.unwrap_or(i64::MAX), self.options.grid_range);
        if self.seeking.is_none() {
            return false;
        }
        // Advice runs forward through one run of rows; a moved run ends it
        // rather than advise ranges out of order. (Decoder lanes, the caller
        // that restarts, never advise: their sources take no advice.)
        self.end_hints();
        let seeking = self.seeking.as_mut().expect("checked above");
        self.next = range.start.max(first);
        self.stop = range.end.min(stop);
        self.pending = None;
        self.exhausted = false;
        // `first` stays the query's first row: a chunk's first seek decoding
        // back across windows is the pattern of any later sample, not a
        // pushed start. What earlier runs learned about the index is dropped.
        seeking.index_predicts = true;
        seeking.previous_start = None;
        seeking.same_start_count = 0;
        seeking.same_start_frames = 0;
        true
    }

    /// Continue past the current range up to `stop`, as one run of rows.
    pub fn extend_stop(&mut self, stop: i64) {
        let (_, limit) = grid_index_span(self.count.unwrap_or(i64::MAX), self.options.grid_range);
        self.stop = stop.min(limit).max(self.stop);
    }

    /// The index of the next row this sampler returns.
    pub fn next_index(&self) -> i64 {
        self.next
    }

    /// The index this sampler stops before.
    pub fn stop_index(&self) -> i64 {
        self.stop
    }

    /// Whether this sampler still seeks, so `restart` can move it.
    pub fn seeks(&self) -> bool {
        self.seeking.is_some()
    }

    pub fn frame(&self) -> &ffmpeg_next::frame::Video {
        self.decoder.frame()
    }

    /// Preserve the existing corrupt-frame warning/placeholder policy. Callers
    /// drain this diagnostic rather than silently losing the original codec error.
    pub fn take_decode_error(&mut self) -> Option<Error> {
        self.decode_error.take()
    }

    fn next_timed(&mut self) -> Result<Option<f64>> {
        while !self.exhausted {
            match self.decoder.next_frame() {
                Ok(true) => {
                    if let Some(t) = self.decoder.timestamp_s() {
                        return Ok(Some(t));
                    }
                }
                Ok(false) => self.exhausted = true,
                Err(Error::Codec(error)) => {
                    self.decode_error = Some(Error::Codec(error));
                    self.exhausted = true;
                }
                // Source failures and cancellation must not become placeholders.
                Err(error) => return Err(error),
            }
        }
        Ok(None)
    }

    pub fn next_sample(&mut self) -> Result<Option<Sample>> {
        self.decoder.check_status()?;
        if self.next >= self.stop || self.options.grid_range.0 >= self.stop {
            return Ok(None);
        }
        if let Some(mut seeking) = self.seeking.take() {
            match self.seek_sample(&mut seeking) {
                Ok(SeekStep::Row {
                    sample,
                    continue_seeking,
                }) => {
                    if continue_seeking {
                        self.seeking = Some(seeking);
                    } else {
                        self.end_hints();
                    }
                    return Ok(Some(sample));
                }
                Ok(SeekStep::Retry) | Err(Error::Codec(_)) => {
                    self.end_hints();
                    // Open first; descriptor exhaustion must not destroy the
                    // existing decoder. Other source failures remain fatal.
                    match (seeking.reopen)() {
                        Ok(decoder) => self.decoder = decoder,
                        Err(error @ Error::Codec(_)) => {
                            self.decode_error = Some(error);
                            self.exhausted = true;
                        }
                        Err(Error::Source(error))
                            if matches!(
                                error.raw_os_error(),
                                Some(ffmpeg_next::error::EMFILE | ffmpeg_next::error::ENFILE)
                            ) =>
                        {
                            self.decode_error = Some(Error::Source(error));
                            self.exhausted = true;
                        }
                        Err(error) => return Err(error),
                    }
                    self.pending = None;
                    // Fall through to the same sequential sampler. No second
                    // grid implementation or output replay is introduced.
                }
                Err(error) => return Err(error),
            }
        }
        if let Some(duration) = self.options.duration_s {
            let k = self.next;
            let start = k as f64 * self.options.window_s;
            let end = (start + self.options.window_s).min(duration);
            // The first frame at or after `start` is this row's; nothing earlier
            // is selected, so unreferenced earlier pictures need not be decoded.
            self.decoder.skip_unreferenced_before(Some(start));
            if self.options.content {
                if self.pending.is_none() {
                    self.pending = self.next_timed()?;
                }
                while self.pending.is_some_and(|t| t < start) {
                    self.pending = self.next_timed()?;
                }
            }
            let timestamp = self.pending.filter(|t| *t < end);
            self.next += 1;
            return Ok(Some(Sample {
                index: k,
                count: self.count,
                timestamp_s: timestamp.unwrap_or(start),
                has_frame: timestamp.is_some(),
            }));
        }
        // Unknown duration uses the actual temporal cell, not a dense row count.
        // Retain the established 1 ns tolerance for this path only.
        self.decoder.skip_unreferenced_before(Some(
            self.next as f64 * self.options.window_s - TIME_EPSILON,
        ));
        while let Some(t) = self.next_timed()? {
            if t + TIME_EPSILON < self.next as f64 * self.options.window_s {
                continue;
            }
            // Preserve Python float // at decimal boundaries (1.0 // 0.1 = 9).
            // Removing the floating remainder before rounding the integral
            // quotient avoids substituting floor(t / w), which gives 10 here.
            let k =
                ((t - t.rem_euclid(self.options.window_s)) / self.options.window_s).round() as i64;
            if k >= self.stop {
                self.exhausted = true;
                return Ok(None);
            }
            self.next = k.saturating_add(1);
            if k >= self.options.grid_range.0 {
                return Ok(Some(Sample {
                    index: k,
                    count: None,
                    timestamp_s: t,
                    has_frame: self.options.content,
                }));
            }
        }
        Ok(None)
    }

    fn seek_sample(&mut self, seeking: &mut Seeking) -> Result<SeekStep> {
        let k = self.next;
        let grid = k as f64 * self.options.window_s;
        // `pending` is the decoder's current frame. Decoding on from it selects
        // the same frame a seek would, and skips the GOP prefix a seek repeats.
        // Seek when the index shows a later keyframe; when it cannot tell,
        // decode forward and let the keyframes actually read decide.
        let forward = self.pending.is_some_and(|t| t >= grid)
            || (self.pending.is_some()
                && seeking.index_predicts
                && self.decoder.seek_restarts_later(grid) != Some(true));
        if forward {
            // Forward rows advise ahead as seeks do: when the index places no
            // later keyframe, decoding on from the current one reads inside
            // the row's advised span, which starts at that keyframe or earlier.
            // The index is loaded: an earlier seek produced `pending`.
            self.advise_ahead(k);
            if let Some(step) = self.forward_sample(k, grid)? {
                return Ok(step);
            }
            seeking.index_predicts = false;
        }
        self.decoder.seek(grid)?;
        // After the seek: some demuxers (Matroska) load their index on the
        // first seek. This row's reads still follow the advice.
        self.advise_ahead(k);
        self.decoder.skip_unreferenced_before(Some(grid));
        let mut decoded = 0usize;
        let mut seek_start = None;
        let mut selected = None;
        while self.decoder.next_frame()? {
            decoded = decoded.saturating_add(1);
            if self.decoder.frame().is_corrupt() {
                return Ok(SeekStep::Retry);
            }
            if let Some(t) = self.decoder.timestamp_s() {
                if seek_start.is_none() {
                    seek_start = Some(t);
                    if t > grid {
                        // An index can skip an earlier eligible frame. Reopen
                        // and decode sequentially instead of trusting the seek.
                        return Ok(SeekStep::Retry);
                    }
                }
                if t >= grid {
                    selected = Some(t);
                    break;
                }
            }
        }
        let continue_seeking =
            !seeking.finish_seek(k, grid, self.options.window_s, seek_start, decoded);
        // Seeking may already have decoded a future window's first frame. Keep
        // that lookahead for the next sample, forward or sequential.
        self.pending = selected;
        Ok(self.seek_row(k, grid, selected, continue_seeking))
    }

    /// None when, after decoding pictures for this sample, decoding forward
    /// reaches a keyframe at or before `grid`: a seek would have started there
    /// and skipped those pictures, so the index mispredicted.
    fn forward_sample(&mut self, k: i64, grid: f64) -> Result<Option<SeekStep>> {
        self.decoder.skip_unreferenced_before(Some(grid));
        let mut key = self.decoder.last_keyframe().map(|(position, _)| position);
        let mut decoded = 0usize;
        let mut selected = self.pending.filter(|t| *t >= grid);
        while selected.is_none() && self.decoder.next_frame()? {
            if self.decoder.frame().is_corrupt() {
                return Ok(Some(SeekStep::Retry));
            }
            selected = self.decoder.timestamp_s().filter(|t| *t >= grid);
            let latest = self.decoder.last_keyframe();
            if latest.map(|(position, _)| position) != key {
                let skippable = latest.is_some_and(|(_, time)| time.is_some_and(|t| t <= grid));
                if decoded > 0 && skippable && selected.is_none() {
                    return Ok(None);
                }
                key = latest.map(|(position, _)| position);
            }
            decoded += 1;
        }
        self.pending = selected;
        Ok(Some(self.seek_row(k, grid, selected, true)))
    }

    fn seek_row(
        &mut self,
        k: i64,
        grid: f64,
        selected: Option<f64>,
        continue_seeking: bool,
    ) -> SeekStep {
        let duration = self
            .options
            .duration_s
            .expect("seek strategy needs duration");
        let timestamp = selected.filter(|t| *t < (grid + self.options.window_s).min(duration));
        self.next += 1;
        SeekStep::Row {
            sample: Sample {
                index: k,
                count: self.count,
                timestamp_s: timestamp.unwrap_or(grid),
                has_frame: timestamp.is_some(),
            },
            continue_seeking,
        }
    }
}

impl Seeking {
    fn finish_seek(
        &mut self,
        k: i64,
        grid: f64,
        window: f64,
        start: Option<f64>,
        frames: usize,
    ) -> bool {
        match start {
            None => {
                self.same_start_count = 0;
                self.same_start_frames = 0;
            }
            Some(t)
                if self
                    .previous_start
                    .is_some_and(|previous| t <= previous + TIME_EPSILON) =>
            {
                self.same_start_count = self.same_start_count.saturating_add(1);
                self.same_start_frames = self.same_start_frames.saturating_add(frames);
            }
            Some(_) => {
                self.same_start_count = 1;
                self.same_start_frames = frames;
            }
        }
        let first_pushed = k == self.first
            && k > 0
            && start.is_some_and(|start| grid - start > window + TIME_EPSILON);
        self.previous_start = start;
        (self.same_start_count >= SAME_START_LIMIT || first_pushed)
            && self
                .decode_budget
                .is_none_or(|budget| self.same_start_frames >= budget)
    }
}
