//! Image preparation for image `infer` and `embed` (src/ai/image_prep.rs).
//!
//! Turns an image's encoded bytes into the pixels the model processor would produce from them, at
//! the model's exact input size, so the receiver's own resize is a no-op. The steps follow the
//! processor's order: decode, EXIF orientation, transparency flattened onto white, 8-bit RGB, the
//! processor's target-size rule, antialiased bicubic, then JPEG.

use std::borrow::Cow;
use std::io::Cursor;

use image::imageops::FilterType;
use image::{ColorType, DynamicImage, ImageDecoder, ImageFormat, ImageReader, RgbImage};

/// The preparation policy's version. It is part of image `infer` and `embed` cache keys, beside the model
/// identity: bump it whenever any step changes (EXIF handling, flattening, the target-size rule,
/// the resampling filter or the JPEG encoding), even if the geometry stays the same, so cached
/// answers computed from differently prepared pixels are never replayed.
pub(crate) const IMAGE_PREPARATION: &str = "image-prep-v1";

/// JPEG quality of a prepared image, with 4:4:4 chroma (no subsampling). Measured against the
/// reference processor's own resize (81 mixed-format images, 1,024 tokens): resampling alone is
/// within MAE 0.52 and 49.8 dB PSNR; JPEG adds at most MAE 0.49 at 100, 1.36 at 98 and 2.67 at
/// 95. Lossless PNG adds nothing but encodes 10x slower and decodes 2x slower on the receiver.
const JPEG_QUALITY: i32 = 100;

/// The processor rejects images with a longer-to-shorter side ratio above this.
const MAX_ASPECT_RATIO: f64 = 200.0;

/// Background a transparent image is flattened onto: the processor's own (white).
const BACKGROUND: [u8; 3] = [255, 255, 255];

/// The model's input geometry: both sides are multiples of `factor`, and the pixel count is
/// within `[min_pixels, max_pixels]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ImageGeometry {
    pub(crate) factor: u32,
    pub(crate) min_pixels: u64,
    pub(crate) max_pixels: u64,
}

/// Why an image could not be prepared. The caller sends the original bytes instead, so the
/// receiver applies its own handling (and its own errors) exactly as before.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum PrepareError {
    Decode(String),
    AspectRatio { height: u32, width: u32 },
    Encode(String),
}

impl std::fmt::Display for PrepareError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decode(message) => write!(f, "image could not be decoded: {message}"),
            Self::AspectRatio { height, width } => write!(
                f,
                "image aspect ratio must be at most {MAX_ASPECT_RATIO}, got {width}x{height}"
            ),
            Self::Encode(message) => write!(f, "image could not be encoded: {message}"),
        }
    }
}

impl ImageGeometry {
    /// The geometry for a token budget, where each image token covers `token_side`² pixels. (The
    /// runtime receives `max_pixels` already derived, from the model contract.)
    #[cfg(test)]
    pub(crate) fn for_budget(tokens: u64, token_side: u32, min_pixels: u64) -> Self {
        Self {
            factor: token_side,
            min_pixels,
            max_pixels: tokens * u64::from(token_side) * u64::from(token_side),
        }
    }

    /// The size the processor resizes a `height` × `width` image to (its `smart_resize`): each
    /// side rounded to a multiple of `factor` (half to even, as Python's `round`), then scaled
    /// down if over `max_pixels` or up if under `min_pixels`, keeping the aspect ratio.
    pub(crate) fn target_size(&self, height: u32, width: u32) -> Result<(u32, u32), PrepareError> {
        if height == 0 || width == 0 {
            return Err(PrepareError::Decode("image has a zero dimension".into()));
        }
        let (h, w) = (f64::from(height), f64::from(width));
        if h.max(w) / h.min(w) > MAX_ASPECT_RATIO {
            return Err(PrepareError::AspectRatio { height, width });
        }
        let factor = f64::from(self.factor);
        let mut h_bar = (h / factor).round_ties_even() * factor;
        let mut w_bar = (w / factor).round_ties_even() * factor;
        if h_bar * w_bar > self.max_pixels as f64 {
            let beta = ((h * w) / self.max_pixels as f64).sqrt();
            h_bar = factor.max((h / beta / factor).floor() * factor);
            w_bar = factor.max((w / beta / factor).floor() * factor);
        } else if h_bar * w_bar < self.min_pixels as f64 {
            let beta = (self.min_pixels as f64 / (h * w)).sqrt();
            h_bar = (h * beta / factor).ceil() * factor;
            w_bar = (w * beta / factor).ceil() * factor;
        }
        Ok((h_bar as u32, w_bar as u32))
    }
}

/// The bytes to send for an image: prepared to `geometry`, or the original bytes when they are
/// already exactly what preparation would produce (an upright, opaque JPEG at the target size).
/// Images whose pixel format the processor converts differently (16-bit, CMYK and other
/// non-8-bit-RGB/grey sources) are sent unchanged too, so the receiver handles them as before.
pub(crate) fn prepare<'a>(
    bytes: &'a [u8],
    geometry: &ImageGeometry,
) -> Result<Cow<'a, [u8]>, PrepareError> {
    match prepared_pixels(bytes, geometry)? {
        None => Ok(Cow::Borrowed(bytes)),
        Some(pixels) => encode_jpeg(&pixels).map(Cow::Owned),
    }
}

/// The prepared pixels before encoding, or `None` when the original bytes go unchanged.
fn prepared_pixels(
    bytes: &[u8],
    geometry: &ImageGeometry,
) -> Result<Option<RgbImage>, PrepareError> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| PrepareError::Decode(e.to_string()))?;
    let format = reader.format();
    let mut decoder = reader
        .into_decoder()
        .map_err(|e| PrepareError::Decode(e.to_string()))?;
    let orientation = decoder
        .orientation()
        .map_err(|e| PrepareError::Decode(e.to_string()))?;
    let color = decoder.color_type();
    if !matches!(
        color,
        ColorType::L8 | ColorType::La8 | ColorType::Rgb8 | ColorType::Rgba8
    ) {
        return Ok(None);
    }
    let mut decoded =
        DynamicImage::from_decoder(decoder).map_err(|e| PrepareError::Decode(e.to_string()))?;
    decoded.apply_orientation(orientation);
    let (target_h, target_w) = geometry.target_size(decoded.height(), decoded.width())?;
    // The receiver applies the same rule to whatever arrives. The rule isn't idempotent for every
    // geometry (a downscale can land under `min_pixels`, so a second pass scales it back up): when
    // it would resize the prepared image again, send the original, which it resizes exactly once.
    if geometry.target_size(target_h, target_w)? != (target_h, target_w) {
        return Ok(None);
    }
    let upright = orientation == image::metadata::Orientation::NoTransforms;
    if format == Some(ImageFormat::Jpeg)
        && upright
        && !color.has_alpha()
        && (decoded.height(), decoded.width()) == (target_h, target_w)
    {
        return Ok(None);
    }
    let rgb = flatten_to_rgb(decoded);
    Ok(Some(
        if (rgb.height(), rgb.width()) == (target_h, target_w) {
            rgb
        } else {
            image::imageops::resize(&rgb, target_w, target_h, FilterType::CatmullRom)
        },
    ))
}

/// 8-bit RGB, with any transparency composited onto [`BACKGROUND`] as the processor does.
fn flatten_to_rgb(image: DynamicImage) -> RgbImage {
    if !image.color().has_alpha() {
        return image.into_rgb8();
    }
    let rgba = image.into_rgba8();
    let mut out = RgbImage::new(rgba.width(), rgba.height());
    for (dst, src) in out.pixels_mut().zip(rgba.pixels()) {
        let alpha = u32::from(src[3]);
        for c in 0..3 {
            let blended = u32::from(src[c]) * alpha + u32::from(BACKGROUND[c]) * (255 - alpha);
            dst[c] = ((blended + 127) / 255) as u8;
        }
    }
    out
}

fn encode_jpeg(image: &RgbImage) -> Result<Vec<u8>, PrepareError> {
    let encode = || -> Result<Vec<u8>, turbojpeg::Error> {
        let mut compressor = turbojpeg::Compressor::new()?;
        compressor.set_quality(JPEG_QUALITY)?;
        compressor.set_subsamp(turbojpeg::Subsamp::None)?;
        compressor.compress_to_vec(turbojpeg::Image {
            pixels: image.as_raw().as_slice(),
            width: image.width() as usize,
            height: image.height() as usize,
            pitch: image.width() as usize * 3,
            format: turbojpeg::PixelFormat::RGB,
        })
    };
    encode().map_err(|e| PrepareError::Encode(e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma, Rgb, Rgba, RgbaImage};

    /// The managed infer model at 1,024 tokens: 32-pixel tokens, the processor's 65,536-pixel floor.
    const ONE_MP: ImageGeometry = ImageGeometry {
        factor: 32,
        min_pixels: 65_536,
        max_pixels: 1_048_576,
    };

    fn png(image: &DynamicImage) -> Vec<u8> {
        let mut out = Vec::new();
        image
            .write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
            .unwrap();
        out
    }

    fn decode(bytes: &[u8]) -> RgbImage {
        image::load_from_memory(bytes).unwrap().into_rgb8()
    }

    #[test]
    fn geometry_follows_the_budget() {
        assert_eq!(ImageGeometry::for_budget(1024, 32, 65_536), ONE_MP);
        assert_eq!(
            ImageGeometry::for_budget(2048, 32, 65_536).max_pixels,
            2_097_152
        );
    }

    #[test]
    fn target_size_matches_the_processor_rule() {
        // Values from the reference processor (transformers smart_resize, factor 32): a 4:3
        // photo over the cap scales down and floors to 32; one under it only rounds.
        // Expected values computed with the processor's own Python code.
        assert_eq!(ONE_MP.target_size(1536, 2048), Ok((864, 1152)));
        assert_eq!(ONE_MP.target_size(3024, 4032), Ok((864, 1152)));
        assert_eq!(ONE_MP.target_size(4000, 3000), Ok((1152, 864)));
        assert_eq!(ONE_MP.target_size(480, 640), Ok((480, 640)));
        assert_eq!(ONE_MP.target_size(500, 700), Ok((512, 704)));
        // Python's round is half to even: 400 / 32 = 12.5 rounds to 12, 48 / 32 = 1.5 to 2, and
        // 80 / 32 = 2.5 to 2.
        let no_floor = ImageGeometry {
            min_pixels: 1,
            ..ONE_MP
        };
        assert_eq!(no_floor.target_size(400, 48), Ok((384, 64)));
        assert_eq!(no_floor.target_size(80, 80), Ok((64, 64)));
        // Under the floor scales up and ceils.
        assert_eq!(ONE_MP.target_size(400, 48), Ok((768, 96)));
        assert_eq!(ONE_MP.target_size(100, 100), Ok((256, 256)));
        assert_eq!(
            ONE_MP.target_size(10, 2001),
            Err(PrepareError::AspectRatio {
                height: 10,
                width: 2001
            })
        );
    }

    #[test]
    fn a_large_image_is_resized_to_its_target_as_jpeg() {
        let photo = DynamicImage::ImageRgb8(RgbImage::from_fn(2048, 1536, |x, y| {
            Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        }));
        let bytes = png(&photo);
        let prepared = prepare(&bytes, &ONE_MP).unwrap();
        assert!(matches!(prepared, Cow::Owned(_)));
        assert_eq!(image::guess_format(&prepared).unwrap(), ImageFormat::Jpeg);
        let out = decode(&prepared);
        assert_eq!((out.width(), out.height()), (1152, 864));
    }

    #[test]
    fn a_jpeg_already_at_its_target_size_passes_through_unchanged() {
        let photo = RgbImage::from_pixel(1152, 864, Rgb([10, 20, 30]));
        let jpeg = encode_jpeg(&photo).unwrap();
        let prepared = prepare(&jpeg, &ONE_MP).unwrap();
        assert!(matches!(prepared, Cow::Borrowed(_)));
        assert_eq!(&*prepared, jpeg.as_slice());
    }

    #[test]
    fn a_png_at_its_target_size_is_still_reencoded() {
        let photo = DynamicImage::ImageRgb8(RgbImage::from_pixel(640, 480, Rgb([1, 2, 3])));
        let bytes = png(&photo);
        let prepared = prepare(&bytes, &ONE_MP).unwrap();
        assert_eq!(image::guess_format(&prepared).unwrap(), ImageFormat::Jpeg);
        assert_eq!(decode(&prepared).dimensions(), (640, 480));
    }

    #[test]
    fn transparency_is_flattened_onto_white() {
        let mut rgba = RgbaImage::from_pixel(256, 256, Rgba([0, 0, 0, 0]));
        rgba.put_pixel(0, 0, Rgba([0, 0, 0, 255]));
        let bytes = png(&DynamicImage::ImageRgba8(rgba));
        let prepared = prepare(&bytes, &ONE_MP).unwrap();
        let out = decode(&prepared);
        // Fully transparent (black) pixels become white, as the reference loader composites them
        // (llama.cpp's own decoder drops alpha and would show black); JPEG keeps them within a
        // small error.
        let corner = out.get_pixel(255, 255);
        assert!(corner.0.iter().all(|&c| c >= 250), "{corner:?}");
    }

    #[test]
    fn greyscale_becomes_rgb() {
        let grey = DynamicImage::ImageLuma8(GrayImage::from_pixel(256, 256, Luma([90])));
        let bytes = png(&grey);
        let out = decode(&prepare(&bytes, &ONE_MP).unwrap());
        let pixel = out.get_pixel(5, 5);
        assert!(pixel.0.iter().all(|&c| c.abs_diff(90) <= 2), "{pixel:?}");
    }

    #[test]
    fn sixteen_bit_images_are_sent_unchanged() {
        let deep =
            DynamicImage::ImageRgb16(image::ImageBuffer::from_pixel(64, 64, Rgb([1u16, 2, 3])));
        let bytes = png(&deep);
        assert!(matches!(
            prepare(&bytes, &ONE_MP).unwrap(),
            Cow::Borrowed(_)
        ));
    }

    /// A geometry whose rule isn't idempotent: 500x700 becomes 192x288 (under `min_pixels`),
    /// which a second pass scales to 224x320. Preparing would make the receiver resize twice and
    /// change the model's input, so the original goes unchanged and is resized once, as before.
    #[test]
    fn an_image_the_receiver_would_resize_again_is_sent_unchanged() {
        let tight = ImageGeometry {
            factor: 32,
            min_pixels: 65_536,
            max_pixels: 70_000,
        };
        assert_eq!(tight.target_size(500, 700), Ok((192, 288)));
        assert_eq!(tight.target_size(192, 288), Ok((224, 320)));
        let photo = DynamicImage::ImageRgb8(RgbImage::from_pixel(700, 500, Rgb([9, 8, 7])));
        let bytes = png(&photo);
        assert!(matches!(prepare(&bytes, &tight).unwrap(), Cow::Borrowed(_)));
    }

    /// The managed 1 MP geometry is stable for typical photos: the prepared size is a fixed point,
    /// so preparation goes ahead.
    #[test]
    fn the_managed_geometry_targets_are_fixed_points() {
        for (h, w) in [
            (1536, 2048),
            (3024, 4032),
            (480, 640),
            (500, 700),
            (100, 100),
            (720, 1280),
        ] {
            let target = ONE_MP.target_size(h, w).unwrap();
            assert_eq!(
                ONE_MP.target_size(target.0, target.1),
                Ok(target),
                "{h}x{w}"
            );
        }
    }

    /// The managed embed pair at 2,048 tokens: 32-pixel tokens, an 8-token floor.
    const EMBED_2K: ImageGeometry = ImageGeometry {
        factor: 32,
        min_pixels: 8_192,
        max_pixels: 2_097_152,
    };

    /// llama.cpp's own target-size rule for Qwen2/2.5/3-VL (b10360, `img_tool::
    /// calc_size_preserved_ratio(inp_size, align_size, min_pixels, max_pixels)` in
    /// https://github.com/ggml-org/llama.cpp/blob/b10360/tools/mtmd/mtmd-image.cpp), transcribed
    /// with its float32 math and `std::round` (half away from zero, as `f32::round`). Returns
    /// `(height, width)`.
    fn llama_target_size(geometry: &ImageGeometry, height: u32, width: u32) -> (u32, u32) {
        let align = geometry.factor as i32;
        let (min_pixels, max_pixels) = (geometry.min_pixels as i32, geometry.max_pixels as i32);
        let (height, width) = (height as i32, width as i32);
        let round_by_factor = |x: f32| (x / align as f32).round() as i32 * align;
        let ceil_by_factor = |x: f32| (x / align as f32).ceil() as i32 * align;
        let floor_by_factor = |x: f32| (x / align as f32).floor() as i32 * align;
        let mut h_bar = align.max(round_by_factor(height as f32));
        let mut w_bar = align.max(round_by_factor(width as f32));
        if h_bar * w_bar > max_pixels {
            let beta = ((height * width) as f32 / max_pixels as f32).sqrt();
            h_bar = align.max(floor_by_factor(height as f32 / beta));
            w_bar = align.max(floor_by_factor(width as f32 / beta));
        } else if h_bar * w_bar < min_pixels {
            let beta = (min_pixels as f32 / (height * width) as f32).sqrt();
            h_bar = ceil_by_factor(height as f32 * beta);
            w_bar = ceil_by_factor(width as f32 * beta);
        }
        (h_bar as u32, w_bar as u32)
    }

    /// Local preparation follows the reference processor, not llama.cpp's own rule: at a half the
    /// processor rounds to even and llama.cpp away from zero, so a 720x1280 frame becomes 704x1280
    /// (880 tokens), as a server preparing the same original sends, not llama.cpp's 736x1280 (920).
    #[test]
    fn a_half_rounds_to_even_as_the_processor_does() {
        assert_eq!(ONE_MP.target_size(720, 1280), Ok((704, 1280)));
        assert_eq!(llama_target_size(&ONE_MP, 720, 1280), (736, 1280));
        let frame = DynamicImage::ImageRgb8(RgbImage::from_pixel(1280, 720, Rgb([4, 5, 6])));
        let out = decode(&prepare(&png(&frame), &ONE_MP).unwrap());
        assert_eq!(out.dimensions(), (1280, 704));
        assert_eq!((out.height() / 32) * (out.width() / 32), 880);
    }

    /// llama.cpp copies an image already at its target size instead of resizing it, so its rule
    /// must map every prepared size to itself, for both managed geometries: then the model sees
    /// exactly the prepared pixels.
    #[test]
    fn llama_cpp_keeps_every_prepared_size() {
        let mut sizes: Vec<(u32, u32)> = Vec::new();
        for h in (1..=5000).step_by(37) {
            for w in (1..=5000).step_by(41) {
                sizes.push((h, w));
            }
        }
        // Halves, multiples, tiny images under the floor, huge ones over the cap and extreme
        // aspect ratios (up to the processor's 200:1 limit).
        for edge in [
            1, 2, 15, 16, 17, 31, 32, 33, 48, 80, 400, 720, 1008, 1040, 1072, 1080,
        ] {
            sizes.extend([
                (edge, 1280),
                (1280, edge),
                (edge, edge),
                (edge, 1920),
                (edge, 4096),
            ]);
        }
        sizes.extend([
            (1, 200),
            (200, 1),
            (50, 10_000),
            (10_000, 50),
            (100, 20_000),
            (12_000, 9_000),
            (20_000, 20_000),
            (65_000, 1_000),
            (3024, 4032),
            (4032, 3024),
            (2160, 3840),
            (1080, 1920),
        ]);
        let mut checked = 0;
        for geometry in [ONE_MP, EMBED_2K] {
            for &(h, w) in &sizes {
                let Ok(target) = geometry.target_size(h, w) else {
                    continue;
                };
                // Only a processor fixed point is prepared (otherwise the original goes).
                if geometry.target_size(target.0, target.1) != Ok(target) {
                    continue;
                }
                assert_eq!(
                    llama_target_size(&geometry, target.0, target.1),
                    target,
                    "{h}x{w} -> {target:?} under {geometry:?}"
                );
                checked += 1;
            }
        }
        assert!(checked > 20_000, "{checked}");
    }

    /// A JPEG whose EXIF says "rotate 90 degrees clockwise" (orientation 6) is prepared upright, as
    /// the reference loader shows it; llama.cpp's own decoder ignores EXIF.
    #[test]
    fn exif_orientation_is_applied() {
        // 640 wide, 480 tall: left half red, right half blue.
        let photo = RgbImage::from_fn(640, 480, |x, _| {
            if x < 320 {
                Rgb([255, 0, 0])
            } else {
                Rgb([0, 0, 255])
            }
        });
        let jpeg = encode_jpeg(&photo).unwrap();
        // A big-endian TIFF block with one IFD entry: Orientation (0x0112), SHORT, 1, value 6.
        let mut exif = b"Exif\0\0MM\0\x2a\0\0\0\x08".to_vec();
        exif.extend_from_slice(&[0, 1, 0x01, 0x12, 0, 3, 0, 0, 0, 1, 0, 6, 0, 0, 0, 0, 0, 0]);
        let mut rotated = jpeg[..2].to_vec();
        rotated.extend_from_slice(&[0xFF, 0xE1]);
        rotated.extend_from_slice(&((exif.len() + 2) as u16).to_be_bytes());
        rotated.extend_from_slice(&exif);
        rotated.extend_from_slice(&jpeg[2..]);

        let prepared = prepare(&rotated, &ONE_MP).unwrap();
        assert!(matches!(prepared, Cow::Owned(_)));
        let out = decode(&prepared);
        assert_eq!(out.dimensions(), (480, 640));
        // Rotated clockwise, the left (red) half is now on top.
        let (top, bottom) = (out.get_pixel(240, 100), out.get_pixel(240, 540));
        assert!(top[0] > 200 && top[2] < 50, "{top:?}");
        assert!(bottom[2] > 200 && bottom[0] < 50, "{bottom:?}");
    }

    #[test]
    fn undecodable_bytes_are_an_error_for_the_caller_to_pass_through() {
        assert!(matches!(
            prepare(b"not an image", &ONE_MP),
            Err(PrepareError::Decode(_))
        ));
    }

    #[test]
    fn preparation_is_deterministic() {
        let photo = DynamicImage::ImageRgb8(RgbImage::from_fn(1600, 1200, |x, y| {
            Rgb([
                (x * 7 % 256) as u8,
                (y * 3 % 256) as u8,
                ((x + y) % 256) as u8,
            ])
        }));
        let bytes = png(&photo);
        assert_eq!(
            prepare(&bytes, &ONE_MP).unwrap(),
            prepare(&bytes, &ONE_MP).unwrap()
        );
    }
}

/// The pixel and client-cost gates' driver (src/ai/image_prep.rs): prepares every file
/// in `CHOWDER_TEST_IMAGE_PREP_DIR` at 1,024 tokens into `<dir>/prepared/`, and writes each
/// image's preparation time (ms) and output size to `<dir>/prepared/timings.tsv`. Run in release:
/// `cargo test --release --lib image_prep_gate -- --ignored`.
#[cfg(test)]
mod gate {
    use super::*;
    use std::fmt::Write as _;

    #[test]
    #[ignore = "needs CHOWDER_TEST_IMAGE_PREP_DIR"]
    fn image_prep_gate() {
        let dir = std::path::PathBuf::from(
            std::env::var("CHOWDER_TEST_IMAGE_PREP_DIR").expect("CHOWDER_TEST_IMAGE_PREP_DIR"),
        );
        let out = dir.join("prepared");
        std::fs::create_dir_all(&out).unwrap();
        let geometry = ImageGeometry::for_budget(1024, 32, 65_536);
        let mut timings = String::from("file\tms\tbytes_in\tbytes_out\tpassthrough\tresult\n");
        let mut entries: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.path().is_file())
            .collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let path = entry.path();
            let bytes = std::fs::read(&path).unwrap();
            let start = std::time::Instant::now();
            let result = prepare(&bytes, &geometry);
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            let name = path.file_name().unwrap().to_string_lossy().to_string();
            match result {
                Ok(prepared) => {
                    let passthrough = matches!(prepared, Cow::Borrowed(_));
                    std::fs::write(out.join(format!("{name}.prepared")), &prepared).unwrap();
                    // The same pixels before JPEG, losslessly: separates resampling from encoding.
                    if let Some(pixels) = prepared_pixels(&bytes, &geometry).unwrap() {
                        pixels
                            .save(out.join(format!("{name}.lossless.png")))
                            .unwrap();
                    }
                    writeln!(
                        timings,
                        "{name}\t{ms:.2}\t{}\t{}\t{passthrough}\tok",
                        bytes.len(),
                        prepared.len()
                    )
                    .unwrap();
                }
                Err(error) => {
                    writeln!(
                        timings,
                        "{name}\t{ms:.2}\t{}\t0\tfalse\t{error}",
                        bytes.len()
                    )
                    .unwrap();
                }
            }
        }
        std::fs::write(out.join("timings.tsv"), timings).unwrap();
    }
}
