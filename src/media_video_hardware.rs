//! FFmpeg hardware negotiation and the process's shared device context; source and decoder
//! lifetimes stay with the reader.

use crate::media_decoder::{Error, Result};
use ffmpeg_next::{self as ffmpeg, ffi};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

/// Must outlive the codec context whose worker callbacks borrow this flag.
pub(crate) struct Selection {
    pub format: ffmpeg::format::Pixel,
    failed: Box<AtomicBool>,
    /// Declared last: released after the codec context's own reference.
    _device: Option<DeviceUse>,
}

/// One device context per process, shared by every decoder using it: with
/// CUDA, a context costs device memory (about 590 MiB on an H100) and decoding
/// does not depend on which context it runs in. It is Chowder's own context,
/// not the device's primary one, which the CUDA runtime (ONNX Runtime) owns:
/// FFmpeg refuses a primary context already active with other flags, and
/// would otherwise set its scheduling flags for every runtime user. Released
/// when the last decoder using it drops; a context that has failed for good
/// is retired, so new decoders get a fresh one while its users drain.
struct Device(*mut ffi::AVBufferRef);

// SAFETY: FFmpeg's device contexts are shared across decoder threads by
// design; the reference is unreferenced once, when the last user drops.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe { ffi::av_buffer_unref(&mut self.0) };
    }
}

impl Device {
    /// The CUDA context, the first field of FFmpeg's `AVCUDADeviceContext`.
    fn cuda_context(&self) -> *mut std::ffi::c_void {
        unsafe {
            let device = (*self.0).data as *const ffi::AVHWDeviceContext;
            *((*device).hwctx as *const *mut std::ffi::c_void)
        }
    }
}

static DEVICE: Mutex<Weak<Device>> = Mutex::new(Weak::new());

fn current() -> Option<Arc<Device>> {
    DEVICE.lock().unwrap_or_else(|e| e.into_inner()).upgrade()
}

/// A decoder's use of the shared device context.
struct DeviceUse(#[allow(dead_code, reason = "held for its drop")] Arc<Device>);

impl DeviceUse {
    /// A new reference to the shared device, created if no decoder holds it.
    fn acquire(device_type: ffi::AVHWDeviceType) -> Result<(*mut ffi::AVBufferRef, Self)> {
        let mut shared = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
        let device = match shared.upgrade() {
            Some(device) => device,
            None => {
                let mut device = std::ptr::null_mut();
                let status = unsafe {
                    ffi::av_hwdevice_ctx_create(
                        &mut device,
                        device_type,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        0,
                    )
                };
                if status < 0 {
                    let message = format!("device initialization: {}", ffmpeg::Error::from(status));
                    // A CUDA failure surfaces as an external-library error;
                    // creating a context fails that way when memory is short.
                    return Err(
                        if status == ffi::AVERROR_EXTERNAL || status == ffi::AVERROR(ENOMEM) {
                            Error::Capacity(message)
                        } else {
                            Error::Hardware(message)
                        },
                    );
                }
                let device = Arc::new(Device(device));
                *shared = Arc::downgrade(&device);
                device
            }
        };
        let reference = unsafe { ffi::av_buffer_ref(device.0) };
        if reference.is_null() {
            return Err(Error::Capacity("device reference: out of memory".into()));
        }
        Ok((reference, Self(device)))
    }
}

/// Free device memory seen from the shared CUDA context, if one is open.
pub(crate) fn free_device_bytes() -> Option<u64> {
    #[cfg(test)]
    if let Some(free) = FREE_BYTES_FOR_TEST.get() {
        return Some(free);
    }
    let device = current()?;
    nvdec::free_bytes(device.cuda_context())
}

#[cfg(test)]
thread_local! {
    /// Per test thread, so parallel tests that observe free memory never see
    /// another test's override.
    pub(crate) static FREE_BYTES_FOR_TEST: std::cell::Cell<Option<u64>> =
        const { std::cell::Cell::new(None) };
}

/// Below this much free device memory, a decoder that cannot be set up lacks
/// capacity rather than support. A heuristic: a 1080p H.264 decoder's surfaces
/// take about 66 MiB and a 4K HEVC one's about 200 MiB, so an 8K or 10-bit
/// stream may need more, and a MIG slice reports its own, smaller memory.
const SETUP_FREE_BYTES: u64 = 512 << 20;

/// The error for a hardware decoder that could not be set up: a lack of
/// capacity when the device is short of memory, otherwise a fault, which is
/// final as before.
pub(crate) fn setup_error(message: String) -> Error {
    if free_device_bytes().is_some_and(|free| free < SETUP_FREE_BYTES) {
        Error::Capacity(message)
    } else {
        Error::Hardware(message)
    }
}

/// `ENOMEM`, the same on Linux and macOS.
const ENOMEM: i32 = 12;

/// The shared CUDA context, for observations in it, while one is open.
pub(crate) fn with_cuda_context<T>(f: impl FnOnce(*mut std::ffi::c_void) -> T) -> Option<T> {
    current().map(|device| f(device.cuda_context()))
}

/// Retire the shared context unconditionally, as a sticky error would.
#[cfg(test)]
pub(crate) fn retire_device() {
    *DEVICE.lock().unwrap() = Weak::new();
}

/// The shared device context currently handed to new decoders, if any.
#[cfg(test)]
pub(crate) fn current_device_context() -> Option<*mut std::ffi::c_void> {
    current().map(|device| device.cuda_context())
}

/// Retire the shared context after `error` if it is a hardware or capacity
/// failure and the context has failed for good. Every path that ends a read on
/// such an error calls it before the error leaves native code.
pub(crate) fn retire_after(error: &Error) {
    if matches!(error, Error::Hardware(_) | Error::Capacity(_)) {
        retire_failed_device();
    }
}

/// After a hardware failure: retire the shared context if it has failed for
/// good, so the next decoder opens a fresh one.
pub(crate) fn retire_failed_device() {
    let mut shared = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(device) = shared.upgrade() {
        if nvdec::context_failed(device.cuda_context()) {
            *shared = Weak::new();
        }
    }
}

/// CUDA driver observations from `media_nvdec_engines.c`.
pub(crate) mod nvdec {
    use std::ffi::c_void;

    #[cfg(chowder_nvdec_probe)]
    extern "C" {
        fn chowder_nvdec_engines(context: *mut c_void) -> std::os::raw::c_int;
        fn chowder_cuda_free_bytes(context: *mut c_void, free: *mut u64) -> std::os::raw::c_int;
        fn chowder_cuda_context_failed(context: *mut c_void) -> std::os::raw::c_int;
    }

    /// NVDEC engines on `context`'s device, or on device 0 in a context made
    /// for the query when `context` is null.
    #[cfg(chowder_nvdec_probe)]
    pub(crate) fn engines(context: *mut c_void) -> Option<usize> {
        let engines = unsafe { chowder_nvdec_engines(context) };
        usize::try_from(engines).ok().filter(|&engines| engines > 0)
    }

    #[cfg(chowder_nvdec_probe)]
    pub(crate) fn free_bytes(context: *mut c_void) -> Option<u64> {
        let mut free = 0;
        (unsafe { chowder_cuda_free_bytes(context, &mut free) } == 0).then_some(free)
    }

    #[cfg(chowder_nvdec_probe)]
    pub(crate) fn context_failed(context: *mut c_void) -> bool {
        unsafe { chowder_cuda_context_failed(context) != 0 }
    }

    #[cfg(not(chowder_nvdec_probe))]
    pub(crate) fn engines(_: *mut c_void) -> Option<usize> {
        None
    }

    #[cfg(not(chowder_nvdec_probe))]
    pub(crate) fn free_bytes(_: *mut c_void) -> Option<u64> {
        None
    }

    #[cfg(not(chowder_nvdec_probe))]
    pub(crate) fn context_failed(_: *mut c_void) -> bool {
        false
    }
}

impl Selection {
    pub fn check(&self) -> Result<()> {
        if self.failed.load(Ordering::Acquire) {
            Err(setup_error("decoder initialization failed".into()))
        } else {
            Ok(())
        }
    }
}

/// A host observation, not proof that a particular stream is hardware-decodable.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Hardware {
    #[default]
    Cpu,
    Nvidia,
}

impl Hardware {
    pub(crate) fn from_host(accelerator: &str, cuda_visible_devices: Option<&str>) -> Self {
        match accelerator {
            // VideoToolbox was slower for the qualified sparse-frame workload.
            // Apple hosts intentionally keep CPU decoding for this release.
            "cuda" if !matches!(cuda_visible_devices.map(str::trim), Some("" | "-1")) => {
                Self::Nvidia
            }
            _ => Self::Cpu,
        }
    }

    fn device_type(self) -> Option<ffi::AVHWDeviceType> {
        match self {
            Self::Cpu => None,
            Self::Nvidia => Some(ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_CUDA),
        }
    }
}

fn pixel_format(device: ffi::AVHWDeviceType) -> ffi::AVPixelFormat {
    match device {
        ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_CUDA => ffi::AVPixelFormat::AV_PIX_FMT_CUDA,
        _ => ffi::AVPixelFormat::AV_PIX_FMT_NONE,
    }
}

unsafe extern "C" fn select_format(
    context: *mut ffi::AVCodecContext,
    formats: *const ffi::AVPixelFormat,
) -> ffi::AVPixelFormat {
    // FFmpeg invokes this while the codec owns a live hardware-device reference
    // and supplies a NONE-terminated list. No Python state or callback is involved.
    unsafe {
        let device = (*(*context).hw_device_ctx)
            .data
            .cast::<ffi::AVHWDeviceContext>();
        let wanted = pixel_format((*device).type_);
        offered_hardware_format(wanted, formats, &*(*context).opaque.cast::<AtomicBool>())
    }
}

/// `formats` must point to FFmpeg's NONE-terminated format list.
unsafe fn offered_hardware_format(
    wanted: ffi::AVPixelFormat,
    mut formats: *const ffi::AVPixelFormat,
    failed: &AtomicBool,
) -> ffi::AVPixelFormat {
    unsafe {
        while *formats != ffi::AVPixelFormat::AV_PIX_FMT_NONE {
            if *formats == wanted {
                return wanted;
            }
            formats = formats.add(1);
        }
    }
    // FFmpeg also calls us again after hardware initialization failure, with
    // that format removed. Never accept software here: the failure reason is
    // not exposed, so doing so could hide a broken driver or resource failure.
    // Some codecs later report EOF instead of propagating this rejection.
    failed.store(true, Ordering::Release);
    ffi::AVPixelFormat::AV_PIX_FMT_NONE
}

/// Whether `codec` has an upstream configuration decoding on `device_type`.
///
/// # Safety
/// `codec` is a decoder FFmpeg returned.
unsafe fn offers_device(codec: *const ffi::AVCodec, device_type: ffi::AVHWDeviceType) -> bool {
    let mut index = 0;
    loop {
        let config = unsafe { ffi::avcodec_get_hw_config(codec, index) };
        if config.is_null() {
            return false;
        }
        let config = unsafe { &*config };
        if config.device_type == device_type
            && config.methods & ffi::AV_CODEC_HW_CONFIG_METHOD_HW_DEVICE_CTX as i32 != 0
        {
            return true;
        }
        index += 1;
    }
}

fn nvdec_supports_dimensions(codec: ffi::AVCodecID, width: u32, height: u32) -> bool {
    use ffi::AVCodecID::*;

    let (min_width, min_height) = match codec {
        AV_CODEC_ID_MPEG1VIDEO
        | AV_CODEC_ID_MPEG2VIDEO
        | AV_CODEC_ID_MPEG4
        | AV_CODEC_ID_VC1
        | AV_CODEC_ID_WMV3
        | AV_CODEC_ID_VP8 => (48, 16),
        // NVIDIA lists 48x16 on earlier GPUs and 48x64 on Blackwell/Jetson Thor.
        // Use the more restrictive limit since this check runs before device selection.
        AV_CODEC_ID_H264 => (48, 64),
        AV_CODEC_ID_HEVC => (144, 144),
        AV_CODEC_ID_VP9 | AV_CODEC_ID_AV1 => (128, 128),
        // The table omits JPEG. The NVDEC driver reports 64x64 on Turing and Ampere.
        AV_CODEC_ID_MJPEG => (64, 64),
        _ => return true,
    };
    // A zero dimension is unknown, so let FFmpeg negotiate that axis.
    !(1..min_width).contains(&width) && !(1..min_height).contains(&height)
}

/// Choose the hardware backend or CPU fallback before opening a device.
pub(crate) fn decodes_on(
    hardware: Hardware,
    codec: ffi::AVCodecID,
    width: u32,
    height: u32,
) -> Hardware {
    let Some(device_type) = hardware.device_type() else {
        return Hardware::Cpu;
    };
    if !nvdec_supports_dimensions(codec, width, height) {
        return Hardware::Cpu;
    }
    let decoder = unsafe { ffi::avcodec_find_decoder(codec) };
    if !decoder.is_null() && unsafe { offers_device(decoder, device_type) } {
        hardware
    } else {
        Hardware::Cpu
    }
}

/// Select CPU before attempting hardware when this codec has no matching
/// upstream configuration. Once attempted, device/decoder failures propagate.
pub(crate) fn configure(
    decoder: &mut ffmpeg::codec::decoder::Decoder,
    hardware: Hardware,
) -> Result<Option<Selection>> {
    let Some(device_type) = hardware.device_type() else {
        return Ok(None);
    };
    unsafe {
        let context = decoder.as_mut_ptr();
        let codec = ffi::avcodec_find_decoder((*context).codec_id);
        if codec.is_null() {
            return Err(Error::Codec(ffmpeg::Error::DecoderNotFound));
        }
        if !offers_device(codec, device_type) {
            return Ok(None);
        }
        let (device, used) = DeviceUse::acquire(device_type)?;
        // Transfer exactly one owned reference to the existing codec context;
        // its Drop releases it on normal close and on codec-open failure.
        (*context).hw_device_ctx = device;
        let failed = Box::new(AtomicBool::new(false));
        (*context).opaque = (&*failed as *const AtomicBool).cast_mut().cast();
        (*context).get_format = Some(select_format);
        Ok(Some(Selection {
            format: pixel_format(device_type).into(),
            failed,
            _device: Some(used),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvdec_minimum_dimensions_by_codec() {
        use ffi::AVCodecID::*;

        for (codec, width, height) in [
            (AV_CODEC_ID_MPEG1VIDEO, 48, 16),
            (AV_CODEC_ID_MPEG2VIDEO, 48, 16),
            (AV_CODEC_ID_MPEG4, 48, 16),
            (AV_CODEC_ID_VC1, 48, 16),
            (AV_CODEC_ID_WMV3, 48, 16),
            (AV_CODEC_ID_VP8, 48, 16),
            (AV_CODEC_ID_H264, 48, 64),
            (AV_CODEC_ID_HEVC, 144, 144),
            (AV_CODEC_ID_VP9, 128, 128),
            (AV_CODEC_ID_AV1, 128, 128),
            (AV_CODEC_ID_MJPEG, 64, 64),
        ] {
            assert!(nvdec_supports_dimensions(codec, width, height), "{codec:?}");
            assert!(
                !nvdec_supports_dimensions(codec, width - 1, height),
                "{codec:?}"
            );
            assert!(
                !nvdec_supports_dimensions(codec, width, height - 1),
                "{codec:?}"
            );
            assert!(nvdec_supports_dimensions(codec, 0, height), "{codec:?}");
            assert!(nvdec_supports_dimensions(codec, width, 0), "{codec:?}");
            assert!(
                !nvdec_supports_dimensions(codec, 0, height - 1),
                "{codec:?}"
            );
            assert!(!nvdec_supports_dimensions(codec, width - 1, 0), "{codec:?}");
        }
        assert!(nvdec_supports_dimensions(AV_CODEC_ID_PPM, 1, 1));
    }

    #[test]
    fn host_selection_respects_absence_and_cuda_visibility() {
        assert_eq!(Hardware::from_host("cpu", None), Hardware::Cpu);
        for mask in [None, Some(""), Some("0")] {
            assert_eq!(Hardware::from_host("metal", mask), Hardware::Cpu);
        }
        for mask in ["", "  ", "-1"] {
            assert_eq!(Hardware::from_host("cuda", Some(mask)), Hardware::Cpu);
        }
        for mask in [None, Some("0"), Some("GPU-example")] {
            assert_eq!(Hardware::from_host("cuda", mask), Hardware::Nvidia);
        }
    }

    #[test]
    fn negotiation_never_substitutes_software_after_hardware_failure() {
        let hardware = Hardware::Nvidia;
        let device_type = hardware.device_type().unwrap();
        let wanted = pixel_format(device_type);
        let failed = AtomicBool::new(false);
        // Test policy even in CPU-only FFmpeg builds: no device allocation
        // or driver availability may turn this regression into a skip.
        unsafe {
            let offered = [
                ffi::AVPixelFormat::AV_PIX_FMT_YUV420P,
                wanted,
                ffi::AVPixelFormat::AV_PIX_FMT_NONE,
            ];
            assert_eq!(
                offered_hardware_format(wanted, offered.as_ptr(), &failed),
                wanted
            );
            assert!(!failed.load(Ordering::Acquire));
            let retry = [
                ffi::AVPixelFormat::AV_PIX_FMT_YUV420P,
                ffi::AVPixelFormat::AV_PIX_FMT_NONE,
            ];
            assert_eq!(
                offered_hardware_format(wanted, retry.as_ptr(), &failed),
                ffi::AVPixelFormat::AV_PIX_FMT_NONE,
            );
            assert!(failed.load(Ordering::Acquire));
        }
        let selection = Selection {
            format: wanted.into(),
            failed: Box::new(failed),
            _device: None,
        };
        assert!(matches!(selection.check(), Err(Error::Hardware(_))));
    }

    #[test]
    fn a_setup_failure_lacks_capacity_only_when_device_memory_is_short() {
        FREE_BYTES_FOR_TEST.set(Some(100 << 20));
        assert!(matches!(setup_error("x".into()), Error::Capacity(_)));
        FREE_BYTES_FOR_TEST.set(Some(4 << 30));
        assert!(matches!(setup_error("x".into()), Error::Hardware(_)));
        FREE_BYTES_FOR_TEST.set(None);
    }

    /// Explicitly invoked on a Linux NVIDIA host.
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn a_retired_context_drains_while_new_decoders_get_a_fresh_one() {
        let cuda = ffi::AVHWDeviceType::AV_HWDEVICE_TYPE_CUDA;
        let (mut old_ref, old) = DeviceUse::acquire(cuda).unwrap();
        let retired = current_device_context().unwrap();
        retire_device();
        let (mut new_ref, new) = DeviceUse::acquire(cuda).unwrap();
        assert_ne!(current_device_context().unwrap(), retired);
        // The retired context is still usable by its users until they drop.
        assert!(nvdec::free_bytes(old.0.cuda_context()).is_some());
        unsafe {
            ffi::av_buffer_unref(&mut old_ref);
            ffi::av_buffer_unref(&mut new_ref);
        }
        drop((old, new));
    }

    #[test]
    fn software_and_unsupported_codec_do_not_open_a_device() {
        for hardware in [Hardware::Cpu, Hardware::Nvidia] {
            let codec = ffmpeg::decoder::find(ffmpeg::codec::Id::PPM).unwrap();
            let mut decoder = ffmpeg::codec::context::Context::new_with_codec(codec).decoder();
            assert!(configure(&mut decoder, hardware).unwrap().is_none());
            assert!(unsafe { (*decoder.as_ptr()).hw_device_ctx.is_null() });
        }
    }
}
