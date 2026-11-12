//! Apple-Silicon RapidOCR inference through MNN's native C++ API.
//!
//! Chowder owns the complete OCR algorithm in Rust. A tiny exception-safe C ABI shim is the only
//! C++ in the path because MNN publishes no stable C or Rust inference API. MNN's ARM CPU backend
//! handles one-off detector shapes; recurring detector shapes and all bounded recognizer width
//! buckets use Metal. Python sees one GIL-free call returning final OCR spans.

use std::collections::VecDeque;
use std::sync::{LazyLock, Mutex};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
use super::ocr_page::OcrBox;

pyo3::create_exception!(chowder._native, MnnInferenceError, PyRuntimeError);

#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
const MAX_STATUS_RECORDS: usize = 32;

#[derive(Clone)]
struct MnnStatus {
    requested: &'static str,
    effective: &'static str,
    detector_backend: Option<&'static str>,
    recognizer_backend: Option<&'static str>,
    metal_detector_shapes: Option<usize>,
    metal_recognizer_widths: Option<usize>,
}

static STATUS: LazyLock<Mutex<VecDeque<(String, MnnStatus)>>> =
    LazyLock::new(|| Mutex::new(VecDeque::new()));

#[cfg(any(test, all(target_os = "macos", target_arch = "aarch64")))]
fn record_status(fingerprint: &str, status: MnnStatus) {
    let mut records = STATUS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(index) = records.iter().position(|(key, _)| key == fingerprint) {
        records.remove(index);
    }
    records.push_back((fingerprint.to_string(), status));
    while records.len() > MAX_STATUS_RECORDS {
        records.pop_front();
    }
}

#[pyfunction]
pub(crate) fn mnn_ocr_status(py: Python<'_>, fingerprint: &str) -> PyResult<Option<Py<PyAny>>> {
    let status = STATUS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .iter()
        .find(|(key, _)| key == fingerprint)
        .map(|(_, value)| value.clone());
    let Some(status) = status else {
        return Ok(None);
    };
    let result = PyDict::new(py);
    result.set_item("requested", status.requested)?;
    result.set_item("effective", status.effective)?;
    result.set_item("detector_backend", status.detector_backend)?;
    result.set_item("recognizer_backend", status.recognizer_backend)?;
    if let Some(count) = status.metal_detector_shapes {
        result.set_item("metal_detector_shapes", count)?;
    }
    if let Some(count) = status.metal_recognizer_widths {
        result.set_item("metal_recognizer_widths", count)?;
    }
    Ok(Some(result.into_any().unbind()))
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod apple_silicon {
    use std::collections::{HashMap, VecDeque};
    use std::ffi::{c_char, c_float, c_int, CStr, CString};
    use std::ptr::NonNull;
    use std::sync::{Arc, Mutex};

    use super::{record_status, MnnStatus};
    use crate::pdf::models::det::{preprocess as det_preprocess, resize_bounds};
    use crate::pdf::models::ocr_det::{crop_rotate, postprocess, Quad};
    use crate::pdf::models::ocr_page::{sort_boxes, OcrBox};
    use crate::pdf::models::rec::{
        ctc_decode, load_chars, pad_width_for, preprocess_crop, REC_BATCH, REC_H,
    };

    const CPU_BACKEND: i32 = 0;
    const METAL_BACKEND: i32 = 1;
    const MAX_REC_MODELS: usize = 8;
    const MAX_DET_METAL_MODELS: usize = 8;
    const DET_METAL_PROMOTE_AFTER: u32 = 24;
    const RESIZE_MIN_SIDE: f64 = 30.0;
    const RESIZE_MAX_SIDE: f64 = 2000.0;
    const BOX_THRESH: f32 = 0.5;
    const UNCLIP_RATIO: f64 = 1.6;
    const USE_DILATION: bool = true;
    const TEXT_SCORE: f32 = 0.5;
    const ERROR_CAPACITY: usize = 1024;

    #[repr(C)]
    struct ChowderMnnSession {
        _private: [u8; 0],
    }

    unsafe extern "C" {
        fn chowder_mnn_session_create(
            runtime_path: *const c_char,
            model_path: *const c_char,
            backend: c_int,
            threads: c_int,
            error: *mut c_char,
            error_capacity: usize,
        ) -> *mut ChowderMnnSession;
        fn chowder_mnn_session_destroy(session: *mut ChowderMnnSession);
        fn chowder_mnn_session_run(
            session: *mut ChowderMnnSession,
            input_values: *const c_float,
            input_length: usize,
            shape: *const usize,
            rank: usize,
            error: *mut c_char,
            error_capacity: usize,
        ) -> c_int;
        fn chowder_mnn_session_output_data(session: *const ChowderMnnSession) -> *const c_float;
        fn chowder_mnn_session_output_length(session: *const ChowderMnnSession) -> usize;
        fn chowder_mnn_session_output_shape(session: *const ChowderMnnSession) -> *const c_int;
        fn chowder_mnn_session_output_rank(session: *const ChowderMnnSession) -> usize;
        fn chowder_mnn_session_backend(session: *const ChowderMnnSession) -> c_int;
    }

    fn ffi_error(buffer: &[c_char]) -> String {
        // The bridge always NUL-terminates this fixed-capacity buffer.
        unsafe { CStr::from_ptr(buffer.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }

    struct NativeSession {
        raw: NonNull<ChowderMnnSession>,
        backend: i32,
    }

    // MNN sessions are never accessed without the Rust `Mutex<NativeSession>` that owns each one.
    // The pointer itself is stable until Drop, and the C++ bridge retains all tensor memory.
    unsafe impl Send for NativeSession {}

    impl NativeSession {
        fn new(runtime_path: &str, model_path: &str, backend: i32) -> Result<Self, String> {
            let runtime = CString::new(runtime_path)
                .map_err(|_| format!("MNN runtime path contains NUL: {runtime_path:?}"))?;
            let path = CString::new(model_path)
                .map_err(|_| format!("MNN model path contains NUL: {model_path:?}"))?;
            let mut error = [0 as c_char; ERROR_CAPACITY];
            let raw = unsafe {
                chowder_mnn_session_create(
                    runtime.as_ptr(),
                    path.as_ptr(),
                    backend,
                    4,
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            let raw = NonNull::new(raw).ok_or_else(|| ffi_error(&error))?;
            let actual = unsafe { chowder_mnn_session_backend(raw.as_ptr()) };
            if actual != backend {
                unsafe { chowder_mnn_session_destroy(raw.as_ptr()) };
                return Err(format!(
                    "MNN requested backend {backend}, but bridge reported {actual}"
                ));
            }
            Ok(Self {
                raw,
                backend: actual,
            })
        }

        fn run(&mut self, input: &[f32], shape: &[usize]) -> Result<TensorOutput, String> {
            let mut error = [0 as c_char; ERROR_CAPACITY];
            let code = unsafe {
                chowder_mnn_session_run(
                    self.raw.as_ptr(),
                    input.as_ptr(),
                    input.len(),
                    shape.as_ptr(),
                    shape.len(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            if code != 0 {
                return Err(ffi_error(&error));
            }
            let rank = unsafe { chowder_mnn_session_output_rank(self.raw.as_ptr()) };
            let length = unsafe { chowder_mnn_session_output_length(self.raw.as_ptr()) };
            let shape_ptr = unsafe { chowder_mnn_session_output_shape(self.raw.as_ptr()) };
            let data_ptr = unsafe { chowder_mnn_session_output_data(self.raw.as_ptr()) };
            if rank == 0 || shape_ptr.is_null() || (length != 0 && data_ptr.is_null()) {
                return Err("MNN returned an invalid output tensor".to_string());
            }
            let dimensions = unsafe { std::slice::from_raw_parts(shape_ptr, rank) };
            let mut shape = Vec::with_capacity(rank);
            let mut expected = 1usize;
            for &dimension in dimensions {
                let dimension = usize::try_from(dimension)
                    .map_err(|_| "MNN returned a negative output dimension".to_string())?;
                expected = expected
                    .checked_mul(dimension)
                    .ok_or_else(|| "MNN output shape overflows usize".to_string())?;
                shape.push(dimension);
            }
            if expected != length {
                return Err(format!(
                    "MNN output length {length} does not match shape product {expected}"
                ));
            }
            let values = if length == 0 {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(data_ptr, length) }.to_vec()
            };
            Ok(TensorOutput { shape, values })
        }

        fn backend_name(&self) -> &'static str {
            if self.backend == METAL_BACKEND {
                "metal"
            } else {
                "arm_cpu"
            }
        }
    }

    impl Drop for NativeSession {
        fn drop(&mut self) {
            unsafe { chowder_mnn_session_destroy(self.raw.as_ptr()) };
        }
    }

    struct TensorOutput {
        shape: Vec<usize>,
        values: Vec<f32>,
    }

    type SharedSession = Arc<Mutex<NativeSession>>;

    struct SessionPool<K> {
        capacity: usize,
        entries: VecDeque<(K, SharedSession)>,
    }

    impl<K: Eq + Clone> SessionPool<K> {
        fn new(capacity: usize) -> Self {
            Self {
                capacity,
                entries: VecDeque::new(),
            }
        }

        fn get_or_insert_with(
            &mut self,
            key: K,
            create: impl FnOnce() -> Result<NativeSession, String>,
        ) -> Result<SharedSession, String> {
            if let Some(index) = self
                .entries
                .iter()
                .position(|(candidate, _)| candidate == &key)
            {
                let (_, session) = self.entries.remove(index).expect("known session index");
                self.entries.push_back((key, Arc::clone(&session)));
                return Ok(session);
            }
            let session = Arc::new(Mutex::new(create()?));
            self.entries.push_back((key, Arc::clone(&session)));
            while self.entries.len() > self.capacity {
                self.entries.pop_front();
            }
            Ok(session)
        }

        fn len(&self) -> usize {
            self.entries.len()
        }
    }

    pub(super) struct Runtime {
        runtime_path: String,
        det_path: String,
        rec_path: String,
        chars: Vec<String>,
        fingerprint: String,
        det_cpu: SharedSession,
        det_counts: Mutex<HashMap<(usize, usize), u32>>,
        det_metal: Mutex<SessionPool<(usize, usize)>>,
        rec_metal: Mutex<SessionPool<usize>>,
    }

    impl Runtime {
        pub(super) fn new(
            runtime_path: String,
            det_path: String,
            rec_path: String,
            dict_path: String,
            fingerprint: String,
        ) -> Result<Self, String> {
            let chars = load_chars(&dict_path)?;
            let det_cpu = Arc::new(Mutex::new(NativeSession::new(
                &runtime_path,
                &det_path,
                CPU_BACKEND,
            )?));
            Ok(Self {
                runtime_path,
                det_path,
                rec_path,
                chars,
                fingerprint,
                det_cpu,
                det_counts: Mutex::new(HashMap::new()),
                det_metal: Mutex::new(SessionPool::new(MAX_DET_METAL_MODELS)),
                rec_metal: Mutex::new(SessionPool::new(MAX_REC_MODELS)),
            })
        }

        fn detector(&self, shape: (usize, usize)) -> Result<SharedSession, String> {
            let count = {
                let mut counts = self
                    .det_counts
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let count = counts.entry(shape).or_default();
                // Only the promotion threshold matters, not lifetime usage.
                // Keep a hot shape promoted without eventually wrapping its counter.
                *count = count.saturating_add(1).min(DET_METAL_PROMOTE_AFTER);
                *count
            };
            if count < DET_METAL_PROMOTE_AFTER {
                return Ok(Arc::clone(&self.det_cpu));
            }
            self.det_metal
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get_or_insert_with(shape, || {
                    NativeSession::new(&self.runtime_path, &self.det_path, METAL_BACKEND)
                })
        }

        fn recognizer(&self, pad_width: usize) -> Result<SharedSession, String> {
            self.rec_metal
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get_or_insert_with(pad_width, || {
                    NativeSession::new(&self.runtime_path, &self.rec_path, METAL_BACKEND)
                })
        }

        pub(super) fn run(
            &self,
            rgb: &[u8],
            ori_w: usize,
            ori_h: usize,
        ) -> Result<Vec<OcrBox>, String> {
            let expected = ori_w
                .checked_mul(ori_h)
                .and_then(|pixels| pixels.checked_mul(3))
                .ok_or_else(|| "MNN OCR dimensions overflow".to_string())?;
            if rgb.len() != expected {
                return Err(format!("MNN OCR rgb len {} != w*h*3 {expected}", rgb.len()));
            }

            let (width, height, ratio_h, ratio_w, bounded) =
                resize_bounds(rgb, ori_w, ori_h, RESIZE_MIN_SIDE, RESIZE_MAX_SIDE);
            let (det_input, det_w, det_h) = det_preprocess(&bounded, width, height);
            let detector = self.detector((det_h, det_w))?;
            let (detector_backend, prediction) = {
                let mut session = detector
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let backend = session.backend_name();
                let output = session.run(&det_input, &[1, 3, det_h, det_w])?;
                (backend, output)
            };
            let expected_shape = [1, 1, det_h, det_w];
            if prediction.shape != expected_shape {
                return Err(format!(
                    "unexpected MNN detector output {:?}, expected {expected_shape:?}",
                    prediction.shape
                ));
            }
            let (boxes, _) = postprocess(
                &prediction.values,
                det_h,
                det_w,
                width,
                height,
                BOX_THRESH,
                UNCLIP_RATIO,
                USE_DILATION,
            )?;
            if boxes.is_empty() {
                self.record_effective(detector_backend, false);
                return Ok(Vec::new());
            }
            let order = sort_boxes(&boxes);
            let mut crops = Vec::with_capacity(order.len());
            for &index in &order {
                let quad = &boxes[index];
                let quad_f: [[f64; 2]; 4] =
                    std::array::from_fn(|point| [quad[point][0] as f64, quad[point][1] as f64]);
                let (crop_w, crop_h, crop) = crop_rotate(&bounded, width, height, &quad_f)?;
                crops.push((crop, crop_w, crop_h));
            }
            let recognized = self.recognize(&crops)?;
            self.record_effective(detector_backend, true);
            Ok(project_boxes(
                &boxes,
                &order,
                &recognized,
                ratio_w,
                ratio_h,
                ori_w,
                ori_h,
            ))
        }

        fn recognize(
            &self,
            crops: &[(Vec<u8>, usize, usize)],
        ) -> Result<Vec<(String, f32)>, String> {
            let ratio = |index: usize| crops[index].1 as f64 / crops[index].2 as f64;
            let mut order: Vec<usize> = (0..crops.len()).collect();
            order.sort_by(|&left, &right| {
                ratio(left)
                    .partial_cmp(&ratio(right))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mut recognized = vec![(String::new(), 0.0f32); crops.len()];
            for group in order.chunks(REC_BATCH) {
                let max_ratio = group.iter().copied().map(ratio).fold(0.0, f64::max);
                let pad_width = pad_width_for(max_ratio);
                let mut input = Vec::with_capacity(REC_BATCH * 3 * REC_H * pad_width);
                for &index in group {
                    let (crop, width, height) = &crops[index];
                    input.extend(preprocess_crop(crop, *width, *height, pad_width));
                }
                input.resize(REC_BATCH * 3 * REC_H * pad_width, 0.0);
                let recognizer = self.recognizer(pad_width)?;
                let output = recognizer
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .run(&input, &[REC_BATCH, 3, REC_H, pad_width])?;
                if output.shape.len() != 3 || output.shape[0] != REC_BATCH {
                    return Err(format!(
                        "unexpected MNN recognizer output shape {:?}",
                        output.shape
                    ));
                }
                let steps = output.shape[1];
                let classes = output.shape[2];
                let sample_length = steps
                    .checked_mul(classes)
                    .ok_or_else(|| "MNN recognizer output shape overflows".to_string())?;
                for (batch_index, &crop_index) in group.iter().enumerate() {
                    let start = batch_index * sample_length;
                    let end = start + sample_length;
                    recognized[crop_index] =
                        ctc_decode(&output.values[start..end], steps, classes, &self.chars);
                }
            }
            Ok(recognized)
        }

        fn record_effective(&self, detector_backend: &'static str, recognizer_ran: bool) {
            let detector_shapes = self
                .det_metal
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .len();
            let recognizer_widths = self
                .rec_metal
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .len();
            record_status(
                &self.fingerprint,
                MnnStatus {
                    requested: "mnn",
                    effective: "mnn",
                    detector_backend: Some(detector_backend),
                    recognizer_backend: Some(if recognizer_ran { "metal" } else { "not_run" }),
                    metal_detector_shapes: Some(detector_shapes),
                    metal_recognizer_widths: Some(recognizer_widths),
                },
            );
        }
    }

    fn project_boxes(
        boxes: &[Quad],
        order: &[usize],
        recognized: &[(String, f32)],
        ratio_w: f64,
        ratio_h: f64,
        ori_w: usize,
        ori_h: usize,
    ) -> Vec<OcrBox> {
        let (rw, rh) = (ratio_w as f32, ratio_h as f32);
        let (limit_w, limit_h) = (ori_w as f32, ori_h as f32);
        let mut result = Vec::new();
        for (&box_index, (text, score)) in order.iter().zip(recognized) {
            if *score < TEXT_SCORE || text.trim().is_empty() {
                continue;
            }
            let mut xs = [0.0f32; 4];
            let mut ys = [0.0f32; 4];
            for point in 0..4 {
                xs[point] = ((boxes[box_index][point][0] as f32) * rw).clamp(0.0, limit_w);
                ys[point] = ((boxes[box_index][point][1] as f32) * rh).clamp(0.0, limit_h);
            }
            let left = xs.iter().copied().fold(f32::INFINITY, f32::min) as f64;
            let top = ys.iter().copied().fold(f32::INFINITY, f32::min) as f64;
            let right = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let bottom = ys.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            if right > left && bottom > top {
                result.push(((left, top, right, bottom), text.clone(), *score as f64));
            }
        }
        result
    }
}

#[pyclass(module = "chowder._native")]
pub(crate) struct MnnOCRRuntime {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    inner: std::sync::Arc<apple_silicon::Runtime>,
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[pymethods]
impl MnnOCRRuntime {
    #[new]
    #[pyo3(signature = (runtime_path, det_path, rec_path, dict_path, *, plan_fingerprint="direct"))]
    fn new(
        py: Python<'_>,
        runtime_path: String,
        det_path: String,
        rec_path: String,
        dict_path: String,
        plan_fingerprint: &str,
    ) -> PyResult<Self> {
        let fingerprint = plan_fingerprint.to_string();
        let inner = py
            .detach(move || {
                apple_silicon::Runtime::new(
                    runtime_path,
                    det_path,
                    rec_path,
                    dict_path,
                    fingerprint,
                )
            })
            .map_err(MnnInferenceError::new_err)?;
        Ok(Self {
            inner: std::sync::Arc::new(inner),
        })
    }

    fn __call__(
        &self,
        py: Python<'_>,
        rgb: &[u8],
        width: usize,
        height: usize,
    ) -> PyResult<Vec<OcrBox>> {
        let runtime = std::sync::Arc::clone(&self.inner);
        let rgb = rgb.to_vec();
        py.detach(move || runtime.run(&rgb, width, height))
            .map_err(MnnInferenceError::new_err)
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
#[pymethods]
impl MnnOCRRuntime {
    #[new]
    #[pyo3(signature = (_runtime_path, _det_path, _rec_path, _dict_path, *, plan_fingerprint="direct"))]
    fn new(
        _runtime_path: &str,
        _det_path: &str,
        _rec_path: &str,
        _dict_path: &str,
        plan_fingerprint: &str,
    ) -> PyResult<Self> {
        let _ = plan_fingerprint;
        Err(MnnInferenceError::new_err(
            "MNN OCR is available only on native Apple Silicon macOS",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_is_bounded_and_updates_in_place() {
        let status = |count| MnnStatus {
            requested: "mnn",
            effective: "mnn",
            detector_backend: Some("arm_cpu"),
            recognizer_backend: Some("not_run"),
            metal_detector_shapes: Some(count),
            metal_recognizer_widths: Some(0),
        };
        for index in 0..=MAX_STATUS_RECORDS {
            record_status(&format!("status-{index}"), status(0));
        }
        record_status("status-32", status(1));
        let records = STATUS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        assert_eq!(records.len(), MAX_STATUS_RECORDS);
        assert!(records.iter().all(|(key, _)| key != "status-0"));
        assert_eq!(records.back().expect("last record").0, "status-32");
        assert_eq!(
            records.back().expect("last record").1.metal_detector_shapes,
            Some(1)
        );
    }
}
