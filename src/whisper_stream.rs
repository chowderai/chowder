//! Bounded native window calls. A source owns copied continuation, never a live
//! inference state/permit between calls. All model work uses the existing gate.
use super::*;
use crate::whisper_ffi::WindowCheckpoint;
use std::sync::atomic::AtomicUsize;

type MediaWindowResult = (Vec<(f64, f64, String)>, usize);

#[pyfunction]
pub fn native_media_window_supported() -> bool {
    whisper_ffi::window_supported()
}

#[pyclass(name = "NativeMediaSession", module = "chowder._native")]
pub struct NativeMediaSession {
    // Field order matters: free checkpoint before dropping its context lease.
    checkpoint: Option<WindowCheckpoint>,
    loaded: Option<LoadedWhisper>,
    model_path: String,
    plan: WhisperNativePlan,
    language: Option<String>,
    detected_language: Option<String>,
    threads: Option<i32>,
    cursor: usize,
    finished: bool,
}

#[pymethods]
impl NativeMediaSession {
    #[new]
    #[pyo3(signature = (model_path, launch_plan, language=None, n_threads=None))]
    fn new(
        model_path: String,
        launch_plan: String,
        language: Option<String>,
        n_threads: Option<i32>,
    ) -> PyResult<Self> {
        if !whisper_ffi::window_supported() {
            return Err(PyRuntimeError::new_err(
                "native media windows require Whisper window ABI v1",
            ));
        }
        if n_threads.is_some_and(|n| n <= 0) {
            return Err(PyRuntimeError::new_err(
                "native media threads must be positive",
            ));
        }
        let plan = WhisperNativePlan::parse(&launch_plan).map_err(PyRuntimeError::new_err)?;
        Ok(Self {
            checkpoint: None,
            loaded: None,
            model_path,
            plan,
            language,
            detected_language: None,
            threads: n_threads,
            cursor: 0,
            finished: false,
        })
    }

    fn close(&mut self) {
        self.checkpoint = None;
        self.loaded = None;
        self.finished = true;
        self.detected_language = None;
    }

    /// Last successful window's language; diagnostic only, never a source lock.
    #[getter]
    fn detected_language(&self) -> Option<String> {
        self.detected_language.clone()
    }

    #[pyo3(signature = (pcm_f32le, offset_samples, end_of_source, cancel_check=None))]
    fn run(
        &mut self,
        py: Python<'_>,
        pcm_f32le: PyBackedBytes,
        offset_samples: usize,
        end_of_source: bool,
        cancel_check: Option<Py<PyAny>>,
    ) -> PyResult<MediaWindowResult> {
        if self.finished {
            return Err(PyRuntimeError::new_err("native media session is closed"));
        }
        let size = pcm_f32le.as_ref().len();
        if size == 0
            || size % 4 != 0
            || size / 4 > 484800
            || offset_samples != self.cursor.min(1600)
            || size / 4 <= offset_samples
            || (!end_of_source && size / 4 != offset_samples + 483200)
        {
            self.close();
            return Err(PyRuntimeError::new_err(
                "invalid bounded native media window",
            ));
        }
        let inherited = crate::query_cancel::token_from_python_check(cancel_check.as_ref());
        let synthetic = inherited.is_none();
        let token = inherited
            .unwrap_or_else(|| Arc::new(crate::query_cancel::QueryCancellation::default()));
        // Reject oversized input before copying. The PCM copy is <=30.3 seconds.
        let samples: Vec<f32> = pcm_f32le
            .as_ref()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let this = &mut *self;
        let result = py.detach(|| {
            // Check an already-set stage stop/custom callback before starting
            // model work, including very short windows that finish before a poll.
            match crate::query_cancel::poll_python(cancel_check.as_ref()) {
                Ok(Some(cause)) => token.cancel_with(cause),
                Ok(None) => {}
                Err(error) => Python::attach(|py| token.cancel_with_pyerr(py, &error)),
            }
            if token.is_cancelled() {
                return Err(if synthetic {
                    token.take_pyerr()
                } else {
                    token
                        .cancelled_cause()
                        .expect("cancelled cause")
                        .into_pyerr()
                });
            }
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::scope(|scope| {
                let worker_token = Arc::clone(&token);
                scope.spawn(move || {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        this.step(&samples, offset_samples, end_of_source, worker_token)
                    }))
                    .unwrap_or_else(|_| {
                        Err(PyRuntimeError::new_err(
                            "native media window worker panicked",
                        ))
                    });
                    let _ = tx.send(result);
                });
                loop {
                    match rx.recv_timeout(crate::query_cancel::POLL_INTERVAL) {
                        Ok(result) => {
                            if token.is_cancelled() {
                                return Err(if synthetic {
                                    token.take_pyerr()
                                } else {
                                    token
                                        .cancelled_cause()
                                        .expect("cancelled cause")
                                        .into_pyerr()
                                });
                            }
                            return result;
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                            if !token.is_cancelled() {
                                match crate::query_cancel::poll_python(cancel_check.as_ref()) {
                                    Ok(Some(cause)) => token.cancel_with(cause),
                                    Ok(None) => {}
                                    Err(error) => {
                                        Python::attach(|py| token.cancel_with_pyerr(py, &error))
                                    }
                                }
                            }
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                            return Err(PyRuntimeError::new_err(
                                "native media window worker disconnected",
                            ))
                        }
                    }
                }
            })
        });
        // One error-retirement owner, after the scoped native worker has joined.
        // This covers decoder errors, cancellation and caught worker panics alike.
        if result.is_err() {
            self.close();
        }
        result
    }
}

unsafe extern "C" fn one_encoder(
    _ctx: *mut sys::whisper_context,
    _state: *mut sys::whisper_state,
    data: *mut c_void,
) -> bool {
    // SAFETY: boxed counter stays alive through the synchronous full call.
    let calls = unsafe { &*data.cast::<AtomicUsize>() };
    calls.fetch_add(1, Ordering::Relaxed) == 0
}

impl NativeMediaSession {
    fn step(
        &mut self,
        samples: &[f32],
        offset: usize,
        eof: bool,
        cancellation: Arc<crate::query_cancel::QueryCancellation>,
    ) -> PyResult<MediaWindowResult> {
        if let Some(cause) = cancellation.cancelled_cause() {
            return Err(cause.into_pyerr());
        }
        if self.loaded.is_none() {
            self.loaded = Some(
                load_model(&self.model_path, &self.plan)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?,
            );
        }
        let loaded = self.loaded.as_ref().expect("loaded above");
        let resident = loaded.resident.resident();
        let _permit = resident.admission.acquire(&cancellation)?;
        let remaining = samples.len() - offset;
        if eof && remaining <= 1600 {
            // The existing continuation contract treats <=100 ms as a terminal
            // sub-window, not another decoder pass. Handle it before upstream's
            // language probe, which cannot inspect a sub-frame (e.g. one sample).
            self.checkpoint = None;
            self.cursor += remaining;
            self.finished = true;
            record_effective(&self.plan, loaded);
            return Ok((Vec::new(), remaining));
        }
        let native_error = |e| PyRuntimeError::new_err(format!("native media window: {e}"));
        let mut state = resident.context.state().map_err(native_error)?;
        if let Some(checkpoint) = &self.checkpoint {
            state.restore_window(checkpoint).map_err(native_error)?;
        }
        let mut params = FullParams::greedy().map_err(native_error)?;
        let multilingual = resident.context.is_multilingual().map_err(native_error)?;
        params.set_language(super::transcription_language(
            self.language.as_deref(),
            multilingual,
        ));
        params.set_n_threads(self.threads.unwrap_or_else(default_threads));
        params.set_window(
            offset,
            self.checkpoint.is_none() || (eof && samples.len() - offset <= 80000),
        );
        let mut probe = Box::new(WhisperCancelProbe {
            cancellation: Arc::clone(&cancellation),
        });
        params.set_abort_callback(
            Some(whisper_abort_callback),
            probe.as_mut() as *mut _ as *mut c_void,
        );
        let mut calls = Box::new(AtomicUsize::new(0));
        params
            .set_encoder_begin_callback(Some(one_encoder), calls.as_mut() as *mut _ as *mut c_void);
        let completed = state.full(params, samples);
        if let Some(cause) = cancellation.cancelled_cause() {
            return Err(cause.into_pyerr());
        }
        completed.map_err(native_error)?;
        // Upstream can accept a short EOF tail without entering the encoder.
        // Such a successful no-op has no next-window cursor to report. Consume
        // that tail rather than treating frame rounding as an invalid advance.
        // Cancellation and native errors above must still fail, never become EOF.
        let advance = if eof && calls.load(Ordering::Relaxed) == 0 && remaining <= 480000 {
            remaining
        } else {
            state
                .next_window_sample()
                .map_err(native_error)?
                .and_then(|n| n.checked_sub(offset))
                .filter(|n| *n > 0 && *n <= 480000)
                .ok_or_else(|| {
                    PyRuntimeError::new_err("native media returned invalid window advance")
                })?
                .min(remaining)
        };
        let segments = state.segments(samples.len()).map_err(native_error)?;
        let detected_language = state.language().map_err(native_error)?;
        let done = eof && advance + 1600 >= remaining;
        let checkpoint = if done {
            None
        } else {
            Some(state.save_window().map_err(native_error)?)
        };
        drop(state);
        record_effective(&self.plan, loaded);
        self.checkpoint = checkpoint;
        self.detected_language = Some(detected_language);
        self.cursor += advance;
        self.finished = done;
        // _permit drops on return. The context lease remains until close/drop,
        // avoiding unsafe checkpoint restore into a newly evicted/reloaded model.
        Ok((segments, advance))
    }
}
