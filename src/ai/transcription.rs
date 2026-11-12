//! The hosted transcription proxy: one clip's 16 kHz mono f32 PCM → one OpenAI-compatible
//! `/v1/audio/transcriptions` request → whisper-shaped `(start_s, end_s, text)` segments.
//!
//! This is the transcription counterpart of [`super::transport`]'s `infer_batch` / `embed_batch`
//! serving adapters: the Flight server's media transcription calls [`transcribe_openai`] when an
//! operator configured `CHOWDER_TRANSCRIBE_INFERENCE_URL`, exactly as the AI faces call their
//! adapters for `CHOWDER_INFER_INFERENCE_URL` / `CHOWDER_EMBED_INFERENCE_URL`. It shares the
//! transport's HTTP client construction (timeouts, bearer, private CA), its single-threaded batch
//! runtime, and its interruptible await so a cancelled Flight exchange drops the in-flight request.
//!
//! The wire is the OpenAI audio API rather than vLLM's or whisper.cpp's native surface: any server
//! speaking `verbose_json` with segment timestamps (vLLM, whisper.cpp's server, faster-whisper
//! servers) sits behind the same URL. The PCM is encoded as a 16-bit PCM WAV — the one container
//! every such server decodes — and the request pins `temperature=0` so the route is deterministic
//! enough to cache under its content identity. `reqwest`'s `multipart` feature is deliberately not
//! enabled (it drags mime detection this crate has no other use for); the form is a few dozen
//! bytes of framing assembled here, which also makes the request body golden-testable.
//!
//! An endpoint may also declare **speech planning** (`src/ai/transcription.rs`):
//! the media face then plans speech spans across a long source with [`plan_speech`] (raw PCM, at
//! most [`SPEECH_PLAN_MAX_SAMPLES`], to `/v1/audio/speech-regions`) and transcribes each planned
//! span with [`transcribe_span`] (at most [`SPEECH_SPAN_MAX_SAMPLES`], to
//! `/v1/audio/span-transcriptions`). `/v1` is the OpenAI API's path convention the transcription
//! server follows. Every call shares the serving runtime's pooled client.

use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::PyAny;
use reqwest::Client;
use serde_json::Value;

use super::transport::{next_batch_interruptible, AiServingRuntime};

/// The PCM contract shared with the local whisper arm: 16 kHz mono, `f32le` samples.
pub(crate) const TRANSCRIPTION_SAMPLE_RATE_HZ: u32 = 16_000;
/// Speech planning sees at most the planner's lookahead: 31 s.
pub(crate) const SPEECH_PLAN_MAX_SAMPLES: usize = 31 * 16_000;
/// A planned span is at most the model's input: 30 s.
pub(crate) const SPEECH_SPAN_MAX_SAMPLES: usize = 30 * 16_000;
/// Bounds on one planning response and one span's segments.
const MAX_SPEECH_REGIONS: usize = 1000;
const MAX_SPAN_SEGMENTS: usize = 32 * 448;
/// The `response_format` this proxy requires: only `verbose_json` carries segment timestamps, and
/// Chowder's `transcript` column is a list of timestamped segments, not one string.
pub(crate) const RESPONSE_FORMAT: &str = "verbose_json";
const WAV_FILENAME: &str = "audio.wav";
const WAV_CONTENT_TYPE: &str = "audio/wav";

/// Encode 16 kHz mono `f32le` PCM as a canonical 16-bit PCM WAV (44-byte RIFF header). Samples are
/// clamped to `[-1, 1]` before scaling. This proxy chooses integer PCM for interoperable
/// audio transport; the local arm consumes f32 PCM without this wire quantization.
pub(crate) fn wav_from_pcm_f32le(pcm: &[u8]) -> Result<Vec<u8>, String> {
    if !pcm.len().is_multiple_of(4) {
        return Err(format!(
            "pcm must be whole f32le samples; got {} bytes",
            pcm.len()
        ));
    }
    let sample_count = pcm.len() / 4;
    let data_bytes = u32::try_from(sample_count * 2)
        .map_err(|_| "clip too long for a 32-bit WAV data chunk".to_string())?;
    let riff_bytes = riff_size(data_bytes)?;
    let mut out = Vec::with_capacity(44 + sample_count * 2);
    let channels: u16 = 1;
    let bits_per_sample: u16 = 16;
    let block_align = channels * (bits_per_sample / 8);
    let byte_rate = TRANSCRIPTION_SAMPLE_RATE_HZ * u32::from(block_align);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_bytes.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // WAVE_FORMAT_PCM
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&TRANSCRIPTION_SAMPLE_RATE_HZ.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for sample in pcm.as_chunks::<4>().0 {
        let value = f32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]);
        // NaN clamps to 0 rather than poisoning the clip: `f32::clamp` propagates NaN and the
        // `as i16` cast of NaN is 0, which is the same silent sample either way.
        let scaled = (value.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&scaled.to_le_bytes());
    }
    Ok(out)
}

fn riff_size(data_bytes: u32) -> Result<u32, String> {
    data_bytes
        .checked_add(36)
        .ok_or_else(|| "clip too long for a 32-bit WAV RIFF chunk".to_string())
}

/// One assembled `multipart/form-data` body plus the boundary its `Content-Type` must carry.
pub(crate) struct MultipartForm {
    pub(crate) boundary: String,
    pub(crate) body: Vec<u8>,
}

/// A boundary that appears in none of `parts`. Deterministic (a counter, not randomness) so the
/// body is reproducible in tests; the containment loop is what makes it correct.
fn boundary_avoiding(parts: &[&[u8]]) -> String {
    let mut n = 0u32;
    loop {
        let candidate = format!("chowder-transcribe-{n:08x}");
        let needle = candidate.as_bytes();
        if !parts
            .iter()
            .any(|part| part.windows(needle.len()).any(|w| w == needle))
        {
            return candidate;
        }
        n += 1;
    }
}

/// Assemble the transcription form: text `fields` in order, then the WAV as the `file` part.
pub(crate) fn multipart_form(fields: &[(&str, &str)], wav: &[u8]) -> MultipartForm {
    let mut parts: Vec<&[u8]> = fields.iter().map(|(_, v)| v.as_bytes()).collect();
    parts.push(wav);
    let boundary = boundary_avoiding(&parts);
    let mut body = Vec::with_capacity(wav.len() + 512);
    for (name, value) in fields {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(
            format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
        );
        body.extend_from_slice(value.as_bytes());
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
    body.extend_from_slice(
        format!(
            "Content-Disposition: form-data; name=\"file\"; filename=\"{WAV_FILENAME}\"\r\n\
             Content-Type: {WAV_CONTENT_TYPE}\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(wav);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    MultipartForm { boundary, body }
}

/// The request's text fields, in wire order. `temperature=0` and `verbose_json` are the route's
/// request contract; a change here is a change to what the route's output identity attests.
pub(crate) fn request_fields<'a>(
    model: &'a str,
    language: Option<&'a str>,
) -> Vec<(&'a str, &'a str)> {
    let mut fields = vec![
        ("model", model),
        ("response_format", RESPONSE_FORMAT),
        ("timestamp_granularities[]", "segment"),
        ("temperature", "0"),
    ];
    if let Some(language) = language
        .map(str::trim)
        .filter(|l| !l.is_empty() && *l != "auto")
    {
        fields.push(("language", language));
    }
    fields
}

fn truncated(body: &Value) -> String {
    let text = body.to_string();
    if text.len() <= 400 {
        text
    } else {
        let mut end = 400;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        format!("{}…", &text[..end])
    }
}

/// Decode a `verbose_json` transcription body into whisper-shaped segments. A body without a
/// `segments` array is a contract failure, not an empty transcript: text without timestamps
/// cannot be bucketed into `window_s` frames, and silently spanning it over the clip would put
/// every word in the first window. A speechless clip is `segments: []` (with empty `text`).
pub(crate) fn parse_verbose_json(body: &Value) -> Result<Vec<(f64, f64, String)>, String> {
    let segments = match body.get("segments").and_then(Value::as_array) {
        Some(segments) => segments,
        None => {
            return Err(format!(
                "transcription response has no `segments` array; the endpoint must support \
                 response_format={RESPONSE_FORMAT} with segment timestamps: {}",
                truncated(body)
            ))
        }
    };
    let mut out = Vec::with_capacity(segments.len());
    for (index, segment) in segments.iter().enumerate() {
        let start = segment.get("start").and_then(Value::as_f64);
        let end = segment.get("end").and_then(Value::as_f64);
        let text = segment.get("text").and_then(Value::as_str);
        match (start, end, text) {
            (Some(start), Some(end), Some(text)) if start.is_finite() && end.is_finite() => {
                out.push((start, end, text.trim().to_string()));
            }
            _ => {
                return Err(format!(
                    "transcription response segment {index} lacks numeric start/end and text: \
                     {}",
                    truncated(segment)
                ))
            }
        }
    }
    if out.is_empty() {
        if let Some(text) = body.get("text").and_then(Value::as_str) {
            if !text.trim().is_empty() {
                return Err(format!(
                    "transcription response carries text without segment timestamps; the \
                     endpoint must return per-segment `start`/`end`: {}",
                    truncated(body)
                ));
            }
        }
    }
    Ok(out)
}

fn provider_diagnostic(body: &str) -> String {
    match serde_json::from_str::<Value>(body) {
        Ok(json) => json
            .pointer("/error/message")
            .and_then(Value::as_str)
            .or_else(|| json.get("error").and_then(Value::as_str))
            .or_else(|| json.get("message").and_then(Value::as_str))
            .or_else(|| json.get("detail").and_then(Value::as_str))
            .filter(|message| !message.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| truncated(&json)),
        Err(_) => {
            let trimmed = body.trim();
            let mut end = trimmed.len().min(400);
            while !trimmed.is_char_boundary(end) {
                end -= 1;
            }
            trimmed[..end].to_string()
        }
    }
}

/// One transcription over HTTP: POST the WAV to `/v1/audio/transcriptions`, parse the segments.
pub(crate) async fn call_transcribe(
    client: &Client,
    base_url: &str,
    model: &str,
    language: Option<&str>,
    wav: Vec<u8>,
) -> Result<Vec<(f64, f64, String)>, String> {
    let url = format!("{}/v1/audio/transcriptions", base_url.trim_end_matches('/'));
    let form = multipart_form(&request_fields(model, language), &wav);
    drop(wav); // The multipart body owns the bytes while the network request is in flight.
    let content_type = format!("multipart/form-data; boundary={}", form.boundary);
    // One owned body, shared by every attempt without copying.
    let body = bytes::Bytes::from(form.body);
    let resp = super::transport::send_when_available(|| {
        client
            .post(&url)
            .header(reqwest::header::CONTENT_TYPE, &content_type)
            .body(body.clone())
    })
    .await
    .map_err(|e| {
        format!(
            "transcription request failed: {e} (timeout={}, connect={}, request={})",
            e.is_timeout(),
            e.is_connect(),
            e.is_request()
        )
    })?;
    let status = resp.status();
    let text = resp
        .text()
        .await
        .map_err(|e| format!("transcription response unreadable ({status}): {e}"))?;
    if !status.is_success() {
        return Err(format!(
            "transcription endpoint HTTP {}: {}",
            status.as_u16(),
            provider_diagnostic(&text)
        ));
    }
    let body: Value = serde_json::from_str(&text)
        .map_err(|e| format!("transcription response not JSON ({status}): {e}"))?;
    parse_verbose_json(&body)
}

/// Run one transcription-endpoint call on the serving runtime, observing the owning exchange's
/// cancellation: a cancelled exchange drops the in-flight request.
fn run_on<T: Send>(
    py: Python<'_>,
    runtime: &AiServingRuntime,
    cancel_check: Option<&Py<PyAny>>,
    call: impl std::future::Future<Output = Result<T, String>> + Send,
) -> PyResult<T> {
    let stream = futures::stream::once(call);
    futures::pin_mut!(stream);
    match next_batch_interruptible(py, runtime.reactor(), stream.as_mut(), cancel_check)? {
        Some(Ok(value)) => Ok(value),
        Some(Err(message)) => Err(pyo3::exceptions::PyRuntimeError::new_err(format!(
            "transcription proxy: {message}"
        ))),
        None => Err(pyo3::exceptions::PyRuntimeError::new_err(
            "transcription proxy: request produced no result",
        )),
    }
}

/// Transcribe one clip through an OpenAI-compatible `/v1/audio/transcriptions` endpoint, GIL-free.
///
/// `pcm_f32le` is the same 16 kHz mono payload the local whisper arm consumes; `model` is the
/// served model id the endpoint expects in the form's `model` field; `language` is the optional
/// ISO code (`None` lets the server detect). The request rides the serving runtime's pooled client
/// (which carries the bearer); `cancel_check` is polled between awaits so a cancelled Flight
/// exchange drops the request. Any failure is a Python exception: unlike the row-batched AI faces
/// there is no per-row error column at this boundary. The caller decides whether a failed
/// clip becomes source/window error metadata or a query failure.
#[pyfunction]
#[pyo3(signature = (base_url, model, pcm_f32le, language=None, cancel_check=None, *, runtime))]
pub(crate) fn transcribe_openai(
    py: Python<'_>,
    base_url: &str,
    model: &str,
    pcm_f32le: PyBackedBytes,
    language: Option<String>,
    cancel_check: Option<Py<PyAny>>,
    runtime: PyRef<'_, AiServingRuntime>,
) -> PyResult<Vec<(f64, f64, String)>> {
    let pcm: &[u8] = &pcm_f32le;
    let wav = py.detach(|| wav_from_pcm_f32le(pcm)).map_err(|e| {
        pyo3::exceptions::PyValueError::new_err(format!("transcription proxy: {e}"))
    })?;
    let client = runtime.client();
    run_on(
        py,
        &runtime,
        cancel_check.as_ref(),
        call_transcribe(client, base_url, model, language.as_deref(), wav),
    )
}

/// The samples in one bounded raw-PCM payload, or why it is not one.
fn bounded_samples(pcm: &[u8], maximum: usize) -> Result<usize, String> {
    if pcm.is_empty() || !pcm.len().is_multiple_of(4) {
        return Err("PCM must be a non-empty whole number of f32 samples".to_string());
    }
    let samples = pcm.len() / 4;
    if samples > maximum {
        return Err(format!(
            "PCM has {samples} samples, above the {maximum}-sample bound"
        ));
    }
    Ok(samples)
}

/// POST one raw PCM payload to a speech-planning route; the response's JSON body.
async fn call_raw(
    client: &Client,
    base_url: &str,
    path: &str,
    model: &str,
    language: Option<&str>,
    pcm: Vec<u8>,
) -> Result<Value, String> {
    let url = format!("{}{path}", base_url.trim_end_matches('/'));
    let pcm = bytes::Bytes::from(pcm);
    let response = super::transport::send_when_available(|| {
        let mut request = client
            .post(&url)
            .header(reqwest::header::CONTENT_TYPE, "application/octet-stream")
            .header("x-chowder-model", model);
        if let Some(language) = language {
            request = request.header("x-chowder-language", language);
        }
        request.body(pcm.clone())
    })
    .await
    .map_err(|e| {
        format!(
            "transcription request failed: {e} (timeout={}, connect={}, request={})",
            e.is_timeout(),
            e.is_connect(),
            e.is_request()
        )
    })?;
    let status = response.status();
    let text = response
        .text()
        .await
        .map_err(|e| format!("transcription response unreadable ({status}): {e}"))?;
    if !status.is_success() {
        return Err(format!(
            "transcription endpoint HTTP {}: {}",
            status.as_u16(),
            provider_diagnostic(&text)
        ));
    }
    serde_json::from_str(&text)
        .map_err(|e| format!("transcription response not JSON ({status}): {e}"))
}

/// Speech regions as `(start, end)` sample indices: ordered, non-overlapping, within the input.
pub(crate) fn parse_speech_regions(
    body: &Value,
    samples: usize,
) -> Result<Vec<(usize, usize)>, String> {
    let regions = body
        .get("regions")
        .and_then(Value::as_array)
        .filter(|regions| regions.len() <= MAX_SPEECH_REGIONS)
        .ok_or_else(|| {
            format!(
                "invalid bounded speech-planning response: {}",
                truncated(body)
            )
        })?;
    let mut previous = 0usize;
    regions
        .iter()
        .map(|region| {
            let bound = |key: &str| {
                region
                    .get(key)
                    .and_then(Value::as_u64)
                    .and_then(|v| usize::try_from(v).ok())
            };
            match (bound("start"), bound("end")) {
                (Some(start), Some(end)) if previous <= start && start < end && end <= samples => {
                    previous = end;
                    Ok((start, end))
                }
                _ => Err(format!("invalid ordered speech region: {region}")),
            }
        })
        .collect()
}

/// A planned span's native segments, in seconds from the span's start: finite, ordered by start,
/// each starting inside the span and lasting at most 60 s.
pub(crate) fn parse_span_segments(
    body: &Value,
    samples: usize,
) -> Result<Vec<(f64, f64, String)>, String> {
    let segments = body
        .get("segments")
        .and_then(Value::as_array)
        .filter(|segments| segments.len() <= MAX_SPAN_SEGMENTS)
        .ok_or_else(|| format!("invalid bounded span response: {}", truncated(body)))?;
    let duration = samples as f64 / f64::from(TRANSCRIPTION_SAMPLE_RATE_HZ);
    let mut previous = 0.0f64;
    segments
        .iter()
        .map(|segment| {
            let start = segment.get("start").and_then(Value::as_f64);
            let end = segment.get("end").and_then(Value::as_f64);
            let text = segment.get("text").and_then(Value::as_str);
            match (start, end, text) {
                (Some(start), Some(end), Some(text))
                    if start.is_finite()
                        && end.is_finite()
                        && previous <= start
                        && start < duration
                        && start < end
                        && end <= 60.0 =>
                {
                    previous = start;
                    Ok((start, end, text.to_string()))
                }
                _ => Err(format!("invalid span segment: {segment}")),
            }
        })
        .collect()
}

/// Plan speech in at most 31 s of raw 16 kHz mono f32 PCM: the endpoint's ordered speech regions,
/// as sample indices. Raises for an invalid payload or response; cancellation drops the request.
#[pyfunction]
#[pyo3(signature = (base_url, model, pcm_f32le, cancel_check=None, *, runtime))]
pub(crate) fn plan_speech(
    py: Python<'_>,
    base_url: &str,
    model: &str,
    pcm_f32le: PyBackedBytes,
    cancel_check: Option<Py<PyAny>>,
    runtime: PyRef<'_, AiServingRuntime>,
) -> PyResult<Vec<(usize, usize)>> {
    let samples = bounded_samples(&pcm_f32le, SPEECH_PLAN_MAX_SAMPLES)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("speech planning: {e}")))?;
    let pcm = pcm_f32le.to_vec();
    let client = runtime.client();
    run_on(py, &runtime, cancel_check.as_ref(), async move {
        let body = call_raw(
            client,
            base_url,
            "/v1/audio/speech-regions",
            model,
            None,
            pcm,
        )
        .await?;
        parse_speech_regions(&body, samples)
    })
}

/// Transcribe one planned speech span (at most 30 s of raw 16 kHz mono f32 PCM): native segments
/// in seconds from the span's start. Raises for an invalid payload or response; cancellation drops
/// the request.
#[pyfunction]
#[pyo3(signature = (base_url, model, pcm_f32le, language=None, cancel_check=None, *, runtime))]
pub(crate) fn transcribe_span(
    py: Python<'_>,
    base_url: &str,
    model: &str,
    pcm_f32le: PyBackedBytes,
    language: Option<String>,
    cancel_check: Option<Py<PyAny>>,
    runtime: PyRef<'_, AiServingRuntime>,
) -> PyResult<Vec<(f64, f64, String)>> {
    let samples = bounded_samples(&pcm_f32le, SPEECH_SPAN_MAX_SAMPLES)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("span transcription: {e}")))?;
    let pcm = pcm_f32le.to_vec();
    let client = runtime.client();
    run_on(py, &runtime, cancel_check.as_ref(), async move {
        let body = call_raw(
            client,
            base_url,
            "/v1/audio/span-transcriptions",
            model,
            language.as_deref(),
            pcm,
        )
        .await?;
        parse_span_segments(&body, samples)
    })
}

#[cfg(test)]
mod tests {
    use super::{
        bounded_samples, multipart_form, parse_span_segments, parse_speech_regions,
        parse_verbose_json, request_fields, wav_from_pcm_f32le, RESPONSE_FORMAT,
        SPEECH_SPAN_MAX_SAMPLES,
    };
    use serde_json::json;

    fn pcm(samples: &[f32]) -> Vec<u8> {
        samples.iter().flat_map(|s| s.to_le_bytes()).collect()
    }

    #[test]
    fn wav_header_is_canonical_16khz_mono_s16() {
        let wav = wav_from_pcm_f32le(&pcm(&[0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0])).unwrap();
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u16::from_le_bytes([wav[20], wav[21]]), 1, "PCM format tag");
        assert_eq!(u16::from_le_bytes([wav[22], wav[23]]), 1, "mono");
        assert_eq!(
            u32::from_le_bytes([wav[24], wav[25], wav[26], wav[27]]),
            16_000
        );
        assert_eq!(
            u16::from_le_bytes([wav[34], wav[35]]),
            16,
            "bits per sample"
        );
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(
            u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]),
            14,
            "7 samples × 2 bytes"
        );
        assert_eq!(wav.len(), 44 + 14);
        let samples: Vec<i16> = wav[44..]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        // Clamped at ±1.0 → ±32767; -0.5 rounds symmetrically.
        assert_eq!(samples, [0, 16384, -16384, 32767, -32767, 32767, -32767]);
    }

    #[test]
    fn wav_rejects_a_partial_sample() {
        assert!(wav_from_pcm_f32le(&[0, 0, 0])
            .unwrap_err()
            .contains("whole f32le"));
        assert_eq!(
            wav_from_pcm_f32le(&[]).unwrap().len(),
            44,
            "empty clip is a bare header"
        );
    }

    #[test]
    fn multipart_body_frames_fields_then_the_wav_file() {
        let wav = b"RIFFfake".to_vec();
        let form = multipart_form(&request_fields("whisper-large-v3", Some("en")), &wav);
        let body = String::from_utf8(form.body.clone()).unwrap();
        let b = &form.boundary;
        let expected = format!(
            "--{b}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nwhisper-large-v3\r\n\
             --{b}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\n{RESPONSE_FORMAT}\r\n\
             --{b}\r\nContent-Disposition: form-data; name=\"timestamp_granularities[]\"\r\n\r\nsegment\r\n\
             --{b}\r\nContent-Disposition: form-data; name=\"temperature\"\r\n\r\n0\r\n\
             --{b}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n\
             --{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n\
             Content-Type: audio/wav\r\n\r\nRIFFfake\r\n--{b}--\r\n"
        );
        assert_eq!(body, expected);
    }

    #[test]
    fn language_is_omitted_when_absent_or_blank() {
        assert!(request_fields("m", None)
            .iter()
            .all(|(k, _)| *k != "language"));
        assert!(request_fields("m", Some("  "))
            .iter()
            .all(|(k, _)| *k != "language"));
        assert!(request_fields("m", Some("de")).contains(&("language", "de")));
        assert_eq!(
            request_fields("m", Some(" auto ")),
            request_fields("m", None)
        );
    }

    #[test]
    fn riff_size_rejects_overflow_without_allocating_a_giant_clip() {
        assert_eq!(super::riff_size(u32::MAX - 36).unwrap(), u32::MAX);
        assert!(super::riff_size(u32::MAX - 35).is_err());
    }

    #[test]
    fn boundary_never_collides_with_the_payload() {
        // A payload that contains the first candidate boundary forces the counter forward.
        let wav = b"xx--chowder-transcribe-00000000--xx".to_vec();
        let form = multipart_form(&[("model", "m")], &wav);
        assert_ne!(form.boundary, "chowder-transcribe-00000000");
        let needle = form.boundary.as_bytes();
        assert!(!wav.windows(needle.len()).any(|w| w == needle));
    }

    #[test]
    fn parses_verbose_json_segments_and_trims_text() {
        let body = json!({
            "text": " And so my fellow Americans",
            "language": "en",
            "duration": 11.0,
            "segments": [
                {"id": 0, "start": 0.0, "end": 5.5, "text": " And so my fellow", "tokens": [1, 2]},
                {"id": 1, "start": 5.5, "end": 11.0, "text": " Americans "}
            ]
        });
        assert_eq!(
            parse_verbose_json(&body).unwrap(),
            vec![
                (0.0, 5.5, "And so my fellow".to_string()),
                (5.5, 11.0, "Americans".to_string())
            ]
        );
    }

    #[test]
    fn a_silent_clip_is_zero_segments() {
        let body = json!({"text": "", "segments": []});
        assert_eq!(
            parse_verbose_json(&body).unwrap(),
            Vec::<(f64, f64, String)>::new()
        );
    }

    #[test]
    fn text_without_segments_is_a_contract_failure_not_a_transcript() {
        let plain = json!({"text": "hello there"});
        assert!(parse_verbose_json(&plain)
            .unwrap_err()
            .contains("no `segments` array"));
        let empty_segments = json!({"text": "hello there", "segments": []});
        assert!(parse_verbose_json(&empty_segments)
            .unwrap_err()
            .contains("without segment timestamps"));
    }

    #[test]
    fn a_malformed_segment_is_rejected_by_index() {
        let body = json!({"text": "x", "segments": [{"start": 0.0, "end": 1.0, "text": "x"}, {"start": "1", "text": "y"}]});
        assert!(parse_verbose_json(&body)
            .unwrap_err()
            .contains("segment 1 lacks"));
    }

    #[test]
    fn speech_regions_must_be_ordered_and_inside_the_input() {
        let body = json!({"regions": [{"start": 0, "end": 10}, {"start": 12, "end": 20}]});
        assert_eq!(
            parse_speech_regions(&body, 20).unwrap(),
            [(0, 10), (12, 20)]
        );
        for bad in [
            json!({"regions": [{"start": 5, "end": 5}]}),
            json!({"regions": [{"start": 10, "end": 12}, {"start": 0, "end": 4}]}),
            json!({"regions": [{"start": 0, "end": 21}]}),
            json!({"regions": [{"start": -1, "end": 4}]}),
            json!({"regions": [{"start": 0.5, "end": 4}]}),
            json!({"segments": []}),
        ] {
            assert!(parse_speech_regions(&bad, 20).is_err(), "{bad}");
        }
    }

    #[test]
    fn span_segments_must_start_inside_the_span_in_order() {
        let samples = 2 * 16_000;
        let body = json!({"segments": [
            {"start": 0.0, "end": 1.0, "text": " a"},
            {"start": 1.0, "end": 2.5, "text": " b"},
        ]});
        assert_eq!(
            parse_span_segments(&body, samples).unwrap(),
            [(0.0, 1.0, " a".to_string()), (1.0, 2.5, " b".to_string())]
        );
        for bad in [
            json!({"segments": [{"start": 2.0, "end": 3.0, "text": "past the span"}]}),
            json!({"segments": [{"start": 1.0, "end": 1.0, "text": "empty"}]}),
            json!({"segments": [{"start": 1.0, "end": 2.0, "text": "b"}, {"start": 0.5, "end": 1.0, "text": "a"}]}),
            json!({"segments": [{"start": 0.0, "end": 61.0, "text": "too long"}]}),
            json!({"segments": [{"start": 0.0, "end": 1.0}]}),
            json!({"regions": []}),
        ] {
            assert!(parse_span_segments(&bad, samples).is_err(), "{bad}");
        }
    }

    #[test]
    fn raw_pcm_must_be_whole_samples_within_the_bound() {
        assert_eq!(bounded_samples(&[0; 8], 2).unwrap(), 2);
        assert!(bounded_samples(&[], 2).is_err());
        assert!(bounded_samples(&[0; 6], 2).is_err());
        assert!(bounded_samples(&[0; 12], 2).is_err());
        assert!(bounded_samples(
            &vec![0; 4 * (SPEECH_SPAN_MAX_SAMPLES + 1)],
            SPEECH_SPAN_MAX_SAMPLES
        )
        .is_err());
    }
}
