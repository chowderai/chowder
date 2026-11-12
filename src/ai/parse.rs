//! Parse llama-server chat completions into typed inference results without the GIL.
//!
//! The golden cases below define the parser contract.

use serde_json::Value;

/// The three tokens the model emits as its first token (lowercased; the parser folds case +
/// whitespace).
pub(crate) const BOOLEAN_LABELS: [&str; 3] = ["true", "false", "unknown"];

/// Stable identity of the scalar Boolean confidence calculation. It is carried in internal wire
/// metadata and cache keys; changing the calculation must change this value so older scores cannot
/// be replayed.
pub(crate) const BOOLEAN_CONFIDENCE_METHOD: &str = "emitted_token_probability";

/// Confidence extraction for one Boolean response. Like [`InferConfidence`], this makes the valid
/// states explicit: a null input was not scored, scoring succeeded, or the model output remains
/// usable but its requested logprob was unavailable.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub(crate) enum BooleanConfidence {
    #[default]
    NotRequested,
    Scored {
        probability: f64,
        method: String,
    },
    Failed {
        error: String,
        method: Option<String>,
    },
}

impl BooleanConfidence {
    pub(crate) fn scored(probability: f64) -> Self {
        Self::Scored {
            probability,
            method: BOOLEAN_CONFIDENCE_METHOD.to_string(),
        }
    }

    pub(crate) fn failed(error: impl Into<String>) -> Self {
        Self::Failed {
            error: error.into(),
            method: Some(BOOLEAN_CONFIDENCE_METHOD.to_string()),
        }
    }

    pub(crate) fn is_scored(&self) -> bool {
        matches!(self, Self::Scored { .. })
    }

    pub(crate) fn wire_parts(&self) -> (Option<f64>, Option<&str>, Option<&str>) {
        match self {
            Self::NotRequested => (None, None, None),
            Self::Scored {
                probability,
                method,
            } => (Some(*probability), None, Some(method)),
            Self::Failed { error, method } => (None, Some(error), method.as_deref()),
        }
    }

    pub(crate) fn from_wire(
        probability: Option<f64>,
        error: Option<String>,
        method: Option<String>,
    ) -> Self {
        match (probability, error, method) {
            (Some(_), Some(error), method) => Self::Failed {
                error: format!(
                    "invalid Boolean confidence wire state (both probability and error): {error}"
                ),
                method,
            },
            (Some(probability), None, Some(method)) if method == BOOLEAN_CONFIDENCE_METHOD => {
                Self::Scored {
                    probability,
                    method,
                }
            }
            (Some(_), None, Some(method)) => Self::Failed {
                error: format!(
                    "Boolean confidence method mismatch: expected {BOOLEAN_CONFIDENCE_METHOD}, got {method}"
                ),
                method: Some(method),
            },
            (Some(_), None, None) => Self::Failed {
                error: "invalid Boolean confidence wire state (probability has no method)"
                    .to_string(),
                method: None,
            },
            (None, Some(error), method) => Self::Failed { error, method },
            (None, None, Some(method)) => Self::Failed {
                error: "invalid Boolean confidence wire state (method has no score or error)"
                    .to_string(),
                method: Some(method),
            },
            (None, None, None) => Self::NotRequested,
        }
    }
}

/// The output-relevant fields of one parsed `infer` response — this is the parser's result
/// (the Python `BooleanResult` mirrors these fields for the mock test harness), minus `error`,
/// which the transport sets on a failed request, not the parser.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct BooleanParsed {
    pub answer: Option<bool>,
    pub confidence: BooleanConfidence,
    pub raw_token: Option<String>,
    pub prompt_n: Option<i64>,
    pub prompt_ms: Option<f64>,
    pub predicted_n: Option<i64>,
    pub predicted_ms: Option<f64>,
    /// The classifier's probabilities in [`BOOLEAN_LABELS`] order (`true`, `false`, `unknown`),
    /// when the model is a three-way classifier; `None` for a generative Boolean model, which
    /// reports only the emitted token's probability. Absent from older cached rows (defaults to
    /// `None`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probabilities: Option<[f64; 3]>,
}

impl BooleanParsed {
    /// The all-null parse — a row that was never inferred (e.g. NULL input content). Its envelope
    /// carries a null `output` with no `error` (a null input is not a failure).
    pub(crate) fn null() -> Self {
        Self {
            answer: None,
            confidence: BooleanConfidence::NotRequested,
            raw_token: None,
            prompt_n: None,
            prompt_ms: None,
            predicted_n: None,
            predicted_ms: None,
            probabilities: None,
        }
    }

    /// A Boolean result is reusable only when both the verdict and its requested confidence were
    /// produced. Keeping the admission predicate beside the typed state prevents cache callers from
    /// accidentally persisting a confidence-only failure. A classifier's `unknown` (a null answer
    /// with its three probabilities) is a complete result too.
    pub(crate) fn is_cacheable(&self) -> bool {
        (self.answer.is_some() || self.probabilities.is_some()) && self.confidence.is_scored()
    }
}

/// The label `token` matches (trim + lowercase), or `None`.
fn match_label(token: &str) -> Option<String> {
    let norm = token.trim().to_lowercase();
    BOOLEAN_LABELS.contains(&norm.as_str()).then_some(norm)
}

/// The probability in a chat logprob entry: `exp(logprob)` (llama.cpp reports natural-log logprobs
/// on `/v1/chat/completions`), or `None` when absent/non-numeric.
fn prob_of(entry: &Value) -> Option<f64> {
    entry.get("logprob").and_then(Value::as_f64).map(f64::exp)
}

/// The emitted (argmax, temp-0) token's probability: its own logprob if present, else the max
/// over its `top_logprobs` candidate list (the argmax). `None` if no logprobs are available.
fn emitted_prob(position: &Value) -> Option<f64> {
    if let Some(own) = prob_of(position) {
        return Some(own);
    }
    let alts = position.get("top_logprobs").and_then(Value::as_array)?;
    alts.iter().filter_map(prob_of).reduce(f64::max)
}

/// Read the emitted first token from a `/v1/chat/completions` response, match it to a label
/// (case/whitespace folded), and report its probability as `confidence`. The token and its per-token
/// logprobs live under `choices[0].logprobs.content[0]` (requested via `logprobs: true`);
/// `top_logprobs` there carries the runner-up buckets. `confidence` is `None` if the response
/// carried no logprobs (the parse still classifies `choices[0].message.content`).
fn parse_boolean_choice(completion: &Value) -> (Option<String>, Option<f64>, Option<String>) {
    let choice = completion.get("choices").and_then(|c| c.get(0));
    let content = choice
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let positions = choice
        .and_then(|c| c.get("logprobs"))
        .and_then(|l| l.get("content"))
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty());

    match positions {
        // No logprobs (absent or empty) → classify the message content, confidence None.
        None => {
            let raw = (!content.is_empty()).then(|| content.to_string());
            (match_label(content), None, raw)
        }
        Some(positions) => {
            let first = &positions[0];
            let tok = first.get("token").and_then(Value::as_str).unwrap_or("");
            let token = if tok.is_empty() { content } else { tok };
            let raw = (!token.is_empty()).then(|| token.to_string());
            (match_label(token), emitted_prob(first), raw)
        }
    }
}

/// The raw llama.cpp per-request timing components `(prompt_n, prompt_ms, predicted_n,
/// predicted_ms)`, as-is from the response's `timings` object. Each `None` when absent or
/// non-numeric — bools are excluded (`as_f64` returns `None` for them). Without timings,
/// nonnegative usage prompt/completion counts may supply observed token counts; no latency is invented.
fn completion_timings(completion: &Value) -> (Option<i64>, Option<f64>, Option<i64>, Option<f64>) {
    let Some(timings) = completion.get("timings").filter(|v| v.is_object()) else {
        // OpenAI-compatible providers expose observed token counts without timings.
        // Never fabricate latency by dividing wall-clock time or estimating tokens.
        let count = |key: &str| {
            completion
                .get("usage")?
                .get(key)?
                .as_i64()
                .filter(|n| *n >= 0)
        };
        return (
            count("prompt_tokens"),
            None,
            count("completion_tokens"),
            None,
        );
    };
    let num = |key: &str| timings.get(key).and_then(Value::as_f64);
    // Python `int(float_v)` truncates toward zero; `as i64` does the same.
    let int = |key: &str| num(key).map(|v| v as i64);
    (
        int("prompt_n"),
        num("prompt_ms"),
        int("predicted_n"),
        num("predicted_ms"),
    )
}

/// Parse one `/v1/chat/completions` response into a `infer` result: tri-state → nullable bool
/// (true→Some(true), false→Some(false), unknown / unrecognized → None).
pub(crate) fn parse_boolean(completion: &Value) -> BooleanParsed {
    let (label, probability, raw_token) = parse_boolean_choice(completion);
    let answer = match label.as_deref() {
        Some("true") => Some(true),
        Some("false") => Some(false),
        _ => None,
    };
    let (prompt_n, prompt_ms, predicted_n, predicted_ms) = completion_timings(completion);
    let confidence = probability.map_or_else(
        || BooleanConfidence::failed("provider response omitted a numeric emitted-token logprob"),
        BooleanConfidence::scored,
    );
    BooleanParsed {
        answer,
        confidence,
        raw_token,
        prompt_n,
        prompt_ms,
        predicted_n,
        predicted_ms,
        probabilities: None,
    }
}

/// Confidence postprocessing for one generative response. The enum makes the three valid states
/// explicit: no scoring was requested, scoring succeeded, or scoring failed without invalidating
/// the model output. It cannot represent contradictory JSON+error or score-without-method states.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub(crate) enum InferConfidence {
    #[default]
    NotRequested,
    Scored {
        json: String,
        method: String,
    },
    Failed {
        error: String,
        method: Option<String>,
    },
}

impl InferConfidence {
    /// Flatten the typed state into the three Flight columns. The peer of [`Self::from_wire`]; the
    /// pair is what keeps a wire round trip lossless.
    pub(crate) fn wire_parts(&self) -> (Option<&str>, Option<&str>, Option<&str>) {
        match self {
            Self::NotRequested => (None, None, None),
            Self::Scored { json, method } => (Some(json), None, Some(method)),
            Self::Failed { error, method } => (None, Some(error), method.as_deref()),
        }
    }

    /// Rebuild typed state from the flat Flight columns, turning malformed combinations into a
    /// confidence-only failure rather than silently accepting contradictory metadata.
    pub(crate) fn from_wire(
        json: Option<String>,
        error: Option<String>,
        method: Option<String>,
    ) -> Self {
        match (json, error, method) {
            (Some(_), Some(error), method) => Self::Failed {
                error: format!(
                    "invalid confidence wire state (both confidence_json and confidence_error): \
                     {error}"
                ),
                method,
            },
            (Some(json), None, Some(method)) => Self::Scored { json, method },
            (Some(_), None, None) => Self::Failed {
                error: "invalid confidence wire state (confidence_json has no method)".to_string(),
                method: None,
            },
            (None, Some(error), method) => Self::Failed { error, method },
            (None, None, Some(method)) => Self::Failed {
                error: "invalid confidence wire state (method has no score or error)".to_string(),
                method: Some(method),
            },
            (None, None, None) => Self::NotRequested,
        }
    }
}

/// The output-relevant fields of one parsed `infer` response: constrained JSON (any supported root) or free-form TEXT
/// (`content`) plus the same timings as infer. The transport keeps JSON as a string so confidence
/// scoring sees the exact model text; after scoring, cache admission validates and normalizes it
/// once for the plan-owned Arrow decoder. A failure becomes a per-row error there, not here.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) struct InferParsed {
    /// The trimmed `content` string (constrained JSON of any supported root, or free-form TEXT), or `None` when the response
    /// carried no content (or a row that was never inferred — see [`InferParsed::null`]).
    pub output_json: Option<String>,
    /// Query-local semantic-validation state. Successful preparation normalizes JSON-Schema
    /// integer spellings in `output_json` for Arrow decoding; failures retain the row-local
    /// diagnostic. It is deliberately not serialized: every cache read revalidates against the
    /// plan-owned schema, so old or corrupt entries cannot bypass the current contract.
    #[serde(skip)]
    pub output_validation: Option<Result<(), String>>,
    /// Explicit confidence postprocessing state; incomplete cache records are misses,
    /// not silently upgraded to the current result contract.
    pub confidence: InferConfidence,
    /// `finish_reason == "length"`: generation reached its token budget. Complete constrained
    /// JSON may still be accepted/scored, but length-terminated responses are not cached.
    /// Incomplete constrained JSON or truncated free-form output gets a targeted row error.
    pub truncated: bool,
    pub prompt_n: Option<i64>,
    pub prompt_ms: Option<f64>,
    pub predicted_n: Option<i64>,
    pub predicted_ms: Option<f64>,
}

impl InferParsed {
    /// The all-null parse — a row that was never inferred (e.g. NULL input). Its envelope carries a
    /// null `output` with no `error` (a null input is not a failure).
    pub(crate) fn null() -> Self {
        Self {
            output_json: None,
            output_validation: None,
            confidence: InferConfidence::NotRequested,
            truncated: false,
            prompt_n: None,
            prompt_ms: None,
            predicted_n: None,
            predicted_ms: None,
        }
    }

    /// Whether this result is safe to persist. Output failures are never cacheable; constrained
    /// calls additionally require a completed confidence score so a transient scoring/provider
    /// failure cannot poison the key forever. Free-form calls request no confidence by design.
    pub(crate) fn is_cacheable(&self, confidence_required: bool) -> bool {
        !self.truncated
            && self.output_json.is_some()
            && if confidence_required {
                matches!(self.confidence, InferConfidence::Scored { .. })
            } else {
                matches!(self.confidence, InferConfidence::NotRequested)
            }
    }

    /// Whether a constrained response has a model value whose tokens should be scored. A response
    /// that lands exactly on the token limit can still contain complete, valid JSON; the envelope
    /// accepts that value, so it must receive confidence too. Truncation remains a separate cache-
    /// admission concern in [`Self::is_cacheable`]. Null/empty responses remain `NotRequested`.
    pub(crate) fn should_score_confidence(&self) -> bool {
        self.output_json.is_some()
    }

    /// Enforce the method advertised before cache lookup against the method that produced a fresh
    /// row. A mismatch is confidence-only failure, never valid output failure and never cacheable.
    pub(crate) fn validate_confidence_method(&mut self, expected: &str) {
        match &mut self.confidence {
            InferConfidence::Scored { method, .. }
            | InferConfidence::Failed {
                method: Some(method),
                ..
            } if method != expected => {
                let actual = method.clone();
                self.confidence = InferConfidence::Failed {
                    error: format!(
                        "field confidence method mismatch: response used {actual:?}, cache expects \
                         {expected:?}"
                    ),
                    method: Some(actual),
                };
            }
            InferConfidence::Failed { method, .. } if method.is_none() => {
                *method = Some(expected.to_string());
            }
            InferConfidence::NotRequested => {
                self.confidence = InferConfidence::Failed {
                    error:
                        "field confidence scoring was expected but returned no score or diagnostic"
                            .to_string(),
                    method: Some(expected.to_string()),
                };
            }
            _ => {}
        }
    }
}

/// Parse one `/v1/chat/completions` response into an `infer` result: content is
/// `choices[0].message.content` (trimmed); timings come from llama.cpp's non-standard top-level
/// `timings` object, or observed `usage` token counts without invented latency. The result may carry constrained JSON (scalar, list or struct root) or free-form TEXT.
/// Cache admission normalizes/validates constrained output before the plan-owned Arrow decoder;
/// confidence scoring first sees the exact model text.
pub(crate) fn parse_infer(completion: &Value) -> InferParsed {
    let content = completion
        .pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let output_json = (!content.is_empty()).then(|| content.to_string());
    let truncated = completion
        .pointer("/choices/0/finish_reason")
        .and_then(Value::as_str)
        == Some("length");
    let (prompt_n, prompt_ms, predicted_n, predicted_ms) = completion_timings(completion);
    InferParsed {
        output_json,
        output_validation: None,
        confidence: InferConfidence::NotRequested,
        truncated,
        prompt_n,
        prompt_ms,
        predicted_n,
        predicted_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn serialized_infer_requires_explicit_confidence_state() {
        let expected = InferParsed::null();
        let mut value = serde_json::to_value(&expected).unwrap();
        assert_eq!(
            serde_json::from_value::<InferParsed>(value.clone()).unwrap(),
            expected
        );
        value.as_object_mut().unwrap().remove("confidence");
        assert!(serde_json::from_value::<InferParsed>(value).is_err());
    }

    #[test]
    fn usage_only_completion_reports_observed_tokens_without_invented_latency() {
        assert_eq!(
            completion_timings(&json!({"usage": {"prompt_tokens": 42, "completion_tokens": 7}})),
            (Some(42), None, Some(7), None)
        );
        assert_eq!(
            completion_timings(&json!({"usage": {"prompt_tokens": -1, "completion_tokens": true}})),
            (None, None, None, None)
        );
    }

    fn parsed(
        answer: Option<bool>,
        confidence: Option<f64>,
        raw_token: Option<&str>,
        prompt_n: Option<i64>,
        prompt_ms: Option<f64>,
        predicted_n: Option<i64>,
        predicted_ms: Option<f64>,
    ) -> BooleanParsed {
        let confidence = confidence.map_or_else(
            || {
                BooleanConfidence::failed(
                    "provider response omitted a numeric emitted-token logprob",
                )
            },
            BooleanConfidence::scored,
        );
        BooleanParsed {
            answer,
            confidence,
            raw_token: raw_token.map(str::to_string),
            prompt_n,
            prompt_ms,
            predicted_n,
            predicted_ms,
            probabilities: None,
        }
    }

    /// One golden case per parser branch (+ edge cases) — `/v1/chat/completions` fixtures asserted
    /// directly against `parse_boolean`. The emitted token + its logprobs live under
    /// `choices[0].logprobs.content[0]`; the logprob cases write the expected confidence as
    /// `exp(logprob)`, the same `f64::exp` the parser runs, so the comparison is bit-exact.
    #[test]
    fn parse_boolean_golden_cases() {
        let cases: Vec<(&str, Value, BooleanParsed)> = vec![
            (
                "logprob present -> exp(logprob) + full timings",
                json!({"choices": [{"message": {"content": "true"},
                       "logprobs": {"content": [{"token": "true", "logprob": -0.05}]}}],
                       "timings": {"prompt_n": 312, "prompt_ms": 19.5, "predicted_n": 1, "predicted_ms": 0.08}}),
                parsed(
                    Some(true),
                    Some((-0.05_f64).exp()),
                    Some("true"),
                    Some(312),
                    Some(19.5),
                    Some(1),
                    Some(0.08),
                ),
            ),
            (
                "own logprob absent -> top_logprobs fallback (max)",
                json!({"choices": [{"message": {"content": "true"},
                       "logprobs": {"content": [{"token": "true",
                           "top_logprobs": [{"logprob": -0.05}, {"logprob": -3.2}]}]}}]}),
                parsed(
                    Some(true),
                    Some((-0.05_f64).exp()),
                    Some("true"),
                    None,
                    None,
                    None,
                    None,
                ),
            ),
            (
                "unknown token -> answer None, confidence still reported",
                json!({"choices": [{"message": {"content": "unknown"},
                       "logprobs": {"content": [{"token": "unknown", "logprob": -0.33}]}}]}),
                parsed(
                    None,
                    Some((-0.33_f64).exp()),
                    Some("unknown"),
                    None,
                    None,
                    None,
                    None,
                ),
            ),
            (
                "unrecognized token -> label None -> answer None",
                json!({"choices": [{"message": {"content": "maybe"},
                       "logprobs": {"content": [{"token": "maybe", "logprob": -0.69}]}}]}),
                parsed(
                    None,
                    Some((-0.69_f64).exp()),
                    Some("maybe"),
                    None,
                    None,
                    None,
                    None,
                ),
            ),
            (
                "case + whitespace folding",
                json!({"choices": [{"message": {"content": " TRUE\n"},
                       "logprobs": {"content": [{"token": " TRUE\n", "logprob": -0.22}]}}]}),
                parsed(
                    Some(true),
                    Some((-0.22_f64).exp()),
                    Some(" TRUE\n"),
                    None,
                    None,
                    None,
                    None,
                ),
            ),
            (
                "no logprobs -> classify message content, confidence None",
                json!({"choices": [{"message": {"content": "false"}}]}),
                parsed(Some(false), None, Some("false"), None, None, None, None),
            ),
            (
                "empty logprobs.content -> message-content fallback",
                json!({"choices": [{"message": {"content": "true"}, "logprobs": {"content": []}}]}),
                parsed(Some(true), None, Some("true"), None, None, None, None),
            ),
            (
                "token empty -> fall through to content (its logprob still read)",
                json!({"choices": [{"message": {"content": "true"},
                       "logprobs": {"content": [{"token": "", "logprob": -0.51}]}}]}),
                parsed(
                    Some(true),
                    Some((-0.51_f64).exp()),
                    Some("true"),
                    None,
                    None,
                    None,
                    None,
                ),
            ),
            (
                "timings bool value excluded (as_f64 -> None)",
                json!({"choices": [{"message": {"content": "true"},
                       "logprobs": {"content": [{"token": "true", "logprob": -0.1}]}}],
                       "timings": {"prompt_n": true, "prompt_ms": 12.0}}),
                parsed(
                    Some(true),
                    Some((-0.1_f64).exp()),
                    Some("true"),
                    None,
                    Some(12.0),
                    None,
                    None,
                ),
            ),
            (
                "float prompt_n truncates toward zero",
                json!({"choices": [{"message": {"content": "true"},
                       "logprobs": {"content": [{"token": "true", "logprob": -0.1}]}}],
                       "timings": {"prompt_n": 312.9, "prompt_ms": 19.5}}),
                parsed(
                    Some(true),
                    Some((-0.1_f64).exp()),
                    Some("true"),
                    Some(312),
                    Some(19.5),
                    None,
                    None,
                ),
            ),
            (
                "position present but no logprob -> confidence None",
                json!({"choices": [{"message": {"content": "true"},
                       "logprobs": {"content": [{"token": "true"}]}}]}),
                parsed(Some(true), None, Some("true"), None, None, None, None),
            ),
            (
                "empty message content + empty logprobs -> all None",
                json!({"choices": [{"message": {"content": ""}, "logprobs": {"content": []}}]}),
                parsed(None, None, None, None, None, None, None),
            ),
            (
                "no choices -> all None",
                json!({}),
                parsed(None, None, None, None, None, None, None),
            ),
        ];
        for (name, completion, expected) in cases {
            assert_eq!(parse_boolean(&completion), expected, "case: {name}");
        }
    }

    #[test]
    fn boolean_cache_admits_only_a_verdict_with_scored_confidence() {
        let missing_logprobs = parse_boolean(&json!({
            "choices": [{"message": {"content": "true"}}]
        }));
        assert_eq!(missing_logprobs.answer, Some(true));
        assert!(matches!(
            missing_logprobs.confidence,
            BooleanConfidence::Failed {
                method: Some(ref method),
                ..
            } if method == BOOLEAN_CONFIDENCE_METHOD
        ));
        assert!(!missing_logprobs.is_cacheable());

        let scored = parse_boolean(&json!({
            "choices": [{"message": {"content": "true"},
                "logprobs": {"content": [{"token": "true", "logprob": -0.1}]}}]
        }));
        assert!(scored.is_cacheable());

        let unknown = parse_boolean(&json!({
            "choices": [{"message": {"content": "unknown"},
                "logprobs": {"content": [{"token": "unknown", "logprob": -0.1}]}}]
        }));
        assert!(!unknown.is_cacheable());
    }

    #[test]
    fn boolean_wire_rejects_a_score_from_an_unknown_method() {
        assert!(matches!(
            BooleanConfidence::from_wire(
                Some(0.9),
                None,
                Some("emitted_token_probability:v2".to_string())
            ),
            BooleanConfidence::Failed {
                method: Some(method),
                ..
            } if method == "emitted_token_probability:v2"
        ));
    }

    #[test]
    fn parse_infer_reads_chat_content_and_timings() {
        // /v1/chat/completions shape: the JSON is choices[0].message.content (trimmed); llama.cpp
        // adds a top-level `timings` object we reuse.
        let resp = json!({
            "choices": [{"message": {"role": "assistant", "content": "  {\"a\": 1}  "}}],
            "timings": {"prompt_n": 42, "prompt_ms": 1.5, "predicted_n": 7, "predicted_ms": 0.9}
        });
        let p = parse_infer(&resp);
        assert_eq!(p.output_json.as_deref(), Some(r#"{"a": 1}"#));
        assert_eq!(p.prompt_n, Some(42));
        assert_eq!(p.predicted_n, Some(7));
        assert_eq!(parse_infer(&json!({"choices": []})).output_json, None);
        assert_eq!(parse_infer(&json!({})).output_json, None);
    }

    #[test]
    fn different_scoring_identity_is_not_an_alias_for_field_confidence() {
        let mut parsed = parse_infer(&json!({
            "choices": [{"message": {"content": "{\"label\":\"x\"}"}}]
        }));
        parsed.confidence = InferConfidence::Scored {
            json: r#"{"label":0.9}"#.to_string(),
            method: "other-confidence:geometric-mean:v1".to_string(),
        };
        parsed.validate_confidence_method(crate::ai::confidence::confidence_method());
        assert_eq!(parsed.output_json.as_deref(), Some(r#"{"label":"x"}"#));
        assert!(!parsed.is_cacheable(true));
        assert!(matches!(
            parsed.confidence,
            InferConfidence::Failed { ref error, .. }
                if error.starts_with("field confidence method mismatch:")
        ));
    }

    #[test]
    fn constrained_cache_admits_only_successfully_scored_output() {
        let mut parsed = parse_infer(&json!({
            "choices": [{"message": {"content": "{\"label\":\"x\"}"}}]
        }));
        assert!(parsed.should_score_confidence());
        assert!(!parsed.is_cacheable(true));
        assert!(parsed.is_cacheable(false));

        parsed.confidence = InferConfidence::Failed {
            error: "temporary provider failure".to_string(),
            method: Some("field-confidence:geometric-mean:v1".to_string()),
        };
        assert!(!parsed.is_cacheable(true));

        parsed.confidence = InferConfidence::Scored {
            json: r#"{"label":0.9}"#.to_string(),
            method: "field-confidence:geometric-mean:v1".to_string(),
        };
        assert!(parsed.is_cacheable(true));
        assert!(!parsed.is_cacheable(false));

        parsed.truncated = true;
        assert!(parsed.should_score_confidence());
        assert!(!parsed.is_cacheable(true));
        assert!(!InferParsed::null().should_score_confidence());
    }

    #[test]
    fn advertised_confidence_method_rejects_mismatched_fresh_scores() {
        let mut parsed = parse_infer(&json!({
            "choices": [{"message": {"content": "{\"label\":\"x\"}"}}]
        }));
        parsed.confidence = InferConfidence::Scored {
            json: r#"{"label":0.9}"#.to_string(),
            method: "field-confidence:geometric-mean:v2".to_string(),
        };

        parsed.validate_confidence_method("field-confidence:geometric-mean:v1");

        assert!(matches!(
            parsed.confidence,
            InferConfidence::Failed {
                method: Some(ref method),
                ..
            } if method == "field-confidence:geometric-mean:v2"
        ));
        assert!(!parsed.is_cacheable(true));
    }
}
