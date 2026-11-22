//! Field-level and whole-text confidence for `infer` output.
//!
//! Scoring runs on the Rust completion thread without Python or retained activity guards.
//! Raw tokens/logprobs stay inside [`score_completion_mode`]; they are not stored on
//! `InferParsed`, serialized into the result cache, or sent over Flight.

mod chat_completion;
mod error;
mod scan;
mod scorer;
mod scoring;
mod tree;

use chat_completion::ChatCompletion;
use scoring::ConfidenceScorer;

use std::sync::LazyLock;

use serde::Deserialize;
use serde_json::Value;

use super::parse::InferConfidence;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ConfidenceMode {
    Structured,
    Enum,
    Text,
}

impl ConfidenceMode {
    pub(crate) fn for_schema(schema: Option<&Value>) -> Self {
        match schema {
            None => Self::Text,
            Some(schema)
                if schema.get("type").and_then(Value::as_str) == Some("string")
                    && schema.get("enum").and_then(Value::as_array).is_some() =>
            {
                Self::Enum
            }
            Some(_) => Self::Structured,
        }
    }
}

/// One process-wide scorer. `ConfidenceScorer` is immutable configuration, so one instance
/// serves every runtime and column.
static SCORER: LazyLock<ConfidenceScorer> = LazyLock::new(ConfidenceScorer::new);

/// The versioned scoring identity, read from the scorer rather than mirrored as a literal here. It
/// rides internal wire metadata and the persistent cache key, so an algorithm change is a clean
/// miss instead of old scores replayed under new semantics.
static CONFIDENCE_METHOD: LazyLock<String> = LazyLock::new(|| {
    format!(
        "field-confidence:{}:scalar-prompts-enum-label-v3",
        SCORER.algorithm()
    )
});

pub(crate) fn confidence_method() -> &'static str {
    &CONFIDENCE_METHOD
}

#[cfg(test)]
pub(crate) fn score_completion(body: &Value) -> InferConfidence {
    score_completion_mode(body, ConfidenceMode::Structured)
}

/// Score a generative completion using its declared output mode.
///
/// `body` is the response the transport already parsed for content and timings, so the completion is
/// re-read from that `Value` rather than re-lexed from the response text.
///
/// A scoring failure is confidence-only metadata: alignment problems (a provider that omitted
/// logprobs, tokens that do not reconstruct the content) leave a perfectly good model output intact
/// and become a partial-success diagnostic in the public envelope's `error`. Only
/// [`InferConfidence::Scored`] is cacheable, so a transient provider failure cannot poison the key.
pub(crate) fn score_completion_mode(body: &Value, mode: ConfidenceMode) -> InferConfidence {
    let method = confidence_method().to_string();
    let scored = ChatCompletion::deserialize(body)
        .map_err(|error| format!("field confidence: malformed chat completion: {error}"))
        .and_then(|completion| {
            (match mode {
                ConfidenceMode::Text => SCORER.score_text_completion(&completion),
                ConfidenceMode::Structured => SCORER.score_chat_completion(&completion),
                ConfidenceMode::Enum => SCORER.score_enum_completion(&completion),
            })
            .map_err(|error| format!("field confidence: {error}"))
        })
        .and_then(|confidence| {
            // The twin is serialized rather than built into Arrow directly because this same string
            // is what the LMDB value and the Flight `confidence_json` column carry. One
            // representation for all three keeps the local and offloaded paths byte-identical.
            serde_json::to_string(&confidence).map_err(|error| {
                format!("field confidence: confidence is not serializable: {error}")
            })
        });
    match scored {
        Ok(json) => InferConfidence::Scored { json, method },
        Err(error) => InferConfidence::Failed {
            error,
            method: Some(method),
        },
    }
}

#[cfg(test)]
mod integration_tests {
    use super::*;
    use serde_json::json;

    fn completion(content: &str, tokens: &[(&str, f64)]) -> Value {
        json!({"choices": [{
            "message": {"content": content},
            "logprobs": {"content": tokens.iter().map(|(token, logprob)| json!({
                "token": token,
                "bytes": token.as_bytes(),
                "logprob": logprob,
            })).collect::<Vec<_>>()},
        }]})
    }

    #[test]
    fn text_scores_only_aligned_answer_tokens_without_json_parsing() {
        let body = completion(
            "Hello é!",
            &[
                ("<think>reason</think>", -9.0),
                ("Hello ", -0.2),
                ("é!", -0.6),
                ("<|eot_id|>", 0.5),
            ],
        );
        let InferConfidence::Scored { json, .. } =
            score_completion_mode(&body, ConfidenceMode::Text)
        else {
            panic!("valid TEXT must score")
        };
        let score: f64 = serde_json::from_str(&json).unwrap();
        assert!((score - (-0.4_f64).exp()).abs() < 1e-12);
    }

    #[test]
    fn text_rejects_positive_logprobs() {
        let body = completion("answer", &[("answer", 0.0000001)]);
        assert!(matches!(
            score_completion_mode(&body, ConfidenceMode::Text),
            InferConfidence::Failed { .. }
        ));
    }

    #[test]
    fn root_enum_quote_exclusion_preserves_escaped_quotes_and_mixed_tokens() {
        for (content, tokens, expected) in [
            (
                r#""mostly positive""#,
                vec![
                    ("\"", -20.0),
                    ("mostly ", -0.2),
                    ("positive", -0.6),
                    ("\"", -30.0),
                ],
                -0.4_f64,
            ),
            (
                r#""positive""#,
                vec![("\"pos", -0.2), ("itive\"", -0.6)],
                -0.4,
            ),
            (
                r#""a\"b""#,
                vec![
                    ("\"", -20.0),
                    ("a\\", -0.2),
                    ("\"", -0.8),
                    ("b", -0.2),
                    ("\"", -30.0),
                ],
                -0.4,
            ),
        ] {
            let body = completion(content, &tokens);
            let InferConfidence::Scored { json, .. } =
                score_completion_mode(&body, ConfidenceMode::Enum)
            else {
                panic!("enum must score")
            };
            let score: f64 = serde_json::from_str(&json).unwrap();
            assert!((score - expected.exp()).abs() < 1e-12);
        }
        let empty = completion(r#""""#, &[("\"\"", -0.1)]);
        assert!(matches!(
            score_completion_mode(&empty, ConfidenceMode::Enum),
            InferConfidence::Failed { .. }
        ));
    }

    #[test]
    fn enum_scores_only_tokens_overlapping_label_interior() {
        for (content, tokens) in [
            (
                r#""positive""#,
                vec![(" \t\"", -30.0), ("positive", -0.2), ("\"\n", -40.0)],
            ),
            (
                r#""positive""#,
                vec![("\"", -30.0), ("positive", -0.2), ("\"<|eot_id|>", -40.0)],
            ),
            (
                "\"positive\"\r\n",
                vec![("\"", -30.0), ("positive", -0.2), ("\"\r\n", -40.0)],
            ),
            (r#"" ""#, vec![("\"", -30.0), (" ", -0.2), ("\"", -40.0)]),
        ] {
            let body = completion(content, &tokens);
            let InferConfidence::Scored { json, .. } =
                score_completion_mode(&body, ConfidenceMode::Enum)
            else {
                panic!("label evidence must score")
            };
            let score: f64 = serde_json::from_str(&json).unwrap();
            assert!((score - (-0.2_f64).exp()).abs() < 1e-12);
        }
    }

    #[test]
    fn method_is_read_from_the_scorer_not_a_local_literal() {
        assert_eq!(
            confidence_method(),
            format!(
                "field-confidence:{}:scalar-prompts-enum-label-v3",
                ConfidenceScorer::new().algorithm()
            )
        );
        assert_eq!(
            confidence_method(),
            "field-confidence:geometric-mean:v1:scalar-prompts-enum-label-v3"
        );
    }

    #[test]
    fn a_scored_completion_yields_the_twin_as_json() {
        let body = completion(
            r#"{"label":"x"}"#,
            &[(r#"{"label":"#, -0.01), (r#""x""#, -0.2), ("}", -0.01)],
        );
        let InferConfidence::Scored { json, method } = score_completion(&body) else {
            panic!("a well-formed completion with logprobs must score");
        };
        assert_eq!(method, confidence_method());
        // Shape-preserving: an object in, an object out, keyed the same.
        let twin: Value = serde_json::from_str(&json).unwrap();
        let score = twin["label"].as_f64().expect("label carries a score");
        assert!((score - (-0.2_f64).exp()).abs() < 1e-9, "got {score}");
    }

    #[test]
    fn a_missing_logprob_is_confidence_only_failure() {
        // No `logprobs` at all — the provider answered but cannot be scored. The caller still has a
        // usable `output`; only the confidence is unavailable.
        let body = json!({"choices": [{"message": {"content": r#"{"label":"x"}"#}}]});
        let InferConfidence::Failed { error, method } = score_completion(&body) else {
            panic!("a completion without logprobs cannot be scored");
        };
        assert_eq!(method.as_deref(), Some(confidence_method()));
        assert!(error.starts_with("field confidence: "), "{error}");
    }

    #[test]
    fn a_token_entry_missing_its_logprob_is_not_treated_as_certain() {
        let body = json!({"choices": [{
            "message": {"content": r#"{"label":"x"}"#},
            "logprobs": {"content": [{
                "token": r#"{"label":"x"}"#,
                "bytes": br#"{"label":"x"}"#,
            }]},
        }]});
        let InferConfidence::Failed { error, method } = score_completion(&body) else {
            panic!("a token without a logprob must not manufacture confidence 1.0");
        };
        assert_eq!(method.as_deref(), Some(confidence_method()));
        assert!(error.contains("missing field `logprob`"), "{error}");
    }

    #[test]
    fn non_json_content_is_confidence_only_failure() {
        // A provider that ignores the structured response format must not erase the output.
        let body = completion("just prose", &[("just prose", -0.1)]);
        assert!(matches!(
            score_completion(&body),
            InferConfidence::Failed { .. }
        ));
    }

    #[test]
    fn token_alignment_scores_whitespace_inside_first_json_token() {
        let body = completion(
            r#""people""#,
            &[(" ", -5.0), (" \"", -0.1), ("people", -0.2), ("\"", -0.3)],
        );
        let InferConfidence::Scored { json, .. } = score_completion(&body) else {
            panic!("trimmed JSON whitespace must not prevent scoring");
        };
        let score: f64 = serde_json::from_str(&json).unwrap();
        assert!((score - (-0.2_f64).exp()).abs() < 1e-9);
    }

    #[test]
    fn token_alignment_preserves_all_root_shapes_and_existing_whitespace() {
        for content in [
            r#""東京🎉""#,
            "123",
            "true",
            "null",
            "[1,2]",
            r#"{"label":"x"}"#,
            " \"people\"",
        ] {
            let token = format!("\n\t{content}\r\n");
            let body = completion(content, &[(&token, -0.2)]);
            let expected = SCORER
                .score_chat_completion(
                    &ChatCompletion::deserialize(&completion(&token, &[(&token, -0.2)])).unwrap(),
                )
                .unwrap();
            let InferConfidence::Scored { json, .. } = score_completion(&body) else {
                panic!("cannot score {content}")
            };
            assert_eq!(
                serde_json::from_str::<Value>(&json).unwrap(),
                serde_json::to_value(expected).unwrap()
            );
        }
    }

    #[test]
    fn token_alignment_uses_reported_bytes_or_all_token_text_fallback() {
        for missing_bytes in [false, true] {
            let mut body = completion(r#""people""#, &[(" \"people\"", -0.2)]);
            if missing_bytes {
                body["choices"][0]["logprobs"]["content"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove("bytes");
            } else {
                body["choices"][0]["logprobs"]["content"][0]["token"] = json!("not authoritative");
            }
            assert!(matches!(
                score_completion(&body),
                InferConfidence::Scored { .. }
            ));
        }
    }

    #[test]
    fn token_alignment_decodes_utf8_across_token_boundaries() {
        let body = json!({"choices": [{
            "message": {"content": "\"é\""},
            "logprobs": {"content": [
                {"token": "�", "bytes": [32, 34, 195], "logprob": -0.2},
                {"token": "�", "bytes": [169, 34, 10], "logprob": -0.2},
            ]},
        }]});
        let InferConfidence::Scored { json, .. } = score_completion(&body) else {
            panic!("decode the generation, not individual tokens");
        };
        let score: f64 = serde_json::from_str(&json).unwrap();
        assert!((score - (-0.2_f64).exp()).abs() < 1e-9);
    }

    #[test]
    fn terminal_markers_preserve_content_token_probabilities() {
        for (content, tokens, expected) in [
            (
                r#"{"ok":true}"#,
                vec![(r#"{"ok":true}"#, -0.2), ("<|eot_id|>", -9.0)],
                json!({"ok": (-0.2_f64).exp()}),
            ),
            (
                r#""people""#,
                vec![(" \"", -0.1), ("people\"<|im_end|>", -0.3)],
                json!((-0.2_f64).exp()),
            ),
            ("123", vec![(" 123<|eot|>", -0.2)], json!((-0.2_f64).exp())),
        ] {
            let InferConfidence::Scored { json, .. } =
                score_completion(&completion(content, &tokens))
            else {
                panic!("terminal marker must not invalidate {content}");
            };
            assert_eq!(serde_json::from_str::<Value>(&json).unwrap(), expected);
        }
    }

    #[test]
    fn token_alignment_rejects_invalid_utf8_and_mixed_byte_authority_is_ignored() {
        let mut body = completion(r#""people""#, &[(" \"", -0.2), ("people\"", -0.2)]);
        body["choices"][0]["logprobs"]["content"][0]["bytes"] = json!([255]);
        assert!(matches!(
            score_completion(&body),
            InferConfidence::Failed { .. }
        ));
        // One absent bytes field makes token text authoritative for EVERY entry.
        body["choices"][0]["logprobs"]["content"][1]
            .as_object_mut()
            .unwrap()
            .remove("bytes");
        assert!(matches!(
            score_completion(&body),
            InferConfidence::Scored { .. }
        ));
    }

    #[test]
    fn separate_reasoning_tokens_do_not_affect_trimmed_answer_confidence() {
        let body = completion(
            r#""people""#,
            &[("Reasoning:", -9.0), (" \"people\"", -0.2)],
        );
        let InferConfidence::Scored { json, .. } = score_completion(&body) else {
            panic!("a separate reasoning token must not prevent answer alignment");
        };
        let score: f64 = serde_json::from_str(&json).unwrap();
        assert!((score - (-0.2_f64).exp()).abs() < 1e-9);
    }

    #[test]
    fn reasoning_ambiguous_and_mismatched_tokens_still_fail() {
        for token in [
            "Think first. \"people\"",
            " \"people\" then \"people\"",
            " \"other\"",
            "\u{00a0}\"people\"",
        ] {
            assert!(matches!(
                score_completion(&completion(r#""people""#, &[(token, -0.2)])),
                InferConfidence::Failed { .. }
            ));
        }
    }
}

#[cfg(test)]
mod tests;
