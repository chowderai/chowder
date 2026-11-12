//! Rust API coverage beyond the recorded scoring cases in
//! `tests/data/confidence/scoring_cases.jsonl`: confidence traversal, serialization,
//! conversion errors and `Send`/`Sync`. Ownership and borrowed inputs enforce the
//! mutation guarantees at compile time.

use super::{ChatCompletion, Confidence, ConfidenceScorer, Error, PathSegment, Scorer, Token};

fn score(json: &str, tokens: &[(&str, f64)]) -> Confidence {
    let tokens: Vec<Token<'_>> = tokens
        .iter()
        .map(|(text, logprob)| Token::new(text, *logprob))
        .collect();
    ConfidenceScorer::new()
        .score(json, &tokens)
        .expect("scores")
}

// --- Thread safety -------------------------------------------------------

/// A scorer is safe to share across threads, checked as a compile-time fact.
/// If `ConfidenceScorer` ever gained interior mutability this would stop compiling,
/// which is a better outcome than a flaky concurrency test.
const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ConfidenceScorer>();
    assert_send_sync::<Confidence>();
    assert_send_sync::<Error>();
};

#[test]
fn one_scorer_serves_many_threads() {
    let scorer = ConfidenceScorer::new();
    let handles: Vec<_> = (0..8)
        .map(|n| {
            std::thread::spawn(move || {
                let json = format!("{{\"n\": {n}}}");
                let tokens = [Token::new(&json, -0.5)];
                scorer.score(&json, &tokens).map(|c| c.min())
            })
        })
        .collect();

    for handle in handles {
        let score = handle.join().expect("thread").expect("scores");
        assert_eq!(score, Some((-0.5f64).exp()));
    }
}

#[test]
fn a_scorer_is_reusable_and_holds_no_state() {
    let scorer = ConfidenceScorer::new();
    let first = scorer.score("1", &[Token::new("1", -1.0)]).unwrap();
    let second = scorer.score("2", &[Token::new("2", -2.0)]).unwrap();
    let first_again = scorer.score("1", &[Token::new("1", -1.0)]).unwrap();

    assert_eq!(first, first_again);
    assert_ne!(first, second);
}

#[test]
fn scoring_does_not_consume_its_inputs() {
    // The Python suite asserts this at runtime (`test_tokens_are_not_mutated`).
    // Here it is the signature: `&str` and `&[Token]` cannot be mutated. This
    // test exists to show the inputs are still usable afterwards, which is the
    // property the Python test was really protecting.
    let json = String::from(r#"{"a": 1}"#);
    let tokens = vec![Token::new(r#"{"a": 1}"#, -0.25)];
    let scorer = ConfidenceScorer::new();

    let first = scorer.score(&json, &tokens).unwrap();
    let second = scorer.score(&json, &tokens).unwrap();

    assert_eq!(first, second);
    assert_eq!(tokens.len(), 1);
    assert_eq!(tokens[0].logprob, -0.25);
}

// --- Algorithm identity --------------------------------------------------

#[test]
fn each_scorer_carries_its_own_stable_identity() {
    assert_eq!(ConfidenceScorer::new().algorithm(), "geometric-mean:v1");
    assert_eq!(
        ConfidenceScorer::with_scorer(Scorer::GeometricMean).algorithm(),
        "geometric-mean:v1"
    );
    assert_eq!(
        ConfidenceScorer::with_scorer(Scorer::Minimum).algorithm(),
        "minimum:v1"
    );
    assert_eq!(super::super::scorer::DEFAULT_ALGORITHM, "geometric-mean:v1");
}

#[test]
fn the_default_scorer_is_the_geometric_mean() {
    let tokens = [("{\"k\": ", 0.0), ("\"ab\"", -2.0), ("}", 0.0)];
    let default = score("{\"k\": \"ab\"}", &tokens);
    let explicit = {
        let toks: Vec<Token<'_>> = tokens.iter().map(|(t, l)| Token::new(t, *l)).collect();
        ConfidenceScorer::with_scorer(Scorer::GeometricMean)
            .score("{\"k\": \"ab\"}", &toks)
            .unwrap()
    };
    assert_eq!(default, explicit);
}

// --- Confidence::min -----------------------------------------------------

#[test]
fn min_reaches_the_least_confident_value_in_a_subtree() {
    let confidence = score(
        r#"{"a": 1, "b": [2, 3]}"#,
        &[
            (r#"{"a": "#, 0.0),
            ("1", -1.0),
            (r#", "b": ["#, 0.0),
            ("2", -4.0),
            (", ", 0.0),
            ("3", -2.0),
            ("]}", 0.0),
        ],
    );

    // Containers hold no score of their own, so this is how a caller asks how
    // confident the model was about an object as a whole.
    let overall = confidence.min().expect("has scalars");
    assert!((overall - (-4.0f64).exp()).abs() < 1e-15);
}

#[test]
fn min_of_a_container_with_no_scalars_is_none() {
    let confidence = score(
        r#"{"empty": {}, "also": []}"#,
        &[(r#"{"empty": {}, "also": []}"#, -0.1)],
    );
    assert_eq!(confidence.min(), None);

    match &confidence {
        Confidence::Object(fields) => {
            assert_eq!(fields["empty"].min(), None);
            assert_eq!(fields["also"].min(), None);
        }
        other => panic!("expected an object, got {other:?}"),
    }
}

#[test]
fn min_of_a_bare_score_is_itself() {
    assert_eq!(Confidence::Score(0.25).min(), Some(0.25));
}

// --- flatten -------------------------------------------------------------

#[test]
fn flatten_addresses_every_score_by_path() {
    let confidence = score(
        r#"{"a": [1, {"b": 2}]}"#,
        &[(r#"{"a": [1, {"b": 2}]}"#, -0.5)],
    );

    let flat = confidence.flatten();
    let paths: Vec<String> = flat
        .iter()
        .map(|(path, _)| {
            path.iter()
                .map(PathSegment::to_string)
                .collect::<Vec<_>>()
                .join("/")
        })
        .collect();

    assert_eq!(paths, vec!["a/0", "a/1/b"]);
    assert!(flat.iter().all(|(_, score)| *score == (-0.5f64).exp()));
}

#[test]
fn a_key_holding_path_characters_stays_one_segment() {
    // The Python suite checks the same thing: paths are structural, so a key
    // containing a separator does not need escaping.
    let confidence = score(r#"{"a/b": 1}"#, &[(r#"{"a/b": 1}"#, -0.5)]);
    let flat = confidence.flatten();

    assert_eq!(flat.len(), 1);
    assert_eq!(flat[0].0, vec![PathSegment::Key("a/b".to_string())]);
}

// --- Serialization -------------------------------------------------------

#[test]
fn a_twin_serialises_to_the_shape_of_the_document() {
    let confidence = score(r#"{"a": 1, "b": [2]}"#, &[(r#"{"a": 1, "b": [2]}"#, 0.0)]);
    // Untagged, so the twin round-trips to JSON that looks like the document it
    // mirrors -- which is what makes it printable next to the model's output.
    assert_eq!(
        serde_json::to_string(&confidence).unwrap(),
        r#"{"a":1.0,"b":[1.0]}"#
    );
}

#[test]
fn serialisation_preserves_the_documents_key_order() {
    let json = r#"{"zebra": 1, "apple": 2}"#;
    let confidence = score(json, &[(json, 0.0)]);
    assert_eq!(
        serde_json::to_string(&confidence).unwrap(),
        r#"{"zebra":1.0,"apple":1.0}"#
    );
}

// --- ChatCompletion construction ----------------------------------------

const RESPONSE: &str = r#"{
  "id": "chatcmpl-1",
  "model": "gpt-4o",
  "choices": [{
    "index": 0,
    "finish_reason": "stop",
    "message": {"role": "assistant", "content": "{\"a\": 1}"},
    "logprobs": {"content": [
      {"token": "{\"a\": 1}", "bytes": [123, 34, 97, 34, 58, 32, 49, 125], "logprob": -0.5, "top_logprobs": []}
    ]}
  }]
}"#;

#[test]
fn a_response_parses_from_a_string() {
    let response: ChatCompletion = RESPONSE.parse().expect("parses");
    let confidence = ConfidenceScorer::new()
        .score_chat_completion(&response)
        .expect("scores");
    assert_eq!(confidence.min(), Some((-0.5f64).exp()));
}

#[test]
fn a_response_converts_from_a_parsed_value() {
    let value: serde_json::Value = serde_json::from_str(RESPONSE).unwrap();
    let response = ChatCompletion::try_from(value).expect("converts");
    assert_eq!(response.choices.len(), 1);
}

#[test]
fn unknown_provider_fields_are_ignored_not_rejected() {
    // deny_unknown_fields is deliberately not set: providers add fields freely,
    // and the response above already carries several the structs do not name.
    let response: ChatCompletion = r#"{"choices": [], "usage": {"total_tokens": 7},
        "system_fingerprint": "fp_1", "service_tier": "default"}"#
        .parse()
        .expect("parses despite unknown fields");
    assert!(response.choices.is_empty());
}

#[test]
fn a_value_of_the_wrong_shape_is_refused_rather_than_defaulted() {
    // TryFrom, not From: silently producing an empty ChatCompletion would turn
    // a caller's mistake into "chat completion contains no choices".
    let value = serde_json::json!({"choices": "not a list"});
    assert!(ChatCompletion::try_from(value).is_err());
}

#[test]
fn a_token_byte_outside_the_valid_range_is_refused_by_deserialisation() {
    // 27 lines of hand-written checking in the Python adapter; here it is the
    // type `Option<Vec<u8>>` and serde does it.
    for bad in ["-1", "256", "1.5", "\"7\""] {
        let raw = format!(
            r#"{{"choices": [{{"message": {{"content": "1"}},
               "logprobs": {{"content": [{{"token": "1", "bytes": [{bad}], "logprob": 0.0}}]}}}}]}}"#
        );
        assert!(
            raw.parse::<ChatCompletion>().is_err(),
            "byte {bad} should have been refused"
        );
    }
}

#[test]
fn required_token_fields_are_not_silently_defaulted() {
    for (field, entry) in [
        ("token", r#"{"bytes":[49],"logprob":-0.5}"#),
        ("logprob", r#"{"token":"1","bytes":[49]}"#),
    ] {
        let raw = format!(
            r#"{{"choices":[{{"message":{{"content":"1"}},"logprobs":{{"content":[{entry}]}}}}]}}"#
        );
        assert!(
            raw.parse::<ChatCompletion>().is_err(),
            "missing {field} must be a malformed response, not a default value"
        );
    }
}

// --- Errors --------------------------------------------------------------

#[test]
fn errors_are_matchable_rather_than_only_printable() {
    // The point of the enum: `except ValueError` cannot tell these apart.
    let scorer = ConfidenceScorer::new();

    let error = scorer
        .score("{oops}", &[Token::new("{oops}", -0.1)])
        .unwrap_err();
    assert!(matches!(error, Error::InvalidJson { .. }));

    let error = scorer.score("1", &[Token::new("1", 0.5)]).unwrap_err();
    assert!(matches!(error, Error::PositiveLogprob { largest } if largest == 0.5));

    let error = scorer.score("1", &[Token::new("1", f64::NAN)]).unwrap_err();
    assert!(matches!(error, Error::NaNLogprob));

    let error = scorer.score("12", &[Token::new("1", -0.1)]).unwrap_err();
    assert!(matches!(error, Error::TokensDoNotReconstruct { .. }));
}

#[test]
fn negative_infinite_logprobs_score_as_zero() {
    for scorer in [Scorer::GeometricMean, Scorer::Minimum] {
        let confidence = ConfidenceScorer::with_scorer(scorer)
            .score("1", &[Token::new("1", f64::NEG_INFINITY)])
            .unwrap();
        assert_eq!(confidence, Confidence::Score(0.0));
    }
}

#[test]
fn finite_logprob_sum_overflow_scores_as_zero() {
    let confidence = ConfidenceScorer::new()
        .score(
            "12",
            &[Token::new("1", -f64::MAX), Token::new("2", -f64::MAX)],
        )
        .unwrap();

    assert_eq!(confidence, Confidence::Score(0.0));
}

#[test]
fn unpaired_surrogate_keys_are_rejected_instead_of_merged() {
    let json = r#"{"\ud800": 1, "\ud801": 2}"#;
    let error = ConfidenceScorer::new()
        .score(json, &[Token::new(json, -0.1)])
        .unwrap_err();

    assert!(matches!(error, Error::InvalidJson { .. }));
    assert!(error.to_string().contains("unpaired Unicode surrogate"));
}

#[test]
fn a_valid_surrogate_pair_in_a_key_is_decoded() {
    let json = r#"{"\ud83c\udf89": 1}"#;
    let confidence = ConfidenceScorer::new()
        .score(json, &[Token::new(json, -0.1)])
        .unwrap();

    let Confidence::Object(fields) = confidence else {
        panic!("object root expected");
    };
    assert_eq!(
        fields.keys().map(String::as_str).collect::<Vec<_>>(),
        ["🎉"]
    );
}

#[test]
fn errors_implement_the_standard_error_trait() {
    fn takes_std_error(_: &dyn std::error::Error) {}
    let error = ConfidenceScorer::new()
        .score("{oops}", &[Token::new("{oops}", -0.1)])
        .unwrap_err();
    takes_std_error(&error);
    assert!(error.to_string().contains("Invalid JSON string"));
}

#[test]
fn a_misalignment_says_where_not_just_how_long() {
    // Same length, different text: lengths describe nothing, so the message has
    // to name the first difference.
    let error = ConfidenceScorer::new()
        .score(r#"{"a": 1}"#, &[Token::new(r#"{"b": 1}"#, -0.1)])
        .unwrap_err();
    let message = error.to_string();
    assert!(message.contains("first differ at byte 2"), "{message}");
}

#[test]
fn trimmed_json_whitespace_uses_original_tokens_and_probabilities() {
    for content in [
        r#""people""#,
        "123",
        "true",
        "null",
        "[1,2]",
        r#"{"label":"東京🎉"}"#,
    ] {
        for with_bytes in [false, true] {
            let raw = format!(" \t{content}");
            let mut entries = vec![
                serde_json::json!({"token": " ", "logprob": -9.0}),
                serde_json::json!({"token": raw, "logprob": -0.2}),
                serde_json::json!({"token": "<|eot_id|>", "logprob": -9.0}),
            ];
            if with_bytes {
                for entry in &mut entries {
                    entry["bytes"] = serde_json::json!(entry["token"].as_str().unwrap().as_bytes());
                    entry["token"] = serde_json::json!("not authoritative");
                }
            }
            let response = ChatCompletion::try_from(serde_json::json!({"choices": [{
                "message": {"content": content}, "logprobs": {"content": entries}
            }]}))
            .unwrap();
            let expected = score(&raw, &[(&raw, -0.2)]);
            let actual = ConfidenceScorer::new()
                .score_chat_completion(&response)
                .unwrap();
            assert_eq!(
                serde_json::to_value(actual).unwrap(),
                serde_json::to_value(expected).unwrap()
            );
        }
    }
}

#[test]
fn trimmed_whitespace_and_split_utf8_preserve_shared_end_token_probability() {
    let response = ChatCompletion::try_from(serde_json::json!({"choices": [{
        "message": {"content": "\"é\""},
        "logprobs": {"content": [
            {"token": "�", "bytes": [32, 34, 195], "logprob": -0.1},
            {"token": "�", "bytes": [169, 34, 60, 101, 111, 116, 62], "logprob": -0.3}
        ]}
    }]}))
    .unwrap();
    assert!(
        (ConfidenceScorer::new()
            .score_chat_completion(&response)
            .unwrap()
            .min()
            .unwrap()
            - (-0.2_f64).exp())
        .abs()
            < 1e-12
    );
}
