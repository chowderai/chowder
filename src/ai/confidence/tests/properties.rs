//! Property tests, standing in for the Hypothesis tests in the Python suite.
//!
//! Documents are composed as text rather than serialized from a map, so the
//! strategies can exercise repeated keys before parsing resolves them.
//!
//! A test-local insertion-ordered JSON oracle resolves duplicate keys the
//! same way `json.loads` does -- last value wins, at the first occurrence's
//! position -- so "the twin has the shape the parsed document has" is a property
//! that pins the behaviour the Python suite tests against `json.loads`.

use super::ordered_json::OrderedValue as Value;
use super::{Confidence, ConfidenceScorer, Scorer, Token};
use proptest::prelude::*;

// --- Strategies ----------------------------------------------------------

/// Scalars worth keeping in the mix: three of these do not survive a
/// parse/serialise round trip, which is what values are located without.
/// Everything stays ASCII so that chunking by byte is chunking by character;
/// multi-byte handling is covered by tests/data/confidence/scoring_cases.jsonl and the real
/// provider fixtures instead.
fn scalar_text() -> impl Strategy<Value = String> {
    prop_oneof![
        Just("1".to_string()),
        Just("-0.0".to_string()),
        Just("2.5".to_string()),
        Just("1e3".to_string()),
        Just("0".to_string()),
        Just("\"\"".to_string()),
        Just("\"x\"".to_string()),
        Just("\"\\u0041\"".to_string()),
        Just("true".to_string()),
        Just("false".to_string()),
        Just("null".to_string()),
        (100000i64..999999i64).prop_map(|n| n.to_string()),
        "[a-j]{5,9}".prop_map(|text| format!("\"{text}\"")),
    ]
}

/// A tiny key alphabet, so a repeat is a repeat of something already present
/// rather than a rare coincidence. The empty key is legal JSON and included.
fn key_text() -> impl Strategy<Value = String> {
    prop_oneof![
        Just("\"a\"".to_string()),
        Just("\"b\"".to_string()),
        Just("\"c\"".to_string()),
        Just("\"\"".to_string()),
    ]
}

fn value_text() -> impl Strategy<Value = String> {
    scalar_text().prop_recursive(3, 12, 3, |inner| {
        prop_oneof![
            prop::collection::vec(inner.clone(), 0..3)
                .prop_map(|items| format!("[{}]", items.join(", "))),
            prop::collection::vec((key_text(), inner), 1..3).prop_map(|pairs| {
                let body: Vec<String> = pairs
                    .into_iter()
                    .map(|(key, value)| format!("{key}: {value}"))
                    .collect();
                format!("{{{}}}", body.join(", "))
            }),
        ]
    })
}

/// Object text in which some key is written twice, guaranteed rather than left
/// to chance, with independently drawn values so it is observable which
/// occurrence the score came from.
fn document_with_repeated_key() -> impl Strategy<Value = String> {
    (
        prop::collection::vec((key_text(), value_text()), 1..3),
        value_text(),
        0usize..4,
    )
        .prop_map(|(pairs, extra, at)| {
            let mut all = pairs.clone();
            let repeat = (pairs[0].0.clone(), extra);
            all.insert(at.min(all.len()), repeat);
            let body: Vec<String> = all
                .into_iter()
                .map(|(key, value)| format!("{key}: {value}"))
                .collect();
            format!("{{{}}}", body.join(", "))
        })
}

// --- Helpers -------------------------------------------------------------

fn tokenize(document: &str, stride: usize) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut start = 0;
    while start < document.len() {
        let mut end = (start + stride).min(document.len());
        while !document.is_char_boundary(end) {
            end += 1;
        }
        pieces.push(&document[start..end]);
        start = end;
    }
    if pieces.is_empty() {
        pieces.push("");
    }
    pieces
}

fn score_with(document: &str, stride: usize, logprob: f64, scorer: Scorer) -> Confidence {
    let pieces = tokenize(document, stride);
    let tokens: Vec<Token<'_>> = pieces
        .iter()
        .map(|piece| Token::new(piece, logprob))
        .collect();
    ConfidenceScorer::with_scorer(scorer)
        .score(document, &tokens)
        .unwrap_or_else(|err| panic!("scoring {document:?}: {err}"))
}

/// Whether the twin has exactly the shape of the parsed document: same keys in
/// the same order, same lengths, a score wherever there was a scalar.
fn mirrors(confidence: &Confidence, parsed: &Value, path: &str) -> Result<(), String> {
    match (confidence, parsed) {
        (Confidence::Object(got), Value::Object(want)) => {
            let got_keys: Vec<&String> = got.keys().collect();
            let want_keys: Vec<&String> = want.keys().collect();
            if got_keys != want_keys {
                return Err(format!(
                    "{path}: keys {got_keys:?} do not mirror {want_keys:?}"
                ));
            }
            for (key, value) in want {
                mirrors(&got[key], value, &format!("{path}.{key}"))?;
            }
            Ok(())
        }
        (Confidence::Array(got), Value::Array(want)) => {
            if got.len() != want.len() {
                return Err(format!("{path}: length {} vs {}", got.len(), want.len()));
            }
            for (index, (g, w)) in got.iter().zip(want).enumerate() {
                mirrors(g, w, &format!("{path}[{index}]"))?;
            }
            Ok(())
        }
        (Confidence::Score(_), value) if value.is_scalar() => Ok(()),
        _ => Err(format!("{path}: shape mismatch")),
    }
}

fn scores(confidence: &Confidence) -> Vec<f64> {
    confidence.flatten().into_iter().map(|(_, s)| s).collect()
}

// --- Properties ----------------------------------------------------------

proptest! {
    /// The twin mirrors the document as the parser reads it -- including which
    /// occurrence of a repeated key survives, and where it sits.
    #[test]
    fn twin_mirrors_the_parsed_document(
        document in prop_oneof![value_text(), document_with_repeated_key()],
        stride in 1usize..7,
    ) {
        let parsed: Value = serde_json::from_str(&document)
            .expect("the strategy only builds valid JSON");
        let confidence = score_with(&document, stride, -0.5, Scorer::GeometricMean);
        prop_assert!(mirrors(&confidence, &parsed, "<root>").is_ok(),
            "{}", mirrors(&confidence, &parsed, "<root>").unwrap_err());
    }

    /// Every score is a probability. Nothing may exceed 1.0, which is what a
    /// caller comparing against a threshold depends on.
    #[test]
    fn every_score_is_a_probability(
        document in value_text(),
        stride in 1usize..7,
        logprob in -20.0f64..=0.0,
    ) {
        for scorer in [Scorer::GeometricMean, Scorer::Minimum] {
            let confidence = score_with(&document, stride, logprob, scorer);
            for score in scores(&confidence) {
                prop_assert!((0.0..=1.0).contains(&score), "score {score} out of range");
            }
        }
    }

    /// With every token equally likely, every value scores exp(logprob) no
    /// matter how the document was split. This is the sharpest statement of
    /// "tokenisation does not leak into the answer": any off-by-one in the
    /// token-boundary lookup would still land on a token, but a wrong *count*
    /// of tokens cannot change a mean of identical values, so the property that
    /// actually bites is combined with the mirror check above.
    #[test]
    fn uniform_logprobs_make_tokenisation_irrelevant(
        document in value_text(),
        stride_a in 1usize..7,
        stride_b in 1usize..7,
        logprob in -8.0f64..=0.0,
    ) {
        let expected = logprob.exp();
        for stride in [stride_a, stride_b] {
            for scorer in [Scorer::GeometricMean, Scorer::Minimum] {
                let confidence = score_with(&document, stride, logprob, scorer);
                for score in scores(&confidence) {
                    prop_assert!((score - expected).abs() <= expected.abs() * 1e-12,
                        "stride {stride}: got {score:.17e}, expected {expected:.17e}");
                }
            }
        }
    }

    /// Formatting does not change which values get scored. Values are located
    /// by parse position rather than by matching their text.
    ///
    /// Note what is deliberately not claimed: that the numbers are bit
    /// identical. Whitespace changes how many tokens cover a value, and a mean
    /// over a different count of identical log probabilities can land one ULP
    /// away -- `(n * l) / n` is not exactly `l` in binary floating point. The
    /// scores agree to 1e-12, which is asserted below; demanding more would be
    /// asserting something neither implementation promises.
    #[test]
    fn formatting_does_not_change_which_values_are_scored(
        document in value_text(),
        logprob in -8.0f64..=0.0,
    ) {
        let parsed: Value = serde_json::from_str(&document).unwrap();
        let compact = serde_json::to_string(&parsed).unwrap();
        let pretty = serde_json::to_string_pretty(&parsed).unwrap();

        let from_compact = score_with(&compact, 3, logprob, Scorer::GeometricMean);
        let from_pretty = score_with(&pretty, 5, logprob, Scorer::GeometricMean);

        let paths = |c: &Confidence| -> Vec<String> {
            c.flatten()
                .into_iter()
                .map(|(path, _)| {
                    path.iter().map(|s| s.to_string()).collect::<Vec<_>>().join("/")
                })
                .collect()
        };
        prop_assert_eq!(paths(&from_compact), paths(&from_pretty));

        for (got, want) in scores(&from_compact).iter().zip(scores(&from_pretty)) {
            prop_assert!((got - want).abs() <= want.abs() * 1e-12,
                "{got:.17e} vs {want:.17e}");
        }
    }

    /// Whatever the tokenisation, scoring either succeeds or returns an error.
    /// It never panics and never leaves a value unscored.
    #[test]
    fn every_scalar_is_scored_exactly_once(
        document in prop_oneof![value_text(), document_with_repeated_key()],
        stride in 1usize..9,
    ) {
        let parsed: Value = serde_json::from_str(&document).unwrap();
        let confidence = score_with(&document, stride, -0.25, Scorer::GeometricMean);

        fn count(value: &Value) -> usize {
            match value {
                Value::Object(fields) => fields.values().map(count).sum(),
                Value::Array(items) => items.iter().map(count).sum(),
                _ => 1,
            }
        }
        prop_assert_eq!(scores(&confidence).len(), count(&parsed));
    }

    /// Trailing tokens beyond the document -- an end-of-turn marker, a newline --
    /// sit past every value and cannot change an answer.
    #[test]
    fn trailing_tokens_never_change_a_score(
        document in value_text(),
        stride in 1usize..7,
    ) {
        let plain = score_with(&document, stride, -0.5, Scorer::GeometricMean);

        let pieces = tokenize(&document, stride);
        let mut tokens: Vec<Token<'_>> = pieces
            .iter()
            .map(|piece| Token::new(piece, -0.5))
            .collect();
        // Wildly unlikely, so leaking one into the final value would show.
        tokens.push(Token::new("<|eot|>", -9999.0));
        tokens.push(Token::new("\n", -9999.0));

        let with_trailing = ConfidenceScorer::new().score(&document, &tokens).unwrap();
        prop_assert_eq!(scores(&plain), scores(&with_trailing));
    }
}
