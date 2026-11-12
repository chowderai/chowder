//! Real BPE boundaries, including split UTF-8, without a tokenizer or model dependency.
//!
//! Preserves the original Python real-tokenization suite's shape, probability,
//! byte-authority and independent-recomputation invariants over the frozen corpus.

use serde::Deserialize;
use serde_json::{json, Value};

use super::ordered_json::OrderedValue;
use super::{ChatCompletion, Confidence, ConfidenceScorer, PathSegment};

fn assert_shape(document: &OrderedValue, confidence: &Confidence) {
    match (document, confidence) {
        (OrderedValue::Object(expected), Confidence::Object(actual)) => {
            assert_eq!(
                expected.keys().collect::<Vec<_>>(),
                actual.keys().collect::<Vec<_>>()
            );
            for (key, value) in expected {
                assert_shape(value, &actual[key]);
            }
        }
        (OrderedValue::Array(expected), Confidence::Array(actual)) => {
            assert_eq!(expected.len(), actual.len());
            for (value, score) in expected.iter().zip(actual) {
                assert_shape(value, score);
            }
        }
        (value, Confidence::Score(score)) if value.is_scalar() => {
            assert!(
                *score > 0.0 && *score <= 1.0,
                "invalid probability: {score}"
            );
        }
        _ => panic!("confidence does not mirror the document"),
    }
}

#[test]
fn real_bpe_fixtures_preserve_shape_and_independently_recomputed_scores() {
    let corpus = include_str!("../../../../tests/data/confidence/real_tokenizations.jsonl");
    let mut fixtures = 0;
    let mut recomputed = 0;
    let mut split_utf8 = false;
    for line in corpus.lines().filter(|line| !line.trim().is_empty()) {
        let case: Value = serde_json::from_str(line).unwrap();
        let content = case["content"].as_str().unwrap();
        let entries = case["tokens"].as_array().unwrap();
        let joined_text: String = entries
            .iter()
            .map(|entry| entry["token"].as_str().unwrap())
            .collect();
        split_utf8 |= joined_text != content;
        let body = json!({"choices": [{
            "message": {"content": content},
            "logprobs": {"content": entries},
        }]});
        let response = ChatCompletion::deserialize(&body).unwrap();
        let confidence = ConfidenceScorer::new()
            .score_chat_completion(&response)
            .unwrap();
        let document: Value = serde_json::from_str(content).unwrap();
        let ordered: OrderedValue = serde_json::from_str(content).unwrap();
        assert_shape(&ordered, &confidence);

        // Locate uniquely spelled scalar literals with plain string search, not
        // the scorer's JSON scanner. Token bounds are independently counted from
        // the reported bytes so split characters cannot shift later values.
        let mut offset = 0;
        let starts: Vec<usize> = entries
            .iter()
            .map(|entry| {
                let start = offset;
                offset += entry["bytes"].as_array().unwrap().len();
                start
            })
            .collect();
        assert_eq!(offset, content.len());
        for (path, score) in confidence.flatten() {
            let value = path.iter().fold(&document, |node, segment| match segment {
                PathSegment::Key(key) => &node[key],
                PathSegment::Index(index) => &node[*index],
            });
            let literal = serde_json::to_string(value).unwrap();
            let mut positions = content.match_indices(&literal);
            let Some((start, _)) = positions.next() else {
                continue;
            };
            if positions.next().is_some() {
                continue;
            }
            let first = starts.iter().rposition(|offset| *offset <= start).unwrap();
            let last = starts
                .iter()
                .rposition(|offset| *offset < start + literal.len())
                .unwrap();
            let logprobs = &entries[first..=last];
            let expected = (logprobs
                .iter()
                .map(|entry| entry["logprob"].as_f64().unwrap())
                .sum::<f64>()
                / logprobs.len() as f64)
                .exp();
            assert!(
                (score - expected).abs() <= 1e-12,
                "{}: {path:?}",
                case["name"]
            );
            recomputed += 1;
        }
        fixtures += 1;
    }
    assert_eq!(
        fixtures, 64,
        "retain the complete frozen tokenization corpus"
    );
    assert!(
        split_utf8,
        "the corpus must exercise byte authority over lossy token text"
    );
    assert!(
        recomputed > 100,
        "only {recomputed} independently recomputed scalar values"
    );
}
