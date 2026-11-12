//! Parity against captured provider tokenizations and log probabilities in
//! `tests/data/confidence/`, using scores recorded from the original implementation.

use std::collections::BTreeMap;
use std::path::PathBuf;

use super::{ChatCompletion, Confidence, ConfidenceScorer};
use serde_json::Value;

fn data_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/confidence")
        .join(name)
}

fn load(name: &str) -> Vec<Value> {
    let raw = std::fs::read_to_string(data_path(name))
        .unwrap_or_else(|err| panic!("reading {name}: {err}"));
    raw.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("fixture line is valid JSON"))
        .collect()
}

/// A confidence twin as `path -> probability`, matching the Python test helper.
fn flatten(value: &Confidence) -> BTreeMap<String, f64> {
    value
        .flatten()
        .into_iter()
        .map(|(path, score)| {
            let joined = path
                .iter()
                .map(|segment| segment.to_string())
                .collect::<Vec<_>>()
                .join("\u{1f}");
            (joined, score)
        })
        .collect()
}

/// The same, for the `expected` blob, which is plain JSON numbers.
fn flatten_json(value: &Value) -> BTreeMap<String, f64> {
    let mut found = BTreeMap::new();
    fn walk(node: &Value, path: &mut Vec<String>, found: &mut BTreeMap<String, f64>) {
        match node {
            Value::Object(fields) => {
                for (key, child) in fields {
                    path.push(key.clone());
                    walk(child, path, found);
                    path.pop();
                }
            }
            Value::Array(items) => {
                for (index, child) in items.iter().enumerate() {
                    path.push(index.to_string());
                    walk(child, path, found);
                    path.pop();
                }
            }
            other => {
                found.insert(
                    path.join("\u{1f}"),
                    other.as_f64().expect("expected holds a number"),
                );
            }
        }
    }
    walk(value, &mut Vec::new(), &mut found);
    found
}

fn assert_close(name: &str, actual: &BTreeMap<String, f64>, expected: &BTreeMap<String, f64>) {
    assert_eq!(
        actual.keys().collect::<Vec<_>>(),
        expected.keys().collect::<Vec<_>>(),
        "{name}: scored a different set of paths"
    );
    for (path, want) in expected {
        let got = actual[path];
        let tolerance = want.abs() * 1e-12;
        assert!(
            (got - want).abs() <= tolerance,
            "{name} at {path:?}: got {got:.17e}, expected {want:.17e}"
        );
    }
}

#[test]
fn scores_match_the_python_package_on_captured_responses() {
    let fixtures = load("chat_completions.jsonl");
    assert!(!fixtures.is_empty(), "no captured responses");

    let scorer = ConfidenceScorer::new();
    for fixture in &fixtures {
        let name = fixture["name"].as_str().unwrap();
        let response: ChatCompletion = ChatCompletion::try_from(fixture["response"].clone())
            .unwrap_or_else(|err| panic!("{name}: deserialising response: {err}"));

        let confidence = scorer
            .score_chat_completion(&response)
            .unwrap_or_else(|err| panic!("{name}: scoring: {err}"));

        assert_close(
            name,
            &flatten(&confidence),
            &flatten_json(&fixture["expected"]),
        );
    }
}

#[test]
fn every_captured_response_deserialises() {
    // The typed structs replace the original's duck typing, so the risk this
    // guards is a provider field shape the derive rejects outright.
    for fixture in load("chat_completions.jsonl") {
        let name = fixture["name"].as_str().unwrap().to_string();
        ChatCompletion::try_from(fixture["response"].clone())
            .unwrap_or_else(|err| panic!("{name}: {err}"));
    }
}
