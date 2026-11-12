//! The Boolean route's three-way classifier contract: prompt, token ids, request and readout.
//!
//! A Boolean classifier GGUF (`tools/convert_boolean_classifier.py`) carries its own serving
//! contract under `chowder.classifier.*`: the user-turn template, the checkpoint's Jinja chat
//! template and Hugging Face tokenizer, the label order with the output rows that hold the
//! classifier's weights, and the training length and truncation side. The model host reads those
//! keys when it pins the model (`chowder.llm.models.boolean.classifier_contract`) and hands them
//! here, so the prompt is rendered and tokenized exactly as the checkpoint was trained and the
//! request carries token ids, never text the server would re-tokenize.
//!
//! The model's output layer is zero except the three label rows, so llama.cpp's logits for those
//! tokens are the classifier's logits. The request restricts sampling to them (an equal
//! `logit_bias` on all three, then `top_k` 3 at temperature 1) and asks for post-sampling
//! probabilities, which are then exactly the softmax over the three. The shared bias cancels in
//! the softmax.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

use serde_json::{json, Value};
use tokenizers::Tokenizer;

use super::lists::{ListKind, ListSettings};
use super::parse::{BooleanConfidence, BooleanParsed, BOOLEAN_LABELS};
use super::prompt_lists::ChatTemplate;
use super::transport::InferenceCallError;
use crate::model_cache::{model_cache, ModelCache};

/// The contract version a classifier GGUF must declare.
pub(crate) const CLASSIFIER_CONTRACT: &str = "chowder-classifier-v1";
const DOCUMENT: &str = "{document}";
const PROPOSITION: &str = "{proposition}";
/// Equal on all three labels, far above every other (zero) logit: keeps exactly the labels.
const LABEL_BIAS: f64 = 100.0;

/// The fields of a classifier GGUF's `chowder.classifier.*` contract, as the host read them.
#[derive(Debug, Clone)]
pub(crate) struct ClassifierContract {
    /// A stable identity for the contract's bytes (the GGUF's content hash), so a classifier is
    /// built once per model rather than once per query.
    pub(crate) key: String,
    pub(crate) contract: String,
    pub(crate) labels: Vec<String>,
    pub(crate) label_token_ids: Vec<u32>,
    pub(crate) user_template: String,
    pub(crate) chat_template: String,
    pub(crate) hf_tokenizer: String,
    pub(crate) hf_tokenizer_config: Option<String>,
    pub(crate) max_prompt_tokens: usize,
    pub(crate) truncation: String,
}

/// A loaded classifier: everything needed to turn `(question, document)` into a request, and a
/// response into a [`BooleanParsed`].
pub(crate) struct BooleanClassifier {
    tokenizer: Tokenizer,
    template: ChatTemplate,
    user_template: String,
    label_token_ids: [u32; 3],
    max_prompt_tokens: usize,
}

impl std::fmt::Debug for BooleanClassifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BooleanClassifier")
            .field("label_token_ids", &self.label_token_ids)
            .field("max_prompt_tokens", &self.max_prompt_tokens)
            .finish_non_exhaustive()
    }
}

/// Cap on distinct cached classifiers (see `BooleanClassifier::shared`).
const MAX_CLASSIFIERS: usize = 4;

/// Process-scoped classifiers by contract key: count-bounded and single-flight (`model_cache`).
static CLASSIFIERS: LazyLock<ModelCache<BooleanClassifier>> =
    LazyLock::new(|| model_cache(MAX_CLASSIFIERS));

impl BooleanClassifier {
    /// Validate and load a contract. Errors name the field so a non-conforming GGUF is explained.
    pub(crate) fn new(contract: &ClassifierContract) -> Result<Self, String> {
        if contract.contract != CLASSIFIER_CONTRACT {
            return Err(format!(
                "classifier contract {:?} is not supported (expected {CLASSIFIER_CONTRACT:?})",
                contract.contract
            ));
        }
        if contract.labels != BOOLEAN_LABELS {
            return Err(format!(
                "classifier labels {:?} must be {BOOLEAN_LABELS:?}",
                contract.labels
            ));
        }
        let label_token_ids: [u32; 3] = contract
            .label_token_ids
            .clone()
            .try_into()
            .map_err(|ids| format!("classifier needs 3 label token ids, got {ids:?}"))?;
        if contract.truncation != "left" {
            return Err(format!(
                "classifier truncation {:?} is not supported (expected \"left\")",
                contract.truncation
            ));
        }
        if contract.max_prompt_tokens == 0 {
            return Err("classifier max_prompt_tokens must be positive".into());
        }
        if !contract.user_template.contains(DOCUMENT)
            || !contract.user_template.contains(PROPOSITION)
        {
            return Err(format!(
                "classifier user_template must contain {DOCUMENT} and {PROPOSITION}"
            ));
        }
        let tokenizer = Tokenizer::from_bytes(contract.hf_tokenizer.as_bytes())
            .map_err(|e| format!("classifier tokenizer: {e}"))?;
        let config = contract
            .hf_tokenizer_config
            .as_deref()
            .map(serde_json::from_str::<Value>)
            .transpose()
            .map_err(|e| format!("classifier tokenizer config: {e}"))?;
        let template = ChatTemplate::from_source(contract.chat_template.clone(), config.as_ref())?;
        Ok(Self {
            tokenizer,
            template,
            user_template: contract.user_template.clone(),
            label_token_ids,
            max_prompt_tokens: contract.max_prompt_tokens,
        })
    }

    /// The loaded classifier for `contract`, built once per contract key and shared. Count-bounded
    /// and single-flight through the shared `model_cache`, like the tokenizer cache: a session that
    /// loads successive model versions can't grow it without bound (each entry holds a full
    /// tokenizer), and concurrent first calls build it once. Realistic cardinality is 1, so the cap
    /// is a defensive ceiling; an evicted classifier is simply rebuilt on its next use.
    pub(crate) fn shared(contract: &ClassifierContract) -> Result<Arc<Self>, String> {
        CLASSIFIERS.get_or_insert_with(contract.key.as_str(), || Self::new(contract).map(Arc::new))
    }

    /// The user turn: the template with both placeholders replaced in ONE pass, so a document that
    /// itself contains `{proposition}` is left verbatim.
    pub(crate) fn user_turn(&self, question: &str, document: &str) -> String {
        let mut out = String::with_capacity(self.user_template.len() + document.len());
        let mut rest = self.user_template.as_str();
        while let Some(start) = rest.find('{') {
            out.push_str(&rest[..start]);
            let tail = &rest[start..];
            if let Some(after) = tail.strip_prefix(DOCUMENT) {
                out.push_str(document);
                rest = after;
            } else if let Some(after) = tail.strip_prefix(PROPOSITION) {
                out.push_str(question);
                rest = after;
            } else {
                out.push('{');
                rest = &tail[1..];
            }
        }
        out.push_str(rest);
        out
    }

    /// The prompt's token ids: the chat template's rendering of the user turn (generation prompt,
    /// thinking off), tokenized as the checkpoint's tokenizer does by default, then cut from the
    /// LEFT to `max_prompt_tokens` as in training, preferentially retaining the final proposition within that token budget.
    pub(crate) fn prompt_ids(&self, question: &str, document: &str) -> Result<Vec<u32>, String> {
        let prompt = self.template.render(&self.user_turn(question, document))?;
        let encoding = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| format!("tokenizing the prompt: {e}"))?;
        let ids = encoding.get_ids();
        let start = ids.len().saturating_sub(self.max_prompt_tokens);
        Ok(ids[start..].to_vec())
    }

    /// The llama-server `/completion` body for one prompt.
    pub(crate) fn request(&self, ids: &[u32]) -> Value {
        json!({
            "prompt": ids,
            "n_predict": 1,
            "n_probs": 3,
            "post_sampling_probs": true,
            "logit_bias": self.label_token_ids.iter().map(|id| json!([id, LABEL_BIAS])).collect::<Vec<_>>(),
            "samplers": ["top_k", "temperature"],
            "top_k": 3,
            "temperature": 1.0,
            "cache_prompt": false,
        })
    }

    /// Read a `/completion` response: the three label probabilities (renormalized over the
    /// labels), the most probable label as the answer (`unknown` → no answer), its probability as
    /// the confidence, and llama.cpp's timings.
    pub(crate) fn parse(&self, completion: &Value) -> BooleanParsed {
        let timings = completion.get("timings").filter(|t| t.is_object());
        let num = |key: &str| timings.and_then(|t| t.get(key)).and_then(Value::as_f64);
        let int = |key: &str| num(key).map(|v| v as i64);
        let mut parsed = BooleanParsed {
            prompt_n: int("prompt_n"),
            prompt_ms: num("prompt_ms"),
            predicted_n: int("predicted_n"),
            predicted_ms: num("predicted_ms"),
            ..BooleanParsed::null()
        };
        let top = completion
            .get("completion_probabilities")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("top_probs"))
            .and_then(Value::as_array);
        let Some(top) = top else {
            parsed.confidence =
                BooleanConfidence::failed("provider response omitted the label probabilities");
            return parsed;
        };
        let by_id: HashMap<u64, f64> = top
            .iter()
            .filter_map(|t| Some((t.get("id")?.as_u64()?, t.get("prob")?.as_f64()?)))
            .collect();
        let raw: Vec<f64> = self
            .label_token_ids
            .iter()
            .map(|id| by_id.get(&u64::from(*id)).copied().unwrap_or(0.0))
            .collect();
        read_out(parsed, [raw[0], raw[1], raw[2]])
    }

    /// The `/classify` body for prompts (token ids): the classifier's softmax over its classes.
    pub(crate) fn classify_request(model: &str, prompts: &[Vec<u32>]) -> Value {
        json!({
            "model": model,
            "input": prompts,
            "add_special_tokens": false,
            "use_activation": true,
        })
    }

    /// Read one `/classify` result strictly: its class probabilities in the contract's label
    /// order. Every check must pass or the row is an error, never a value:
    ///
    /// - `probs` holds exactly the contract's label count, each a finite number in `[0, 1]`
    ///   (nothing is filtered, so no entry can shift another into a different class);
    /// - `num_classes`, when present, is that count;
    /// - `label` is a string equal to the contract's label at the most probable position. A null
    ///   or missing label (a server with no label mapping) cannot vouch for the head.
    pub(crate) fn parse_classified(&self, item: &Value, prompt_tokens: usize) -> BooleanParsed {
        let parsed = BooleanParsed {
            prompt_n: i64::try_from(prompt_tokens).ok(),
            ..BooleanParsed::null()
        };
        match classified_probabilities(item) {
            Ok(probabilities) => read_out(parsed, probabilities),
            Err(reason) => BooleanParsed {
                confidence: BooleanConfidence::failed(format!("classify response {reason}")),
                ..parsed
            },
        }
    }
}

/// The class probabilities of one `/classify` item, validated against the contract's labels (see
/// [`BooleanClassifier::parse_classified`]), or why the item can't be trusted.
fn classified_probabilities(item: &Value) -> Result<[f64; 3], String> {
    let count = BOOLEAN_LABELS.len();
    let probs = item
        .get("probs")
        .and_then(Value::as_array)
        .ok_or("omitted the class probabilities")?;
    if probs.len() != count {
        return Err(format!(
            "has {} class probabilities, expected {count}",
            probs.len()
        ));
    }
    let mut values = [0.0; 3];
    for (index, (value, slot)) in probs.iter().zip(values.iter_mut()).enumerate() {
        *slot = value
            .as_f64()
            .filter(|p| p.is_finite() && (0.0..=1.0).contains(p))
            .ok_or_else(|| {
                format!("class probability {index} is {value}, not a number in [0, 1]")
            })?;
    }
    if let Some(classes) = item.get("num_classes") {
        if classes.as_u64() != Some(count as u64) {
            return Err(format!("declares num_classes {classes}, expected {count}"));
        }
    }
    // The contract's most probable label, by the same first-maximum rule `read_out` applies.
    let best = (1..count).fold(0, |best, i| if values[i] > values[best] { i } else { best });
    let expected = BOOLEAN_LABELS[best];
    match item.get("label") {
        Some(Value::String(label)) if label == expected => Ok(values),
        Some(Value::String(label)) => Err(format!(
            "labelled its most probable class {label:?}, where the classifier contract's label \
             order says {expected:?}"
        )),
        Some(other) => Err(format!(
            "gave the label {other}, so the head's label order can't be checked (expected \
             {expected:?})"
        )),
        None => Err(format!(
            "omitted the label, so the head's label order can't be checked (expected {expected:?})"
        )),
    }
}

/// The three label probabilities, renormalized over the labels, read as the route's answer: the
/// most probable label (`unknown` → no answer), its probability as the confidence, and all three.
fn read_out(mut parsed: BooleanParsed, raw: [f64; 3]) -> BooleanParsed {
    let total: f64 = raw.iter().sum();
    if !(total.is_finite() && total > 0.0) || raw.iter().any(|p| !p.is_finite() || *p < 0.0) {
        parsed.confidence =
            BooleanConfidence::failed("provider response carried no usable label probabilities");
        return parsed;
    }
    let probabilities = [raw[0] / total, raw[1] / total, raw[2] / total];
    // First maximum in label order, so a tie resolves deterministically.
    let label = (1..3).fold(0, |best, i| {
        if probabilities[i] > probabilities[best] {
            i
        } else {
            best
        }
    });
    parsed.answer = match label {
        0 => Some(true),
        1 => Some(false),
        _ => None,
    };
    parsed.raw_token = Some(BOOLEAN_LABELS[label].to_string());
    parsed.confidence = BooleanConfidence::scored(probabilities[label]);
    parsed.probabilities = Some(probabilities);
    parsed
}

/// One `/classify` row: its prompt's token ids.
pub(crate) type ClassifyRow = Vec<u32>;

/// Boolean rows as `/classify` lists of token ids. The response carries one result per input, by
/// index; each row's prompt tokens are its own id count (the provider reports only a total).
pub(crate) struct ClassifyList {
    model: String,
}

impl ListKind for ClassifyList {
    type Row = ClassifyRow;
    type Out = (Value, usize);
    const FACE: &'static str = "classify list";
    const PATH: &'static str = "/classify";

    fn new(settings: &ListSettings, _tokenizer: Option<Arc<Tokenizer>>) -> Result<Self, String> {
        Ok(Self {
            model: settings.model.clone(),
        })
    }

    fn payload(&self, rows: &[ClassifyRow]) -> Value {
        BooleanClassifier::classify_request(&self.model, rows)
    }

    fn outputs(
        &self,
        body: Value,
        rows: Vec<ClassifyRow>,
    ) -> Result<Vec<(Value, usize)>, InferenceCallError> {
        classified_items(&body, rows.len())
            .map(|items| items.into_iter().zip(rows.iter().map(Vec::len)).collect())
    }
}

/// The per-input results of a `/classify` response, in input order, or the call is untrusted.
pub(crate) fn classified_items(
    body: &Value,
    count: usize,
) -> Result<Vec<Value>, InferenceCallError> {
    let untrusted = |why: &str| InferenceCallError::Query(format!("classify response {why}"));
    let data = body
        .get("data")
        .and_then(Value::as_array)
        .ok_or_else(|| untrusted("has no data"))?;
    let mut items: Vec<Option<Value>> = vec![None; count];
    for item in data {
        let index = item
            .get("index")
            .and_then(Value::as_u64)
            .and_then(|i| usize::try_from(i).ok())
            .filter(|i| *i < count)
            .ok_or_else(|| untrusted("has a result without a valid index"))?;
        if items[index].replace(item.clone()).is_some() {
            return Err(untrusted("repeats an index"));
        }
    }
    items
        .into_iter()
        .map(|item| item.ok_or_else(|| untrusted("omits a result")))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // The tiny tokenizer: printable ASCII and "\n" densely (ids 0–95, as a real vocabulary is
    // dense), then the added tokens.
    const TRUE: u32 = 96;
    const FALSE: u32 = 97;
    const UNKNOWN: u32 = 98;
    const BOS: u32 = 99;
    const GEN: u32 = 100;

    #[test]
    fn a_classify_result_is_read_in_the_contracts_label_order() {
        let classifier = BooleanClassifier::new(&tiny_contract(64)).unwrap();
        let item =
            json!({"index": 0, "label": "unknown", "probs": [0.2, 0.1, 0.7], "num_classes": 3});
        let parsed = classifier.parse_classified(&item, 17);
        assert_eq!(parsed.answer, None);
        assert_eq!(parsed.raw_token.as_deref(), Some("unknown"));
        assert_eq!(parsed.prompt_n, Some(17));
        let p = parsed.probabilities.unwrap();
        assert!((p[2] - 0.7).abs() < 1e-12 && (p.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let sunny = json!({"index": 0, "label": "true", "probs": [0.8, 0.15, 0.05]});
        assert_eq!(classifier.parse_classified(&sunny, 1).answer, Some(true));
    }

    #[test]
    fn a_classify_result_the_contract_cannot_vouch_for_fails_its_row() {
        let classifier = BooleanClassifier::new(&tiny_contract(64)).unwrap();
        let failed = |item: Value| {
            let parsed = classifier.parse_classified(&item, 1);
            assert!(parsed.answer.is_none() && parsed.probabilities.is_none());
            match parsed.confidence {
                BooleanConfidence::Failed { error, .. } => error,
                other => panic!("expected a failure, got {other:?}"),
            }
        };
        let swapped = failed(json!({"label": "false", "probs": [0.8, 0.15, 0.05]}));
        assert!(swapped.contains("label"), "{swapped}");
        let two = failed(json!({"label": "true", "probs": [0.8, 0.2]}));
        assert!(two.contains("2 class probabilities"), "{two}");
        let none = failed(json!({"label": "true"}));
        assert!(none.contains("omitted"), "{none}");
        let negative = failed(json!({"label": "false", "probs": [-1.0, 0.5, 0.5]}));
        assert!(negative.contains("class probability 0"), "{negative}");
        let zero = failed(json!({"label": "true", "probs": [0.0, 0.0, 0.0]}));
        assert!(zero.contains("no usable"), "{zero}");
    }

    /// Review of #358: every way a `/classify` item can fail to vouch for the contract's head.
    fn classify_error(item: Value) -> String {
        let classifier = BooleanClassifier::new(&tiny_contract(64)).unwrap();
        let parsed = classifier.parse_classified(&item, 1);
        assert!(
            parsed.answer.is_none() && parsed.probabilities.is_none(),
            "accepted {item}: {parsed:?}"
        );
        match parsed.confidence {
            BooleanConfidence::Failed { error, .. } => error,
            other => panic!("expected a row error for {item}, got {other:?}"),
        }
    }

    #[test]
    fn a_null_or_missing_label_cannot_vouch_for_the_head() {
        let null = classify_error(json!({"label": null, "probs": [0.8, 0.15, 0.05]}));
        assert!(null.contains("label"), "{null}");
        let missing = classify_error(json!({"probs": [0.8, 0.15, 0.05]}));
        assert!(missing.contains("label"), "{missing}");
        let number = classify_error(json!({"label": 0, "probs": [0.8, 0.15, 0.05]}));
        assert!(number.contains("label"), "{number}");
        let wrong = classify_error(json!({"label": "unknown", "probs": [0.8, 0.15, 0.05]}));
        assert!(wrong.contains("label"), "{wrong}");
    }

    #[test]
    fn class_probabilities_are_never_filtered_into_new_positions() {
        let shifted = classify_error(
            json!({"label": "true", "probs": [null, 0.8, 0.15, 0.05], "num_classes": 4}),
        );
        assert!(shifted.contains("4 class probabilities"), "{shifted}");
        for (probs, why) in [
            (json!([null, 0.15, 0.05]), "probability 0"),
            (json!([0.8, "0.15", 0.05]), "probability 1"),
            (json!([0.8, 0.15, -0.05]), "probability 2"),
            (json!([1.5, 0.15, 0.05]), "probability 0"),
            (json!([0.8, 0.15]), "2 class probabilities"),
            (json!([0.8, 0.1, 0.05, 0.05]), "4 class probabilities"),
        ] {
            let error = classify_error(json!({"label": "true", "probs": probs}));
            assert!(error.contains(why), "{why}: {error}");
        }
    }

    #[test]
    fn num_classes_must_be_the_contracts_label_count() {
        let error =
            classify_error(json!({"label": "true", "probs": [0.8, 0.15, 0.05], "num_classes": 4}));
        assert!(error.contains("num_classes"), "{error}");
        let classifier = BooleanClassifier::new(&tiny_contract(64)).unwrap();
        let ok = json!({"label": "true", "probs": [0.8, 0.15, 0.05], "num_classes": 3});
        assert_eq!(classifier.parse_classified(&ok, 1).answer, Some(true));
    }

    #[test]
    fn classify_results_are_matched_by_index_and_must_be_complete() {
        let body = json!({"data": [
            {"index": 1, "label": "false", "probs": [0.1, 0.8, 0.1]},
            {"index": 0, "label": "true", "probs": [0.8, 0.1, 0.1]},
        ]});
        let items = classified_items(&body, 2).unwrap();
        assert_eq!(items[0]["label"], "true");
        assert_eq!(items[1]["label"], "false");
        for (body, count) in [
            (json!({"data": [{"index": 0, "probs": []}]}), 2),
            (json!({"data": [{"index": 0}, {"index": 0}]}), 2),
            (json!({"data": [{"index": 5}]}), 1),
            (json!({}), 1),
        ] {
            assert!(matches!(
                classified_items(&body, count),
                Err(InferenceCallError::Query(_))
            ));
        }
    }

    #[test]
    fn a_classify_list_sends_token_ids_and_reads_each_rows_count() {
        let settings = ListSettings {
            base_url: "http://unused".into(),
            model: "bitsy".into(),
            rows: 4,
            requests: 1,
            tokenizer_key: None,
        };
        let list = ClassifyList::new(&settings, None).unwrap();
        let rows = vec![vec![1, 2, 3], vec![4]];
        assert_eq!(
            list.payload(&rows),
            json!({"model": "bitsy", "input": [[1, 2, 3], [4]],
                   "add_special_tokens": false, "use_activation": true})
        );
        let body = json!({"data": [
            {"index": 0, "probs": [0.8, 0.1, 0.1]}, {"index": 1, "probs": [0.1, 0.8, 0.1]},
        ]});
        let outputs = list.outputs(body, rows).unwrap();
        assert_eq!(
            outputs.iter().map(|(_, n)| *n).collect::<Vec<_>>(),
            vec![3, 1]
        );
    }

    #[test]
    fn the_classifier_cache_is_bounded_and_reuses_a_loaded_contract() {
        // Review of #356: the map kept every model version's tokenizer forever.
        let first = BooleanClassifier::shared(&tiny_contract(64)).unwrap();
        let again = BooleanClassifier::shared(&tiny_contract(64)).unwrap();
        assert!(
            Arc::ptr_eq(&first, &again),
            "same contract key: built once, shared"
        );
        for version in 0..(MAX_CLASSIFIERS * 3) {
            let mut contract = tiny_contract(64);
            contract.key = format!("version-{version}");
            BooleanClassifier::shared(&contract).unwrap();
        }
        assert!(
            CLASSIFIERS.len() <= MAX_CLASSIFIERS,
            "{} classifiers cached, cap {MAX_CLASSIFIERS}",
            CLASSIFIERS.len()
        );
    }

    /// A tiny character tokenizer whose label words and chat markers are added tokens.
    pub(crate) fn tiny_contract(max_prompt_tokens: usize) -> ClassifierContract {
        ClassifierContract {
            key: format!("tiny-{max_prompt_tokens}"),
            contract: CLASSIFIER_CONTRACT.into(),
            labels: BOOLEAN_LABELS.iter().map(|s| s.to_string()).collect(),
            label_token_ids: vec![TRUE, FALSE, UNKNOWN],
            user_template: "D:{document}|P:{proposition}|A:".into(),
            chat_template: "<s>{% for m in messages %}{{ m.content }}{% endfor %}\
                            {% if add_generation_prompt %}<a>{% endif %}"
                .into(),
            hf_tokenizer: tiny_tokenizer_json(),
            hf_tokenizer_config: None,
            max_prompt_tokens,
            truncation: "left".into(),
        }
    }

    /// One dense remapped token id per printable ASCII character/newline, plus added tokens.
    fn tiny_tokenizer_json() -> String {
        json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": TRUE, "content": "true", "single_word": false, "lstrip": false,
                 "rstrip": false, "normalized": false, "special": false},
                {"id": FALSE, "content": "false", "single_word": false, "lstrip": false,
                 "rstrip": false, "normalized": false, "special": false},
                {"id": UNKNOWN, "content": "unknown", "single_word": false, "lstrip": false,
                 "rstrip": false, "normalized": false, "special": false},
                {"id": BOS, "content": "<s>", "single_word": false, "lstrip": false,
                 "rstrip": false, "normalized": false, "special": true},
                {"id": GEN, "content": "<a>", "single_word": false, "lstrip": false,
                 "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Split", "pattern": {"Regex": "(?s)."},
                              "behavior": "Isolated", "invert": false},
            "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": char_vocab(), "unk_token": "?"}
        })
        .to_string()
    }

    fn char_vocab() -> Value {
        let chars = (0x20u8..0x7f).map(char::from).chain(['\n']);
        Value::Object(
            chars
                .enumerate()
                .map(|(id, c)| (c.to_string(), json!(id)))
                .collect(),
        )
    }

    #[test]
    fn the_user_turn_substitutes_in_one_pass() {
        let c = BooleanClassifier::new(&tiny_contract(100)).unwrap();
        assert_eq!(
            c.user_turn("q?", "doc {proposition} {x}"),
            "D:doc {proposition} {x}|P:q?|A:"
        );
    }

    #[test]
    fn prompt_ids_render_the_template_and_cut_from_the_left() {
        let c = BooleanClassifier::new(&tiny_contract(100)).unwrap();
        let rendered = c.template.render(&c.user_turn("q", "ab")).unwrap();
        assert_eq!(rendered, "<s>D:ab|P:q|A:<a>");
        let ids = c.prompt_ids("q", "ab").unwrap();
        // "<s>" "D:ab|P:q|A:" "<a>" → the special tokens and one id per character.
        assert_eq!(ids.first(), Some(&BOS));
        assert_eq!(ids.last(), Some(&GEN));
        assert_eq!(ids.len(), 2 + "D:ab|P:q|A:".len());
        let short = BooleanClassifier::new(&tiny_contract(5)).unwrap();
        let cut = short.prompt_ids("q", "ab").unwrap();
        assert_eq!(
            cut,
            ids[ids.len() - 5..].to_vec(),
            "keeps the end: the proposition"
        );
    }

    #[test]
    fn the_request_restricts_sampling_to_the_three_labels() {
        let c = BooleanClassifier::new(&tiny_contract(100)).unwrap();
        let body = c.request(&[1, 2, 3]);
        assert_eq!(body["prompt"], json!([1, 2, 3]));
        assert_eq!(
            body["logit_bias"],
            json!([[TRUE, 100.0], [FALSE, 100.0], [UNKNOWN, 100.0]])
        );
        assert_eq!(body["top_k"], json!(3));
        assert_eq!(body["post_sampling_probs"], json!(true));
        assert_eq!(body["n_predict"], json!(1));
    }

    fn response(probs: &[(u32, f64)]) -> Value {
        json!({
            "completion_probabilities": [{"top_probs": probs.iter()
                .map(|(id, p)| json!({"id": id, "prob": p, "token": "x"})).collect::<Vec<_>>()}],
            "timings": {"prompt_n": 40, "prompt_ms": 12.5, "predicted_n": 1, "predicted_ms": 0.2}
        })
    }

    #[test]
    fn the_readout_is_the_most_probable_label() {
        let c = BooleanClassifier::new(&tiny_contract(100)).unwrap();
        let yes = c.parse(&response(&[(TRUE, 0.5), (FALSE, 0.25), (UNKNOWN, 0.25)]));
        assert_eq!(yes.answer, Some(true));
        assert_eq!(yes.confidence, BooleanConfidence::scored(0.5));
        assert_eq!(yes.probabilities, Some([0.5, 0.25, 0.25]));
        assert_eq!(yes.prompt_n, Some(40));
        assert!(yes.is_cacheable());

        // `unknown` is a complete result with no answer: SQL NULL.
        let unknown = c.parse(&response(&[(UNKNOWN, 0.5), (TRUE, 0.375), (FALSE, 0.125)]));
        assert_eq!(unknown.answer, None);
        assert_eq!(unknown.raw_token.as_deref(), Some("unknown"));
        assert_eq!(unknown.probabilities, Some([0.375, 0.125, 0.5]));
        assert!(unknown.is_cacheable());
    }

    #[test]
    fn probabilities_are_renormalized_over_the_labels() {
        let c = BooleanClassifier::new(&tiny_contract(100)).unwrap();
        let p = c
            .parse(&response(&[(TRUE, 0.2), (FALSE, 0.2), (7, 0.6)]))
            .probabilities
            .unwrap();
        assert!((p[0] - 0.5).abs() < 1e-12 && (p[1] - 0.5).abs() < 1e-12 && p[2] == 0.0);
    }

    #[test]
    fn a_response_without_label_probabilities_is_a_confidence_failure() {
        let c = BooleanClassifier::new(&tiny_contract(100)).unwrap();
        let missing = c.parse(&json!({"content": "true"}));
        assert_eq!(missing.answer, None);
        assert!(!missing.confidence.is_scored());
        assert!(!missing.is_cacheable());
        let zeros = c.parse(&response(&[(7, 1.0)]));
        assert!(!zeros.confidence.is_scored());
    }

    #[test]
    fn a_nonconforming_contract_is_explained() {
        let mut bad = tiny_contract(100);
        bad.labels = vec!["yes".into(), "no".into(), "maybe".into()];
        assert!(BooleanClassifier::new(&bad).unwrap_err().contains("labels"));
        let mut bad = tiny_contract(100);
        bad.contract = "other".into();
        assert!(BooleanClassifier::new(&bad)
            .unwrap_err()
            .contains("not supported"));
        let mut bad = tiny_contract(100);
        bad.user_template = "no placeholders".into();
        assert!(BooleanClassifier::new(&bad)
            .unwrap_err()
            .contains("user_template"));
    }
}
