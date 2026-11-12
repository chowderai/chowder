//! A served route's model files, read and verified once when the server starts.
//!
//! A `vllm` endpoint's prompt lists render each row with the model's own chat template and count
//! tokens with its own tokenizer; a Boolean classifier route renders and tokenizes with its
//! classifier contract. The serving layer reads each of those files ONCE at startup, checks the
//! exact bytes it read against the endpoint's pinned SHA-256, and builds this snapshot from them.
//! Every request then uses only the snapshot: a file replaced on disk after startup changes
//! nothing until the server restarts with new pins, so the rendering, the tokenizer and the
//! hashes that vouch for them always describe the same bytes.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyAny;
use serde_json::Value;
use tokenizers::Tokenizer;

use super::classifier::BooleanClassifier;
use super::prompt_lists::ChatTemplate;

/// The parsed model files of one served route (see the module docs).
#[pyclass(frozen, module = "chowder._native")]
pub(crate) struct ServedModelFiles {
    /// The model's tokenizer and the SHA-256 of the bytes it was built from (the list batchers'
    /// identity for it).
    pub(crate) tokenizer: Option<(Arc<Tokenizer>, String)>,
    pub(crate) template: Option<Arc<ChatTemplate>>,
    pub(crate) classifier: Option<Arc<BooleanClassifier>>,
}

impl std::fmt::Debug for ServedModelFiles {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ServedModelFiles")
            .field("tokenizer", &self.tokenizer.as_ref().map(|(_, key)| key))
            .field("template", &self.template.is_some())
            .field("classifier", &self.classifier)
            .finish()
    }
}

/// The chat template a route's files describe: the template file's text, or, when the template
/// file IS a `tokenizer_config.json`, its `chat_template` (the default of a named list). The
/// config, when given, supplies the special tokens. Mirrors [`ChatTemplate::load`] over bytes
/// already read.
pub(crate) fn chat_template_from_files(
    template: &str,
    template_is_config: bool,
    config: Option<&str>,
) -> Result<ChatTemplate, String> {
    let parse = |text: &str, what: &str| {
        serde_json::from_str::<Value>(text).map_err(|e| format!("parsing {what}: {e}"))
    };
    if template_is_config {
        let config = parse(template, "tokenizer_config.json")?;
        let source = match config.get("chat_template") {
            Some(Value::String(source)) => source.clone(),
            Some(Value::Array(named)) => named
                .iter()
                .find(|t| t.get("name").and_then(Value::as_str) == Some("default"))
                .and_then(|t| t.get("template"))
                .and_then(Value::as_str)
                .ok_or("tokenizer_config.json has no default chat template")?
                .to_string(),
            _ => return Err("tokenizer_config.json has no chat_template".into()),
        };
        return ChatTemplate::from_source(source, Some(&config));
    }
    let config = config
        .map(|text| parse(text, "tokenizer_config.json"))
        .transpose()?;
    ChatTemplate::from_source(template.to_string(), config.as_ref())
}

#[pymethods]
impl ServedModelFiles {
    /// Build the snapshot from bytes the caller has read and verified. `tokenizer_sha256` is the
    /// pin `tokenizer` was checked against; `classifier_contract` is a classifier contract (the
    /// keys of `chowder.classifier.*`, plus `key`, the contract file's SHA-256).
    #[new]
    #[pyo3(signature = (
        *, tokenizer=None, tokenizer_sha256=None, chat_template=None, template_is_config=false,
        tokenizer_config=None, classifier_contract=None
    ))]
    fn new(
        py: Python<'_>,
        tokenizer: Option<Vec<u8>>,
        tokenizer_sha256: Option<String>,
        chat_template: Option<String>,
        template_is_config: bool,
        tokenizer_config: Option<String>,
        classifier_contract: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let invalid = pyo3::exceptions::PyValueError::new_err;
        let classifier = match classifier_contract {
            Some(contract) => super::runtime::classifier_from_py(&contract)?,
            None => None,
        };
        let built = py.detach(|| -> Result<_, String> {
            let tokenizer = match (tokenizer, tokenizer_sha256) {
                (Some(bytes), Some(key)) => Some((
                    Arc::new(
                        Tokenizer::from_bytes(&bytes)
                            .map_err(|e| format!("loading the tokenizer: {e}"))?,
                    ),
                    key,
                )),
                (None, None) => None,
                _ => return Err("a tokenizer needs its bytes and their SHA-256".into()),
            };
            let template = chat_template
                .map(|source| {
                    chat_template_from_files(
                        &source,
                        template_is_config,
                        tokenizer_config.as_deref(),
                    )
                })
                .transpose()?
                .map(Arc::new);
            Ok((tokenizer, template))
        });
        let (tokenizer, template) = built.map_err(invalid)?;
        Ok(Self {
            tokenizer,
            template,
            classifier,
        })
    }

    /// Whether this route classifies (a classifier contract) rather than generates.
    #[getter]
    fn classifies(&self) -> bool {
        self.classifier.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_config_file_template_is_its_chat_template_and_supplies_special_tokens() {
        let config = json!({"chat_template": "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}", "bos_token": "<s>"}).to_string();
        let from_config = chat_template_from_files(&config, true, None).unwrap();
        assert_eq!(from_config.render("hi").unwrap(), "<s>hi");
        let separate = chat_template_from_files(
            "{{ bos_token }}[{% for m in messages %}{{ m.content }}{% endfor %}]",
            false,
            Some(&config),
        )
        .unwrap();
        assert_eq!(separate.render("hi").unwrap(), "<s>[hi]");
    }

    #[test]
    fn a_config_without_a_template_is_refused() {
        let error = chat_template_from_files("{}", true, None).err().unwrap();
        assert!(error.contains("no chat_template"), "{error}");
    }
}
