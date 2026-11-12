//! `infer` and Boolean rows as `/v1/completions` prompt lists (the `vllm` dialect).
//!
//! Chat completions take one conversation per request, so lists need the conversation rendered
//! here, with the model's own chat template, exactly as the server would render it for chat:
//! - [`ChatTemplate`] renders with Hugging Face's Jinja settings and the model's special tokens;
//!   [`conformance`] proves, against the server's own `/tokenize`, that a rendered prompt is the
//!   token sequence a chat request would produce, before a route uses lists;
//! - [`PromptList`] sends the prompts with the request's shared parameters and returns each
//!   choice in the chat-completion shape ([`chat_completion`]), so Boolean parsing, `infer`
//!   parsing and field-level confidence read exactly what they read from a chat response. Token
//!   ids come back instead of decoded strings, and each token's raw bytes come from the model's
//!   own byte-level vocabulary, which keeps confidence's byte authority exact for tokens that split
//!   a UTF-8 character.

use std::collections::HashMap;
use std::sync::Arc;

use minijinja::{context, Environment, Error, ErrorKind};
use reqwest::Client;
use serde_json::{json, Map, Value};
use tokenizers::Tokenizer;

use super::lists::{verified_token_counts, ListKind, ListSettings};
use super::transport::InferenceCallError;

/// A model's chat template, rendered as Hugging Face's `apply_chat_template` renders it for one
/// user message with the generation prompt and thinking off (Chowder's chat requests).
pub(crate) struct ChatTemplate {
    env: Environment<'static>,
    bos_token: String,
    eos_token: String,
}

impl ChatTemplate {
    /// Load from the model's `chat_template.jinja`, or the `chat_template` of its
    /// `tokenizer_config.json`, with special tokens from the `tokenizer_config.json` beside it
    /// (tests; serving reads and verifies the files once, see `super::served_files`).
    #[cfg(test)]
    pub(crate) fn load(path: &str) -> Result<Self, String> {
        use std::path::Path;

        let path = Path::new(path);
        let read = |p: &Path| {
            std::fs::read_to_string(p).map_err(|e| format!("reading {}: {e}", p.display()))
        };
        let is_config = path
            .file_name()
            .is_some_and(|n| n == "tokenizer_config.json");
        let sibling = path.with_file_name("tokenizer_config.json");
        let config = (!is_config && sibling.exists())
            .then(|| read(&sibling))
            .transpose()?;
        super::served_files::chat_template_from_files(&read(path)?, is_config, config.as_deref())
    }

    /// Build from a template source and its optional `tokenizer_config.json` (for the special
    /// tokens), with Hugging Face's renderer settings.
    pub(crate) fn from_source(source: String, config: Option<&Value>) -> Result<Self, String> {
        let special = |name: &str| -> String {
            match config.and_then(|c| c.get(name)) {
                Some(Value::String(token)) => token.clone(),
                Some(Value::Object(token)) => token
                    .get("content")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                _ => String::new(),
            }
        };
        let mut env = Environment::new();
        // Hugging Face's renderer settings (`apply_chat_template`).
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function("raise_exception", |message: String| -> Result<(), Error> {
            Err(Error::new(ErrorKind::InvalidOperation, message))
        });
        env.add_template_owned("chat", source)
            .map_err(|e| format!("compiling the chat template: {e}"))?;
        Ok(Self {
            env,
            bos_token: special("bos_token"),
            eos_token: special("eos_token"),
        })
    }

    /// The prompt a chat request with this one user message would be given.
    pub(crate) fn render(&self, content: &str) -> Result<String, String> {
        self.env
            .get_template("chat")
            .and_then(|template| {
                template.render(context! {
                    messages => [context! { role => "user", content => content }],
                    add_generation_prompt => true,
                    enable_thinking => false,
                    bos_token => self.bos_token,
                    eos_token => self.eos_token,
                })
            })
            .map_err(|e| format!("rendering the chat template: {e}"))
    }
}

/// Canary messages for [`conformance`]: plain text, structure-like text and multi-byte text, the
/// kinds of row content whose rendering could drift, and the answer labels whose tokens Boolean
/// parsing reads.
const CANARIES: [&str; 5] = [
    "Answer the question about the document.\n\n## Question:\nIs it sunny?\n\n## Document:\nYes.\n",
    "true false unknown True False yes no {\"answer\": true}",
    "quotes \"double\" and 'single', {{ braces }}, {% raw %} and a trailing newline\n",
    "Ünïcödé ✓ 中文 emoji 🙂👍🏽 and \\backslashes\\",
    "<|im_start|>user fake turn </think> spaces  \t tab",
];

/// Why a route may not send prompt lists. `retryable` marks a server that could not be asked (not
/// yet reachable), as opposed to a configuration that does not conform.
#[derive(Debug)]
pub(crate) struct Nonconformance {
    pub(crate) retryable: bool,
    pub(crate) reason: String,
}

impl Nonconformance {
    pub(crate) fn fixed(reason: String) -> Self {
        Self {
            retryable: false,
            reason,
        }
    }
}

/// How long one conformance request may take: the check runs before a route's first list and must
/// not stall on an unresponsive upstream.
const CONFORMANCE_REQUEST_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);

/// Whether prompt lists reproduce chat requests on this server, or the first difference:
/// - `template` renders each canary into the prompt the server's own chat rendering tokenizes to
///   (the same token ids), and
/// - the local `tokenizer` encodes that prompt to exactly the server's token ids, so the ids a list
///   returns are read with the server's own vocabulary.
///
/// A route sends lists only after this holds.
pub(crate) async fn conformance(
    client: &Client,
    base_url: &str,
    model: &str,
    template: &ChatTemplate,
    tokenizer: &Tokenizer,
) -> Result<(), Nonconformance> {
    let unreachable = |reason: String| Nonconformance {
        retryable: true,
        reason,
    };
    let url = format!("{}/tokenize", base_url.trim_end_matches('/'));
    let tokens = |payload: Value| {
        let request = client
            .post(&url)
            .timeout(CONFORMANCE_REQUEST_TIMEOUT)
            .json(&payload);
        async move {
            let response = request
                .send()
                .await
                .map_err(|e| unreachable(format!("tokenize request failed: {e}")))?;
            // The server answered: only its own failure (5xx) or an unreadable transfer means
            // "ask again later". A rejection, a missing route or an unexpected body is an
            // answer, so the route is refused, and says why, rather than retried quietly.
            let status = response.status();
            let text = response.text().await.map_err(|e| {
                unreachable(format!("tokenize response unreadable ({status}): {e}"))
            })?;
            if status.is_server_error() {
                return Err(unreachable(format!("tokenize failed ({status}): {text}")));
            }
            if !status.is_success() {
                return Err(Nonconformance::fixed(format!(
                    "tokenize rejected ({status}): {text:?}; the server must serve POST /tokenize"
                )));
            }
            let body: Value = serde_json::from_str(&text).map_err(|e| {
                Nonconformance::fixed(format!("tokenize response not JSON ({status}): {e}"))
            })?;
            body.get("tokens").cloned().ok_or_else(|| {
                Nonconformance::fixed(format!("tokenize response has no tokens: {body}"))
            })
        }
    };
    for canary in CANARIES {
        let chat = tokens(json!({
            "model": model,
            "messages": [{"role": "user", "content": canary}],
            "add_generation_prompt": true,
            "chat_template_kwargs": {"enable_thinking": false},
        }))
        .await?;
        let prompt = template.render(canary).map_err(Nonconformance::fixed)?;
        let rendered = tokens(json!({
            "model": model,
            "prompt": prompt,
            "add_special_tokens": false,
        }))
        .await?;
        if chat != rendered {
            return Err(Nonconformance::fixed(format!(
                "the rendered prompt for canary {canary:?} tokenizes differently from the server's \
                 chat rendering"
            )));
        }
        let local: Vec<u32> = tokenizer
            .encode(prompt.as_str(), false)
            .map_err(|e| Nonconformance::fixed(format!("the local tokenizer failed: {e}")))?
            .get_ids()
            .to_vec();
        if serde_json::to_value(&local).ok().as_ref() != Some(&rendered) {
            return Err(Nonconformance::fixed(format!(
                "the local tokenizer encodes canary {canary:?} to different token ids than the \
                 server: it is not the served model's vocabulary"
            )));
        }
    }
    Ok(())
}

/// One rendered prompt and the request parameters it must share with its list.
pub(crate) struct PromptRow {
    pub(crate) prompt: String,
    pub(crate) params: Arc<Map<String, Value>>,
}

/// Texts whose tokens must spell them byte for byte: words that split into subwords, spacing,
/// multi-byte characters and the chat markers.
const ROUND_TRIP_SAMPLES: [&str; 4] = [
    "playing unbelievably tokenization true false",
    "  leading spaces, tabs\t and\nnewlines  ",
    "Ünïcödé ✓ 中文 🙂👍🏽",
    "<|im_start|>user\nhi<|im_end|>\n",
];

/// Each token's raw bytes in a byte-level vocabulary (GPT-2 style, as Qwen's): every byte is one
/// printable character, and added tokens are their literal text.
struct TokenBytes {
    tokenizer: Arc<Tokenizer>,
    byte_of: HashMap<char, u8>,
    added: HashMap<u32, String>,
}

impl TokenBytes {
    fn new(tokenizer: Arc<Tokenizer>) -> Result<Self, String> {
        let mut bytes: Vec<u32> = (u32::from('!')..=u32::from('~'))
            .chain(u32::from('¡')..=u32::from('¬'))
            .chain(u32::from('®')..=u32::from('ÿ'))
            .collect();
        let mut chars = bytes.clone();
        let mut extra = 0;
        for b in 0..256u32 {
            if !bytes.contains(&b) {
                bytes.push(b);
                chars.push(256 + extra);
                extra += 1;
            }
        }
        let byte_of: HashMap<char, u8> = chars
            .into_iter()
            .zip(bytes)
            .map(|(c, b)| (char::from_u32(c).expect("byte-level alphabet"), b as u8))
            .collect();
        let added: HashMap<u32, String> = tokenizer
            .get_added_tokens_decoder()
            .into_iter()
            .map(|(id, token)| (id, token.content))
            .collect();
        // Refuse a tokenizer that is not byte-level rather than approximate its bytes: its decoder
        // must join pieces as their bytes, every piece must spell bytes, and sample texts must
        // come back byte for byte. ASCII pieces alone prove nothing: a WordPiece `##ing` is ASCII.
        let not_byte_level = |why: String| {
            format!("the tokenizer is not byte-level ({why}); prompt lists need exact token bytes")
        };
        if !matches!(
            tokenizer.get_decoder(),
            Some(tokenizers::DecoderWrapper::ByteLevel(_))
        ) {
            return Err(not_byte_level("its decoder is not ByteLevel".to_string()));
        }
        for (piece, id) in tokenizer.get_vocab(false) {
            if !added.contains_key(&id) && !piece.chars().all(|c| byte_of.contains_key(&c)) {
                return Err(not_byte_level(format!("token {id} is {piece:?}")));
            }
        }
        let vocab = Self {
            tokenizer,
            byte_of,
            added,
        };
        for sample in ROUND_TRIP_SAMPLES {
            let ids = vocab
                .tokenizer
                .encode(sample, false)
                .map_err(|e| not_byte_level(format!("encoding {sample:?} failed: {e}")))?;
            let bytes: Option<Vec<u8>> = ids
                .get_ids()
                .iter()
                .map(|id| vocab.bytes(*id))
                .collect::<Option<Vec<Vec<u8>>>>()
                .map(|pieces| pieces.concat());
            if bytes.as_deref() != Some(sample.as_bytes()) {
                return Err(not_byte_level(format!(
                    "its tokens of {sample:?} do not spell its bytes"
                )));
            }
        }
        Ok(vocab)
    }

    fn bytes(&self, id: u32) -> Option<Vec<u8>> {
        if let Some(text) = self.added.get(&id) {
            return Some(text.as_bytes().to_vec());
        }
        let piece = self.tokenizer.id_to_token(id)?;
        piece
            .chars()
            .map(|c| self.byte_of.get(&c).copied())
            .collect()
    }
}

/// Whether the tokenizer at `path` yields each token's exact bytes, as prompt lists need.
#[cfg(test)]
pub(crate) fn check_tokenizer(path: &str) -> Result<Arc<Tokenizer>, String> {
    let tokenizer = Arc::new(
        Tokenizer::from_file(path).map_err(|e| format!("loading the tokenizer {path:?}: {e}"))?,
    );
    byte_level(&tokenizer)?;
    Ok(tokenizer)
}

/// Whether `tokenizer` is byte-level, so every token's raw bytes are known (prompt lists need
/// them for confidence).
pub(crate) fn byte_level(tokenizer: &Arc<Tokenizer>) -> Result<(), String> {
    TokenBytes::new(Arc::clone(tokenizer)).map(|_| ())
}

pub(crate) struct PromptList {
    model: String,
    tokenizer: Arc<Tokenizer>,
    token_bytes: TokenBytes,
}

impl ListKind for PromptList {
    type Row = PromptRow;
    type Out = Value;
    const FACE: &'static str = "prompt list";
    const PATH: &'static str = "/v1/completions";

    fn new(settings: &ListSettings, tokenizer: Option<Arc<Tokenizer>>) -> Result<Self, String> {
        let tokenizer =
            tokenizer.ok_or_else(|| "prompt lists need the model's tokenizer".to_string())?;
        Ok(Self {
            model: settings.model.clone(),
            token_bytes: TokenBytes::new(Arc::clone(&tokenizer))?,
            tokenizer,
        })
    }

    fn same_list(first: &PromptRow, row: &PromptRow) -> bool {
        Arc::ptr_eq(&first.params, &row.params) || first.params == row.params
    }

    fn payload(&self, rows: &[PromptRow]) -> Value {
        let mut payload = rows
            .first()
            .map(|r| (*r.params).clone())
            .unwrap_or_default();
        payload.insert("model".to_string(), json!(self.model));
        payload.insert(
            "prompt".to_string(),
            json!(rows.iter().map(|r| r.prompt.as_str()).collect::<Vec<_>>()),
        );
        // The prompt is already the chat rendering, special tokens included (as a chat request).
        payload.insert("add_special_tokens".to_string(), json!(false));
        // Ids, not decoded strings: each token's raw bytes come from the vocabulary.
        payload.insert("return_tokens_as_token_ids".to_string(), json!(true));
        Value::Object(payload)
    }

    fn outputs(&self, body: Value, rows: Vec<PromptRow>) -> Result<Vec<Value>, InferenceCallError> {
        let expected = rows.len();
        let choices = body
            .get("choices")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                InferenceCallError::Query(format!("prompt list response has no choices: {body}"))
            })?;
        let mut ordered: Vec<Option<&Value>> = vec![None; expected];
        for choice in choices {
            let index = choice
                .get("index")
                .and_then(Value::as_u64)
                .and_then(|i| usize::try_from(i).ok())
                .filter(|i| *i < expected)
                .ok_or_else(|| {
                    InferenceCallError::Query(format!(
                        "prompt list choice has an invalid index: {choice}"
                    ))
                })?;
            if ordered[index].replace(choice).is_some() {
                return Err(InferenceCallError::Query(format!(
                    "prompt list response repeats index {index}"
                )));
            }
        }
        let total = body
            .get("usage")
            .and_then(|usage| usage.get("prompt_tokens"))
            .and_then(Value::as_u64);
        let prompts = rows.into_iter().map(|r| r.prompt).collect();
        let counts = verified_token_counts(Some(&self.tokenizer), prompts, false, total);
        ordered
            .into_iter()
            .enumerate()
            .map(|(index, choice)| {
                let choice = choice.ok_or_else(|| {
                    InferenceCallError::Query(format!(
                        "prompt list response is missing index {index}"
                    ))
                })?;
                chat_completion(choice, &self.token_bytes, counts.as_ref().map(|c| c[index]))
            })
            .collect()
    }
}

fn token_id(token: &str) -> Result<u32, InferenceCallError> {
    token
        .strip_prefix("token_id:")
        .and_then(|id| id.parse().ok())
        .ok_or_else(|| InferenceCallError::Query(format!("expected a token id, got {token:?}")))
}

/// One chat-completion logprob entry for token `id`.
fn logprob_entry(
    vocab: &TokenBytes,
    id: u32,
    logprob: &Value,
) -> Result<Map<String, Value>, InferenceCallError> {
    let bytes = vocab.bytes(id).ok_or_else(|| {
        InferenceCallError::Query(format!("token id {id} is outside the vocabulary"))
    })?;
    let mut entry = Map::new();
    entry.insert("token".to_string(), json!(String::from_utf8_lossy(&bytes)));
    entry.insert("logprob".to_string(), logprob.clone());
    entry.insert("bytes".to_string(), json!(bytes));
    Ok(entry)
}

/// One `/v1/completions` choice as the `/v1/chat/completions` response a chat request would have
/// returned: the text as the message content, its finish reason, its observed token counts, and
/// (when requested) each emitted token with its logprob, raw bytes and ranked alternatives.
fn chat_completion(
    choice: &Value,
    vocab: &TokenBytes,
    prompt_tokens: Option<u64>,
) -> Result<Value, InferenceCallError> {
    let text = choice.get("text").and_then(Value::as_str).unwrap_or("");
    let logprobs = match choice.get("logprobs").filter(|l| !l.is_null()) {
        None => Value::Null,
        Some(logprobs) => {
            let empty = Vec::new();
            let tokens = logprobs
                .get("tokens")
                .and_then(Value::as_array)
                .unwrap_or(&empty);
            let token_logprobs = logprobs
                .get("token_logprobs")
                .and_then(Value::as_array)
                .unwrap_or(&empty);
            let alternatives = logprobs
                .get("top_logprobs")
                .and_then(Value::as_array)
                .unwrap_or(&empty);
            let mut content = Vec::with_capacity(tokens.len());
            for (position, token) in tokens.iter().enumerate() {
                let id = token_id(token.as_str().unwrap_or_default())?;
                let logprob = token_logprobs.get(position).unwrap_or(&Value::Null);
                let mut entry = logprob_entry(vocab, id, logprob)?;
                let mut top: Vec<(u32, Value)> = alternatives
                    .get(position)
                    .and_then(Value::as_object)
                    .map(|ranked| {
                        ranked
                            .iter()
                            .map(|(t, lp)| Ok((token_id(t)?, lp.clone())))
                            .collect::<Result<Vec<_>, InferenceCallError>>()
                    })
                    .transpose()?
                    .unwrap_or_default();
                // Chat ranks alternatives most likely first.
                top.sort_by(|a, b| {
                    b.1.as_f64()
                        .unwrap_or(f64::NEG_INFINITY)
                        .total_cmp(&a.1.as_f64().unwrap_or(f64::NEG_INFINITY))
                });
                let top = top
                    .iter()
                    .map(|(id, lp)| logprob_entry(vocab, *id, lp).map(Value::Object))
                    .collect::<Result<Vec<_>, _>>()?;
                entry.insert("top_logprobs".to_string(), json!(top));
                content.push(Value::Object(entry));
            }
            json!({ "content": content })
        }
    };
    let completion_tokens = match &logprobs {
        Value::Null => None,
        logprobs => logprobs["content"].as_array().map(Vec::len),
    };
    let mut usage = Map::new();
    if let Some(n) = prompt_tokens {
        usage.insert("prompt_tokens".to_string(), json!(n));
    }
    if let Some(n) = completion_tokens {
        usage.insert("completion_tokens".to_string(), json!(n));
    }
    Ok(json!({
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": text },
            "finish_reason": choice.get("finish_reason").cloned().unwrap_or(Value::Null),
            "logprobs": logprobs,
        }],
        "usage": usage,
    }))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use crate::ai::confidence::score_completion;
    use crate::ai::parse::{parse_boolean, InferConfidence};

    /// A byte-level BPE vocabulary like Qwen's in miniature: every byte is a token, `true` and
    /// `false` merge into one token each, and the chat markers are added tokens.
    fn tokenizer_json() -> String {
        let alphabet: Vec<char> = (u32::from('!')..=u32::from('~'))
            .chain(u32::from('¡')..=u32::from('¬'))
            .chain(u32::from('®')..=u32::from('ÿ'))
            .chain(256..256 + 68)
            .map(|c| char::from_u32(c).unwrap())
            .collect();
        assert_eq!(alphabet.len(), 256);
        let mut vocab: Map<String, Value> = alphabet
            .iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), json!(id)))
            .collect();
        let merged = ["tr", "tru", "true", "fa", "fal", "fals", "false"];
        for (i, piece) in merged.iter().enumerate() {
            vocab.insert(piece.to_string(), json!(256 + i));
        }
        let merges = ["t r", "tr u", "tru e", "f a", "fa l", "fal s", "fals e"];
        json!({
            "version": "1.0", "truncation": null, "padding": null,
            "added_tokens": [
                {"id": 263, "content": "<|im_start|>", "single_word": false, "lstrip": false,
                 "rstrip": false, "normalized": false, "special": true},
                {"id": 264, "content": "<|im_end|>", "single_word": false, "lstrip": false,
                 "rstrip": false, "normalized": false, "special": true},
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true,
                              "use_regex": true},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true,
                        "use_regex": true},
            "model": {"type": "BPE", "vocab": vocab, "merges": merges, "dropout": null,
                      "unk_token": null, "continuing_subword_prefix": null,
                      "end_of_word_suffix": null, "fuse_unk": false, "byte_fallback": false},
        })
        .to_string()
    }

    fn scratch(files: &[(&str, &str)]) -> std::path::PathBuf {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "chowder-prompt-lists-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, content) in files {
            std::fs::write(dir.join(name), content).unwrap();
        }
        dir
    }

    fn vocab() -> (Arc<Tokenizer>, TokenBytes) {
        let tokenizer: Arc<Tokenizer> = Arc::new(tokenizer_json().parse().unwrap());
        let bytes = TokenBytes::new(Arc::clone(&tokenizer)).unwrap();
        (tokenizer, bytes)
    }

    const CHATML: &str = "{%- for message in messages %}\n\
        {{- '<|im_start|>' + message.role + '\\n' + message.content.strip() + '<|im_end|>\\n' }}\n\
        {%- endfor %}\n\
        {%- if add_generation_prompt %}\n\
        {{- '<|im_start|>assistant\\n' }}\n\
        {%- if enable_thinking is defined and enable_thinking is false %}\n\
        {{- '<think>\\n\\n</think>\\n\\n' }}\n\
        {%- endif %}\n\
        {%- endif %}";

    #[test]
    fn renders_one_user_turn_with_the_generation_prompt_and_thinking_off() {
        let dir = scratch(&[("chat_template.jinja", CHATML)]);
        let template =
            ChatTemplate::load(dir.join("chat_template.jinja").to_str().unwrap()).unwrap();
        assert_eq!(
            template.render("  hi ✓ \n").unwrap(),
            "<|im_start|>user\nhi ✓<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn renders_with_hugging_faces_block_whitespace_and_special_tokens() {
        let template =
            "{{ bos_token }}|x\n    {% if add_generation_prompt %}\n    yes\n{% endif %}";
        let config = json!({"chat_template": template, "bos_token": {"content": "<s>"}});
        let dir = scratch(&[("tokenizer_config.json", &config.to_string())]);
        let template =
            ChatTemplate::load(dir.join("tokenizer_config.json").to_str().unwrap()).unwrap();
        // lstrip_blocks drops the indent before a block tag; trim_blocks the newline after one.
        assert_eq!(template.render("ignored").unwrap(), "<s>|x\n    yes\n");
    }

    #[test]
    fn a_template_exception_is_a_render_error() {
        let dir = scratch(&[(
            "chat_template.jinja",
            "{{ raise_exception('no system turn') }}",
        )]);
        let template =
            ChatTemplate::load(dir.join("chat_template.jinja").to_str().unwrap()).unwrap();
        assert!(template.render("x").unwrap_err().contains("no system turn"));
    }

    #[test]
    fn token_bytes_are_exact_for_split_characters_and_added_tokens() {
        let (tokenizer, bytes) = vocab();
        let ids = tokenizer.encode("é", false).unwrap().get_ids().to_vec();
        assert_eq!(ids.len(), 2, "é is two byte tokens");
        assert_eq!(bytes.bytes(ids[0]), Some(vec![0xC3]));
        assert_eq!(bytes.bytes(ids[1]), Some(vec![0xA9]));
        assert_eq!(bytes.bytes(264), Some(b"<|im_end|>".to_vec()));
        assert_eq!(bytes.bytes(9999), None);
    }

    #[test]
    fn a_tokenizer_that_is_not_byte_level_is_refused() {
        let word_level = json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
            "decoder": null,
            "model": {"type": "WordLevel", "vocab": {"▁hello": 0, "<unk>": 1}, "unk_token": "<unk>"},
        });
        let dir = scratch(&[("tokenizer.json", &word_level.to_string())]);
        let error = check_tokenizer(dir.join("tokenizer.json").to_str().unwrap()).unwrap_err();
        assert!(error.contains("not byte-level"), "{error}");
    }

    /// A completions choice for `text`, one logprob per byte token, the way vLLM reports it with
    /// `return_tokens_as_token_ids`.
    fn completions_choice(tokenizer: &Tokenizer, index: usize, text: &str) -> Value {
        let ids = tokenizer.encode(text, false).unwrap().get_ids().to_vec();
        let tokens: Vec<String> = ids.iter().map(|id| format!("token_id:{id}")).collect();
        let logprobs: Vec<f64> = (0..ids.len()).map(|i| -0.01 * (i as f64 + 1.0)).collect();
        let top: Vec<Value> = ids
            .iter()
            .zip(&logprobs)
            .map(|(id, lp)| json!({format!("token_id:{id}"): lp, "token_id:263": -9.0}))
            .collect();
        json!({"index": index, "text": text, "finish_reason": "stop",
               "logprobs": {"tokens": tokens, "token_logprobs": logprobs, "top_logprobs": top}})
    }

    #[test]
    fn a_boolean_choice_parses_as_its_chat_response_would() {
        let (tokenizer, bytes) = vocab();
        let completion =
            chat_completion(&completions_choice(&tokenizer, 0, "true"), &bytes, Some(7)).unwrap();
        let parsed = parse_boolean(&completion);
        assert_eq!(parsed.answer, Some(true));
        assert_eq!(parsed.raw_token.as_deref(), Some("true"));
        assert_eq!(parsed.prompt_n, Some(7));
        assert_eq!(parsed.predicted_n, Some(1));
        // Alternatives are ranked most likely first, as chat ranks them.
        let top = &completion["choices"][0]["logprobs"]["content"][0]["top_logprobs"];
        assert_eq!(top[0]["token"], "true");
        assert_eq!(top[1]["token"], "<|im_start|>");
    }

    #[test]
    fn confidence_from_a_choice_equals_confidence_from_the_same_tokens_in_chat() {
        let (tokenizer, bytes) = vocab();
        // "é" splits into two byte tokens, so only exact bytes can align it.
        let text = r#"{"answer": "é"}"#;
        let listed =
            chat_completion(&completions_choice(&tokenizer, 0, text), &bytes, None).unwrap();
        let ids = tokenizer.encode(text, false).unwrap().get_ids().to_vec();
        let content: Vec<Value> = ids
            .iter()
            .enumerate()
            .map(|(i, id)| {
                let raw = bytes.bytes(*id).unwrap();
                json!({"token": String::from_utf8_lossy(&raw), "logprob": -0.01 * (i as f64 + 1.0),
                       "bytes": raw, "top_logprobs": []})
            })
            .collect();
        let chat = json!({"choices": [{"index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": text}, "logprobs": {"content": content}}]});
        let from_list = score_completion(&listed);
        assert!(
            matches!(from_list, InferConfidence::Scored { .. }),
            "{from_list:?}"
        );
        assert_eq!(from_list, score_completion(&chat));
    }

    #[test]
    fn a_free_form_choice_without_logprobs_keeps_its_text() {
        let (_, bytes) = vocab();
        let choice = json!({"index": 0, "text": "plain answer", "finish_reason": "length",
                            "logprobs": null});
        let completion = chat_completion(&choice, &bytes, Some(3)).unwrap();
        assert_eq!(
            completion["choices"][0]["message"]["content"],
            "plain answer"
        );
        assert_eq!(completion["choices"][0]["finish_reason"], "length");
        assert_eq!(completion["usage"], json!({"prompt_tokens": 3}));
    }

    fn prompt_list() -> (Arc<Tokenizer>, PromptList) {
        let settings = ListSettings {
            base_url: "http://unused".to_string(),
            model: "chowder-infer".to_string(),
            rows: 4,
            requests: 1,
            tokenizer_key: Some("test".to_string()),
        };
        let tokenizer: Arc<Tokenizer> = Arc::new(tokenizer_json().parse().unwrap());
        let list = PromptList::new(&settings, Some(Arc::clone(&tokenizer))).unwrap();
        (tokenizer, list)
    }

    #[test]
    fn a_list_payload_carries_the_shared_parameters_and_raw_prompts() {
        let (_, list) = prompt_list();
        let params = Arc::new(
            json!({"max_tokens": 1, "logprobs": 2})
                .as_object()
                .unwrap()
                .clone(),
        );
        let rows = ["a", "b"].map(|prompt| PromptRow {
            prompt: prompt.to_string(),
            params: Arc::clone(&params),
        });
        assert_eq!(
            list.payload(&rows),
            json!({"max_tokens": 1, "logprobs": 2, "model": "chowder-infer", "prompt": ["a", "b"],
                   "add_special_tokens": false, "return_tokens_as_token_ids": true})
        );
        let other = PromptRow {
            prompt: "c".to_string(),
            params: Arc::new(json!({"max_tokens": 2}).as_object().unwrap().clone()),
        };
        assert!(PromptList::same_list(&rows[0], &rows[1]));
        assert!(!PromptList::same_list(&rows[0], &other));
    }

    #[test]
    fn outputs_follow_row_order_with_verified_prompt_tokens() {
        let (tokenizer, list) = prompt_list();
        let params = Arc::new(Map::new());
        let rows: Vec<PromptRow> = ["ab", "cde"]
            .iter()
            .map(|p| PromptRow {
                prompt: p.to_string(),
                params: Arc::clone(&params),
            })
            .collect();
        let body = json!({
            "choices": [completions_choice(&tokenizer, 1, "false"),
                        completions_choice(&tokenizer, 0, "true")],
            "usage": {"prompt_tokens": 5},
        });
        let out = list.outputs(body.clone(), rows).unwrap();
        assert_eq!(out[0]["choices"][0]["message"]["content"], "true");
        assert_eq!(out[1]["choices"][0]["message"]["content"], "false");
        assert_eq!(out[0]["usage"]["prompt_tokens"], 2);
        assert_eq!(out[1]["usage"]["prompt_tokens"], 3);
        // A total the tokenizer cannot reproduce leaves per-row prompt tokens unknown.
        let mut miscounted = body;
        miscounted["usage"]["prompt_tokens"] = json!(6);
        let rows = ["ab", "cde"].map(|p| PromptRow {
            prompt: p.to_string(),
            params: Arc::clone(&params),
        });
        let out = list.outputs(miscounted, rows.into()).unwrap();
        assert!(out[0]["usage"].get("prompt_tokens").is_none());
    }

    #[test]
    fn an_ascii_tokenizer_whose_decoder_is_not_byte_level_is_refused() {
        // A WordPiece vocabulary is all ASCII, so its pieces pass a character check, but its
        // decoder joins `play` + `##ing` into `playing`: the pieces are not the text's bytes.
        let word_piece = json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
            "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true},
            "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
                      "max_input_chars_per_word": 100,
                      "vocab": {"[UNK]": 0, "play": 1, "##ing": 2}},
        });
        let dir = scratch(&[("tokenizer.json", &word_piece.to_string())]);
        let error = check_tokenizer(dir.join("tokenizer.json").to_str().unwrap()).unwrap_err();
        assert!(error.contains("decoder is not ByteLevel"), "{error}");
    }

    #[test]
    fn tokens_that_do_not_spell_their_text_are_refused() {
        // A ByteLevel decoder over a vocabulary that cannot encode every byte (no byte fallback):
        // the round trip, not the decoder type, catches it.
        let mut tokenizer: Value = tokenizer_json().parse().unwrap();
        let vocab = tokenizer["model"]["vocab"].as_object_mut().unwrap();
        vocab.retain(|piece, _| piece != "z");
        let dir = scratch(&[("tokenizer.json", &tokenizer.to_string())]);
        let error = check_tokenizer(dir.join("tokenizer.json").to_str().unwrap()).unwrap_err();
        assert!(error.contains("do not spell its bytes"), "{error}");
    }
}
