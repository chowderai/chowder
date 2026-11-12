//! Read the JSON answer and its token log probabilities from an OpenAI-style
//! chat completion response.
//!
//! Typed deserialization validates field shapes and byte ranges while retaining
//! optional provider fields. Unknown fields are accepted because providers add
//! response metadata independently of the scoring contract.

use std::convert::Infallible;
use std::ops::Range;

use serde::Deserialize;

use super::error::{Error, Result};

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ChatCompletion {
    #[serde(default)]
    pub choices: Vec<Choice>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Choice {
    /// `Option`, not `#[serde(default)]` into an empty `Message`: the original
    /// distinguishes a choice carrying no message at all from one whose message
    /// carries no content, and defaulting would collapse the two into the same
    /// error. The distinction costs one variant and is worth keeping -- it is
    /// the difference between "the provider sent something unexpected" and "the
    /// model produced nothing".
    #[serde(default)]
    pub message: Option<Message>,
    #[serde(default)]
    pub logprobs: Option<Logprobs>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Message {
    #[serde(default)]
    pub content: Option<String>,
    /// Kept as raw values: the scorer never reads inside a tool call, it only
    /// needs to know one was returned so it can say so.
    #[serde(default)]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub refusal: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Logprobs {
    #[serde(default)]
    pub content: Option<Vec<LogprobEntry>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LogprobEntry {
    /// Required even when `bytes` are available: provider payload drift must be
    /// reported rather than silently substituting an empty token.
    pub token: String,
    /// Required. Defaulting a missing log probability to `0.0` would turn a
    /// malformed provider response into a false confidence of 1.0. Serde
    /// validates every entry's field types up front.
    pub logprob: f64,
    /// The raw bytes of the token. A token holds bytes, not characters, so a
    /// multi-byte character can straddle two of them; when that happens the API
    /// reports each half's `token` as U+FFFD, which reconstructs nothing. These
    /// are the real bytes, and are used whenever every entry provides them.
    #[serde(default)]
    pub bytes: Option<Vec<u8>>,
}

impl TryFrom<serde_json::Value> for ChatCompletion {
    type Error = serde_json::Error;

    /// `TryFrom` rather than `From`: a `Value` of the wrong shape cannot become
    /// a `ChatCompletion`, and silently producing an empty one would turn a
    /// caller's typo into "chat completion contains no choices".
    fn try_from(value: serde_json::Value) -> std::result::Result<Self, Self::Error> {
        serde_json::from_value(value)
    }
}

impl std::str::FromStr for ChatCompletion {
    type Err = serde_json::Error;

    fn from_str(raw: &str) -> std::result::Result<Self, Self::Err> {
        serde_json::from_str(raw)
    }
}

impl ChatCompletion {
    /// The raw scoring document and the token offsets covering it.
    ///
    /// Retains the reconstructed byte stream through scoring, so the document
    /// can be borrowed without copying it into a second text buffer.
    pub(crate) fn aligned_tokens(&self, choice_index: usize) -> Result<AlignedResponse> {
        if self.choices.is_empty() {
            return Err(Error::NoChoices);
        }
        let choice = self
            .choices
            .get(choice_index)
            .ok_or(Error::ChoiceIndexOutOfRange {
                index: choice_index,
                available: self.choices.len(),
            })?;

        let message = choice.message.as_ref().ok_or(Error::NoMessage {
            index: choice_index,
        })?;

        let content = match message.content.as_deref() {
            Some(text) if !text.is_empty() => text,
            _ => {
                if message
                    .tool_calls
                    .as_ref()
                    .is_some_and(|calls| !calls.is_empty())
                {
                    return Err(Error::ToolCallsNotSupported);
                }
                if message
                    .refusal
                    .as_deref()
                    .is_some_and(|text| !text.is_empty())
                {
                    return Err(Error::Refusal);
                }
                return Err(Error::NoContent);
            }
        };

        // An absent logprobs object, an explicit null and an empty entry list all
        // mean the completion was created without logprobs.
        let entries = match choice.logprobs.as_ref().and_then(|lp| lp.content.as_ref()) {
            Some(entries) if !entries.is_empty() => entries,
            _ => return Err(Error::NoLogprobs),
        };

        let (byte_lengths, stream) = build_token_stream(
            entries,
            |entry| entry.bytes.as_deref(),
            |_, bytes, stream| {
                stream.extend_from_slice(bytes);
                Ok::<(), Infallible>(())
            },
            |_, entry, stream| {
                stream.extend_from_slice(entry.token.as_bytes());
                Ok::<(), Infallible>(())
            },
        )
        .unwrap_or_else(|never| match never {});
        let aligned = align_token_stream(&byte_lengths, &stream, content.as_bytes())?;
        let logprobs = entries[aligned.range.clone()]
            .iter()
            .map(|entry| entry.logprob)
            .collect();
        Ok(AlignedResponse {
            stream,
            window: aligned,
            logprobs,
        })
    }
}

/// Shared ownership of the original evidence and its aligned scoring window.
/// The scorer borrows the document from this buffer; adapters do not reconstruct
/// it again or allocate a separate scoring string.
pub(crate) struct AlignedResponse {
    pub stream: Vec<u8>,
    pub window: AlignedTokenWindow,
    pub logprobs: Vec<f64>,
}

impl AlignedResponse {
    pub fn document(&self) -> &str {
        std::str::from_utf8(&self.stream[self.window.document.clone()])
            .expect("displayed content and JSON whitespace are UTF-8")
    }
}

/// The aligned entry range, raw document byte range, and original token offsets.
pub(crate) struct AlignedTokenWindow {
    pub range: Range<usize>,
    pub offsets: Vec<usize>,
    pub document: Range<usize>,
}

/// Build one token byte stream, using raw bytes only when every entry has them.
///
/// Never mix raw bytes and reported token text in one stream. Callbacks append
/// each entry's selected representation and propagate any reconstruction error.
pub(crate) fn build_token_stream<'a, T, B, E>(
    entries: &'a [T],
    mut bytes_field: impl FnMut(&'a T) -> Option<B>,
    mut append_bytes: impl FnMut(usize, B, &mut Vec<u8>) -> std::result::Result<(), E>,
    mut append_token: impl FnMut(usize, &'a T, &mut Vec<u8>) -> std::result::Result<(), E>,
) -> std::result::Result<(Vec<usize>, Vec<u8>), E> {
    // Select one representation for the whole response. If any byte field is
    // absent, reconstruct every entry from its reported token text.
    let byte_fields: Vec<Option<B>> = entries.iter().map(&mut bytes_field).collect();
    let mut lengths = Vec::with_capacity(entries.len());
    let mut stream = Vec::new();

    if byte_fields.iter().all(Option::is_some) {
        for (index, value) in byte_fields.into_iter().enumerate() {
            let start = stream.len();
            append_bytes(index, value.unwrap(), &mut stream)?;
            lengths.push(stream.len() - start);
        }
    } else {
        for (index, entry) in entries.iter().enumerate() {
            let start = stream.len();
            append_token(index, entry, &mut stream)?;
            lengths.push(stream.len() - start);
        }
    }

    Ok((lengths, stream))
}

/// Locate the content in a token stream and build offsets for its token window.
pub(crate) fn align_token_stream(
    byte_lengths: &[usize],
    stream: &[u8],
    content: &[u8],
) -> Result<AlignedTokenWindow> {
    let (first, last, document) = content_token_window(byte_lengths, stream, content)?;

    // The final entry may run past the end of the content -- a last token can
    // carry an end-of-turn marker as well as content bytes -- which is harmless,
    // since no byte index the scanner asks about ever reaches it.
    let mut offsets = Vec::with_capacity(last - first + 1);
    let mut position = 0usize;
    offsets.push(0);
    for length in &byte_lengths[first..last] {
        position += length;
        offsets.push(position);
    }

    Ok(AlignedTokenWindow {
        range: first..last,
        offsets,
        document,
    })
}

/// The smallest token range `[first, last)` covering one exact occurrence of the
/// content.
///
/// If the occurrence begins inside a token, its omitted prefix must consist only
/// of JSON whitespace. That prefix belongs to the raw scoring document, so the
/// original token boundary and indivisible probability stay intact. Non-whitespace
/// prefixes remain invalid. Its end need not be a boundary -- a
/// final token may also contain an end marker, and that token still contributed
/// bytes to the content.
///
/// More than one occurrence anywhere in the stream is ambiguous. This happens
/// when reasoning quotes the final answer before the model emits it, and choosing
/// one would attach a different set of probabilities to the same visible content.
fn content_token_window(
    byte_lengths: &[usize],
    stream: &[u8],
    content: &[u8],
) -> Result<(usize, usize, Range<usize>)> {
    let starts: Vec<usize> = std::iter::once(0)
        .chain(byte_lengths.iter().scan(0usize, |acc, length| {
            *acc += length;
            Some(*acc)
        }))
        .collect();

    let content_start = match memchr::memmem::find(stream, content) {
        Some(at) => at,
        None => {
            return Err(Error::ContentNotInTokenStream {
                detail: misalignment_detail(content, stream),
            })
        }
    };
    if memchr::memmem::find(&stream[content_start + 1..], content).is_some() {
        return Err(Error::ContentAmbiguous);
    }

    // An empty token shares the offset of the one after it, and landing past the
    // last entry equal to content_start takes the later token. That keeps an
    // empty token immediately before the content out of the window, where it
    // would otherwise be scored as part of the first value.
    let first = starts.partition_point(|&start| start <= content_start) - 1;
    if !stream[starts[first]..content_start]
        .iter()
        .all(|byte| matches!(byte, b' ' | b'\t' | b'\r' | b'\n'))
    {
        return Err(Error::ContentNotTokenAligned);
    }

    // The first boundary at or past the content's end closes the window. This is
    // a `<` partition rather than `<=`, so a token starting exactly where the
    // content ends is left out: it contributed nothing to the content.
    let last = starts.partition_point(|&start| start < content_start + content.len());
    Ok((first, last, starts[first]..content_start + content.len()))
}

/// Say where the two stop agreeing, not just how long each is: when they are the
/// same length but different text, lengths describe nothing.
fn misalignment_detail(content: &[u8], stream: &[u8]) -> String {
    for idx in 0..content.len().min(stream.len()) {
        if content[idx] != stream[idx] {
            return format!(
                "They first differ at byte {idx}: the content has {:?}, the tokens have {:?}.",
                String::from_utf8_lossy(&content[idx..(idx + 12).min(content.len())]),
                String::from_utf8_lossy(&stream[idx..(idx + 12).min(stream.len())]),
            );
        }
    }
    format!(
        "The tokens cover {} bytes, short of the {} the content needs.",
        stream.len(),
        content.len()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Entry<'a> {
        token: &'a [u8],
        bytes: Option<&'a [u8]>,
    }

    fn stream(entries: &[Entry<'_>]) -> (Vec<usize>, Vec<u8>) {
        build_token_stream(
            entries,
            |entry| entry.bytes,
            |_, bytes, stream| {
                stream.extend_from_slice(bytes);
                Ok::<(), Infallible>(())
            },
            |_, entry, stream| {
                stream.extend_from_slice(entry.token);
                Ok::<(), Infallible>(())
            },
        )
        .unwrap_or_else(|never| match never {})
    }

    #[test]
    fn complete_byte_fields_win_over_reported_token_text() {
        let entries = [
            Entry {
                token: b"wrong",
                bytes: Some(b"a"),
            },
            Entry {
                token: b"also wrong",
                bytes: Some(b"bc"),
            },
        ];

        assert_eq!(stream(&entries), (vec![1, 2], b"abc".to_vec()));
    }

    #[test]
    fn one_missing_byte_field_selects_token_text_for_every_entry() {
        let entries = [
            Entry {
                token: b"a",
                bytes: Some(b"wrong"),
            },
            Entry {
                token: b"bc",
                bytes: None,
            },
        ];

        assert_eq!(stream(&entries), (vec![1, 2], b"abc".to_vec()));
    }

    #[test]
    fn aligned_window_owns_the_range_and_offset_rules() {
        let entries = [
            Entry {
                token: b"thinking ",
                bytes: None,
            },
            Entry {
                token: b"",
                bytes: None,
            },
            Entry {
                token: b"{\"a\"",
                bytes: None,
            },
            Entry {
                token: b": 1",
                bytes: None,
            },
            Entry {
                token: b"}<eot>",
                bytes: None,
            },
        ];
        let (lengths, bytes) = stream(&entries);

        let aligned = align_token_stream(&lengths, &bytes, b"{\"a\": 1}").unwrap();

        assert_eq!(aligned.range, 2..5);
        assert_eq!(aligned.offsets, vec![0, 4, 7, 13]);
    }

    #[test]
    fn scoring_document_borrows_the_reconstructed_buffer() {
        for prefix in ["", " \t"] {
            let content = r#""people""#;
            let raw = format!("{prefix}{content}");
            let response = ChatCompletion::try_from(serde_json::json!({"choices": [{
                "message": {"content": content},
                "logprobs": {"content": [
                    {"token": "thinking ", "logprob": -9.0},
                    {"token": format!("{raw}<eot>"), "logprob": -0.2}
                ]}
            }]}))
            .unwrap();
            let aligned = response.aligned_tokens(0).unwrap();
            let document = aligned.document();
            assert_eq!(document, raw);
            assert_eq!(
                document.as_ptr(),
                aligned.stream[aligned.window.document.clone()].as_ptr()
            );
            assert_eq!(aligned.logprobs, vec![-0.2]);
            assert_eq!(
                response.choices[0]
                    .message
                    .as_ref()
                    .unwrap()
                    .content
                    .as_deref(),
                Some(content)
            );
        }
    }
}
