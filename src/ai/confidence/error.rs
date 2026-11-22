use std::fmt;

/// Everything that can stop a score being produced.
///
/// The Python original raises `ValueError` with a carefully written message for
/// each of these. A single error type with variants keeps those messages while
/// letting a caller match on the cause instead of parsing prose -- the one place
/// the port is straightforwardly better than the original, since
/// `except ValueError` cannot tell "no logprobs" from "ambiguous alignment".
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// The JSON could not be parsed. Carries the position and what was expected.
    InvalidJson { at: usize, detail: String },
    /// Nesting exceeded [`super::scan::MAX_DEPTH`].
    TooDeep { at: usize },
    /// A log probability was above zero, which would score a value above 1.0.
    PositiveLogprob { largest: f64 },
    /// A token carried NaN, which is not a log probability and cannot produce a
    /// meaningful confidence score.
    NaNLogprob,
    /// The concatenated tokens do not begin with the JSON string.
    TokensDoNotReconstruct { detail: String },
    /// The response carried no choices at all.
    NoChoices,
    /// `choice_index` was outside the range of choices present.
    ChoiceIndexOutOfRange { index: usize, available: usize },
    /// The selected choice carried no message at all, as distinct from a
    /// message that carried no content.
    NoMessage { index: usize },
    /// The selected choice carried no message content.
    NoContent,
    /// The model called a tool instead of emitting content.
    ToolCallsNotSupported,
    /// The model refused instead of emitting content.
    Refusal,
    /// The completion was created without `logprobs: true`.
    NoLogprobs,
    /// No content-token evidence remains for an enum label.
    NoLabelTokens,
    /// The logged tokens do not contain the message content.
    ContentNotInTokenStream { detail: String },
    /// The content appears more than once in the token stream, so which run of
    /// tokens produced it is ambiguous.
    ContentAmbiguous,
    /// The content starts partway through a token, whose single log probability
    /// covers both the omitted prefix and the start of the content.
    ContentNotTokenAligned,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidJson { at, detail } => {
                write!(f, "Invalid JSON string at character {at}: {detail}")
            }
            Error::TooDeep { at } => write!(
                f,
                "JSON string is nested too deeply to scan (limit {} levels, reached at character {at})",
                super::scan::MAX_DEPTH
            ),
            Error::PositiveLogprob { largest } => write!(
                f,
                "Token log probabilities must not be positive, since a probability \
                 cannot exceed 1. The largest is {largest}."
            ),
            Error::NaNLogprob => write!(
                f,
                "Token log probabilities must not be NaN, since NaN is not a \
                 probability."
            ),
            Error::TokensDoNotReconstruct { detail } => write!(
                f,
                "Tokens do not reconstruct the JSON string, so values cannot be \
                 aligned to them. {detail}"
            ),
            Error::NoChoices => write!(f, "Chat completion contains no choices"),
            Error::ChoiceIndexOutOfRange { index, available } => write!(
                f,
                "Chat completion has {available} choice(s), so choice_index {index} \
                 is out of range"
            ),
            Error::NoMessage { index } => {
                write!(f, "Chat completion choices[{index}] has no message")
            }
            Error::NoContent => write!(f, "Chat completion message has no content"),
            Error::ToolCallsNotSupported => write!(
                f,
                "Chat completion returned tool calls rather than message content. \
                 Confidence scoring reads the JSON from message.content, so request structured \
                 output with response_format instead of tool calling."
            ),
            Error::Refusal => write!(f, "Chat completion returned a refusal rather than content"),
            Error::NoLabelTokens => write!(f, "No label tokens remain after excluding JSON quotation tokens."),
            Error::NoLogprobs => write!(
                f,
                "Chat completion has no token log probabilities. \
                 Pass logprobs=True when creating the completion."
            ),
            Error::ContentNotInTokenStream { detail } => write!(
                f,
                "Token log probabilities do not reconstruct the message content, \
                 so values cannot be aligned to tokens. {detail}"
            ),
            Error::ContentAmbiguous => write!(
                f,
                "Token log probabilities contain the message content more than once, \
                 so its probabilities are ambiguous."
            ),
            Error::ContentNotTokenAligned => write!(
                f,
                "The message content begins inside a logged token, so its values \
                 cannot be aligned to token probabilities."
            ),
        }
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;
