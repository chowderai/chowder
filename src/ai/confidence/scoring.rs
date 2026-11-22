//! Token-aligned scoring, independent of engine execution and transport.

use super::chat_completion::ChatCompletion;
use super::error::{Error, Result};
use super::scan;
use super::scorer::Scorer;
use super::tree::Confidence;

/// A decoded token and its log probability, as accepted by [`ConfidenceScorer::score`].
///
/// Borrows its text: scoring never needs to own a token, and the caller
/// generally already has the strings.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Token<'a> {
    pub decoded_token: &'a str,
    pub logprob: f64,
}

#[cfg(test)]
impl<'a> Token<'a> {
    pub fn new(decoded_token: &'a str, logprob: f64) -> Self {
        Token {
            decoded_token,
            logprob,
        }
    }
}

/// A reusable scorer.
///
/// Holds no per-call mutable state, so one instance can serve every request.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConfidenceScorer {
    scorer: Scorer,
}

impl ConfidenceScorer {
    /// A scorer using the default [`Scorer::GeometricMean`] semantics.
    pub fn new() -> Self {
        ConfidenceScorer::default()
    }

    /// A scorer using the given strategy.
    ///
    /// Infallible, unlike the Python constructor: an unknown scorer name is not
    /// representable.
    #[cfg(test)]
    pub fn with_scorer(scorer: Scorer) -> Self {
        ConfidenceScorer { scorer }
    }

    /// Stable identity for this instance's scoring semantics.
    pub fn algorithm(&self) -> &'static str {
        self.scorer.algorithm()
    }

    /// Return a probability for every value, in the shape of the document itself.
    ///
    /// The result mirrors the model's own JSON: the same keys, the same nesting,
    /// the same list lengths, with each value replaced by how confident the model
    /// was about it.
    ///
    /// ```text
    /// output     = {"reasons": [{"reason": "...", "kind": "..."}]}
    /// confidence = {"reasons": [{"reason": 0.371, "kind": 1.0}]}
    /// ```
    ///
    /// Objects and arrays hold their children's confidences rather than one of
    /// their own. A score for a container would average in the punctuation and
    /// key names between its children, which the model is nearly always certain
    /// about, so it would sit above the least certain value inside it.
    /// [`Confidence::min`] answers that question better.
    ///
    /// # Errors
    ///
    /// If the JSON cannot be parsed, if the tokens do not reconstruct it, or if
    /// a log probability is positive or NaN.
    #[cfg(test)]
    pub fn score(&self, json_str: &str, tokens: &[Token<'_>]) -> Result<Confidence> {
        let json_bytes = json_str.as_bytes();

        let mut offsets = Vec::with_capacity(tokens.len() + 1);
        let mut logprobs = Vec::with_capacity(tokens.len());
        let mut position = 0usize;
        let mut first_difference = None;

        offsets.push(0);
        for token in tokens {
            let bytes = token.decoded_token.as_bytes();

            // Every offset below is derived from the tokens, so tokens covering
            // different text would not merely fail to score a value, they would
            // attach scores to the wrong ones. Comparing as we go costs one pass
            // instead of building the whole reconstruction to compare after.
            if first_difference.is_none() && position < json_bytes.len() {
                let overlap = (position + bytes.len()).min(json_bytes.len()) - position;
                let want = &json_bytes[position..position + overlap];
                let have = &bytes[..overlap];
                if want != have {
                    let at = want.iter().zip(have).position(|(a, b)| a != b).unwrap();
                    first_difference = Some(position + at);
                }
            }

            position += bytes.len();
            offsets.push(position);
            logprobs.push(token.logprob);
        }

        // The tokens have to *begin* with the JSON rather than match it exactly:
        // offsets are counted from the first token, so anything the model emitted
        // after the JSON, such as a chat template's end-of-turn marker, sits
        // beyond every value and cannot affect a score.
        if let Some(at) = first_difference {
            return Err(Error::TokensDoNotReconstruct {
                detail: format!(
                    "They first differ at byte {at}: the JSON has {:?}, the tokens have {:?}.",
                    snippet(json_bytes, at),
                    snippet_of_tokens(tokens, at),
                ),
            });
        }
        if position < json_bytes.len() {
            return Err(Error::TokensDoNotReconstruct {
                detail: format!(
                    "The tokens cover {position} bytes, which is short of the {} the \
                     JSON string needs.",
                    json_bytes.len()
                ),
            });
        }

        self.score_aligned(json_str, &offsets, &logprobs)
    }

    /// Score against token offsets already known to cover the document.
    ///
    /// The adapter has verified alignment against the raw byte stream, which is
    /// strictly stronger than the prefix check in [`ConfidenceScorer::score`], so it
    /// comes in here rather than reconstructing text to be compared again.
    pub(crate) fn score_aligned(
        &self,
        json_str: &str,
        offsets: &[usize],
        logprobs: &[f64],
    ) -> Result<Confidence> {
        self.validate_logprobs(logprobs)?;
        scan::Scan::new(json_str, offsets, logprobs, self.scorer).document()
    }

    fn validate_logprobs(&self, logprobs: &[f64]) -> Result<()> {
        // NaN compares false to every bound. Without an explicit rejection it
        // would slip past the positivity check and could become positive
        // infinity under the minimum scorer.
        if logprobs.iter().any(|value| value.is_nan()) {
            return Err(Error::NaNLogprob);
        }

        // A log probability is the log of a value in (0, 1], so it is never
        // positive. Letting one through produces a "probability" above 1, which
        // every caller comparing against a threshold would read as high
        // confidence.
        if let Some(largest) = logprobs
            .iter()
            .copied()
            .filter(|value| *value > 0.0)
            .fold(None, |acc: Option<f64>, v| {
                Some(acc.map_or(v, |a| a.max(v)))
            })
        {
            return Err(Error::PositiveLogprob { largest });
        }

        if logprobs.is_empty() {
            return Err(Error::TokensDoNotReconstruct {
                detail: "No tokens were supplied.".to_string(),
            });
        }

        Ok(())
    }

    pub(crate) fn score_text_completion(
        &self,
        response: &ChatCompletion,
    ) -> Result<super::tree::Confidence> {
        let aligned = response.aligned_tokens(0)?;
        self.validate_logprobs(&aligned.logprobs)?;
        Ok(super::tree::Confidence::Score(
            self.scorer.score(&aligned.logprobs),
        ))
    }

    pub(crate) fn score_enum_completion(&self, response: &ChatCompletion) -> Result<Confidence> {
        let aligned = response.aligned_tokens(0)?;
        self.validate_logprobs(&aligned.logprobs)?;
        let document = aligned.document();
        let label: String = serde_json::from_str(document).map_err(|error| Error::InvalidJson {
            at: error.column().saturating_sub(1),
            detail: error.to_string(),
        })?;
        if label.is_empty() {
            return Err(Error::NoLabelTokens);
        }
        let opening = document.find('"').unwrap();
        let closing = document.rfind('"').unwrap();
        let probabilities: Vec<f64> = aligned
            .logprobs
            .iter()
            .enumerate()
            .filter_map(|(index, &logprob)| {
                let start = aligned.window.offsets[index];
                let end = aligned.window.offsets[index + 1];
                let quote_only = end == start + 1 && (start == opening || start == closing);
                (end > opening && start <= closing && end > start && !quote_only).then_some(logprob)
            })
            .collect();
        if probabilities.is_empty() {
            return Err(Error::NoLabelTokens);
        }
        Ok(Confidence::Score(self.scorer.score(&probabilities)))
    }

    /// Probabilities for the JSON a chat completion returned, shaped like it.
    ///
    /// The completion adapter verifies byte alignment before scoring the structured answer.
    pub fn score_chat_completion(&self, response: &ChatCompletion) -> Result<Confidence> {
        self.score_chat_completion_at(response, 0)
    }

    /// As [`ConfidenceScorer::score_chat_completion`], selecting a choice for requests
    /// made with `n > 1`.
    pub fn score_chat_completion_at(
        &self,
        response: &ChatCompletion,
        choice_index: usize,
    ) -> Result<Confidence> {
        let aligned = response.aligned_tokens(choice_index)?;
        self.score_aligned(
            aligned.document(),
            &aligned.window.offsets,
            &aligned.logprobs,
        )
    }
}

#[cfg(test)]
fn snippet(bytes: &[u8], at: usize) -> String {
    String::from_utf8_lossy(&bytes[at..(at + 12).min(bytes.len())]).into_owned()
}

#[cfg(test)]
fn snippet_of_tokens(tokens: &[Token<'_>], at: usize) -> String {
    let mut out = String::new();
    let mut position = 0;
    for token in tokens {
        let bytes = token.decoded_token.as_bytes();
        if position + bytes.len() > at {
            let start = at.saturating_sub(position);
            out.push_str(&String::from_utf8_lossy(&bytes[start..]));
            if out.len() >= 12 {
                break;
            }
        }
        position += bytes.len();
    }
    out.chars().take(12).collect()
}
