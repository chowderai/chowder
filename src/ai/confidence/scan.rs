//! Walk a JSON document and score each scalar as it is found.
//!
//! Values are located by parse position rather than by matching re-serialized
//! text, so the spans are exact no matter how the document was formatted and the
//! raw text of a value is always a plain slice of the source.
//!
//! # How this differs from the Python original
//!
//! The Python scanner returns a *skeleton* with an empty slot per scalar plus a
//! list of *placements*, each holding a reference to the container to mutate and
//! the key to mutate it at. `ConfidenceScorer.score` then fills those slots in reverse.
//! Rust cannot hand out aliased mutable references into a half-built tree, so
//! that design does not survive the port.
//!
//! It also turns out not to be needed. The token offsets and log probabilities
//! are known *before* the walk begins, so a scalar can be scored the moment it is
//! located and the `Confidence` tree built directly, in one forward pass. The
//! reverse fill existed to make a repeated key resolve to the occurrence
//! `json.loads` keeps; inserting forward into an `IndexMap` does that on its own,
//! because a later insert overwrites the value in place. The whole `Placement`
//! concept, and the subtlety of iterating backwards, disappears.
//!
//! # Bytes, not characters
//!
//! Python indexes strings by code point while tokens carry bytes, which is why
//! the original has to walk the content re-encoding each character to work out
//! token boundaries. Rust's `str` is UTF-8 already, so everything here is a byte
//! offset and that whole step is gone.

use super::error::{Error, Result};
use super::scorer::Scorer;
use super::tree::Confidence;
use indexmap::IndexMap;

/// Maximum nesting the scanner will follow.
///
/// This limit is load-bearing in a way it is not in Python. There, blowing the
/// stack raises `RecursionError`, which the original catches and turns into a
/// `ValueError`. Here it would overflow the real stack and abort the process --
/// no unwinding, no `Result`, nothing a caller could catch. So depth is counted
/// explicitly and refused before the stack is at risk.
///
/// 256 is chosen against measured stack cost, not guessed. `examples/stack_probe`
/// bisects the minimum stack a scan completes in:
///
/// | profile | bytes/level | at depth 256 |
/// |---------|-------------|--------------|
/// | debug   | ~1710       | ~423 KiB     |
/// | release | ~530        | ~135 KiB     |
///
/// Debug binds, and 423 KiB leaves 4.8x headroom inside the 2 MiB Rust gives a
/// spawned thread by default. Raising this to 512 would still fit, but at 2.4x
/// in debug, which is thin for a library that cannot know its caller's stack.
/// For comparison, serde_json's own default limit is 128 -- the ecosystem norm
/// is lower still, for exactly this reason.
///
/// The cost is a real divergence: CPython's ceiling for this shape measures
/// between 400 and 600 levels, so a document nesting 257-400 deep is one the
/// Python package scores and this refuses. No structured output nests anywhere
/// near that, and the alternative to refusing is an uncatchable abort.
///
/// To remove the limit entirely, the walk would have to hold its own stack on
/// the heap rather than recursing. That decouples depth from the real stack
/// completely, at the cost of a noticeably less readable scanner.
pub const MAX_DEPTH: usize = 256;

/// The four characters Python's `json` module treats as whitespace, which is
/// what the original scanner skips. Not `u8::is_ascii_whitespace`, which also
/// accepts form feed and would accept documents `json.loads` rejects.
const WHITESPACE: [u8; 4] = *b" \t\n\r";

pub(crate) struct Scan<'a> {
    src: &'a [u8],
    /// The same bytes as `src`. Kept so a key can be sliced out as text without
    /// re-validating UTF-8 that the caller's `&str` already guarantees.
    text: &'a str,
    /// Byte offset each token starts at, with a final entry for the end. Sorted
    /// non-decreasing; an empty token shares the offset of the one after it.
    offsets: &'a [usize],
    logprobs: &'a [f64],
    scorer: Scorer,
    idx: usize,
    depth: usize,
}

impl<'a> Scan<'a> {
    pub(crate) fn new(
        src: &'a str,
        offsets: &'a [usize],
        logprobs: &'a [f64],
        scorer: Scorer,
    ) -> Self {
        Scan {
            src: src.as_bytes(),
            text: src,
            offsets,
            logprobs,
            scorer,
            idx: 0,
            depth: 0,
        }
    }

    /// Scan the whole document, rejecting trailing content.
    ///
    /// The Python original gets this rejection from a separate `json.loads` pass
    /// whose only purpose is validation -- the scanner alone is lenient about
    /// trailing content and stray commas. Scanning strictly here does both jobs
    /// at once, so the document is walked once rather than twice.
    pub(crate) fn document(mut self) -> Result<Confidence> {
        self.skip_whitespace();
        let confidence = self.value()?;
        self.skip_whitespace();
        if self.idx < self.src.len() {
            return Err(Error::InvalidJson {
                at: self.idx,
                detail: "extra data after the JSON value".to_string(),
            });
        }
        Ok(confidence)
    }

    fn skip_whitespace(&mut self) {
        while self.idx < self.src.len() && WHITESPACE.contains(&self.src[self.idx]) {
            self.idx += 1;
        }
    }

    fn peek(&self) -> Result<u8> {
        self.src.get(self.idx).copied().ok_or(Error::InvalidJson {
            at: self.idx,
            detail: "unexpected end of input".to_string(),
        })
    }

    fn expect(&mut self, byte: u8) -> Result<()> {
        if self.peek()? != byte {
            return Err(Error::InvalidJson {
                at: self.idx,
                detail: format!("expected {:?}", byte as char),
            });
        }
        self.idx += 1;
        Ok(())
    }

    fn value(&mut self) -> Result<Confidence> {
        match self.peek()? {
            b'{' => self.object(),
            b'[' => self.array(),
            _ => {
                // A string, number, or literal -- none of which contain another
                // value, so this is a scalar and gets a score.
                let start = self.idx;
                self.scalar()?;
                Ok(Confidence::Score(self.score_span(start, self.idx)))
            }
        }
    }

    fn object(&mut self) -> Result<Confidence> {
        self.enter()?;
        let mut fields: IndexMap<String, Confidence> = IndexMap::new();
        self.idx += 1; // past '{'

        self.skip_whitespace();
        if self.peek()? == b'}' {
            self.idx += 1;
            self.depth -= 1;
            return Ok(Confidence::Object(fields));
        }

        loop {
            self.skip_whitespace();
            if self.peek()? != b'"' {
                return Err(Error::InvalidJson {
                    at: self.idx,
                    detail: "expected a string key".to_string(),
                });
            }
            let key_start = self.idx;
            self.string()?;
            // The overwhelmingly common case is a key with no escapes, which is
            // already exactly the text wanted: slice it out of the original
            // `&str` and copy once. `decode_string` is only for the rest.
            let body = &self.src[key_start + 1..self.idx - 1];
            let key = if body.contains(&b'\\') {
                decode_string(body).map_err(|()| Error::InvalidJson {
                    at: key_start,
                    detail: "object key contains an unpaired Unicode surrogate escape".to_string(),
                })?
            } else {
                self.text[key_start + 1..self.idx - 1].to_owned()
            };

            self.skip_whitespace();
            self.expect(b':')?;
            self.skip_whitespace();

            // Insert, not entry(): a repeated key must overwrite, so that the
            // last occurrence wins exactly as json.loads has it. IndexMap keeps
            // the first occurrence's position while taking the later value,
            // which is also what a Python dict does.
            fields.insert(key, self.value()?);

            self.skip_whitespace();
            match self.peek()? {
                b',' => self.idx += 1,
                b'}' => {
                    self.idx += 1;
                    self.depth -= 1;
                    return Ok(Confidence::Object(fields));
                }
                _ => {
                    return Err(Error::InvalidJson {
                        at: self.idx,
                        detail: "expected ',' or '}'".to_string(),
                    })
                }
            }
        }
    }

    fn array(&mut self) -> Result<Confidence> {
        self.enter()?;
        let mut items = Vec::new();
        self.idx += 1; // past '['

        self.skip_whitespace();
        if self.peek()? == b']' {
            self.idx += 1;
            self.depth -= 1;
            return Ok(Confidence::Array(items));
        }

        loop {
            self.skip_whitespace();
            items.push(self.value()?);

            self.skip_whitespace();
            match self.peek()? {
                b',' => self.idx += 1,
                b']' => {
                    self.idx += 1;
                    self.depth -= 1;
                    return Ok(Confidence::Array(items));
                }
                _ => {
                    return Err(Error::InvalidJson {
                        at: self.idx,
                        detail: "expected ',' or ']'".to_string(),
                    })
                }
            }
        }
    }

    fn enter(&mut self) -> Result<()> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err(Error::TooDeep { at: self.idx });
        }
        Ok(())
    }

    /// Advance past a scalar, validating it. The value itself is not decoded --
    /// only its span matters, and the span is what gets scored.
    fn scalar(&mut self) -> Result<()> {
        match self.peek()? {
            b'"' => self.string(),
            b't' => self.literal(b"true"),
            b'f' => self.literal(b"false"),
            b'n' => {
                // `null` and `NaN` both start with an n... only in the sense
                // that Python accepts both; `NaN` is capitalised, so no overlap.
                self.literal(b"null")
            }
            // Python's json module accepts NaN, Infinity and -Infinity by
            // default, and the package scores documents containing them today.
            // serde_json rejects all three, so accepting them here is a
            // deliberate choice to match the original rather than the ecosystem.
            b'N' => self.literal(b"NaN"),
            b'I' => self.literal(b"Infinity"),
            b'-' if self.src.get(self.idx + 1) == Some(&b'I') => {
                self.idx += 1;
                self.literal(b"Infinity")
            }
            b'-' | b'0'..=b'9' => self.number(),
            other => Err(Error::InvalidJson {
                at: self.idx,
                detail: format!("unexpected {:?}", other as char),
            }),
        }
    }

    fn literal(&mut self, word: &[u8]) -> Result<()> {
        if self.src[self.idx..].starts_with(word) {
            self.idx += word.len();
            Ok(())
        } else {
            Err(Error::InvalidJson {
                at: self.idx,
                detail: format!("expected {}", String::from_utf8_lossy(word)),
            })
        }
    }

    /// `-? (0 | [1-9][0-9]*) (\.[0-9]+)? ([eE][+-]?[0-9]+)?`
    fn number(&mut self) -> Result<()> {
        let start = self.idx;
        if self.peek()? == b'-' {
            self.idx += 1;
        }

        match self.peek()? {
            // A leading zero admits no more digits, so "01" is two values and
            // the document is rejected for trailing content rather than here.
            b'0' => self.idx += 1,
            b'1'..=b'9' => {
                while matches!(self.src.get(self.idx), Some(b'0'..=b'9')) {
                    self.idx += 1;
                }
            }
            _ => {
                return Err(Error::InvalidJson {
                    at: self.idx,
                    detail: "expected a digit".to_string(),
                })
            }
        }

        if self.src.get(self.idx) == Some(&b'.') {
            self.idx += 1;
            if !matches!(self.src.get(self.idx), Some(b'0'..=b'9')) {
                return Err(Error::InvalidJson {
                    at: self.idx,
                    detail: "expected a digit after the decimal point".to_string(),
                });
            }
            while matches!(self.src.get(self.idx), Some(b'0'..=b'9')) {
                self.idx += 1;
            }
        }

        if matches!(self.src.get(self.idx), Some(b'e' | b'E')) {
            self.idx += 1;
            if matches!(self.src.get(self.idx), Some(b'+' | b'-')) {
                self.idx += 1;
            }
            if !matches!(self.src.get(self.idx), Some(b'0'..=b'9')) {
                return Err(Error::InvalidJson {
                    at: self.idx,
                    detail: "expected a digit in the exponent".to_string(),
                });
            }
            while matches!(self.src.get(self.idx), Some(b'0'..=b'9')) {
                self.idx += 1;
            }
        }

        debug_assert!(self.idx > start);
        Ok(())
    }

    /// Advance past a string, validating escapes. Leaves `idx` just past the
    /// closing quote.
    fn string(&mut self) -> Result<()> {
        self.expect(b'"')?;
        loop {
            let byte = self.peek()?;
            match byte {
                b'"' => {
                    self.idx += 1;
                    return Ok(());
                }
                b'\\' => {
                    self.idx += 1;
                    match self.peek()? {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => self.idx += 1,
                        b'u' => {
                            self.idx += 1;
                            for _ in 0..4 {
                                let digit = self.peek()?;
                                if !digit.is_ascii_hexdigit() {
                                    return Err(Error::InvalidJson {
                                        at: self.idx,
                                        detail: "invalid \\u escape".to_string(),
                                    });
                                }
                                self.idx += 1;
                            }
                        }
                        other => {
                            return Err(Error::InvalidJson {
                                at: self.idx,
                                detail: format!("invalid escape {:?}", other as char),
                            })
                        }
                    }
                }
                // Python's json rejects unescaped control characters unless
                // strict=False, and the package never passes strict=False.
                0x00..=0x1f => {
                    return Err(Error::InvalidJson {
                        at: self.idx,
                        detail: format!("unescaped control character {byte:#04x}"),
                    })
                }
                _ => self.idx += 1,
            }
        }
    }

    /// The score for the value spanning `[start, end)` in bytes.
    ///
    /// A value rarely begins or ends exactly where a token does, so it is scored
    /// from the token holding its first byte through the token holding its last.
    /// That is the smallest run of whole tokens covering it.
    fn score_span(&self, start: usize, end: usize) -> f64 {
        let first = self.token_at(start);
        let last = self.token_at(end - 1);
        self.scorer.score(&self.logprobs[first..=last])
    }

    /// The index of the token whose bytes contain `byte_index`.
    ///
    /// `offsets` holds the byte each token starts at, in non-decreasing order,
    /// so the token wanted is the last one starting at or before `byte_index`.
    /// `partition_point` returns the position just past the last entry that is
    /// `<= byte_index`, hence the minus one -- the same reasoning as the
    /// original's `bisect_right`. An empty token shares the offset of the one
    /// after it, and landing past the last equal entry takes the later token, so
    /// an empty token is never scored on its own.
    fn token_at(&self, byte_index: usize) -> usize {
        let position = self.offsets.partition_point(|&offset| offset <= byte_index);
        // Saturating and clamping are belt-and-braces: the caller has already
        // checked the tokens cover the whole document, so position is in
        // [1, logprobs.len()] for every byte index the scanner produces.
        position.saturating_sub(1).min(self.logprobs.len() - 1)
    }
}

/// Decode the body of a JSON string literal, quotes already stripped.
///
/// Only object keys need this, and only those containing an escape -- a scalar's
/// score comes from its span, so its text is never reconstructed. Rust strings
/// cannot represent Python's lone-surrogate code points; rejecting such a key is
/// safer than mapping distinct keys onto the same replacement character.
fn decode_string(body: &[u8]) -> std::result::Result<String, ()> {
    let mut out = String::with_capacity(body.len());
    let mut idx = 0;
    while idx < body.len() {
        if body[idx] != b'\\' {
            let start = idx;
            while idx < body.len() && body[idx] != b'\\' {
                idx += 1;
            }
            out.push_str(&String::from_utf8_lossy(&body[start..idx]));
            continue;
        }
        idx += 1;
        let escape = body[idx];
        idx += 1;
        match escape {
            b'"' => out.push('"'),
            b'\\' => out.push('\\'),
            b'/' => out.push('/'),
            b'b' => out.push('\u{0008}'),
            b'f' => out.push('\u{000c}'),
            b'n' => out.push('\n'),
            b'r' => out.push('\r'),
            b't' => out.push('\t'),
            b'u' => {
                let unit = hex4(&body[idx..idx + 4]);
                idx += 4;
                // A high surrogate followed by \u and a low surrogate is one
                // character; anything else falls back to the replacement char.
                if (0xd800..0xdc00).contains(&unit)
                    && body.get(idx) == Some(&b'\\')
                    && body.get(idx + 1) == Some(&b'u')
                {
                    let low = hex4(&body[idx + 2..idx + 6]);
                    if (0xdc00..0xe000).contains(&low) {
                        idx += 6;
                        let combined = 0x10000 + ((unit - 0xd800) << 10) + (low - 0xdc00);
                        out.push(char::from_u32(combined).ok_or(())?);
                        continue;
                    }
                }
                out.push(char::from_u32(unit).ok_or(())?);
            }
            _ => unreachable!("escapes were validated during the scan"),
        }
    }
    Ok(out)
}

fn hex4(digits: &[u8]) -> u32 {
    digits.iter().fold(0u32, |acc, &digit| {
        acc * 16 + (digit as char).to_digit(16).unwrap_or(0)
    })
}
