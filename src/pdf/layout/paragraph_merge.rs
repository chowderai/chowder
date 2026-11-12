//! Render-time planning for paragraphs split across columns or pages.
//!
//! Heron correctly emits a separate block for each visual region. A continuation is therefore a
//! rendering relationship, not permission to absorb one `ContentBlock` into another: deleting
//! the later block also deletes its bbox and can move text out of its source page. This module keeps
//! the existing conservative text heuristic but returns a target index for each input block. The
//! markdown renderer can then join continuation fragments without mutating the page-local model.

use crate::pdf::layout::python_text::{py_is_alpha, py_strip, py_trim_end, py_trim_start};

/// The block fields needed by the continuation heuristic.
#[derive(Clone, Copy)]
pub(crate) struct ParagraphBlock<'a> {
    pub(crate) kind: &'a str,
    pub(crate) text: &'a str,
}

/// Sentence terminators (tighter than heading_classifier's — no `:`/`;`).
const TERMINATORS: [char; 4] = ['.', '!', '?', '\u{2026}'];
/// A single trailing closing-quote-class char stripped before checking the terminator
/// (`... company."` ends a sentence).
const CLOSERS: [char; 5] = ['"', '\u{201d}', '\u{2019}', '\'', ')'];

fn strip_trailing_closer(text: &str) -> &str {
    let s = py_trim_end(text);
    match s.chars().last() {
        Some(last) if CLOSERS.contains(&last) => py_trim_end(&s[..s.len() - last.len_utf8()]),
        _ => s,
    }
}

fn ends_with_terminator(text: &str) -> bool {
    strip_trailing_closer(text)
        .chars()
        .last()
        .is_some_and(|c| TERMINATORS.contains(&c))
}

/// First non-whitespace char is lowercase alphabetic — `into …` continues, `Into …`/`1. …` don't.
/// These are Python's `str.lstrip` / `str.isalpha` semantics because the renderer's text contract
/// is defined by those operations; Rust's similarly named predicates differ at Unicode edges.
fn starts_lower_alpha(text: &str) -> bool {
    py_trim_start(text)
        .chars()
        .next()
        .is_some_and(|c| py_is_alpha(c) && c.is_lowercase())
}

fn is_continuation(prev: ParagraphBlock<'_>, curr: ParagraphBlock<'_>) -> bool {
    prev.kind == "text"
        && curr.kind == "text"
        && !py_strip(prev.text).is_empty()
        && !py_strip(curr.text).is_empty()
        && !ends_with_terminator(prev.text)
        && starts_lower_alpha(curr.text)
}

/// Map every block to the earlier block whose rendered fragment it should continue.
///
/// A target equal to the block's own index starts a new rendered part. A smaller target means the
/// block remains independently addressable in the model, while its rendered fragment is appended
/// to the target with a single space. `open` tracks only the target and tail of the current
/// continuation chain because only its last fragment's sentence ending affects the next decision.
pub(crate) fn continuation_targets(blocks: &[ParagraphBlock<'_>]) -> Vec<usize> {
    let mut targets: Vec<usize> = (0..blocks.len()).collect();
    let mut open: Option<(usize, usize)> = None;

    for (index, block) in blocks.iter().copied().enumerate() {
        match block.kind {
            "text" if py_strip(block.text).is_empty() => {
                // An unrendered block has no prose semantics and must not sever a visual
                // continuation relationship between the surrounding text regions.
            }
            "text" => {
                if let Some((target, tail)) = open {
                    if is_continuation(blocks[tail], block) {
                        targets[index] = target;
                        open = Some((target, index));
                        continue;
                    }
                }
                open = Some((index, index));
            }
            "page_header" | "page_footer" => {}
            _ => open = None,
        }
    }
    targets
}

#[cfg(test)]
mod tests {
    use super::{continuation_targets, ParagraphBlock};

    fn block<'a>(kind: &'a str, text: &'a str) -> ParagraphBlock<'a> {
        ParagraphBlock { kind, text }
    }

    #[test]
    fn plans_a_continuation_without_dropping_its_index() {
        let blocks = [
            block("text", "the Entertainment Group"),
            block("text", "into two separate units."),
        ];
        assert_eq!(continuation_targets(&blocks), [0, 0]);
    }

    #[test]
    fn the_last_fragment_controls_a_continuation_chain() {
        let blocks = [
            block("text", "first fragment"),
            block("text", "second fragment."),
            block("text", "third paragraph"),
        ];
        assert_eq!(continuation_targets(&blocks), [0, 0, 2]);
    }

    #[test]
    fn page_furniture_is_skippable_but_structure_is_a_barrier() {
        let through_furniture = [
            block("text", "first fragment"),
            block("page_header", "Running header"),
            block("text", "continues here."),
        ];
        assert_eq!(continuation_targets(&through_furniture), [0, 1, 0]);

        let across_heading = [
            block("text", "first fragment"),
            block("section_header", "New section"),
            block("text", "continues here."),
        ];
        assert_eq!(continuation_targets(&across_heading), [0, 1, 2]);
    }
}
