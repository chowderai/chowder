//! Scoring regression and property suites retained from the pinned confidence scoring source revision.

use super::chat_completion::ChatCompletion;
use super::error::Error;
use super::scan::MAX_DEPTH;
use super::scorer::Scorer;
use super::scoring::{ConfidenceScorer, Token};
use super::tree::{Confidence, PathSegment};

mod api;
mod depth;
mod fixtures;
mod ordered_json;
mod properties;
mod real_tokenizations;
mod scoring_cases;
