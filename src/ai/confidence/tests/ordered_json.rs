//! An independent JSON oracle with insertion-ordered objects for scoring tests.
//!
//! Keep this representation local to the tests: enabling serde_json/preserve_order
//! would also change engine schema serialization, prompts and cache hashes in test builds.

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

#[derive(Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub(super) enum OrderedValue {
    Object(IndexMap<String, OrderedValue>),
    Array(Vec<OrderedValue>),
    String(String),
    Number(serde_json::Number),
    Bool(bool),
    Null,
}

impl OrderedValue {
    pub(super) fn is_scalar(&self) -> bool {
        !matches!(self, Self::Object(_) | Self::Array(_))
    }
}

#[test]
fn oracle_keeps_nested_order_and_last_duplicate_value_at_first_position() {
    let value: OrderedValue =
        serde_json::from_str(r#"{"z":0,"a":{"y":1,"b":2,"y":3},"z":4}"#).unwrap();
    assert_eq!(
        serde_json::to_string(&value).unwrap(),
        r#"{"z":4,"a":{"y":3,"b":2}}"#,
    );
}
