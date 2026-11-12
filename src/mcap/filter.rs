//! Exact DataFusion predicate pushdown and MCAP-level matching.

use super::*;

#[derive(Clone, Debug)]
pub(super) struct McapFilter {
    pub(super) sources: Option<BTreeSet<String>>,
    pub(super) profiles: Option<BTreeSet<String>>,
    pub(super) libraries: Option<BTreeSet<String>>,
    pub(super) topics: Option<BTreeSet<String>>,
    pub(super) channel_ids: Option<BTreeSet<u16>>,
    pub(super) message_encodings: Option<BTreeSet<String>>,
    pub(super) schema_ids: Option<BTreeSet<u16>>,
    pub(super) schema_names: Option<BTreeSet<String>>,
    pub(super) schema_encodings: Option<BTreeSet<String>>,
    pub(super) sequences: Option<BTreeSet<u32>>,
    pub(super) sequence_start: u128,
    pub(super) sequence_end: u128,
    // MCAP's full unsigned time domain represented with an exclusive upper bound that can equal
    // u64::MAX + 1.
    pub(super) start: u128,
    pub(super) end: u128,
    pub(super) publish_start: u128,
    pub(super) publish_end: u128,
    pub(super) empty: bool,
}

impl Default for McapFilter {
    fn default() -> Self {
        Self {
            sources: None,
            profiles: None,
            libraries: None,
            topics: None,
            channel_ids: None,
            message_encodings: None,
            schema_ids: None,
            schema_names: None,
            schema_encodings: None,
            sequences: None,
            sequence_start: 0,
            sequence_end: u32::MAX as u128 + 1,
            start: 0,
            end: u64::MAX as u128 + 1,
            publish_start: 0,
            publish_end: u64::MAX as u128 + 1,
            empty: false,
        }
    }
}

impl McapFilter {
    /// Reference-frame media decoding may need messages preceding the first SQL-visible row. Keep
    /// every exact file/header/channel constraint, but broaden message-level ranges so planning
    /// retains the prerequisite chunks. The ordinary filter remains authoritative for emission.
    pub(super) fn media_prerequisites(&self) -> Self {
        if self.empty {
            return self.clone();
        }
        let mut prerequisite = self.clone();
        prerequisite.sequences = None;
        prerequisite.sequence_start = 0;
        prerequisite.sequence_end = u32::MAX as u128 + 1;
        prerequisite.start = 0;
        prerequisite.end = u64::MAX as u128 + 1;
        prerequisite.publish_start = 0;
        prerequisite.publish_end = u64::MAX as u128 + 1;
        prerequisite
    }

    pub(super) fn apply_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
                if let Some((name, op, value)) = column_literal(left, *op, right) {
                    self.apply_comparison(name, op, value);
                } else if let Some(swapped) = op.swap() {
                    if let Some((name, op, value)) = column_literal(right, swapped, left) {
                        self.apply_comparison(name, op, value);
                    }
                }
            }
            Expr::Between(Between {
                expr,
                negated: false,
                low,
                high,
            }) => {
                if let Expr::Column(column) = expr.as_ref() {
                    if let (Some(low), Some(high)) = (literal_value(low), literal_value(high)) {
                        self.apply_comparison(&column.name, Operator::GtEq, low);
                        self.apply_comparison(&column.name, Operator::LtEq, high);
                    }
                }
            }
            Expr::InList(list) if !list.negated => {
                if let Expr::Column(column) = list.expr.as_ref() {
                    if matches!(
                        column.name.as_str(),
                        "source"
                            | "profile"
                            | "library"
                            | "topic"
                            | "message_encoding"
                            | "schema_name"
                            | "schema_encoding"
                    ) {
                        let incoming: BTreeSet<String> = list
                            .list
                            .iter()
                            .filter_map(literal_value)
                            .filter_map(string_scalar)
                            .map(ToOwned::to_owned)
                            .collect();
                        self.intersect_strings(&column.name, incoming);
                    } else if matches!(column.name.as_str(), "channel_id" | "schema_id") {
                        let incoming: BTreeSet<u16> = list
                            .list
                            .iter()
                            .filter_map(literal_value)
                            .filter_map(uint16_scalar)
                            .collect();
                        self.intersect_ids(&column.name, incoming);
                    } else if column.name == "sequence" {
                        let incoming: BTreeSet<u32> = list
                            .list
                            .iter()
                            .filter_map(literal_value)
                            .filter_map(uint32_scalar)
                            .collect();
                        self.intersect_sequences(incoming);
                    }
                }
            }
            _ => {}
        }
        self.empty |= self.start >= self.end
            || self.publish_start >= self.publish_end
            || self.sequence_start >= self.sequence_end;
        self.empty |= self.sequences.as_ref().is_some_and(|sequences| {
            !sequences.iter().any(|sequence| {
                (*sequence as u128) >= self.sequence_start
                    && (*sequence as u128) < self.sequence_end
            })
        });
    }

    pub(super) fn apply_comparison(&mut self, name: &str, op: Operator, value: &ScalarValue) {
        if matches!(
            name,
            "source"
                | "profile"
                | "library"
                | "topic"
                | "message_encoding"
                | "schema_name"
                | "schema_encoding"
        ) {
            if op == Operator::Eq {
                if let Some(value) = string_scalar(value) {
                    self.intersect_strings(name, BTreeSet::from([value.to_owned()]));
                }
            }
            return;
        }
        if matches!(name, "channel_id" | "schema_id") {
            if op == Operator::Eq {
                if let Some(value) = uint16_scalar(value) {
                    self.intersect_ids(name, BTreeSet::from([value]));
                }
            }
            return;
        }
        if name == "sequence" {
            let Some(value) = integer_scalar(value) else {
                return;
            };
            apply_unsigned_comparison(
                &mut self.sequence_start,
                &mut self.sequence_end,
                &mut self.empty,
                value,
                op,
                u64::from(u32::MAX),
            );
            if op == Operator::Eq && !self.empty {
                self.intersect_sequences(BTreeSet::from([value as u32]));
            }
            return;
        }
        if !matches!(
            name,
            "log_time" | "log_time_ns" | "publish_time" | "publish_time_ns"
        ) {
            return;
        }
        // `log_time` is nullable above Arrow's signed timestamp range. A pushed predicate on that
        // column must exclude those MCAP values just as DataFusion's post-scan comparison would.
        let (start, end) = if matches!(name, "log_time" | "log_time_ns") {
            (&mut self.start, &mut self.end)
        } else {
            (&mut self.publish_start, &mut self.publish_end)
        };
        if matches!(name, "log_time" | "publish_time") {
            *end = (*end).min(i64::MAX as u128 + 1);
        }
        let Some(value) = time_scalar(value) else {
            return;
        };
        apply_unsigned_comparison(start, end, &mut self.empty, value, op, u64::MAX);
    }

    fn intersect_strings(&mut self, name: &str, incoming: BTreeSet<String>) {
        let slot = match name {
            "source" => &mut self.sources,
            "profile" => &mut self.profiles,
            "library" => &mut self.libraries,
            "topic" => &mut self.topics,
            "message_encoding" => &mut self.message_encodings,
            "schema_name" => &mut self.schema_names,
            "schema_encoding" => &mut self.schema_encodings,
            _ => return,
        };
        *slot = Some(match slot.take() {
            Some(current) => current.intersection(&incoming).cloned().collect(),
            None => incoming,
        });
        self.empty |= slot.as_ref().is_some_and(BTreeSet::is_empty);
    }

    fn intersect_sequences(&mut self, incoming: BTreeSet<u32>) {
        self.sequences = Some(match self.sequences.take() {
            Some(current) => current.intersection(&incoming).copied().collect(),
            None => incoming,
        });
        self.empty |= self.sequences.as_ref().is_some_and(BTreeSet::is_empty);
    }

    fn intersect_ids(&mut self, name: &str, incoming: BTreeSet<u16>) {
        let slot = match name {
            "channel_id" => &mut self.channel_ids,
            "schema_id" => &mut self.schema_ids,
            _ => return,
        };
        *slot = Some(match slot.take() {
            Some(current) => current.intersection(&incoming).copied().collect(),
            None => incoming,
        });
        self.empty |= slot.as_ref().is_some_and(BTreeSet::is_empty);
    }

    pub(super) fn matches_source(&self, source: &str) -> bool {
        self.sources
            .as_ref()
            .is_none_or(|sources| sources.contains(source))
    }

    pub(super) fn matches_header(&self, header: &Header) -> bool {
        self.profiles
            .as_ref()
            .is_none_or(|values| values.contains(&header.profile))
            && self
                .libraries
                .as_ref()
                .is_none_or(|values| values.contains(&header.library))
    }

    pub(super) fn has_header_constraints(&self) -> bool {
        self.profiles.is_some() || self.libraries.is_some()
    }

    pub(super) fn matches_channel(&self, channel: &Channel<'_>) -> bool {
        self.topics
            .as_ref()
            .is_none_or(|values| values.contains(&channel.topic))
            && self
                .channel_ids
                .as_ref()
                .is_none_or(|values| values.contains(&channel.id))
            && self
                .message_encodings
                .as_ref()
                .is_none_or(|values| values.contains(&channel.message_encoding))
            && self.schema_ids.as_ref().is_none_or(|values| {
                channel
                    .schema
                    .as_ref()
                    .is_some_and(|schema| values.contains(&schema.id))
            })
            && self.schema_names.as_ref().is_none_or(|values| {
                channel
                    .schema
                    .as_ref()
                    .is_some_and(|schema| values.contains(&schema.name))
            })
            && self.schema_encodings.as_ref().is_none_or(|values| {
                channel
                    .schema
                    .as_ref()
                    .is_some_and(|schema| values.contains(&schema.encoding))
            })
    }

    pub(super) fn has_channel_constraints(&self) -> bool {
        self.topics.is_some()
            || self.channel_ids.is_some()
            || self.message_encodings.is_some()
            || self.schema_ids.is_some()
            || self.schema_names.is_some()
            || self.schema_encodings.is_some()
    }

    pub(super) fn matches(
        &self,
        file_header: Option<&Header>,
        channel: &Channel<'_>,
        message: &MessageHeader,
    ) -> bool {
        !self.empty
            && (!self.has_header_constraints()
                || file_header.is_some_and(|header| self.matches_header(header)))
            && self.matches_channel(channel)
            && self
                .sequences
                .as_ref()
                .is_none_or(|values| values.contains(&message.sequence))
            && (message.sequence as u128) >= self.sequence_start
            && (message.sequence as u128) < self.sequence_end
            && (message.log_time as u128) >= self.start
            && (message.log_time as u128) < self.end
            && (message.publish_time as u128) >= self.publish_start
            && (message.publish_time as u128) < self.publish_end
    }

    pub(super) fn matches_media_prerequisite(
        &self,
        file_header: Option<&Header>,
        channel: &Channel<'_>,
    ) -> bool {
        !self.empty
            && (!self.has_header_constraints()
                || file_header.is_some_and(|header| self.matches_header(header)))
            && self.matches_channel(channel)
    }

    pub(super) fn has_nonindexed_message_constraints(&self) -> bool {
        self.sequences.is_some()
            || self.sequence_start != 0
            || self.sequence_end != u32::MAX as u128 + 1
            || self.publish_start != 0
            || self.publish_end != u64::MAX as u128 + 1
    }

    /// Whether every message in an already source/header-matched file is eligible.
    pub(super) fn has_unrestricted_message_rows(&self) -> bool {
        !self.empty
            && !self.has_channel_constraints()
            && !self.has_nonindexed_message_constraints()
            && self.start == 0
            && self.end == u64::MAX as u128 + 1
    }

    /// Source/channel predicates can be applied to discovery or Summary metadata. Time predicates
    /// cannot use whole-file Statistics because they do not count arbitrary intervals.
    pub(super) fn has_unrestricted_time(&self) -> bool {
        self.start == 0 && self.end == u64::MAX as u128 + 1
    }

    pub(super) fn has_indexed_message_constraints(&self) -> bool {
        self.has_channel_constraints() || !self.has_unrestricted_time()
    }

    pub(super) fn message_index_can_prune_chunk(
        &self,
        summary: &Summary,
        chunk: &ChunkIndex,
    ) -> bool {
        if self.start > chunk.message_start_time as u128
            || self.end <= chunk.message_end_time as u128
        {
            return true;
        }
        chunk.message_index_offsets.keys().any(|channel_id| {
            summary
                .channels
                .get(channel_id)
                .is_some_and(|channel| !self.matches_channel(channel))
        })
    }
}

fn literal_value(expr: &Expr) -> Option<&ScalarValue> {
    let Expr::Literal(value, _) = expr else {
        return None;
    };
    Some(value)
}

fn column_literal<'a>(
    column: &'a Expr,
    op: Operator,
    literal: &'a Expr,
) -> Option<(&'a str, Operator, &'a ScalarValue)> {
    let Expr::Column(column) = column else {
        return None;
    };
    Some((&column.name, op, literal_value(literal)?))
}

pub(super) fn string_scalar(value: &ScalarValue) -> Option<&str> {
    match value {
        ScalarValue::Utf8(Some(value))
        | ScalarValue::Utf8View(Some(value))
        | ScalarValue::LargeUtf8(Some(value)) => Some(value),
        _ => None,
    }
}

fn uint16_scalar(value: &ScalarValue) -> Option<u16> {
    integer_scalar(value).and_then(|value| u16::try_from(value).ok())
}

fn uint32_scalar(value: &ScalarValue) -> Option<u32> {
    integer_scalar(value).and_then(|value| u32::try_from(value).ok())
}

fn integer_scalar(value: &ScalarValue) -> Option<i128> {
    match value {
        ScalarValue::UInt8(Some(value)) => Some(*value as i128),
        ScalarValue::UInt16(Some(value)) => Some(*value as i128),
        ScalarValue::UInt32(Some(value)) => Some(*value as i128),
        ScalarValue::UInt64(Some(value)) => Some(*value as i128),
        ScalarValue::Int8(Some(value)) => Some(*value as i128),
        ScalarValue::Int16(Some(value)) => Some(*value as i128),
        ScalarValue::Int32(Some(value)) => Some(*value as i128),
        ScalarValue::Int64(Some(value)) => Some(*value as i128),
        _ => None,
    }
}

pub(super) fn time_scalar(value: &ScalarValue) -> Option<i128> {
    match value {
        ScalarValue::TimestampNanosecond(Some(value), _) => Some(*value as i128),
        value => integer_scalar(value),
    }
}

fn apply_unsigned_comparison(
    start: &mut u128,
    end: &mut u128,
    empty: &mut bool,
    value: i128,
    op: Operator,
    max: u64,
) {
    let domain_end = max as i128 + 1;
    match op {
        Operator::Eq => {
            if value < 0 || value >= domain_end {
                *empty = true;
            } else {
                let value = value as u128;
                *start = (*start).max(value);
                *end = (*end).min(value + 1);
            }
        }
        Operator::Gt => {
            if value >= max as i128 {
                *empty = true;
            } else if value >= -1 {
                *start = (*start).max((value + 1) as u128);
            }
        }
        Operator::GtEq => {
            if value >= domain_end {
                *empty = true;
            } else if value > 0 {
                *start = (*start).max(value as u128);
            }
        }
        Operator::Lt => {
            if value <= 0 {
                *empty = true;
            } else if value < domain_end {
                *end = (*end).min(value as u128);
            }
        }
        Operator::LtEq => {
            if value < 0 {
                *empty = true;
            } else if value < max as i128 {
                *end = (*end).min(value as u128 + 1);
            }
        }
        _ => {}
    }
}

fn supported_comparison(name: &str, op: Operator, value: &ScalarValue) -> bool {
    match name {
        "source" | "profile" | "library" | "topic" | "message_encoding" | "schema_name"
        | "schema_encoding" => op == Operator::Eq && string_scalar(value).is_some(),
        "channel_id" | "schema_id" => op == Operator::Eq && uint16_scalar(value).is_some(),
        "sequence" => {
            matches!(
                op,
                Operator::Eq | Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq
            ) && integer_scalar(value).is_some()
        }
        "log_time" | "log_time_ns" | "publish_time" | "publish_time_ns" => {
            matches!(
                op,
                Operator::Eq | Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq
            ) && time_scalar(value).is_some()
        }
        _ => false,
    }
}

pub(super) fn is_pushable_filter(expr: &Expr) -> bool {
    match expr {
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
            column_literal(left, *op, right)
                .is_some_and(|(name, op, value)| supported_comparison(name, op, value))
                || op.swap().is_some_and(|swapped| {
                    column_literal(right, swapped, left)
                        .is_some_and(|(name, op, value)| supported_comparison(name, op, value))
                })
        }
        Expr::Between(Between {
            expr,
            negated: false,
            low,
            high,
        }) => {
            let Expr::Column(column) = expr.as_ref() else {
                return false;
            };
            matches!(
                column.name.as_str(),
                "sequence" | "log_time" | "log_time_ns" | "publish_time" | "publish_time_ns"
            ) && literal_value(low)
                .is_some_and(|value| supported_comparison(&column.name, Operator::GtEq, value))
                && literal_value(high)
                    .is_some_and(|value| supported_comparison(&column.name, Operator::LtEq, value))
        }
        Expr::InList(list) if !list.negated && !list.list.is_empty() => {
            let Expr::Column(column) = list.expr.as_ref() else {
                return false;
            };
            match column.name.as_str() {
                "source" | "profile" | "library" | "topic" | "message_encoding" | "schema_name"
                | "schema_encoding" => list
                    .list
                    .iter()
                    .all(|item| literal_value(item).and_then(string_scalar).is_some()),
                "channel_id" | "schema_id" => list
                    .list
                    .iter()
                    .all(|item| literal_value(item).and_then(uint16_scalar).is_some()),
                "sequence" => list
                    .list
                    .iter()
                    .all(|item| literal_value(item).and_then(integer_scalar).is_some()),
                _ => false,
            }
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::logical_expr::{col, lit};

    #[test]
    fn between_uses_the_same_scalar_contract_as_comparisons() {
        let timestamp = ScalarValue::TimestampNanosecond(Some(10), None);
        assert!(!is_pushable_filter(
            &col("sequence").between(lit(timestamp.clone()), lit(timestamp.clone()))
        ));
        assert!(is_pushable_filter(
            &col("log_time").between(lit(timestamp.clone()), lit(timestamp))
        ));
        assert!(is_pushable_filter(
            &col("sequence").between(lit(1_u32), lit(10_u32))
        ));
    }

    #[test]
    fn channel_ids_use_checked_shared_integer_conversion() {
        assert_eq!(uint16_scalar(&ScalarValue::UInt8(Some(7))), Some(7));
        assert_eq!(uint16_scalar(&ScalarValue::Int8(Some(7))), Some(7));
        assert_eq!(uint16_scalar(&ScalarValue::Int8(Some(-1))), None);
        assert_eq!(uint16_scalar(&ScalarValue::UInt64(Some(65536))), None);
        assert_eq!(uint16_scalar(&ScalarValue::UInt16(None)), None);
    }
}
