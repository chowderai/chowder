//! Exact aggregate fast paths backed by MCAP summaries and message indexes.

use super::*;

impl McapExec {
    /// Exact grouped rows from MCAP summary metadata.
    ///
    /// Repartitioning may split one file into many [`McapWork::Indexed`] chunk groups, all sharing
    /// the same Summary. Count each source once. Returning `None` is deliberately conservative: the
    /// optimizer then leaves the ordinary message scan untouched for an indexless file, incomplete
    /// summary, unsupported grouping field, or time predicate.
    pub(super) fn exact_summary_aggregate(
        &self,
        spec: &SummaryAggregateSpec,
    ) -> Option<Vec<SummaryAggregateRow>> {
        if self.filter.empty {
            return Some(if spec.groups.is_empty() && !spec.aggregates.is_empty() {
                vec![SummaryAggregateRow {
                    groups: Vec::new(),
                    aggregates: spec
                        .aggregates
                        .iter()
                        .map(|aggregate| match aggregate {
                            SummaryAggregate::Count => ScalarValue::Int64(Some(0)),
                            aggregate => aggregate.scalar(None).expect("time aggregate scalar"),
                        })
                        .collect(),
                }]
            } else {
                Vec::new()
            });
        }
        if !self.filter.has_unrestricted_time() {
            return None;
        }
        if self.filter.has_nonindexed_message_constraints() {
            return None;
        }
        if spec
            .aggregates
            .iter()
            .any(|aggregate| !matches!(aggregate, SummaryAggregate::Count))
        {
            return self.exact_summary_time_aggregate(spec);
        }

        let mut seen_sources = BTreeSet::new();
        let mut rows = BTreeMap::<Vec<SummaryValue>, i64>::new();
        if spec.groups.is_empty() {
            rows.insert(Vec::new(), 0);
        }
        for work in self.partitions.iter().flatten() {
            let McapWork::Indexed {
                object,
                summary,
                header,
                file_metadata,
                ..
            } = work
            else {
                return None;
            };
            if !seen_sources.insert(object.source.clone()) {
                continue;
            }
            let stats = summary.stats.as_ref()?;
            // File-level dimensions need neither Channel records nor a per-channel loop. Statistics
            // prove whether the file contributes a row and provide its exact message count, while
            // the projected values were already loaded once during object preparation.
            if !self.filter.has_channel_constraints()
                && !spec.groups.is_empty()
                && spec.groups.iter().all(SummaryGroupExpr::is_file_column)
            {
                if stats.message_count == 0 {
                    continue;
                }
                let key = spec
                    .groups
                    .iter()
                    .map(|group| {
                        group.value(object, header.as_deref(), file_metadata.as_ref(), None)
                    })
                    .collect::<Option<Vec<_>>>()?;
                let count = rows.entry(key).or_default();
                if spec.has_count() {
                    *count = count.checked_add(i64::try_from(stats.message_count).ok()?)?;
                }
                continue;
            }
            if !summary_channels_complete(summary) {
                return None;
            }
            // A calendar expression needs no per-message timestamps when the exact file bounds
            // evaluate to the same bucket: every timestamp between those bounds necessarily has
            // that key. Evaluate the already-planned DataFusion expression rather than duplicating
            // its date/time semantics. A boundary-crossing (or invalid) file declines this Summary
            // path and is answered by Message Indexes below.
            let time_values = spec
                .groups
                .iter()
                .map(|group| match group {
                    SummaryGroupExpr::Column(_) => Some(None),
                    SummaryGroupExpr::LogTime(expr) => expr
                        .single_bucket(stats.message_start_time, stats.message_end_time)
                        .map(Some),
                })
                .collect::<Option<Vec<_>>>()?;
            for (channel_id, message_count) in &stats.channel_message_counts {
                if *message_count == 0 {
                    continue;
                }
                let channel = summary.channels.get(channel_id)?;
                if !self.filter.matches_channel(channel) {
                    continue;
                }
                let key = spec
                    .groups
                    .iter()
                    .zip(&time_values)
                    .map(|(group, time_value)| match time_value {
                        Some(value) => Some(value.clone()),
                        None => group.value(
                            object,
                            header.as_deref(),
                            file_metadata.as_ref(),
                            Some(channel),
                        ),
                    })
                    .collect::<Option<Vec<_>>>()?;
                let count = rows.entry(key).or_default();
                if spec.has_count() {
                    *count = count.checked_add(i64::try_from(*message_count).ok()?)?;
                }
            }
        }
        Some(
            rows.into_iter()
                .map(|(groups, count)| SummaryAggregateRow {
                    groups,
                    aggregates: spec
                        .aggregates
                        .iter()
                        .map(|aggregate| match aggregate {
                            SummaryAggregate::Count => ScalarValue::Int64(Some(count)),
                            _ => unreachable!("time aggregates use the Statistics path"),
                        })
                        .collect(),
                })
                .collect(),
        )
    }

    /// Whole-file Statistics carry exact global message bounds but no per-channel bounds. Use
    /// them only when channel predicates cannot narrow the population and every group key is a
    /// file-level value. Timestamp aggregates preserve the scan column's NULL semantics above
    /// Arrow's signed nanosecond domain; ambiguous mixed-domain maxima conservatively fall back.
    fn exact_summary_time_aggregate(
        &self,
        spec: &SummaryAggregateSpec,
    ) -> Option<Vec<SummaryAggregateRow>> {
        if self.filter.has_channel_constraints()
            || spec.groups.iter().any(|group| !group.is_file_column())
        {
            return None;
        }

        #[derive(Default)]
        struct State {
            count: i64,
            min: Option<u64>,
            max: Option<u64>,
        }

        let mut seen_sources = BTreeSet::new();
        let mut states = BTreeMap::<Vec<SummaryValue>, State>::new();
        for work in self.partitions.iter().flatten() {
            let McapWork::Indexed {
                object,
                summary,
                header,
                file_metadata,
                ..
            } = work
            else {
                return None;
            };
            if !seen_sources.insert(object.source.clone()) {
                continue;
            }
            let stats = summary.stats.as_ref()?;
            if stats.message_count == 0 {
                continue;
            }
            let key = spec
                .groups
                .iter()
                .map(|group| group.value(object, header.as_deref(), file_metadata.as_ref(), None))
                .collect::<Option<Vec<_>>>()?;
            let state = states.entry(key).or_default();
            state.count = state
                .count
                .checked_add(i64::try_from(stats.message_count).ok()?)?;
            state.min = Some(state.min.map_or(stats.message_start_time, |current| {
                current.min(stats.message_start_time)
            }));
            state.max = Some(state.max.map_or(stats.message_end_time, |current| {
                current.max(stats.message_end_time)
            }));
        }
        if states.is_empty() && spec.groups.is_empty() {
            states.insert(Vec::new(), State::default());
        }

        states
            .into_iter()
            .map(|(groups, state)| {
                let aggregates = spec
                    .aggregates
                    .iter()
                    .map(|aggregate| match aggregate {
                        SummaryAggregate::Count => Some(ScalarValue::Int64(Some(state.count))),
                        SummaryAggregate::MinLogTime { raw: false }
                            if state.min.is_some_and(|value| value > i64::MAX as u64) =>
                        {
                            aggregate.scalar(None)
                        }
                        SummaryAggregate::MaxLogTime { raw: false }
                            if state.max.is_some_and(|value| value > i64::MAX as u64)
                                && state.min.is_some_and(|value| value <= i64::MAX as u64) =>
                        {
                            // Some rows are NULL and some representable. Statistics do not reveal
                            // the largest representable time, so a metadata answer is not exact.
                            None
                        }
                        SummaryAggregate::MinLogTime { .. } => aggregate.scalar(state.min),
                        SummaryAggregate::MaxLogTime { .. } => aggregate.scalar(state.max),
                    })
                    .collect::<Option<Vec<_>>>()?;
                Some(SummaryAggregateRow { groups, aggregates })
            })
            .collect()
    }

    pub(super) fn indexed_aggregate_objects(&self) -> Option<Vec<IndexedAggregateObject>> {
        if self.filter.empty || self.filter.has_nonindexed_message_constraints() {
            return None;
        }
        let mut objects = BTreeMap::<String, IndexedAggregateObject>::new();
        for work in self.partitions.iter().flatten() {
            let McapWork::Indexed {
                object,
                summary,
                header,
                file_metadata,
                chunks,
                ..
            } = work
            else {
                return None;
            };
            if let Some(entry) = objects.get_mut(object.source.as_str()) {
                entry.chunks.extend(chunks.iter().copied());
            } else {
                objects.insert(
                    object.source.clone(),
                    IndexedAggregateObject {
                        object: Arc::new(object.clone()),
                        summary: Arc::clone(summary),
                        header: header.clone(),
                        file_metadata: file_metadata.clone(),
                        chunks: chunks.to_vec(),
                    },
                );
            }
        }
        for object in objects.values_mut() {
            object.chunks.sort_unstable();
            object.chunks.dedup();
        }
        Some(objects.into_values().collect())
    }
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) enum SummaryValue {
    Utf8View(Option<Arc<str>>),
    UInt16(Option<u16>),
    Date32(Option<i32>),
    TimestampNanosecond(Option<i64>, Option<Arc<str>>),
}

impl SummaryValue {
    pub(super) fn utf8(value: &str) -> Self {
        Self::Utf8View(Some(Arc::from(value)))
    }

    fn optional_utf8(value: Option<&str>) -> Self {
        Self::Utf8View(value.map(Arc::from))
    }

    fn scalar(&self) -> ScalarValue {
        match self {
            Self::Utf8View(value) => ScalarValue::Utf8View(value.as_deref().map(ToOwned::to_owned)),
            Self::UInt16(value) => ScalarValue::UInt16(*value),
            Self::Date32(value) => ScalarValue::Date32(*value),
            Self::TimestampNanosecond(value, timezone) => {
                ScalarValue::TimestampNanosecond(*value, timezone.as_deref().map(Into::into))
            }
        }
    }

    /// Read a whole evaluated bucket column at once. The per-row alternative boxes two
    /// `ScalarValue`s per message on the Message Index aggregate's hot path, which for a
    /// `GROUP BY date_trunc(...)` over millions of indexed messages is pure allocation churn.
    fn from_time_group_array(values: &ArrayRef) -> Option<Vec<Self>> {
        match values.data_type() {
            DataType::Date32 => {
                let values = values.as_any().downcast_ref::<Date32Array>()?;
                Some(
                    (0..values.len())
                        .map(|index| {
                            Self::Date32(values.is_valid(index).then(|| values.value(index)))
                        })
                        .collect(),
                )
            }
            DataType::Timestamp(TimeUnit::Nanosecond, timezone) => {
                let timezone = timezone.clone();
                let values = values.as_any().downcast_ref::<TimestampNanosecondArray>()?;
                Some(
                    (0..values.len())
                        .map(|index| {
                            Self::TimestampNanosecond(
                                values.is_valid(index).then(|| values.value(index)),
                                timezone.clone(),
                            )
                        })
                        .collect(),
                )
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum SummaryGroupColumn {
    Source,
    FileMetadata,
    Profile,
    Library,
    Topic,
    ChannelId,
    MessageEncoding,
    SchemaId,
    SchemaName,
    SchemaEncoding,
}

impl SummaryGroupColumn {
    fn from_field(field: &Field) -> Option<Self> {
        let column = match field.name().as_str() {
            "source" if field.data_type() == &DataType::Utf8View => Self::Source,
            FILE_METADATA_COLUMN if field.data_type() == &DataType::Utf8View => Self::FileMetadata,
            "profile" if field.data_type() == &DataType::Utf8View => Self::Profile,
            "library" if field.data_type() == &DataType::Utf8View => Self::Library,
            "topic" if field.data_type() == &DataType::Utf8View => Self::Topic,
            "channel_id" if field.data_type() == &DataType::UInt16 => Self::ChannelId,
            "message_encoding" if field.data_type() == &DataType::Utf8View => Self::MessageEncoding,
            "schema_id" if field.data_type() == &DataType::UInt16 => Self::SchemaId,
            "schema_name" if field.data_type() == &DataType::Utf8View => Self::SchemaName,
            "schema_encoding" if field.data_type() == &DataType::Utf8View => Self::SchemaEncoding,
            _ => return None,
        };
        Some(column)
    }

    /// Resolve this dimension for one channel, or for a whole file when the caller has no channel
    /// in hand. A channel-level column asked without a channel returns `None`, which every caller
    /// reads as "this fast path does not apply" — so `is_file_column` and this match cannot drift.
    fn value(
        &self,
        object: &McapObject,
        header: Option<&Header>,
        file_metadata: Option<&Arc<str>>,
        channel: Option<&Channel<'_>>,
    ) -> Option<SummaryValue> {
        Some(match self {
            Self::Source => SummaryValue::utf8(&object.source),
            Self::FileMetadata => SummaryValue::Utf8View(Some(Arc::clone(file_metadata?))),
            Self::Profile => SummaryValue::utf8(&header?.profile),
            Self::Library => SummaryValue::utf8(&header?.library),
            Self::Topic => SummaryValue::utf8(&channel?.topic),
            Self::ChannelId => SummaryValue::UInt16(Some(channel?.id)),
            Self::MessageEncoding => SummaryValue::utf8(&channel?.message_encoding),
            Self::SchemaId => {
                SummaryValue::UInt16(channel?.schema.as_ref().map(|schema| schema.id))
            }
            Self::SchemaName => SummaryValue::optional_utf8(
                channel?.schema.as_ref().map(|schema| schema.name.as_str()),
            ),
            Self::SchemaEncoding => SummaryValue::optional_utf8(
                channel?
                    .schema
                    .as_ref()
                    .map(|schema| schema.encoding.as_str()),
            ),
        })
    }

    fn is_file_column(self) -> bool {
        matches!(
            self,
            Self::Source | Self::FileMetadata | Self::Profile | Self::Library
        )
    }
}

#[derive(Clone, Debug)]
pub(super) struct LogTimeGroupExpr {
    expr: Arc<dyn PhysicalExpr>,
    input_schema: SchemaRef,
}

impl LogTimeGroupExpr {
    fn try_new(expr: &Arc<dyn PhysicalExpr>, scan: &McapExec) -> Option<Self> {
        let direct_log_time = |candidate: &Arc<dyn PhysicalExpr>| {
            let column = candidate.downcast_ref::<PhysicalColumn>()?;
            let field = scan.schema.fields().get(column.index())?;
            (column.name() == field.name()
                && field.name() == "log_time"
                && matches!(
                    field.data_type(),
                    DataType::Timestamp(TimeUnit::Nanosecond, _)
                ))
            .then_some(column.index())
        };

        let (log_time_index, evaluation_expr) = if let Some(cast) = expr.downcast_ref::<CastExpr>()
        {
            if cast.cast_type() != &DataType::Date32 {
                return None;
            }
            let index = direct_log_time(cast.expr())?;
            let child = Arc::new(PhysicalColumn::new("log_time", 0)) as Arc<dyn PhysicalExpr>;
            let evaluation_expr = Arc::clone(expr).with_new_children(vec![child]).ok()?;
            (index, evaluation_expr)
        } else {
            let function = ScalarFunctionExpr::try_downcast_func::<
                datafusion::functions::datetime::date_trunc::DateTruncFunc,
            >(expr.as_ref())?;
            let [granularity, value] = function.args() else {
                return None;
            };
            let granularity_literal = granularity.downcast_ref::<PhysicalLiteral>()?;
            string_scalar(granularity_literal.value())?;
            let index = direct_log_time(value)?;
            if !matches!(
                function.return_type(),
                DataType::Timestamp(TimeUnit::Nanosecond, _)
            ) {
                return None;
            }
            let children = vec![
                Arc::clone(granularity) as Arc<dyn PhysicalExpr>,
                Arc::new(PhysicalColumn::new("log_time", 0)) as Arc<dyn PhysicalExpr>,
            ];
            let evaluation_expr = Arc::clone(expr).with_new_children(children).ok()?;
            (index, evaluation_expr)
        };

        let input_schema = Arc::new(Schema::new(vec![
            scan.schema.fields()[log_time_index].clone()
        ]));

        Some(Self {
            expr: evaluation_expr,
            input_schema,
        })
    }

    fn evaluate(&self, log_times: &[u64]) -> DFResult<Vec<SummaryValue>> {
        let timezone = match self.input_schema.field(0).data_type() {
            DataType::Timestamp(TimeUnit::Nanosecond, timezone) => timezone.clone(),
            data_type => {
                return Err(DataFusionError::Internal(format!(
                    "MCAP log-time group expected timestamp[ns], got {data_type:?}"
                )))
            }
        };
        // A raw MCAP timestamp above i64::MAX has no nanosecond representation; a null bucket keeps
        // that row's SQL semantics without failing the whole aggregate.
        let log_time = log_times
            .iter()
            .map(|value| i64::try_from(*value).ok())
            .collect::<TimestampNanosecondArray>()
            .with_timezone_opt(timezone);
        let batch = RecordBatch::try_new(self.input_schema.clone(), vec![Arc::new(log_time)])?;
        let values = self.expr.evaluate(&batch)?.into_array(log_times.len())?;
        SummaryValue::from_time_group_array(&values).ok_or_else(|| {
            DataFusionError::Internal(format!(
                "unsupported MCAP log-time group result type {:?}",
                values.data_type()
            ))
        })
    }

    /// Return the one calendar bucket containing the complete inclusive time range. The recognized
    /// `CAST(... AS DATE)` and `date_trunc` expressions are monotone bucket functions, so equal
    /// endpoint results prove that every message between the Summary's exact bounds has this key.
    fn single_bucket(&self, start: u64, end: u64) -> Option<SummaryValue> {
        if start > end {
            return None;
        }
        let buckets = self.evaluate(&[start, end]).ok()?;
        let [start_bucket, end_bucket] = buckets.as_slice() else {
            return None;
        };
        (start_bucket == end_bucket).then(|| start_bucket.clone())
    }
}

#[derive(Clone, Debug)]
pub(super) enum SummaryGroupExpr {
    Column(SummaryGroupColumn),
    LogTime(LogTimeGroupExpr),
}

impl SummaryGroupExpr {
    fn value(
        &self,
        object: &McapObject,
        header: Option<&Header>,
        file_metadata: Option<&Arc<str>>,
        channel: Option<&Channel<'_>>,
    ) -> Option<SummaryValue> {
        match self {
            Self::Column(column) => column.value(object, header, file_metadata, channel),
            Self::LogTime(_) => None,
        }
    }

    fn is_time_group(&self) -> bool {
        matches!(self, Self::LogTime(_))
    }

    fn is_file_column(&self) -> bool {
        matches!(self, Self::Column(column) if column.is_file_column())
    }
}

#[derive(Clone, Debug)]
pub(super) struct SummaryAggregateSpec {
    pub(super) groups: Vec<SummaryGroupExpr>,
    pub(super) aggregates: Vec<SummaryAggregate>,
}

impl SummaryAggregateSpec {
    fn has_count(&self) -> bool {
        self.aggregates
            .iter()
            .any(|aggregate| matches!(aggregate, SummaryAggregate::Count))
    }

    fn has_time_groups(&self) -> bool {
        self.groups.iter().any(SummaryGroupExpr::is_time_group)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum SummaryAggregate {
    Count,
    MinLogTime { raw: bool },
    MaxLogTime { raw: bool },
}

impl SummaryAggregate {
    pub(super) fn from_expr(
        aggregate: &Arc<datafusion::physical_expr::aggregate::AggregateFunctionExpr>,
        scan: &McapExec,
    ) -> Option<Self> {
        if aggregate.is_distinct() {
            return None;
        }
        let function = aggregate.fun().inner();
        if function.is::<BuiltinCount>()
            && matches!(
                aggregate.expressions().as_slice(),
                [expr]
                    if expr
                        .downcast_ref::<PhysicalLiteral>()
                        .is_some_and(|literal| !literal.value().is_null())
            )
        {
            return Some(Self::Count);
        }

        let expressions = aggregate.expressions();
        let [expr] = expressions.as_slice() else {
            return None;
        };
        let column = expr.downcast_ref::<PhysicalColumn>()?;
        let field = scan.schema.fields().get(column.index())?;
        if column.name() != field.name()
            || !matches!(field.name().as_str(), "log_time" | "log_time_ns")
        {
            return None;
        }
        let raw = field.name() == "log_time_ns";
        if function.is::<Min>() {
            Some(Self::MinLogTime { raw })
        } else if function.is::<Max>() {
            Some(Self::MaxLogTime { raw })
        } else {
            None
        }
    }

    fn scalar(self, value: Option<u64>) -> Option<ScalarValue> {
        match self {
            Self::Count => None,
            Self::MinLogTime { raw: true } | Self::MaxLogTime { raw: true } => {
                Some(ScalarValue::UInt64(value))
            }
            Self::MinLogTime { raw: false } | Self::MaxLogTime { raw: false } => {
                let value = value.and_then(|value| i64::try_from(value).ok());
                Some(ScalarValue::TimestampNanosecond(value, Some("UTC".into())))
            }
        }
    }
}

#[derive(Debug, PartialEq)]
pub(super) struct SummaryAggregateRow {
    pub(super) groups: Vec<SummaryValue>,
    pub(super) aggregates: Vec<ScalarValue>,
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct MessageIndexChannelStats {
    channel_id: u16,
    count: u64,
    raw_min: Option<u64>,
    raw_max: Option<u64>,
    timestamp_min: Option<u64>,
    timestamp_max: Option<u64>,
}

impl CachedMessageIndexChannel {
    fn selected(&self, filter: &McapFilter) -> &[MessageIndexEntry] {
        let start = self
            .entries
            .partition_point(|entry| (entry.log_time as u128) < filter.start);
        let end = self
            .entries
            .partition_point(|entry| (entry.log_time as u128) < filter.end);
        &self.entries[start..end]
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct IndexedMessage {
    pub(super) channel_id: u16,
    pub(super) log_time: u64,
    pub(super) offset: u64,
    pub(super) next_offset: u64,
}

#[derive(Debug)]
pub(super) struct IndexedMessageSelection {
    pub(super) selected: Vec<IndexedMessage>,
    pub(super) total_messages: usize,
}

impl CachedMessageIndex {
    /// Select exact channel/log-time candidates and restore physical message order. Message Index
    /// arrays are writer-ordered arbitrarily, while SQL scans retain data-section order.
    pub(super) fn select_messages(
        &self,
        filter: &McapFilter,
        summary: &Summary,
        uncompressed_size: u64,
    ) -> Option<IndexedMessageSelection> {
        let mut all = self
            .channels
            .iter()
            .flat_map(|channel| {
                channel.entries.iter().map(|entry| IndexedMessage {
                    channel_id: channel.channel_id,
                    log_time: entry.log_time,
                    offset: entry.offset,
                    next_offset: uncompressed_size,
                })
            })
            .collect::<Vec<_>>();
        all.sort_unstable_by_key(|message| message.offset);
        if all.windows(2).any(|pair| pair[0].offset >= pair[1].offset) {
            return None;
        }
        for index in 0..all.len().saturating_sub(1) {
            all[index].next_offset = all[index + 1].offset;
        }
        let total_messages = all.len();
        all.retain(|message| {
            summary
                .channels
                .get(&message.channel_id)
                .is_some_and(|channel| filter.matches_channel(channel))
                && (message.log_time as u128) >= filter.start
                && (message.log_time as u128) < filter.end
        });
        Some(IndexedMessageSelection {
            selected: all,
            total_messages,
        })
    }
}

impl CachedMessageIndex {
    fn stats(&self, filter: &McapFilter) -> Vec<MessageIndexChannelStats> {
        self.channels
            .iter()
            .map(|channel| {
                let selected = channel.selected(filter);
                let representable =
                    selected.partition_point(|entry| entry.log_time <= i64::MAX as u64);
                MessageIndexChannelStats {
                    channel_id: channel.channel_id,
                    count: u64::try_from(selected.len()).unwrap_or(u64::MAX),
                    raw_min: selected.first().map(|entry| entry.log_time),
                    raw_max: selected.last().map(|entry| entry.log_time),
                    timestamp_min: selected
                        .first()
                        .filter(|entry| entry.log_time <= i64::MAX as u64)
                        .map(|entry| entry.log_time),
                    timestamp_max: representable
                        .checked_sub(1)
                        .and_then(|index| selected.get(index))
                        .map(|entry| entry.log_time),
                }
            })
            .collect()
    }
}

pub(super) async fn read_chunk_message_index(
    object: &McapObject,
    chunk: &ChunkIndex,
    metrics: Option<&McapMessageIndexReadMetrics>,
) -> DFResult<Option<Arc<CachedMessageIndex>>> {
    if chunk.message_index_offsets.is_empty() || chunk.message_index_length == 0 {
        return Ok(None);
    }
    let Some(range) =
        validate_message_index_for_fetch(chunk, object.object_meta.size, &object.source)?
    else {
        return Ok(None);
    };
    let start = range.start;
    let end = range.end;
    let cache_key = object
        .summary_cache_key()
        .map(|object| McapMessageIndexCacheKey {
            object,
            start,
            length: chunk.message_index_length,
        });
    if let Some(cached) = cache_key
        .as_ref()
        .and_then(|key| MCAP_MESSAGE_INDEX_CACHE.get(key))
    {
        if let Some(metrics) = metrics {
            metrics.cache_hits.add(1);
        }
        return Ok(Some(cached));
    }
    if cache_key.is_some() {
        if let Some(metrics) = metrics {
            metrics.cache_misses.add(1);
        }
    }
    let bytes = read_range_with_metrics(object, range, metrics.map(|metrics| &metrics.io)).await?;
    if bytes.len() as u64 != chunk.message_index_length {
        return Ok(None);
    }
    if let Some(metrics) = metrics {
        metrics.index_ranges_read.add(1);
    }

    let mut expected = BTreeMap::new();
    for (channel_id, offset) in &chunk.message_index_offsets {
        if expected.insert(*offset, *channel_id).is_some() || *offset < start || *offset >= end {
            return Ok(None);
        }
    }
    let mut seen = BTreeSet::new();
    let mut channels = Vec::with_capacity(expected.len());
    let mut position = 0usize;
    while position < bytes.len() {
        // The Message Index is optional metadata: any framing the record parser rejects falls back
        // to the ordinary chunk scan rather than failing the query.
        let (opcode, body) = match next_record_range(&bytes, position, &object.source) {
            Ok(record) => record,
            Err(_) => return Ok(None),
        };
        let absolute_offset = start + position as u64;
        let expected_channel = expected.get(&absolute_offset).copied();
        let record_end = body.end;
        let record = match mcap::parse_record(opcode, &bytes[body]) {
            Ok(Record::MessageIndex(index)) => index,
            _ => return Ok(None),
        };
        if expected_channel != Some(record.channel_id)
            || !seen.insert(record.channel_id)
            || record.records.is_empty()
            || record.records.iter().any(|entry| {
                entry.offset >= chunk.uncompressed_size
                    || entry.log_time < chunk.message_start_time
                    || entry.log_time > chunk.message_end_time
            })
        {
            return Ok(None);
        }
        let mut entries = record.records;
        entries.sort_unstable_by_key(|entry| entry.log_time);
        channels.push(CachedMessageIndexChannel {
            channel_id: record.channel_id,
            entries,
        });
        position = record_end;
    }
    if seen.len() != expected.len() {
        return Ok(None);
    }
    let cached = Arc::new(CachedMessageIndex { channels });
    if let Some(cache_key) = cache_key {
        MCAP_MESSAGE_INDEX_CACHE.insert(cache_key, Arc::clone(&cached));
    }
    Ok(Some(cached))
}

#[cfg(test)]
pub(super) async fn exact_message_index_aggregate(
    objects: Vec<IndexedAggregateObject>,
    filter: McapFilter,
    spec: SummaryAggregateSpec,
) -> DFResult<Option<Vec<SummaryAggregateRow>>> {
    exact_message_index_aggregate_with_metrics(
        objects,
        filter,
        spec,
        None,
        crate::reader_config::ReaderConfig::default()
            .source_concurrency
            .get(),
    )
    .await
}

pub(super) struct MessageIndexRead {
    object_index: usize,
    index: Option<Arc<CachedMessageIndex>>,
    _permit: tokio::sync::OwnedSemaphorePermit,
}

/// The production index stream, shared by aggregation and its slow-consumer admission tests.
pub(super) fn message_index_reads(
    objects: &[IndexedAggregateObject],
    metrics: Option<McapMessageIndexMetrics>,
    source_concurrency: usize,
) -> impl futures::Stream<Item = DFResult<MessageIndexRead>> + '_ {
    let read_concurrency = message_index_read_concurrency(objects);
    let read_slots = Arc::new(tokio::sync::Semaphore::new(read_concurrency));
    // Each inner stream owns one source until every selected index result has been consumed.
    // The outer window replenishes sources independently; the shared I/O cap preserves
    // within-source parallel reads without multiplying the total cap by source_concurrency.
    // Completed indexes retain their read permit until reduction too: slow consumption must not
    // turn the per-source future buffers into W * read_concurrency payload buffers.
    futures::stream::iter(0..objects.len())
        .map(move |object_index| {
            let object = &objects[object_index];
            let metrics = metrics.clone();
            let read_slots = read_slots.clone();
            futures::stream::iter(object.chunks.iter().copied())
                .map(move |chunk_index| {
                    let source = object.object.clone();
                    let summary = object.summary.clone();
                    let metrics = metrics.clone();
                    let read_slots = read_slots.clone();
                    async move {
                        let read_permit = read_slots.acquire_owned().await.map_err(|_| {
                            exec_datafusion_err!("read_mcap: message-index read capacity closed")
                        })?;
                        let chunk = &summary.chunk_indexes[chunk_index];
                        Ok::<_, DataFusionError>(MessageIndexRead {
                            object_index,
                            index: read_chunk_message_index(
                                &source,
                                chunk,
                                metrics.as_ref().map(|metrics| &metrics.index_read),
                            )
                            .await?,
                            _permit: read_permit,
                        })
                    }
                })
                .buffer_unordered(read_concurrency)
        })
        .flatten_unordered(source_concurrency.max(1))
}

pub(super) async fn exact_message_index_aggregate_with_metrics(
    objects: Vec<IndexedAggregateObject>,
    filter: McapFilter,
    spec: SummaryAggregateSpec,
    metrics: Option<McapMessageIndexMetrics>,
    source_concurrency: usize,
) -> DFResult<Option<Vec<SummaryAggregateRow>>> {
    let mut results = message_index_reads(&objects, metrics, source_concurrency);

    #[derive(Default)]
    struct State {
        count: i64,
        raw_min: Option<u64>,
        raw_max: Option<u64>,
        timestamp_min: Option<u64>,
        timestamp_max: Option<u64>,
    }

    impl State {
        fn add_stats(&mut self, stats: MessageIndexChannelStats) -> DFResult<()> {
            let message_count = i64::try_from(stats.count).map_err(|_| {
                exec_datafusion_err!("read_mcap: message-index count does not fit SQL count(*)")
            })?;
            self.count = self.count.checked_add(message_count).ok_or_else(|| {
                exec_datafusion_err!("read_mcap: message-index count(*) overflow")
            })?;
            self.raw_min = min_option(self.raw_min, stats.raw_min);
            self.raw_max = max_option(self.raw_max, stats.raw_max);
            self.timestamp_min = min_option(self.timestamp_min, stats.timestamp_min);
            self.timestamp_max = max_option(self.timestamp_max, stats.timestamp_max);
            Ok(())
        }

        fn add_timestamp(&mut self, log_time: u64) -> DFResult<()> {
            self.count = self.count.checked_add(1).ok_or_else(|| {
                exec_datafusion_err!("read_mcap: message-index count(*) overflow")
            })?;
            self.raw_min = min_option(self.raw_min, Some(log_time));
            self.raw_max = max_option(self.raw_max, Some(log_time));
            if log_time <= i64::MAX as u64 {
                self.timestamp_min = min_option(self.timestamp_min, Some(log_time));
                self.timestamp_max = max_option(self.timestamp_max, Some(log_time));
            }
            Ok(())
        }
    }

    let mut rows = BTreeMap::<Vec<SummaryValue>, State>::new();
    if spec.groups.is_empty() {
        rows.insert(Vec::new(), State::default());
    }
    while let Some(result) = results.next().await {
        let MessageIndexRead {
            object_index,
            index: Some(index),
            _permit,
        } = result?
        else {
            return Ok(None);
        };
        let object = &objects[object_index];
        if spec.has_time_groups() {
            for indexed_channel in &index.channels {
                let selected = indexed_channel.selected(&filter);
                if selected.is_empty() {
                    continue;
                }
                let Some(channel) = object.summary.channels.get(&indexed_channel.channel_id) else {
                    return Ok(None);
                };
                if !filter.matches_channel(channel) {
                    continue;
                }
                let log_times = selected
                    .iter()
                    .map(|entry| entry.log_time)
                    .collect::<Vec<_>>();
                let time_values = spec
                    .groups
                    .iter()
                    .map(|group| match group {
                        SummaryGroupExpr::Column(_) => Ok(None),
                        SummaryGroupExpr::LogTime(expr) => expr.evaluate(&log_times).map(Some),
                    })
                    .collect::<DFResult<Vec<_>>>()?;
                let column_values = spec
                    .groups
                    .iter()
                    .map(|group| match group {
                        SummaryGroupExpr::Column(_) => group.value(
                            &object.object,
                            object.header.as_deref(),
                            object.file_metadata.as_ref(),
                            Some(channel),
                        ),
                        SummaryGroupExpr::LogTime(_) => None,
                    })
                    .collect::<Vec<_>>();
                // `selected` is non-empty, so the row loop always evaluates row 0 and declines
                // there on any unresolved column value, before touching `rows`.
                let mut key = Vec::with_capacity(spec.groups.len());
                for (row, log_time) in log_times.into_iter().enumerate() {
                    key.clear();
                    for (index, group) in spec.groups.iter().enumerate() {
                        let value = match group {
                            SummaryGroupExpr::Column(_) => column_values[index].as_ref(),
                            SummaryGroupExpr::LogTime(_) => time_values[index]
                                .as_ref()
                                .and_then(|values| values.get(row)),
                        };
                        let Some(value) = value else {
                            return Ok(None);
                        };
                        key.push(value.clone());
                    }
                    if let Some(state) = rows.get_mut(key.as_slice()) {
                        state.add_timestamp(log_time)?;
                    } else {
                        let mut state = State::default();
                        state.add_timestamp(log_time)?;
                        rows.insert(key.clone(), state);
                    }
                }
            }
        } else {
            for channel_stats in index.stats(&filter) {
                if channel_stats.count == 0 {
                    continue;
                }
                let Some(channel) = object.summary.channels.get(&channel_stats.channel_id) else {
                    return Ok(None);
                };
                if !filter.matches_channel(channel) {
                    continue;
                }
                let Some(key) = spec
                    .groups
                    .iter()
                    .map(|group| {
                        group.value(
                            &object.object,
                            object.header.as_deref(),
                            object.file_metadata.as_ref(),
                            Some(channel),
                        )
                    })
                    .collect::<Option<Vec<_>>>()
                else {
                    return Ok(None);
                };
                rows.entry(key).or_default().add_stats(channel_stats)?;
            }
        }
    }
    Ok(Some(
        rows.into_iter()
            .map(|(groups, state)| SummaryAggregateRow {
                groups,
                aggregates: spec
                    .aggregates
                    .iter()
                    .map(|aggregate| match aggregate {
                        SummaryAggregate::Count => ScalarValue::Int64(Some(state.count)),
                        SummaryAggregate::MinLogTime { raw: true } => {
                            aggregate.scalar(state.raw_min).expect("raw minimum scalar")
                        }
                        SummaryAggregate::MaxLogTime { raw: true } => {
                            aggregate.scalar(state.raw_max).expect("raw maximum scalar")
                        }
                        SummaryAggregate::MinLogTime { raw: false } => aggregate
                            .scalar(state.timestamp_min)
                            .expect("timestamp minimum scalar"),
                        SummaryAggregate::MaxLogTime { raw: false } => aggregate
                            .scalar(state.timestamp_max)
                            .expect("timestamp maximum scalar"),
                    })
                    .collect(),
            })
            .collect(),
    ))
}

pub(super) fn message_index_read_concurrency(objects: &[IndexedAggregateObject]) -> usize {
    const LOCAL_CONCURRENCY: usize = 32;
    const REMOTE_CONCURRENCY: usize = 16;

    if objects
        .iter()
        .any(|object| is_remote_source(&object.object.source))
    {
        REMOTE_CONCURRENCY
    } else {
        LOCAL_CONCURRENCY
    }
}

pub(super) fn is_remote_source(source: &str) -> bool {
    source
        .split_once("://")
        .is_some_and(|(scheme, _)| !matches!(scheme, "file" | "memory"))
}

pub(super) fn min_option(left: Option<u64>, right: Option<u64>) -> Option<u64> {
    match (left, right) {
        (Some(left), Some(right)) => Some(left.min(right)),
        (left, right) => left.or(right),
    }
}

pub(super) fn max_option(left: Option<u64>, right: Option<u64>) -> Option<u64> {
    match (left, right) {
        (Some(left), Some(right)) => Some(left.max(right)),
        (left, right) => left.or(right),
    }
}

/// A metadata-only replacement for a supported grouping aggregate directly above an [`McapExec`].
/// Its schema is exactly the replaced AggregateExec's partial-state schema, so the existing final
/// aggregate can merge these already-counted groups without knowing about MCAP.
#[derive(Clone, Debug)]
pub(super) struct McapSummaryAggregateExec {
    schema: SchemaRef,
    pub(super) batch: RecordBatch,
    metrics: ExecutionPlanMetricsSet,
    props: Arc<PlanProperties>,
    progress: crate::source_progress::RegisteredSourceProgress<McapProgressRun>,
}

/// Lower already-reduced summary rows into the replaced aggregate's output batch.
///
/// Free-standing because the Message Index operator needs the batch at execution time and must not
/// have to manufacture a plan node to get one.
pub(super) fn summary_rows_to_batch(
    schema: &SchemaRef,
    spec: &SummaryAggregateSpec,
    rows: &[SummaryAggregateRow],
) -> DFResult<RecordBatch> {
    let expected_fields = spec.groups.len() + spec.aggregates.len();
    if schema.fields().len() != expected_fields {
        return Err(DataFusionError::Internal(format!(
            "unexpected MCAP summary aggregate schema: {schema:?}"
        )));
    }
    let mut arrays = Vec::with_capacity(expected_fields);
    for field_index in 0..expected_fields {
        let field = schema.field(field_index);
        let array = if rows.is_empty() {
            new_empty_array(field.data_type())
        } else if field_index < spec.groups.len() {
            ScalarValue::iter_to_array(rows.iter().map(|row| row.groups[field_index].scalar()))?
        } else {
            let aggregate_index = field_index - spec.groups.len();
            ScalarValue::iter_to_array(
                rows.iter()
                    .map(|row| row.aggregates[aggregate_index].clone()),
            )?
        };
        if array.data_type() != field.data_type() {
            return Err(DataFusionError::Internal(format!(
                "MCAP summary column type {:?} does not match aggregate field {field:?}",
                array.data_type()
            )));
        }
        arrays.push(array);
    }
    RecordBatch::try_new(schema.clone(), arrays).map_err(DataFusionError::from)
}

/// Both metadata replacements emit their whole answer as one batch from one stream.
pub(super) fn single_partition_props(schema: &SchemaRef) -> Arc<PlanProperties> {
    Arc::new(PlanProperties::new(
        EquivalenceProperties::new(schema.clone()),
        Partitioning::UnknownPartitioning(1),
        EmissionType::Incremental,
        Boundedness::Bounded,
    ))
}

impl McapSummaryAggregateExec {
    pub(super) fn progress_registration(
        &self,
    ) -> crate::source_progress::RegisteredSourceProgress<McapProgressRun> {
        self.progress.clone()
    }

    fn try_new(
        schema: SchemaRef,
        spec: &SummaryAggregateSpec,
        rows: Vec<SummaryAggregateRow>,
        progress: crate::source_progress::RegisteredSourceProgress<McapProgressRun>,
    ) -> DFResult<Self> {
        let batch = summary_rows_to_batch(&schema, spec, &rows)?;
        let props = single_partition_props(&schema);
        Ok(Self {
            schema,
            batch,
            metrics: ExecutionPlanMetricsSet::new(),
            props,
            progress,
        })
    }

    pub(super) fn try_with_schema(&self, schema: SchemaRef) -> Option<Self> {
        let batch = RecordBatch::try_new(schema.clone(), self.batch.columns().to_vec()).ok()?;
        let props = single_partition_props(&schema);
        Some(Self {
            schema,
            batch,
            metrics: ExecutionPlanMetricsSet::new(),
            props,
            progress: self.progress.clone(),
        })
    }
}

impl DisplayAs for McapSummaryAggregateExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "McapSummaryAggregateExec: rows={}, chunks=0",
            self.batch.num_rows()
        )
    }
}

impl ExecutionPlan for McapSummaryAggregateExec {
    fn name(&self) -> &str {
        "McapSummaryAggregateExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        _children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        Ok(self)
    }

    fn reset_state(self: Arc<Self>) -> DFResult<Arc<dyn ExecutionPlan>> {
        let mut reset = Arc::unwrap_or_clone(self);
        reset.metrics = ExecutionPlanMetricsSet::new();
        reset.progress = reset.progress.with_run(reset.progress.reset());
        Ok(Arc::new(reset))
    }

    fn execute(
        &self,
        partition: usize,
        _context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        if partition != 0 {
            return Err(exec_datafusion_err!(
                "McapSummaryAggregateExec: invalid partition {partition}"
            ));
        }
        let schema = self.schema.clone();
        let batch = self.batch.clone();
        let progress = self.progress.clone();
        let output_rows = MetricBuilder::new(&self.metrics)
            .with_type(MetricType::Summary)
            .output_rows(partition);
        let stream = futures::stream::once(async move {
            progress.settle_all();
            output_rows.add(batch.num_rows());
            Ok(batch)
        });
        Ok(Box::pin(RecordBatchStreamAdapter::new(schema, stream)))
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

#[derive(Clone, Debug)]
pub(super) struct McapMessageIndexAggregateExec {
    schema: SchemaRef,
    objects: Vec<IndexedAggregateObject>,
    source_concurrency: usize,
    filter: McapFilter,
    spec: SummaryAggregateSpec,
    pub(super) fallback: Arc<dyn ExecutionPlan>,
    metrics: ExecutionPlanMetricsSet,
    props: Arc<PlanProperties>,
    progress: crate::source_progress::RegisteredSourceProgress<McapProgressRun>,
}

impl McapMessageIndexAggregateExec {
    pub(super) fn progress_registration(
        &self,
    ) -> crate::source_progress::RegisteredSourceProgress<McapProgressRun> {
        self.progress.clone()
    }

    fn try_new(
        schema: SchemaRef,
        scan: &McapExec,
        spec: SummaryAggregateSpec,
        fallback: Arc<dyn ExecutionPlan>,
    ) -> Option<Self> {
        let objects = scan.indexed_aggregate_objects()?;
        // Missing indexes are visible in the ChunkIndex at plan time. Leave the ordinary aggregate
        // untouched instead of installing a wrapper that can only fall back at execution time.
        if objects.iter().any(|object| {
            object.chunks.iter().any(|index| {
                let chunk = &object.summary.chunk_indexes[*index];
                chunk.message_index_offsets.is_empty() || chunk.message_index_length == 0
            })
        }) {
            return None;
        }
        let props = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema.clone()),
            Partitioning::UnknownPartitioning(1),
            // Every selected Message Index must be read and reduced before the first aggregate
            // batch is known. Advertise the blocking behavior so DataFusion can reason correctly
            // about parent pipelines and distribution.
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        // This node is deliberately single-partitioned. A retained FinalPartitioned or
        // SinglePartitioned aggregate can have one output partition per hash bucket, so executing
        // only its partition zero would silently omit groups. Coalescing preserves every fallback
        // row while giving execute(0) the single input stream promised by this wrapper.
        let fallback = if fallback
            .properties()
            .output_partitioning()
            .partition_count()
            == 1
        {
            fallback
        } else {
            Arc::new(CoalescePartitionsExec::new(fallback))
        };
        Some(Self {
            schema,
            objects,
            source_concurrency: scan.source_concurrency,
            filter: scan.filter.clone(),
            spec,
            fallback,
            metrics: ExecutionPlanMetricsSet::new(),
            props,
            progress: scan.progress.clone(),
        })
    }

    fn chunk_count(&self) -> usize {
        self.objects.iter().map(|object| object.chunks.len()).sum()
    }

    fn index_bytes(&self) -> u64 {
        self.objects.iter().fold(0u64, |bytes, object| {
            object.chunks.iter().fold(bytes, |bytes, index| {
                bytes.saturating_add(object.summary.chunk_indexes[*index].message_index_length)
            })
        })
    }

    fn index_read_concurrency(&self) -> usize {
        message_index_read_concurrency(&self.objects)
    }
}

impl DisplayAs for McapMessageIndexAggregateExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "McapMessageIndexAggregateExec: files={}, requested_source_window={}, index_ranges={}, index_bytes={}, max_concurrent_index_reads={}, message_chunks=0, fallback_on_invalid_index=true",
            self.objects.len(),
            self.source_concurrency,
            self.chunk_count(),
            self.index_bytes(),
            self.index_read_concurrency()
        )
    }
}

impl ExecutionPlan for McapMessageIndexAggregateExec {
    fn name(&self) -> &str {
        "McapMessageIndexAggregateExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![&self.fallback]
    }

    /// `execute` drains the retained aggregate through `execute(0)`, so a multi-partition fallback
    /// would silently drop every group outside partition zero. Declaring the requirement lets
    /// DataFusion's `SanityCheckPlan` — which this rule deliberately runs before — verify it on
    /// every plan, rather than trusting `try_new` to stay the only construction site.
    fn required_input_distribution(&self) -> Vec<Distribution> {
        vec![Distribution::SinglePartition]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let [fallback] = children.try_into().map_err(|children: Vec<_>| {
            DataFusionError::Internal(format!(
                "McapMessageIndexAggregateExec expected one fallback child, got {}",
                children.len()
            ))
        })?;
        // DataFusion resets the fallback subtree before rebuilding this wrapper. Adopt that
        // child's newly registered run so the exact-index path and its fallback still report one
        // execution generation rather than activating an orphaned pre-reset run.
        let progress = source_progress_registration(&fallback).ok_or_else(|| {
            DataFusionError::Internal(
                "MCAP aggregate fallback lost its source progress registration".to_string(),
            )
        })?;
        Ok(Arc::new(Self {
            schema: self.schema.clone(),
            objects: self.objects.clone(),
            source_concurrency: self.source_concurrency,
            filter: self.filter.clone(),
            spec: self.spec.clone(),
            fallback,
            metrics: ExecutionPlanMetricsSet::new(),
            props: Arc::clone(&self.props),
            progress,
        }))
    }

    fn reset_state(self: Arc<Self>) -> DFResult<Arc<dyn ExecutionPlan>> {
        let mut reset = Arc::unwrap_or_clone(self);
        reset.metrics = ExecutionPlanMetricsSet::new();
        Ok(Arc::new(reset))
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> DFResult<SendableRecordBatchStream> {
        if partition != 0 {
            return Err(exec_datafusion_err!(
                "McapMessageIndexAggregateExec: invalid partition {partition}"
            ));
        }
        let schema = self.schema.clone();
        let objects = self.objects.clone();
        let source_concurrency = self.source_concurrency;
        let filter = self.filter.clone();
        let spec = self.spec.clone();
        let fallback = Arc::clone(&self.fallback);
        let metrics = McapMessageIndexMetrics::new(&self.metrics, partition);
        let progress = self.progress.clone();
        let mut builder = RecordBatchReceiverStreamBuilder::new(schema.clone(), 2);
        let tx = builder.tx();
        builder.spawn(async move {
            progress.activate();
            match exact_message_index_aggregate_with_metrics(
                objects,
                filter,
                spec.clone(),
                Some(metrics.clone()),
                source_concurrency,
            )
            .await?
            {
                Some(rows) => {
                    let batch = summary_rows_to_batch(&schema, &spec, &rows)?;
                    let output_rows = batch.num_rows();
                    if tx.send(Ok(batch)).await.is_ok() {
                        metrics.output_rows.add(output_rows);
                    }
                    progress.settle_all();
                }
                None => {
                    metrics.fallbacks.add(1);
                    let mut stream = fallback.execute(0, context)?;
                    while let Some(batch) = stream.next().await {
                        match batch {
                            Ok(batch) => {
                                let output_rows = batch.num_rows();
                                if tx.send(Ok(batch)).await.is_err() {
                                    break;
                                }
                                metrics.output_rows.add(output_rows);
                            }
                            Err(error) => {
                                let _ = tx.send(Err(error)).await;
                                break;
                            }
                        }
                    }
                }
            }
            Ok(())
        });
        Ok(builder.build())
    }

    fn metrics(&self) -> Option<MetricsSet> {
        Some(self.metrics.clone_inner())
    }
}

/// Recognize exact summary-answerable shapes: `DISTINCT`/group-only, plain `count(*)`, and
/// `min`/`max` over the two log-time representations. The execution-specific exactness checks
/// decide whether whole-file Statistics or Message Indexes can answer the recognized shape.
pub(super) fn summary_aggregate_spec(
    aggregate: &AggregateExec,
    scan: &McapExec,
) -> Option<SummaryAggregateSpec> {
    if !matches!(
        aggregate.mode(),
        AggregateMode::Partial | AggregateMode::Single | AggregateMode::SinglePartitioned
    ) || aggregate.filter_expr().iter().any(Option::is_some)
    {
        return None;
    }

    let group_by = aggregate.group_expr();
    // DataFusion's SQL planner represents a scalar aggregate with an empty `groups` vector, while
    // `PhysicalGroupBy::new_single(vec![])` uses one empty mask. Both mean one global group.
    let valid_groups = if group_by.expr().is_empty() {
        group_by.groups().is_empty() || group_by.groups() == [Vec::<bool>::new()]
    } else {
        group_by.groups() == [vec![false; group_by.expr().len()]]
    };
    if !group_by.is_single() || group_by.has_grouping_set() || !valid_groups {
        return None;
    }
    let mut groups = Vec::with_capacity(group_by.expr().len());
    for (expr, _) in group_by.expr() {
        if let Some(column) = expr.downcast_ref::<PhysicalColumn>() {
            let field = scan.schema.fields().get(column.index())?;
            if column.name() != field.name() {
                return None;
            }
            groups.push(SummaryGroupExpr::Column(SummaryGroupColumn::from_field(
                field,
            )?));
        } else {
            groups.push(SummaryGroupExpr::LogTime(LogTimeGroupExpr::try_new(
                expr, scan,
            )?));
        }
    }

    let aggregates = aggregate
        .aggr_expr()
        .iter()
        .map(|aggregate| SummaryAggregate::from_expr(aggregate, scan))
        .collect::<Option<Vec<_>>>()?;
    if groups.is_empty() && aggregates.is_empty() {
        return None;
    }
    Some(SummaryAggregateSpec { groups, aggregates })
}

/// Replace row-grain grouping with exact MCAP Summary channel metadata. This runs after DataFusion's
/// file repartitioner, so [`McapExec::exact_summary_aggregate`] deduplicates chunk groups by source.
/// If even one reached file cannot prove exact summary counts, the original plan survives.
#[derive(Debug, Default)]
pub(crate) struct McapSummaryAggregateRule;

impl McapSummaryAggregateRule {
    pub(crate) fn new() -> Self {
        Self
    }
}

/// Row-preserving distribution operators change partitions only, not rows or schema. DataFusion
/// can insert a round-robin repartition below a Partial aggregate and a coalesce between Partial
/// and Final, so look through either layer when recognizing MCAP aggregate shapes. A coalesce with
/// `fetch` is also a limit and therefore is deliberately opaque to metadata substitution.
pub(super) fn through_distribution(input: &Arc<dyn ExecutionPlan>) -> Option<&dyn ExecutionPlan> {
    let mut node = input.as_ref();
    loop {
        if let Some(repartition) = node.downcast_ref::<RepartitionExec>() {
            node = repartition.input().as_ref();
        } else if let Some(coalesce) = node.downcast_ref::<CoalescePartitionsExec>() {
            if coalesce.fetch().is_some() {
                return None;
            }
            node = coalesce.input().as_ref();
        } else {
            return Some(node);
        }
    }
}

pub(super) fn mcap_scan_through_distribution(input: &Arc<dyn ExecutionPlan>) -> Option<&McapExec> {
    through_distribution(input)?.downcast_ref::<McapExec>()
}

/// Preserve the partition contract of an aggregate replaced by a single-partition metadata node.
///
/// Physical distribution has already been enforced when this late rule runs. Parents may therefore
/// rely on the replaced aggregate's hash partitioning and partition count. A native repartition
/// keeps that contract while the MCAP-specific operator itself remains a simple one-stream source.
pub(super) fn preserve_replaced_partitioning(
    replacement: Arc<dyn ExecutionPlan>,
    replaced: &dyn ExecutionPlan,
) -> DFResult<Arc<dyn ExecutionPlan>> {
    let partitioning = replaced.properties().output_partitioning();
    if partitioning.partition_count() == 1 {
        return Ok(replacement);
    }
    let repartitioning = match partitioning {
        Partitioning::Hash(expressions, partitions) => {
            Partitioning::Hash(expressions.clone(), *partitions)
        }
        Partitioning::RoundRobinBatch(partitions) => Partitioning::RoundRobinBatch(*partitions),
        // RepartitionExec cannot advertise UnknownPartitioning. Round-robin is a stronger honest
        // guarantee with the same stream count and is sufficient wherever the old plan promised
        // only an unknown distribution.
        Partitioning::UnknownPartitioning(partitions) => Partitioning::RoundRobinBatch(*partitions),
    };
    Ok(Arc::new(RepartitionExec::try_new(
        replacement,
        repartitioning,
    )?))
}

impl PhysicalOptimizerRule for McapSummaryAggregateRule {
    fn optimize(
        &self,
        plan: Arc<dyn ExecutionPlan>,
        _config: &ConfigOptions,
    ) -> DFResult<Arc<dyn ExecutionPlan>> {
        let transformed = plan.transform_up(|node| {
            let Some(aggregate) = node.downcast_ref::<AggregateExec>() else {
                return Ok(Transformed::no(node));
            };

            // `transform_up` has already replaced a qualifying Partial aggregate below us. Its
            // output contains GLOBAL exact counts (the source scan was deduplicated by file), so a
            // hash repartition plus Final merge would only redistribute and re-sum a few metadata
            // rows. Remove that residual aggregate too while adopting its final output field names.
            if matches!(
                aggregate.mode(),
                AggregateMode::Final | AggregateMode::FinalPartitioned
            ) {
                let Some(input) = through_distribution(&aggregate.input) else {
                    return Ok(Transformed::no(node));
                };
                if let Some(metadata) = input.downcast_ref::<McapSummaryAggregateExec>() {
                    if let Some(replacement) = metadata.try_with_schema(aggregate.schema()) {
                        let replacement = preserve_replaced_partitioning(
                            Arc::new(replacement) as Arc<dyn ExecutionPlan>,
                            node.as_ref(),
                        )?;
                        return Ok(Transformed::yes(replacement));
                    }
                }
                // A time predicate cannot use whole-file Statistics, but the Partial aggregate's
                // scan may still expose complete per-channel Message Index records. Wrap the
                // already-optimized final aggregate as a correctness fallback: malformed or
                // incomplete optional indexes transparently execute the ordinary chunk plan.
                if let Some(partial) = input.downcast_ref::<AggregateExec>() {
                    if partial.mode() == &AggregateMode::Partial {
                        if let Some(scan) = mcap_scan_through_distribution(&partial.input) {
                            if let Some(spec) = summary_aggregate_spec(partial, scan) {
                                if let Some(replacement) = McapMessageIndexAggregateExec::try_new(
                                    aggregate.schema(),
                                    scan,
                                    spec,
                                    Arc::clone(&node),
                                ) {
                                    let replacement = preserve_replaced_partitioning(
                                        Arc::new(replacement) as Arc<dyn ExecutionPlan>,
                                        node.as_ref(),
                                    )?;
                                    return Ok(Transformed::yes(replacement));
                                }
                            }
                        }
                    }
                }
            }

            let Some(scan) = mcap_scan_through_distribution(&aggregate.input) else {
                return Ok(Transformed::no(node));
            };
            let Some(spec) = summary_aggregate_spec(aggregate, scan) else {
                return Ok(Transformed::no(node));
            };
            let Some(rows) = scan.exact_summary_aggregate(&spec) else {
                if matches!(
                    aggregate.mode(),
                    AggregateMode::Single | AggregateMode::SinglePartitioned
                ) {
                    if let Some(replacement) = McapMessageIndexAggregateExec::try_new(
                        aggregate.schema(),
                        scan,
                        spec,
                        Arc::clone(&node),
                    ) {
                        let replacement = preserve_replaced_partitioning(
                            Arc::new(replacement) as Arc<dyn ExecutionPlan>,
                            node.as_ref(),
                        )?;
                        return Ok(Transformed::yes(replacement));
                    }
                }
                return Ok(Transformed::no(node));
            };
            let replacement = McapSummaryAggregateExec::try_new(
                aggregate.schema(),
                &spec,
                rows,
                scan.progress.clone(),
            )?;
            let replacement = preserve_replaced_partitioning(
                Arc::new(replacement) as Arc<dyn ExecutionPlan>,
                node.as_ref(),
            )?;
            Ok(Transformed::yes(replacement))
        })?;
        Ok(transformed.data)
    }

    fn name(&self) -> &str {
        "mcap_aggregate_from_summary"
    }

    fn schema_check(&self) -> bool {
        true
    }
}
