//! Indexed, sparse, and linear message scanning.

use super::*;

/// What one scan of MCAP work emitted, and whether a departed consumer cut it short. Progress
/// settles a source only for a scan that was not interrupted: one that reached its limit or the end
/// of its input, even if the satisfied consumer closed the stream right after.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ScanOutcome {
    pub(super) emitted: usize,
    pub(super) interrupted: bool,
}

pub(super) async fn scan_work(
    work: McapWork,
    schema: SchemaRef,
    filter: McapFilter,
    dynamic_time_filter: Option<Arc<dyn PhysicalExpr>>,
    limit: Option<usize>,
    batch_size: usize,
    output: McapScanOutput<'_>,
) -> DFResult<ScanOutcome> {
    if filter.empty || limit == Some(0) {
        return Ok(ScanOutcome::default());
    }
    match work {
        McapWork::Deferred { object } => {
            scan_object_with_metrics(object, schema, filter, limit, batch_size, output).await
        }
        prepared => {
            scan_prepared_work_with_metrics(
                prepared,
                schema,
                filter,
                dynamic_time_filter,
                limit,
                batch_size,
                output,
            )
            .await
        }
    }
}

pub(super) async fn scan_prepared_work_with_metrics(
    work: McapWork,
    schema: SchemaRef,
    filter: McapFilter,
    dynamic_time_filter: Option<Arc<dyn PhysicalExpr>>,
    limit: Option<usize>,
    batch_size: usize,
    output: McapScanOutput<'_>,
) -> DFResult<ScanOutcome> {
    let tx = output.tx;
    let metrics = output.metrics;
    match work {
        McapWork::Deferred { .. } => Err(DataFusionError::Internal(
            "deferred MCAP work reached the prepared scanner".into(),
        )),
        McapWork::Metadata { count, .. } => {
            let mut count = usize::try_from(count).map_err(|_| {
                exec_datafusion_err!("read_mcap: message count does not fit this platform")
            })?;
            if let Some(limit) = limit {
                count = count.min(limit);
            }
            let mut interrupted = false;
            if count > 0 {
                let options = RecordBatchOptions::new().with_row_count(Some(count));
                let batch = RecordBatch::try_new_with_options(schema, vec![], &options)?;
                // This piece's only batch: it ends the work at the piece's input end or limit.
                let ends_work = output
                    .settlement
                    .filter(|settlement| settlement.at_input_end || limit == Some(count))
                    .map(|settlement| settlement.work);
                if publish_batch(tx, batch, ends_work).await {
                    metrics.output_rows.add(count);
                } else {
                    interrupted = true;
                }
            }
            Ok(ScanOutcome {
                emitted: count,
                interrupted,
            })
        }
        McapWork::Indexed {
            object,
            summary,
            header,
            file_metadata,
            chunks,
            decoder_cache,
        } => {
            let requires_ordered_media = MediaDecoderRegistry::projected(&schema)
                && summary_requires_ordered_media(&summary, &filter);
            let selected = summary_for_chunks(&summary, &chunks);
            let mut sink = McapBatchSink::with_decoder_cache_metrics_and_media(
                schema,
                batch_size,
                limit,
                tx,
                decoder_cache,
                Some(metrics),
                requires_ordered_media,
            )?
            .with_settlement(output.settlement);
            scan_indexed(
                McapIndexedFile {
                    object: &object,
                    header: header.as_deref(),
                    file_metadata: file_metadata.as_deref(),
                },
                &filter,
                dynamic_time_filter.as_ref(),
                &selected,
                &mut sink,
                Some(metrics),
            )
            .await?;
            sink.finish().await?;
            Ok(ScanOutcome {
                emitted: sink.emitted(),
                interrupted: sink.interrupted(),
            })
        }
        McapWork::Linear {
            object,
            file_metadata,
        } => {
            let mut sink = McapBatchSink::new_with_metrics(schema, batch_size, limit, tx, metrics)?
                .with_settlement(output.settlement);
            scan_linear(
                &object,
                &filter,
                file_metadata.as_deref(),
                &mut sink,
                Some(metrics),
            )
            .await?;
            sink.finish().await?;
            Ok(ScanOutcome {
                emitted: sink.emitted(),
                interrupted: sink.interrupted(),
            })
        }
    }
}

pub(super) async fn scan_object_with_metrics(
    object: McapObject,
    schema: SchemaRef,
    filter: McapFilter,
    limit: Option<usize>,
    batch_size: usize,
    output: McapScanOutput<'_>,
) -> DFResult<ScanOutcome> {
    let McapScanOutput {
        tx,
        metrics,
        settlement,
    } = output;
    let mut remaining = limit;
    let mut total = ScanOutcome::default();
    let pieces = prepare_object_with_metrics(object, &schema, &filter, Some(metrics)).await?;
    let count = pieces.len();
    for (index, work) in pieces.into_iter().enumerate() {
        // Every piece may meet the limit, but only the last one's input end ends this object.
        let settlement = settlement.map(|settlement| McapSettlementPoint {
            at_input_end: settlement.at_input_end && index + 1 == count,
            ..settlement
        });
        let outcome = scan_prepared_work_with_metrics(
            work,
            schema.clone(),
            filter.clone(),
            None,
            remaining,
            batch_size,
            McapScanOutput {
                tx,
                metrics,
                settlement,
            },
        )
        .await?;
        total.emitted = total.emitted.saturating_add(outcome.emitted);
        remaining = remaining.map(|limit| limit.saturating_sub(outcome.emitted));
        if outcome.interrupted {
            total.interrupted = true;
            break;
        }
        if remaining == Some(0) {
            break;
        }
        if index + 1 < count && tx.is_closed() {
            // Pieces remain that the departed consumer will never receive.
            total.interrupted = true;
            break;
        }
    }
    Ok(total)
}

#[cfg(test)]
pub(super) async fn scan_prepared_work(
    work: McapWork,
    schema: SchemaRef,
    filter: McapFilter,
    dynamic_time_filter: Option<Arc<dyn PhysicalExpr>>,
    limit: Option<usize>,
    batch_size: usize,
    tx: &tokio::sync::mpsc::Sender<DFResult<RecordBatch>>,
) -> DFResult<ScanOutcome> {
    let metrics_set = ExecutionPlanMetricsSet::new();
    let metrics = McapScanMetrics::new(&metrics_set, 0);
    scan_prepared_work_with_metrics(
        work,
        schema,
        filter,
        dynamic_time_filter,
        limit,
        batch_size,
        McapScanOutput {
            tx,
            metrics: &metrics,
            settlement: None,
        },
    )
    .await
}

#[cfg(test)]
pub(super) async fn scan_object(
    object: McapObject,
    schema: SchemaRef,
    filter: McapFilter,
    limit: Option<usize>,
    batch_size: usize,
    tx: &tokio::sync::mpsc::Sender<DFResult<RecordBatch>>,
) -> DFResult<ScanOutcome> {
    let metrics_set = ExecutionPlanMetricsSet::new();
    let metrics = McapScanMetrics::new(&metrics_set, 0);
    scan_object_with_metrics(
        object,
        schema,
        filter,
        limit,
        batch_size,
        McapScanOutput {
            tx,
            metrics: &metrics,
            settlement: None,
        },
    )
    .await
}

pub(super) fn time_filter_may_match(expr: &dyn PhysicalExpr, chunk: &ChunkIndex) -> Option<bool> {
    if let Some(literal) = expr.downcast_ref::<PhysicalLiteral>() {
        return match literal.value() {
            ScalarValue::Boolean(value) => *value,
            _ => None,
        };
    }
    if let Some(is_null) = expr.downcast_ref::<IsNullExpr>() {
        return is_log_time_ns_column(is_null.arg().as_ref()).then_some(false);
    }
    if let Some(is_not_null) = expr.downcast_ref::<IsNotNullExpr>() {
        return is_log_time_ns_column(is_not_null.arg().as_ref()).then_some(true);
    }
    let binary = expr.downcast_ref::<PhysicalBinaryExpr>()?;
    if matches!(binary.op(), Operator::And | Operator::Or) {
        let left = time_filter_may_match(binary.left().as_ref(), chunk);
        let right = time_filter_may_match(binary.right().as_ref(), chunk);
        return match binary.op() {
            Operator::And => match (left, right) {
                (Some(false), _) | (_, Some(false)) => Some(false),
                (Some(true), Some(true)) => Some(true),
                _ => None,
            },
            Operator::Or => match (left, right) {
                (Some(true), _) | (_, Some(true)) => Some(true),
                (Some(false), Some(false)) => Some(false),
                _ => None,
            },
            _ => unreachable!(),
        };
    }
    let column = binary.left().downcast_ref::<PhysicalColumn>()?;
    let literal = binary.right().downcast_ref::<PhysicalLiteral>()?;
    if column.name() != "log_time_ns" {
        return None;
    }
    let value = time_scalar(literal.value())?;
    let min = chunk.message_start_time as i128;
    let max = chunk.message_end_time as i128;
    match binary.op() {
        Operator::Eq => Some(min <= value && value <= max),
        Operator::Lt => Some(min < value),
        Operator::LtEq => Some(min <= value),
        Operator::Gt => Some(max > value),
        Operator::GtEq => Some(max >= value),
        _ => None,
    }
}

pub(super) fn is_log_time_ns_column(expr: &dyn PhysicalExpr) -> bool {
    expr.downcast_ref::<PhysicalColumn>()
        .is_some_and(|column| column.name() == "log_time_ns")
}

pub(super) fn chunk_may_match_dynamic_time_filter(
    filter: &dyn PhysicalExpr,
    chunk: &ChunkIndex,
) -> bool {
    filter
        .downcast_ref::<DynamicFilterPhysicalExpr>()
        .and_then(|filter| filter.current().ok())
        .and_then(|current| time_filter_may_match(current.as_ref(), chunk))
        .unwrap_or(true)
}

#[derive(Clone, Copy)]
pub(super) struct McapIndexedFile<'a> {
    pub(super) object: &'a McapObject,
    pub(super) header: Option<&'a Header>,
    pub(super) file_metadata: Option<&'a str>,
}

pub(super) const ARROW_VIEW_BLOCK_LIMIT: usize = u32::MAX as usize;

pub(super) fn arrow_view_len(len: usize) -> Option<u32> {
    (len < ARROW_VIEW_BLOCK_LIMIT).then_some(len as u32)
}

pub(super) fn chunk_record_body<'a>(
    bytes: &'a Bytes,
    chunk: &ChunkIndex,
    source: &str,
) -> DFResult<&'a [u8]> {
    let expected = usize::try_from(chunk.chunk_length).map_err(|_| {
        exec_datafusion_err!("read_mcap: chunk in {source:?} is too large for this platform")
    })?;
    if bytes.len() != expected {
        return Err(exec_datafusion_err!(
            "read_mcap: short chunk read in {source:?}: expected {expected}, got {}",
            bytes.len()
        ));
    }
    if bytes.len() < MCAP_RECORD_HEADER_LEN || bytes[0] != op::CHUNK {
        return Err(exec_datafusion_err!(
            "read_mcap: ChunkIndex in {source:?} did not point to a Chunk record"
        ));
    }
    let body_len = u64::from_le_bytes(
        bytes[1..MCAP_RECORD_HEADER_LEN]
            .try_into()
            .expect("fixed record header"),
    );
    if body_len
        != chunk
            .chunk_length
            .saturating_sub(MCAP_RECORD_HEADER_LEN as u64)
    {
        return Err(exec_datafusion_err!(
            "read_mcap: Chunk record length disagrees with its ChunkIndex in {source:?}"
        ));
    }
    Ok(&bytes[MCAP_RECORD_HEADER_LEN..])
}

pub(super) fn validate_chunk_index_header(
    header: &ChunkHeader,
    chunk: &ChunkIndex,
    source: &str,
) -> DFResult<()> {
    if header.message_start_time != chunk.message_start_time
        || header.message_end_time != chunk.message_end_time
        || header.uncompressed_size != chunk.uncompressed_size
        || header.compression != chunk.compression
        || header.compressed_size != chunk.compressed_size
    {
        return Err(exec_datafusion_err!(
            "read_mcap: Chunk header disagrees with its ChunkIndex in {source:?}"
        ));
    }
    Ok(())
}

pub(super) fn decompress_exact(
    mut reader: impl Read,
    expected: usize,
    compression: &str,
    source: &str,
) -> DFResult<Vec<u8>> {
    let mut output = Vec::new();
    output.try_reserve_exact(expected).map_err(|error| {
        exec_datafusion_err!(
            "read_mcap: could not reserve {expected} bytes for {compression} chunk decompression in {source:?}: {error}"
        )
    })?;
    output.resize(expected, 0);
    reader.read_exact(&mut output).map_err(|error| {
        exec_datafusion_err!(
            "read_mcap: {compression} chunk decompression in {source:?} ended before its declared uncompressed size: {error}"
        )
    })?;
    let mut extra = [0_u8; 1];
    if reader.read(&mut extra).map_err(|error| {
        exec_datafusion_err!(
            "read_mcap: {compression} chunk decompression in {source:?} failed: {error}"
        )
    })? != 0
    {
        return Err(exec_datafusion_err!(
            "read_mcap: {compression} chunk in {source:?} exceeds its declared uncompressed size"
        ));
    }
    Ok(output)
}

/// Parse one complete indexed Chunk into an owned Arrow buffer. Uncompressed object-store bytes are
/// retained without copying; compressed chunks allocate exactly one decompression buffer, which is
/// subsequently shared by every BinaryView message value in the output batch.
pub(super) fn indexed_chunk_records(
    bytes: Bytes,
    chunk: &ChunkIndex,
    source: &str,
) -> DFResult<Buffer> {
    let expected = validate_chunk_index_limits(chunk, source)?;
    let body = chunk_record_body(&bytes, chunk, source)?;
    // Validate the raw body before `parse_record`: its string parser reserves the declared
    // compression-name length before the parsed header can be compared with the ChunkIndex.
    validate_raw_chunk_body(body, source)?;
    let Record::Chunk { header, data } = mcap::parse_record(op::CHUNK, body).map_err(|error| {
        exec_datafusion_err!("read_mcap: invalid indexed Chunk in {source:?}: {error}")
    })?
    else {
        unreachable!("the Chunk opcode was supplied explicitly")
    };
    validate_chunk_index_header(&header, chunk, source)?;
    let records = match header.compression.as_str() {
        "" => {
            if data.len() != expected {
                return Err(exec_datafusion_err!(
                    "read_mcap: uncompressed Chunk in {source:?} has {} bytes, expected {expected}",
                    data.len()
                ));
            }
            let base = bytes.as_ptr() as usize;
            let start = (data.as_ptr() as usize).checked_sub(base).ok_or_else(|| {
                DataFusionError::Internal(
                    "MCAP parser returned bytes outside its Chunk buffer".into(),
                )
            })?;
            let end = start
                .checked_add(data.len())
                .filter(|end| *end <= bytes.len())
                .ok_or_else(|| {
                    DataFusionError::Internal(
                        "MCAP parser returned bytes outside its Chunk buffer".into(),
                    )
                })?;
            Buffer::from(bytes.slice(start..end))
        }
        "zstd" => {
            let decoder = zstd::stream::read::Decoder::new(data.as_ref()).map_err(|error| {
                exec_datafusion_err!(
                    "read_mcap: could not initialize zstd decoder for {source:?}: {error}"
                )
            })?;
            Buffer::from(Bytes::from(decompress_exact(
                decoder, expected, "zstd", source,
            )?))
        }
        "lz4" => {
            let decoder = lz4::Decoder::new(data.as_ref()).map_err(|error| {
                exec_datafusion_err!(
                    "read_mcap: could not initialize lz4 decoder for {source:?}: {error}"
                )
            })?;
            Buffer::from(Bytes::from(decompress_exact(
                decoder, expected, "lz4", source,
            )?))
        }
        other => {
            return Err(exec_datafusion_err!(
                "read_mcap: unsupported chunk compression {other:?} in {source:?}"
            ));
        }
    };
    if header.uncompressed_crc != 0 {
        let calculated = crc32fast::hash(records.as_slice());
        if calculated != header.uncompressed_crc {
            return Err(exec_datafusion_err!(
                "read_mcap: indexed chunk read of {source:?} failed: Chunk CRC failed (expected {:08X}, got {calculated:08X})",
                header.uncompressed_crc
            ));
        }
    }
    Ok(records)
}

pub(super) fn next_record_range(
    records: &[u8],
    position: usize,
    source: &str,
) -> DFResult<(u8, Range<usize>)> {
    if records.len().saturating_sub(position) < MCAP_RECORD_HEADER_LEN {
        return Err(exec_datafusion_err!(
            "read_mcap: chunk in {source:?} ended in the middle of a record header"
        ));
    }
    let opcode = records[position];
    let body_len = u64::from_le_bytes(
        records[position + 1..position + MCAP_RECORD_HEADER_LEN]
            .try_into()
            .expect("fixed record header"),
    );
    let body_len = usize::try_from(body_len).map_err(|_| {
        exec_datafusion_err!("read_mcap: record in {source:?} is too large for this platform")
    })?;
    let start = position + MCAP_RECORD_HEADER_LEN;
    let end = start
        .checked_add(body_len)
        .filter(|end| *end <= records.len())
        .ok_or_else(|| {
            exec_datafusion_err!("read_mcap: chunk in {source:?} ended in the middle of a record")
        })?;
    Ok((opcode, start..end))
}

#[derive(Debug)]
pub(super) struct ValidatedIndexedMessage {
    header: MessageHeader,
    data: Range<usize>,
}

pub(super) fn binary_buffer_view(
    buffer: &Buffer,
    data: Range<usize>,
    source: &str,
) -> DFResult<BinaryBufferView> {
    let len = arrow_view_len(data.len()).ok_or_else(|| {
        exec_datafusion_err!(
            "read_mcap: message data in {source:?} reaches or exceeds Arrow view storage's 4 GiB block limit"
        )
    })?;
    if buffer.len() < ARROW_VIEW_BLOCK_LIMIT {
        let offset = u32::try_from(data.start).map_err(|_| {
            DataFusionError::Internal(
                "MCAP message offset did not fit its Arrow view backing buffer".into(),
            )
        })?;
        Ok(BinaryBufferView {
            buffer: buffer.clone(),
            offset,
            len,
        })
    } else {
        // Arrow's builder requires each registered backing block, as well as each view offset, to
        // fit below u32::MAX. A zero-copy Buffer slice rebases an early or late value from a valid
        // 4+ GiB Chunk while retaining the same allocation.
        Ok(BinaryBufferView {
            buffer: buffer.slice_with_length(data.start, data.len()),
            offset: 0,
            len,
        })
    }
}

/// Validate every selected Message Index entry before a row is emitted. Returning `None` means the
/// optional index disagreed with the chunk and the caller must execute the ordinary record scan.
pub(super) fn validate_indexed_messages(
    records: &[u8],
    logical_start: u64,
    selected: &[IndexedMessage],
    source: &str,
) -> DFResult<Option<Vec<ValidatedIndexedMessage>>> {
    let mut validated = Vec::with_capacity(selected.len());
    for indexed in selected {
        let Some(relative) = indexed.offset.checked_sub(logical_start) else {
            return Ok(None);
        };
        let Ok(position) = usize::try_from(relative) else {
            return Ok(None);
        };
        let (opcode, body) = match next_record_range(records, position, source) {
            Ok(record) => record,
            Err(_) => return Ok(None),
        };
        if opcode != op::MESSAGE
            || logical_start.saturating_add(body.end as u64) > indexed.next_offset
        {
            return Ok(None);
        }
        let Record::Message { header, data } = mcap::parse_record(opcode, &records[body.clone()])
            .map_err(|error| {
            exec_datafusion_err!("read_mcap: invalid indexed Message record in {source:?}: {error}")
        })?
        else {
            return Ok(None);
        };
        if header.channel_id != indexed.channel_id || header.log_time != indexed.log_time {
            return Ok(None);
        }
        let base = records.as_ptr() as usize;
        let data_start = (data.as_ptr() as usize).checked_sub(base);
        let data_end = data_start
            .and_then(|start| start.checked_add(data.len()))
            .filter(|end| *end <= records.len());
        let (Some(data_start), Some(data_end)) = (data_start, data_end) else {
            return Err(DataFusionError::Internal(
                "MCAP parser returned Message data outside its records buffer".into(),
            ));
        };
        validated.push(ValidatedIndexedMessage {
            header,
            data: data_start..data_end,
        });
    }
    Ok(Some(validated))
}

pub(super) async fn emit_indexed_messages(
    file: McapIndexedFile<'_>,
    filter: &McapFilter,
    summary: &Summary,
    records: &Buffer,
    messages: &[ValidatedIndexedMessage],
    sink: &mut McapBatchSink<'_>,
) -> DFResult<bool> {
    let retains_message_data = sink.retains_message_data();
    for message in messages {
        let channel = summary
            .channels
            .get(&message.header.channel_id)
            .ok_or_else(|| {
                exec_datafusion_err!(
                    "read_mcap: message in {:?} references unknown channel {}",
                    file.object.source,
                    message.header.channel_id
                )
            })?;
        if !filter.matches(file.header, channel, &message.header) {
            continue;
        }
        let data_view = retains_message_data
            .then(|| binary_buffer_view(records, message.data.clone(), &file.object.source))
            .transpose()?;
        if !sink
            .append(McapRow {
                source: &file.object.source,
                profile: file.header.map_or("", |header| header.profile.as_str()),
                library: file.header.map_or("", |header| header.library.as_str()),
                file_metadata: file.file_metadata,
                channel,
                message: &message.header,
                data: &records.as_slice()[message.data.clone()],
                data_view,
            })
            .await?
        {
            return Ok(false);
        }
    }
    Ok(true)
}

pub(super) async fn scan_indexed_records_all(
    file: McapIndexedFile<'_>,
    filter: &McapFilter,
    summary: &Summary,
    records: &Buffer,
    sink: &mut McapBatchSink<'_>,
) -> DFResult<bool> {
    let retains_message_data = sink.retains_message_data();
    let mut position = 0usize;
    while position < records.len() {
        let (opcode, body) = next_record_range(records.as_slice(), position, &file.object.source)?;
        let record_end = body.end;
        let record = mcap::parse_record(opcode, &records.as_slice()[body]).map_err(|error| {
            exec_datafusion_err!(
                "read_mcap: invalid record in indexed chunk {:?}: {error}",
                file.object.source
            )
        })?;
        if let Record::Message {
            header: message,
            data,
        } = record
        {
            let base = records.as_ptr() as usize;
            let data_start = (data.as_ptr() as usize).checked_sub(base).ok_or_else(|| {
                DataFusionError::Internal(
                    "MCAP parser returned Message data outside its records buffer".into(),
                )
            })?;
            let data_end = data_start
                .checked_add(data.len())
                .filter(|end| *end <= records.len())
                .ok_or_else(|| {
                    DataFusionError::Internal(
                        "MCAP parser returned Message data outside its records buffer".into(),
                    )
                })?;
            let channel = summary.channels.get(&message.channel_id).ok_or_else(|| {
                exec_datafusion_err!(
                    "read_mcap: message in {:?} references unknown channel {}",
                    file.object.source,
                    message.channel_id
                )
            })?;
            let emit = filter.matches(file.header, channel, &message);
            let observe = sink.requires_ordered_media()
                && filter.matches_media_prerequisite(file.header, channel);
            if emit || observe {
                let data_view = (emit && retains_message_data)
                    .then(|| binary_buffer_view(records, data_start..data_end, &file.object.source))
                    .transpose()?;
                if !sink
                    .observe(
                        McapRow {
                            source: &file.object.source,
                            profile: file.header.map_or("", |header| header.profile.as_str()),
                            library: file.header.map_or("", |header| header.library.as_str()),
                            file_metadata: file.file_metadata,
                            channel,
                            message: &message,
                            data: data.as_ref(),
                            data_view,
                        },
                        emit,
                    )
                    .await?
                {
                    return Ok(false);
                }
            }
        }
        position = record_end;
    }
    Ok(true)
}

#[derive(Debug)]
pub(super) struct SparseMessageRange {
    logical: Range<u64>,
    messages: Vec<IndexedMessage>,
}

pub(super) fn uncompressed_chunk_records_start(
    prefix: &[u8],
    chunk: &ChunkIndex,
    source: &str,
) -> DFResult<Option<(u64, u32)>> {
    if prefix.len() != EMPTY_CHUNK_PREFIX_LEN || prefix[0] != op::CHUNK {
        return Ok(None);
    }
    let read_u64 = |range: Range<usize>| {
        u64::from_le_bytes(prefix[range].try_into().expect("fixed Chunk field"))
    };
    let body_len = read_u64(1..9);
    let message_start_time = read_u64(9..17);
    let message_end_time = read_u64(17..25);
    let uncompressed_size = read_u64(25..33);
    let uncompressed_crc =
        u32::from_le_bytes(prefix[33..37].try_into().expect("fixed Chunk CRC field"));
    let compression_len = u32::from_le_bytes(
        prefix[37..41]
            .try_into()
            .expect("fixed Chunk compression length"),
    );
    let compressed_size = read_u64(41..49);
    if body_len
        != chunk
            .chunk_length
            .saturating_sub(MCAP_RECORD_HEADER_LEN as u64)
        || message_start_time != chunk.message_start_time
        || message_end_time != chunk.message_end_time
        || uncompressed_size != chunk.uncompressed_size
        || compression_len != 0
        || !chunk.compression.is_empty()
        || compressed_size != chunk.compressed_size
        || compressed_size != uncompressed_size
    {
        return Ok(None);
    }
    let records_start = chunk
        .chunk_start_offset
        .checked_add(EMPTY_CHUNK_PREFIX_LEN as u64)
        .ok_or_else(|| exec_datafusion_err!("read_mcap: Chunk range overflows in {source:?}"))?;
    if records_start.checked_add(uncompressed_size) != Some(chunk_end(chunk, source)?) {
        return Ok(None);
    }
    Ok(Some((records_start, uncompressed_crc)))
}

pub(super) fn coalesce_sparse_message_ranges(
    selected: &[IndexedMessage],
) -> Vec<SparseMessageRange> {
    const MAX_GAP: u64 = 64 * 1024;
    const MAX_RANGE: u64 = 16 * 1024 * 1024;
    let mut ranges: Vec<SparseMessageRange> = Vec::new();
    for message in selected {
        if let Some(current) = ranges.last_mut() {
            let gap = message.offset.saturating_sub(current.logical.end);
            let span = message.next_offset.saturating_sub(current.logical.start);
            if gap <= MAX_GAP && span <= MAX_RANGE {
                current.logical.end = message.next_offset;
                current.messages.push(*message);
                continue;
            }
        }
        ranges.push(SparseMessageRange {
            logical: message.offset..message.next_offset,
            messages: vec![*message],
        });
    }
    ranges
}

/// For an uncompressed, CRC-less chunk, Message Index offsets are real byte-seek locations. Read
/// only selected message intervals, coalescing nearby intervals and issuing independent ranges
/// concurrently. A nonzero Chunk CRC deliberately declines this path because validating it requires
/// the complete records buffer.
pub(super) async fn try_scan_sparse_uncompressed_ranges(
    file: McapIndexedFile<'_>,
    filter: &McapFilter,
    summary: &Summary,
    chunk: &ChunkIndex,
    selection: &IndexedMessageSelection,
    sink: &mut McapBatchSink<'_>,
    metrics: Option<&McapScanMetrics>,
) -> DFResult<Option<bool>> {
    if !chunk.compression.is_empty() {
        return Ok(None);
    }
    let prefix_end = chunk
        .chunk_start_offset
        .checked_add(EMPTY_CHUNK_PREFIX_LEN as u64)
        .ok_or_else(|| {
            exec_datafusion_err!(
                "read_mcap: Chunk prefix range overflows in {:?}",
                file.object.source
            )
        })?;
    let prefix = read_range_with_metrics(
        file.object,
        chunk.chunk_start_offset..prefix_end,
        metrics.map(McapScanMetrics::io),
    )
    .await?;
    let Some((records_start, crc)) =
        uncompressed_chunk_records_start(&prefix, chunk, &file.object.source)?
    else {
        return Ok(None);
    };
    if crc != 0 {
        return Ok(None);
    }

    let ranges = coalesce_sparse_message_ranges(&selection.selected);
    let range_count = ranges.len();
    let selected_bytes = ranges.iter().fold(0_u64, |total, range| {
        total.saturating_add(range.logical.end.saturating_sub(range.logical.start))
    });
    // Model one remote request as 64 KiB of transfer and one local seek as 4 KiB. If selected
    // intervals plus request overhead approach a complete Chunk read, the existing coalesced scan
    // is cheaper and simpler. This also avoids a single giant selected payload accidentally
    // qualifying merely because it is one message among many.
    let request_penalty = if is_remote_source(&file.object.source) {
        64 * 1024_u64
    } else {
        4 * 1024_u64
    };
    let sparse_cost = selected_bytes.saturating_add(
        u64::try_from(range_count)
            .unwrap_or(u64::MAX)
            .saturating_mul(request_penalty),
    );
    if sparse_cost >= chunk.uncompressed_size {
        return Ok(None);
    }
    let base_concurrency = if is_remote_source(&file.object.source) {
        16
    } else {
        32
    };
    let required_matches = sink.remaining_limit();
    if required_matches == Some(0) {
        return Ok(Some(false));
    }
    // A pushed LIMIT is also an I/O limit. Keep no more candidate ranges in flight than rows still
    // required, then stop scheduling ranges once validated Message headers prove that enough rows
    // survive every pushed predicate. Unlimited scans retain the normal source concurrency.
    let concurrency = required_matches.map_or(base_concurrency, |remaining| {
        base_concurrency.min(remaining.max(1))
    });
    let mut fetched = futures::stream::iter(ranges)
        .map(|range| async move {
            let absolute_start =
                records_start
                    .checked_add(range.logical.start)
                    .ok_or_else(|| {
                        exec_datafusion_err!(
                            "read_mcap: sparse Message range overflows in {:?}",
                            file.object.source
                        )
                    })?;
            let absolute_end = records_start
                .checked_add(range.logical.end)
                .ok_or_else(|| {
                    exec_datafusion_err!(
                        "read_mcap: sparse Message range overflows in {:?}",
                        file.object.source
                    )
                })?;
            let bytes = read_range_with_metrics(
                file.object,
                absolute_start..absolute_end,
                metrics.map(McapScanMetrics::io),
            )
            .await?;
            let expected = usize::try_from(absolute_end - absolute_start).map_err(|_| {
                exec_datafusion_err!(
                    "read_mcap: sparse Message range in {:?} is too large for this platform",
                    file.object.source
                )
            })?;
            if bytes.len() != expected {
                return Ok::<_, DataFusionError>(None);
            }
            let buffer = Buffer::from(bytes);
            let validated = validate_indexed_messages(
                buffer.as_slice(),
                range.logical.start,
                &range.messages,
                &file.object.source,
            )?;
            Ok(validated.map(|validated| (buffer, validated)))
        })
        // Preserve physical Message order while still overlapping independent object-store reads.
        .buffered(concurrency);
    let mut validated_ranges = Vec::new();
    let mut matching_messages = 0usize;
    let mut validated_messages = 0usize;
    while let Some(result) = fetched.next().await {
        let Some(validated) = result? else {
            if let Some(metrics) = metrics {
                metrics.message_index_fallbacks.add(1);
            }
            return Ok(None);
        };
        // Counting matches only decides early stop against a pushed limit. Without one,
        // `emit_indexed_messages` is the single evaluation of the predicate.
        if required_matches.is_some() {
            for message in &validated.1 {
                let channel = summary
                    .channels
                    .get(&message.header.channel_id)
                    .ok_or_else(|| {
                        exec_datafusion_err!(
                            "read_mcap: message in {:?} references unknown channel {}",
                            file.object.source,
                            message.header.channel_id
                        )
                    })?;
                if filter.matches(file.header, channel, &message.header) {
                    matching_messages = matching_messages.saturating_add(1);
                }
            }
        }
        validated_messages = validated_messages.saturating_add(validated.1.len());
        validated_ranges.push(validated);
        if required_matches.is_some_and(|required| matching_messages >= required) {
            break;
        }
    }
    drop(fetched);
    if let Some(metrics) = metrics {
        metrics.sparse_index_chunks.add(1);
        metrics.sparse_index_messages.add(validated_messages);
        metrics.sparse_message_ranges.add(validated_ranges.len());
    }
    for (buffer, messages) in &validated_ranges {
        if !emit_indexed_messages(file, filter, summary, buffer, messages, sink).await? {
            return Ok(Some(false));
        }
    }
    Ok(Some(true))
}

/// Use Message Index offsets when coalesced uncompressed byte ranges are cheaper than a complete
/// Chunk read, or when a compressed/CRC-validated Chunk can avoid parsing at least three quarters
/// of its Message records after the mandatory complete read. The index is optional metadata:
/// absence or disagreement falls back to the ordinary scan without changing query results.
pub(super) async fn try_scan_sparse_indexed_chunk(
    file: McapIndexedFile<'_>,
    filter: &McapFilter,
    summary: &Summary,
    chunk: &ChunkIndex,
    sink: &mut McapBatchSink<'_>,
    metrics: Option<&McapScanMetrics>,
) -> DFResult<Option<bool>> {
    if sink.requires_ordered_media()
        || !filter.has_indexed_message_constraints()
        || !filter.message_index_can_prune_chunk(summary, chunk)
    {
        return Ok(None);
    }
    let Some(index) = read_chunk_message_index(
        file.object,
        chunk,
        metrics.map(|metrics| &metrics.index_read),
    )
    .await?
    else {
        if let Some(metrics) = metrics {
            metrics.message_index_fallbacks.add(1);
        }
        return Ok(None);
    };
    let Some(selection) = index.select_messages(filter, summary, chunk.uncompressed_size) else {
        if let Some(metrics) = metrics {
            metrics.message_index_fallbacks.add(1);
        }
        return Ok(None);
    };
    if selection.selected.is_empty() {
        if let Some(metrics) = metrics {
            metrics.chunks_skipped_by_message_index.add(1);
        }
        return Ok(Some(true));
    }
    if let Some(result) =
        try_scan_sparse_uncompressed_ranges(file, filter, summary, chunk, &selection, sink, metrics)
            .await?
    {
        return Ok(Some(result));
    }
    if selection.selected.len().saturating_mul(4) > selection.total_messages {
        return Ok(None);
    }

    let chunk_end =
        validate_chunk_index_for_fetch(chunk, file.object.object_meta.size, &file.object.source)?;
    let bytes = read_range_with_metrics(
        file.object,
        chunk.chunk_start_offset..chunk_end,
        metrics.map(McapScanMetrics::io),
    )
    .await?;
    if let Some(metrics) = metrics {
        metrics.chunks_read.add(1);
    }
    let records = time_chunk_decode(metrics, || {
        indexed_chunk_records(bytes, chunk, &file.object.source)
    })?;
    let Some(validated) = validate_indexed_messages(
        records.as_slice(),
        0,
        &selection.selected,
        &file.object.source,
    )?
    else {
        if let Some(metrics) = metrics {
            metrics.message_index_fallbacks.add(1);
        }
        return scan_indexed_records_all(file, filter, summary, &records, sink)
            .await
            .map(Some);
    };
    if let Some(metrics) = metrics {
        metrics.sparse_index_chunks.add(1);
        metrics.sparse_index_messages.add(validated.len());
    }
    emit_indexed_messages(file, filter, summary, &records, &validated, sink)
        .await
        .map(Some)
}

pub(super) async fn scan_indexed(
    file: McapIndexedFile<'_>,
    filter: &McapFilter,
    dynamic_time_filter: Option<&Arc<dyn PhysicalExpr>>,
    summary: &Summary,
    sink: &mut McapBatchSink<'_>,
    metrics: Option<&McapScanMetrics>,
) -> DFResult<()> {
    let mut first = 0usize;
    while first < summary.chunk_indexes.len() {
        if let Some(dynamic) = dynamic_time_filter {
            while summary
                .chunk_indexes
                .get(first)
                .is_some_and(|chunk| !chunk_may_match_dynamic_time_filter(dynamic.as_ref(), chunk))
            {
                if let Some(metrics) = metrics {
                    metrics.chunks_pruned_dynamic.add(1);
                }
                first += 1;
            }
            if first >= summary.chunk_indexes.len() {
                break;
            }
        }
        let first_chunk = &summary.chunk_indexes[first];
        if let Some(keep_scanning) =
            try_scan_sparse_indexed_chunk(file, filter, summary, first_chunk, sink, metrics).await?
        {
            if !keep_scanning {
                return Ok(());
            }
            first += 1;
            continue;
        }
        // A limited query deliberately reads one chunk at a time so its existing early-stop
        // behavior never turns into a 16 MiB speculative read. Unlimited scans can amortize HTTP
        // request overhead across physically adjacent Chunk records and their tiny intervening
        // Message Index records without crossing a large skipped region.
        let range = next_indexed_chunk_range(
            summary,
            first,
            file.object.object_meta.size,
            &file.object.source,
            !sink.has_limit() && dynamic_time_filter.is_none(),
        )?;

        let bytes = read_range_with_metrics(
            file.object,
            range.start..range.end,
            metrics.map(McapScanMetrics::io),
        )
        .await?;
        if !scan_indexed_range_bytes(
            file,
            filter,
            summary,
            FetchedChunkRange { range, bytes },
            sink,
            metrics,
            dynamic_time_filter.is_some(),
        )
        .await?
        {
            return Ok(());
        }
        first = range.next;
    }
    Ok(())
}

const CHUNK_RANGE_TARGET: u64 = 16 * 1024 * 1024;
const CHUNK_COALESCE_MAX_GAP: u64 = 64 * 1024;

#[derive(Clone, Copy)]
struct IndexedChunkRange {
    first: usize,
    next: usize,
    start: u64,
    end: u64,
}

struct FetchedChunkRange {
    range: IndexedChunkRange,
    bytes: Bytes,
}

fn time_chunk_decode<T>(metrics: Option<&McapScanMetrics>, work: impl FnOnce() -> T) -> T {
    let _timer = metrics.map(|metrics| metrics.chunk_decode_time.timer());
    work()
}

fn next_indexed_chunk_range(
    summary: &Summary,
    first: usize,
    object_size: u64,
    source: &str,
    coalesce: bool,
) -> DFResult<IndexedChunkRange> {
    let first_chunk = summary.chunk_indexes.get(first).ok_or_else(|| {
        DataFusionError::Internal("missing first MCAP chunk for coalesced range".into())
    })?;
    let start = first_chunk.chunk_start_offset;
    let mut end = validate_chunk_index_for_fetch(first_chunk, object_size, source)?;
    let mut next = first + 1;
    if coalesce {
        while let Some(chunk) = summary.chunk_indexes.get(next) {
            let chunk_end = validate_chunk_index_for_fetch(chunk, object_size, source)?;
            let Some(gap) = chunk.chunk_start_offset.checked_sub(end) else {
                break;
            };
            let Some(span) = chunk_end.checked_sub(start) else {
                break;
            };
            if gap > CHUNK_COALESCE_MAX_GAP || span > CHUNK_RANGE_TARGET {
                break;
            }
            end = chunk_end;
            next += 1;
        }
    }
    Ok(IndexedChunkRange {
        first,
        next,
        start,
        end,
    })
}

async fn scan_indexed_range_bytes(
    file: McapIndexedFile<'_>,
    filter: &McapFilter,
    summary: &Summary,
    fetched: FetchedChunkRange,
    sink: &mut McapBatchSink<'_>,
    metrics: Option<&McapScanMetrics>,
    flush_each_chunk: bool,
) -> DFResult<bool> {
    let FetchedChunkRange { range, bytes } = fetched;
    let expected = usize::try_from(range.end - range.start).map_err(|_| {
        exec_datafusion_err!(
            "read_mcap: coalesced chunk range in {:?} is too large for this platform",
            file.object.source
        )
    })?;
    if bytes.len() != expected {
        return Err(exec_datafusion_err!(
            "read_mcap: short coalesced chunk read in {:?}: expected {expected}, got {}",
            file.object.source,
            bytes.len()
        ));
    }
    for chunk in &summary.chunk_indexes[range.first..range.next] {
        if let Some(metrics) = metrics {
            metrics.chunks_read.add(1);
        }
        let offset = usize::try_from(chunk.chunk_start_offset - range.start).map_err(|_| {
            exec_datafusion_err!(
                "read_mcap: chunk offset in {:?} is too large for this platform",
                file.object.source
            )
        })?;
        let length = usize::try_from(chunk.chunk_length).map_err(|_| {
            exec_datafusion_err!(
                "read_mcap: chunk in {:?} is too large for this platform",
                file.object.source
            )
        })?;
        let end = offset.checked_add(length).ok_or_else(|| {
            exec_datafusion_err!(
                "read_mcap: chunk slice overflows in {:?}",
                file.object.source
            )
        })?;
        if end > bytes.len() {
            return Err(exec_datafusion_err!(
                "read_mcap: chunk slice exceeds coalesced range in {:?}",
                file.object.source
            ));
        }
        if !scan_indexed_chunk_bytes(
            file,
            filter,
            summary,
            chunk,
            bytes.slice(offset..end),
            sink,
            metrics,
        )
        .await?
        {
            return Ok(false);
        }
        if flush_each_chunk {
            if !sink.send().await? {
                return Ok(false);
            }
            tokio::task::yield_now().await;
        }
    }
    Ok(true)
}

pub(super) fn chunk_end(chunk: &ChunkIndex, source: &str) -> DFResult<u64> {
    chunk
        .chunk_start_offset
        .checked_add(chunk.chunk_length)
        .ok_or_else(|| exec_datafusion_err!("read_mcap: chunk range overflows in {source:?}"))
}

/// Validate and scan one selected Chunk record before emitting any of its messages. `bytes` may be
/// a zero-copy slice of a larger coalesced object-store range. The resulting records buffer remains
/// alive through every sink append, allowing BinaryView output to retain it directly.
pub(super) async fn scan_indexed_chunk_bytes(
    file: McapIndexedFile<'_>,
    filter: &McapFilter,
    summary: &Summary,
    chunk: &ChunkIndex,
    bytes: Bytes,
    sink: &mut McapBatchSink<'_>,
    metrics: Option<&McapScanMetrics>,
) -> DFResult<bool> {
    let records = time_chunk_decode(metrics, || {
        indexed_chunk_records(bytes, chunk, &file.object.source)
    })?;
    scan_indexed_records_all(file, filter, summary, &records, sink).await
}

#[derive(Debug)]
enum McapRecordLimitPhase {
    RecordHeader,
    ChunkIndexFixed { body_remaining: u64 },
    ChunkIndexMap { body_remaining: u64, remaining: u64 },
    ChunkIndexPostMap { body_remaining: u64 },
    SkipRecord { remaining: u64 },
    Finished,
}

/// Observe the same sequential bytes fed to an upstream reader, but parse only top-level framing,
/// Chunk resource fields, and the allocation-bearing ChunkIndex compression string. This rejects
/// hostile declarations before upstream parsing or decompression without adding a whole-file scan.
#[derive(Debug)]
pub(super) struct McapRecordLimitValidator {
    phase: McapRecordLimitPhase,
    pending: Vec<u8>,
}

impl McapRecordLimitValidator {
    pub(super) fn from_summary_start() -> Self {
        Self {
            phase: McapRecordLimitPhase::RecordHeader,
            pending: Vec::with_capacity(MCAP_CHUNK_INDEX_FIXED_PREFIX_LEN),
        }
    }

    fn fill_pending(pending: &mut Vec<u8>, input: &mut &[u8], target: usize) -> usize {
        let take = target.saturating_sub(pending.len()).min(input.len());
        pending.extend_from_slice(&input[..take]);
        *input = &input[take..];
        take
    }

    #[cfg(test)]
    pub(super) fn is_finished(&self) -> bool {
        matches!(self.phase, McapRecordLimitPhase::Finished)
    }

    pub(super) fn observe(&mut self, mut input: &[u8], source: &str) -> DFResult<()> {
        while !input.is_empty() {
            let mut next = None;
            match &mut self.phase {
                McapRecordLimitPhase::RecordHeader => {
                    Self::fill_pending(&mut self.pending, &mut input, MCAP_RECORD_HEADER_LEN);
                    if self.pending.len() == MCAP_RECORD_HEADER_LEN {
                        let opcode = self.pending[0];
                        let body_len = u64::from_le_bytes(
                            self.pending[1..MCAP_RECORD_HEADER_LEN]
                                .try_into()
                                .expect("fixed record header"),
                        );
                        self.pending.clear();
                        next = Some(if opcode == op::CHUNK {
                            return Err(exec_datafusion_err!(
                                "read_mcap: Chunk record is not valid in the summary section of {source:?}"
                            ));
                        } else if opcode == op::CHUNK_INDEX {
                            if body_len < MCAP_MIN_CHUNK_INDEX_BODY_LEN as u64 {
                                return Err(exec_datafusion_err!(
                                    "read_mcap: ChunkIndex in {source:?} is shorter than its {MCAP_MIN_CHUNK_INDEX_BODY_LEN}-byte minimum"
                                ));
                            }
                            if body_len > MCAP_MAX_TOP_LEVEL_RECORD_BYTES as u64 {
                                return Err(exec_datafusion_err!(
                                    "read_mcap: ChunkIndex in {source:?} declares {body_len} bytes, exceeding the {MCAP_MAX_TOP_LEVEL_RECORD_BYTES}-byte top-level record safety limit"
                                ));
                            }
                            McapRecordLimitPhase::ChunkIndexFixed {
                                body_remaining: body_len,
                            }
                        } else if opcode == op::FOOTER {
                            // The upstream reader transitions to end-magic validation at Footer and
                            // cannot interpret any later bytes as records.
                            McapRecordLimitPhase::Finished
                        } else {
                            if body_len > MCAP_MAX_TOP_LEVEL_RECORD_BYTES as u64 {
                                return Err(exec_datafusion_err!(
                                    "read_mcap: summary record in {source:?} declares {body_len} bytes, exceeding the {MCAP_MAX_TOP_LEVEL_RECORD_BYTES}-byte top-level record safety limit"
                                ));
                            }
                            McapRecordLimitPhase::SkipRecord {
                                remaining: body_len,
                            }
                        });
                    }
                }
                McapRecordLimitPhase::ChunkIndexFixed { body_remaining } => {
                    let consumed = Self::fill_pending(
                        &mut self.pending,
                        &mut input,
                        MCAP_CHUNK_INDEX_FIXED_PREFIX_LEN,
                    ) as u64;
                    *body_remaining = body_remaining.checked_sub(consumed).ok_or_else(|| {
                        exec_datafusion_err!("read_mcap: truncated ChunkIndex in {source:?}")
                    })?;
                    if self.pending.len() == MCAP_CHUNK_INDEX_FIXED_PREFIX_LEN {
                        let map_len = u32::from_le_bytes(
                            self.pending[MCAP_CHUNK_INDEX_FIXED_PREFIX_LEN - 4..]
                                .try_into()
                                .expect("fixed ChunkIndex map-length field"),
                        ) as u64;
                        if !map_len.is_multiple_of(MCAP_CHUNK_INDEX_MAP_ENTRY_LEN) {
                            return Err(exec_datafusion_err!(
                                "read_mcap: ChunkIndex message-index-offset map in {source:?} declares {map_len} bytes, which is not a multiple of its {MCAP_CHUNK_INDEX_MAP_ENTRY_LEN}-byte entry size"
                            ));
                        }
                        let required_tail = map_len
                            .checked_add(MCAP_CHUNK_INDEX_POST_MAP_PREFIX_LEN as u64)
                            .and_then(|length| {
                                length.checked_add(MCAP_CHUNK_INDEX_TRAILING_FIXED_LEN as u64)
                            })
                            .ok_or_else(|| {
                                exec_datafusion_err!(
                                    "read_mcap: ChunkIndex header overflows in {source:?}"
                                )
                            })?;
                        if *body_remaining < required_tail {
                            return Err(exec_datafusion_err!(
                                "read_mcap: truncated ChunkIndex header in {source:?}"
                            ));
                        }
                        let body_remaining = *body_remaining;
                        self.pending.clear();
                        next = Some(McapRecordLimitPhase::ChunkIndexMap {
                            body_remaining,
                            remaining: map_len,
                        });
                    }
                }
                McapRecordLimitPhase::ChunkIndexMap {
                    body_remaining,
                    remaining,
                } => {
                    let take = (*remaining).min(input.len() as u64) as usize;
                    input = &input[take..];
                    *remaining -= take as u64;
                    *body_remaining = body_remaining.checked_sub(take as u64).ok_or_else(|| {
                        exec_datafusion_err!("read_mcap: truncated ChunkIndex in {source:?}")
                    })?;
                    if *remaining == 0 {
                        next = Some(McapRecordLimitPhase::ChunkIndexPostMap {
                            body_remaining: *body_remaining,
                        });
                    }
                }
                McapRecordLimitPhase::ChunkIndexPostMap { body_remaining } => {
                    let consumed = Self::fill_pending(
                        &mut self.pending,
                        &mut input,
                        MCAP_CHUNK_INDEX_POST_MAP_PREFIX_LEN,
                    ) as u64;
                    *body_remaining = body_remaining.checked_sub(consumed).ok_or_else(|| {
                        exec_datafusion_err!("read_mcap: truncated ChunkIndex in {source:?}")
                    })?;
                    if self.pending.len() == MCAP_CHUNK_INDEX_POST_MAP_PREFIX_LEN {
                        let compression_len = u32::from_le_bytes(
                            self.pending[MCAP_CHUNK_INDEX_POST_MAP_PREFIX_LEN - 4..]
                                .try_into()
                                .expect("fixed ChunkIndex compression-length field"),
                        ) as u64;
                        if compression_len > MCAP_MAX_COMPRESSION_NAME_BYTES {
                            return Err(exec_datafusion_err!(
                                "read_mcap: ChunkIndex compression name in {source:?} declares {compression_len} bytes, exceeding the {MCAP_MAX_COMPRESSION_NAME_BYTES}-byte safety limit"
                            ));
                        }
                        let required_tail = compression_len
                            .checked_add(MCAP_CHUNK_INDEX_TRAILING_FIXED_LEN as u64)
                            .ok_or_else(|| {
                                exec_datafusion_err!(
                                    "read_mcap: ChunkIndex compression header overflows in {source:?}"
                                )
                            })?;
                        if *body_remaining < required_tail {
                            return Err(exec_datafusion_err!(
                                "read_mcap: truncated ChunkIndex compression header in {source:?}"
                            ));
                        }
                        let remaining = *body_remaining;
                        self.pending.clear();
                        next = Some(McapRecordLimitPhase::SkipRecord { remaining });
                    }
                }
                McapRecordLimitPhase::SkipRecord { remaining } => {
                    let take = (*remaining).min(input.len() as u64) as usize;
                    input = &input[take..];
                    *remaining -= take as u64;
                    if *remaining == 0 {
                        next = Some(McapRecordLimitPhase::RecordHeader);
                    }
                }
                McapRecordLimitPhase::Finished => return Ok(()),
            }
            if let Some(next) = next {
                self.phase = next;
            }
        }
        Ok(())
    }
}

fn validate_raw_chunk_body(body: &[u8], source: &str) -> DFResult<()> {
    if body.len() < MCAP_MIN_CHUNK_BODY_LEN {
        return Err(exec_datafusion_err!(
            "read_mcap: Chunk header in {source:?} is shorter than its {MCAP_MIN_CHUNK_BODY_LEN}-byte minimum"
        ));
    }
    let uncompressed_size = u64::from_le_bytes(
        body[MCAP_CHUNK_UNCOMPRESSED_SIZE_OFFSET..MCAP_CHUNK_UNCOMPRESSED_SIZE_OFFSET + 8]
            .try_into()
            .expect("fixed Chunk uncompressed-size field"),
    );
    let compression_len = u32::from_le_bytes(
        body[MCAP_CHUNK_COMPRESSION_LENGTH_OFFSET..MCAP_CHUNK_COMPRESSION_LENGTH_OFFSET + 4]
            .try_into()
            .expect("fixed Chunk compression-length field"),
    ) as u64;
    if compression_len > MCAP_MAX_COMPRESSION_NAME_BYTES {
        return Err(exec_datafusion_err!(
            "read_mcap: Chunk compression name in {source:?} declares {compression_len} bytes, exceeding the {MCAP_MAX_COMPRESSION_NAME_BYTES}-byte safety limit"
        ));
    }
    let stored_size_offset = MCAP_CHUNK_FIXED_HEADER_LEN
        .checked_add(compression_len as usize)
        .ok_or_else(|| exec_datafusion_err!("read_mcap: Chunk header overflows in {source:?}"))?;
    let stored_size_end = stored_size_offset
        .checked_add(MCAP_CHUNK_COMPRESSED_SIZE_LEN)
        .filter(|end| *end <= body.len())
        .ok_or_else(|| exec_datafusion_err!("read_mcap: truncated Chunk header in {source:?}"))?;
    let stored_size = u64::from_le_bytes(
        body[stored_size_offset..stored_size_end]
            .try_into()
            .expect("fixed Chunk stored-size field"),
    );
    let remaining = (body.len() - stored_size_end) as u64;
    if stored_size > remaining {
        return Err(exec_datafusion_err!(
            "read_mcap: Chunk in {source:?} declares {stored_size} data bytes but only {remaining} remain in the record"
        ));
    }
    validate_chunk_decompression_limits(
        uncompressed_size,
        stored_size,
        compression_len != 0,
        source,
    )?;
    Ok(())
}

fn decode_linear_chunk_records<'a>(
    header: &ChunkHeader,
    data: Cow<'a, [u8]>,
    source: &str,
) -> DFResult<Cow<'a, [u8]>> {
    let expected = validate_chunk_decompression_limits(
        header.uncompressed_size,
        header.compressed_size,
        !header.compression.is_empty(),
        source,
    )?;
    let records = match header.compression.as_str() {
        "" => {
            if data.len() != expected {
                return Err(exec_datafusion_err!(
                    "read_mcap: uncompressed Chunk in {source:?} has {} bytes, expected {expected}",
                    data.len()
                ));
            }
            data
        }
        "zstd" => {
            let decoder = zstd::stream::read::Decoder::new(data.as_ref()).map_err(|error| {
                exec_datafusion_err!(
                    "read_mcap: could not initialize zstd decoder for {source:?}: {error}"
                )
            })?;
            Cow::Owned(decompress_exact(decoder, expected, "zstd", source)?)
        }
        "lz4" => {
            let decoder = lz4::Decoder::new(data.as_ref()).map_err(|error| {
                exec_datafusion_err!(
                    "read_mcap: could not initialize lz4 decoder for {source:?}: {error}"
                )
            })?;
            Cow::Owned(decompress_exact(decoder, expected, "lz4", source)?)
        }
        other => {
            return Err(exec_datafusion_err!(
                "read_mcap: unsupported chunk compression {other:?} in {source:?}"
            ));
        }
    };
    if header.uncompressed_crc != 0 {
        let calculated = crc32fast::hash(records.as_ref());
        if calculated != header.uncompressed_crc {
            return Err(exec_datafusion_err!(
                "read_mcap: linear chunk read of {source:?} failed: Chunk CRC failed (expected {:08X}, got {calculated:08X})",
                header.uncompressed_crc
            ));
        }
    }
    Ok(records)
}

async fn process_linear_record(
    record: Record<'_>,
    object: &McapObject,
    filter: &McapFilter,
    file_metadata: Option<&str>,
    sink: &mut McapBatchSink<'_>,
    state: &mut LinearScanState,
) -> DFResult<bool> {
    match record {
        Record::Header(header) => state.file_header = Some(header),
        Record::Schema { header, data } => {
            let id = header.id;
            let candidate = Arc::new(McapSchema {
                id,
                name: header.name,
                encoding: header.encoding,
                data: Cow::Owned(data.into_owned()),
            });
            if let Some(existing) = state.schemas.get(&id) {
                if existing.name != candidate.name
                    || existing.encoding != candidate.encoding
                    || existing.data != candidate.data
                {
                    return Err(exec_datafusion_err!(
                        "read_mcap: conflicting schema id {id} in {:?}",
                        object.source
                    ));
                }
            } else {
                state.schemas.insert(id, candidate);
            }
        }
        Record::Channel(channel) => {
            let schema = if channel.schema_id == 0 {
                None
            } else {
                Some(
                    state
                        .schemas
                        .get(&channel.schema_id)
                        .cloned()
                        .ok_or_else(|| {
                            exec_datafusion_err!(
                                "read_mcap: channel {} in {:?} references unknown schema {}",
                                channel.id,
                                object.source,
                                channel.schema_id
                            )
                        })?,
                )
            };
            let id = channel.id;
            let candidate = Arc::new(Channel {
                id,
                topic: channel.topic,
                schema,
                message_encoding: channel.message_encoding,
                metadata: channel.metadata,
            });
            if let Some(existing) = state.channels.get(&id) {
                if existing.topic != candidate.topic
                    || existing.schema.as_ref().map(|schema| schema.id)
                        != candidate.schema.as_ref().map(|schema| schema.id)
                    || existing.message_encoding != candidate.message_encoding
                    || existing.metadata != candidate.metadata
                {
                    return Err(exec_datafusion_err!(
                        "read_mcap: conflicting channel id {id} in {:?}",
                        object.source
                    ));
                }
            } else {
                state.channels.insert(id, candidate);
            }
        }
        Record::Message {
            header: message,
            data,
        } => {
            let channel = state.channels.get(&message.channel_id).ok_or_else(|| {
                exec_datafusion_err!(
                    "read_mcap: message in {:?} references unknown channel {}",
                    object.source,
                    message.channel_id
                )
            })?;
            let emit = filter.matches(state.file_header.as_ref(), channel, &message);
            let observe = sink.requires_ordered_media()
                && filter.matches_media_prerequisite(state.file_header.as_ref(), channel);
            if (emit || observe)
                && !sink
                    .observe(
                        McapRow {
                            source: &object.source,
                            profile: state
                                .file_header
                                .as_ref()
                                .map_or("", |header| header.profile.as_str()),
                            library: state
                                .file_header
                                .as_ref()
                                .map_or("", |header| header.library.as_str()),
                            file_metadata,
                            channel,
                            message: &message,
                            data: data.as_ref(),
                            data_view: None,
                        },
                        emit,
                    )
                    .await?
            {
                return Ok(false);
            }
        }
        _ => {}
    }
    Ok(true)
}

#[derive(Default)]
struct LinearScanState {
    file_header: Option<Header>,
    schemas: HashMap<u16, Arc<McapSchema<'static>>>,
    channels: HashMap<u16, Arc<Channel<'static>>>,
}

pub(super) async fn scan_linear(
    object: &McapObject,
    filter: &McapFilter,
    file_metadata: Option<&str>,
    sink: &mut McapBatchSink<'_>,
    metrics: Option<&McapScanMetrics>,
) -> DFResult<()> {
    let options = LinearReaderOptions::default()
        .with_emit_chunks(true)
        .with_validate_data_section_crc(true)
        .with_validate_summary_section_crc(true)
        .with_record_length_limit(MCAP_MAX_TOP_LEVEL_RECORD_BYTES);
    let mut reader = LinearReader::new_with_options(options);
    let mut position = 0u64;
    const INITIAL_LINEAR_READ_AHEAD: u64 = 64 * 1024;
    let max_read_ahead = if is_remote_source(&object.source) {
        16 * 1024 * 1024
    } else {
        1024 * 1024
    };
    let mut read_ahead = INITIAL_LINEAR_READ_AHEAD;
    let mut state = LinearScanState::default();

    while let Some(event) = reader.next_event() {
        let event = event.map_err(|error| match error {
            mcap::McapError::RecordTooLarge { len, .. } | mcap::McapError::ChunkTooLarge(len) => {
                exec_datafusion_err!(
                    "read_mcap: record in {:?} declares {len} bytes, exceeding the {}-byte safety limit",
                    object.source,
                    MCAP_MAX_TOP_LEVEL_RECORD_BYTES
                )
            }
            error => exec_datafusion_err!(
                "read_mcap: linear read of {:?} failed: {error}",
                object.source
            ),
        })?;
        match event {
            LinearReadEvent::ReadRequest(need) => {
                // Read-ahead is an I/O optimization only. Resource validation happens when the
                // reader yields the current record, so a LIMIT can stop without validating later
                // bytes that merely share this buffer.
                let request_len = (need as u64).max(read_ahead);
                let bytes = read_range_with_metrics(
                    object,
                    position..position.saturating_add(request_len),
                    metrics.map(McapScanMetrics::io),
                )
                .await?;
                if bytes.len() as u64 == request_len && read_ahead < max_read_ahead {
                    read_ahead = read_ahead.saturating_mul(2).min(max_read_ahead);
                }
                reader.insert(bytes.len()).copy_from_slice(&bytes);
                reader.notify_read(bytes.len());
                position += bytes.len() as u64;
            }
            LinearReadEvent::Record { opcode, data } => {
                if opcode == op::CHUNK {
                    validate_raw_chunk_body(data, &object.source)?;
                }
                let record = mcap::parse_record(opcode, data).map_err(|error| {
                    exec_datafusion_err!(
                        "read_mcap: invalid record in {:?}: {error}",
                        object.source
                    )
                })?;
                if let Record::Chunk { header, data } = record {
                    let records = time_chunk_decode(metrics, || {
                        decode_linear_chunk_records(&header, data, &object.source)
                    })?;
                    let mut offset = 0usize;
                    while offset < records.len() {
                        let (nested_opcode, body) =
                            next_record_range(records.as_ref(), offset, &object.source)?;
                        let nested_end = body.end;
                        let nested =
                            mcap::parse_record(nested_opcode, &records[body]).map_err(|error| {
                                exec_datafusion_err!(
                                    "read_mcap: invalid record inside Chunk in {:?}: {error}",
                                    object.source
                                )
                            })?;
                        if !process_linear_record(
                            nested,
                            object,
                            filter,
                            file_metadata,
                            sink,
                            &mut state,
                        )
                        .await?
                        {
                            return Ok(());
                        }
                        offset = nested_end;
                    }
                } else if !process_linear_record(
                    record,
                    object,
                    filter,
                    file_metadata,
                    sink,
                    &mut state,
                )
                .await?
                {
                    return Ok(());
                }
            }
        }
    }
    Ok(())
}
