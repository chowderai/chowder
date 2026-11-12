//! Validated object-store range reads and MCAP header, summary, and metadata loading.

use super::scan::McapRecordLimitValidator;
use super::*;

#[cfg(test)]
pub(super) async fn read_range(object: &McapObject, range: Range<u64>) -> DFResult<Bytes> {
    read_range_with_metrics(object, range, None).await
}

pub(super) async fn read_range_with_metrics(
    object: &McapObject,
    range: Range<u64>,
    metrics: Option<&McapIoMetrics>,
) -> DFResult<Bytes> {
    const BODY_ATTEMPTS: usize = 3;

    let start = range.start.min(object.object_meta.size);
    let end = range.end.min(object.object_meta.size);
    if start >= end {
        return Ok(Bytes::new());
    }
    for attempt in 1..=BODY_ATTEMPTS {
        if let Some(metrics) = metrics {
            metrics.range_requests.add(1);
            metrics
                .range_bytes_requested
                .add(usize::try_from(end - start).unwrap_or(usize::MAX));
        }
        // Measure the range future's wall-clock lifetime. Under buffered callers this may include
        // time after the transport becomes ready but before the consumer polls the future again;
        // retry backoff remains outside the scope.
        let result = {
            let _range_timer = metrics.map(|metrics| metrics.range_elapsed_time.timer());
            let result = crate::source_io::get_pinned_range(
                object.store.as_ref(),
                &object.object_meta,
                start..end,
            )
            .await
            .map_err(|error| {
                exec_datafusion_err!(
                    "read_mcap: range {start}..{end} from {:?} failed: {error}",
                    object.source
                )
            })?;
            result.bytes().await
        };
        match result {
            Ok(bytes) => {
                if let Some(metrics) = metrics {
                    metrics.bytes_read.add(bytes.len());
                }
                return Ok(bytes);
            }
            Err(_) if attempt < BODY_ATTEMPTS => {
                // object_store retries failures observed while sending a request or receiving its
                // headers, but GetResult's streaming body is collected by this layer. A CDN can
                // reset that body after a successful 206 response, so repeat the exact
                // version-pinned range instead of failing a long scan on one transient chunk.
                // Exponential delay plus stable per-range jitter prevents a wave of concurrent
                // chunk/index retries from immediately synchronizing against the same remote host.
                let jitter_ms = (start ^ end) % 71;
                let backoff_ms = 100_u64 << (attempt - 1);
                tokio::time::sleep(Duration::from_millis(backoff_ms + jitter_ms)).await;
            }
            Err(error) => {
                return Err(exec_datafusion_err!(
                    "read_mcap: range {start}..{end} from {:?} failed after {BODY_ATTEMPTS} body attempts: {error}",
                    object.source
                ));
            }
        }
    }
    unreachable!("the bounded MCAP body-attempt loop always returns")
}

#[cfg(test)]
pub(super) async fn read_summary(object: &McapObject) -> DFResult<Option<Summary>> {
    read_summary_with_metrics(object, None).await
}

pub(super) async fn read_summary_with_metrics(
    object: &McapObject,
    metrics: Option<&McapIoMetrics>,
) -> DFResult<Option<Summary>> {
    const FOOTER_WITH_MAGIC_LEN: u64 = 37;
    const SUMMARY_CRC_TRAILER_LEN: u64 = 12;
    // Buffer reasonably bounded Summaries to avoid one remote round trip per record.
    // Larger Summaries retain bounded streaming read-ahead.
    const SUMMARY_PREFETCH_MAX: u64 = 16 * 1024 * 1024;

    if object.object_meta.size < FOOTER_WITH_MAGIC_LEN {
        return Err(exec_datafusion_err!(
            "read_mcap: {:?} is too short to contain an MCAP footer",
            object.source
        ));
    }
    let footer_start = object.object_meta.size - FOOTER_WITH_MAGIC_LEN;
    let footer =
        read_range_with_metrics(object, footer_start..object.object_meta.size, metrics).await?;
    if footer.len() != FOOTER_WITH_MAGIC_LEN as usize {
        return Err(exec_datafusion_err!(
            "read_mcap: short footer read in {:?}",
            object.source
        ));
    }
    // Footer record layout: opcode(1), length(8), summary_start(8),
    // summary_offset_start(8), summary_crc(4), trailing magic(8).
    let summary_start = u64::from_le_bytes(footer[9..17].try_into().expect("fixed footer field"));
    let expected_crc = u32::from_le_bytes(footer[25..29].try_into().expect("fixed footer field"));
    let crc_end = object.object_meta.size - SUMMARY_CRC_TRAILER_LEN;
    let mut hasher = crc32fast::Hasher::new();
    let summary_extent = crc_end.checked_sub(summary_start);
    let prefetched = if summary_start != 0
        && summary_start <= footer_start
        && summary_extent.is_some_and(|size| size <= SUMMARY_PREFETCH_MAX)
    {
        Some(read_range_with_metrics(object, summary_start..crc_end, metrics).await?)
    } else {
        None
    };
    let crc_prefetched = prefetched.is_some() && expected_crc != 0;
    if crc_prefetched {
        hasher.update(prefetched.as_ref().expect("checked above"));
    }

    let mut reader = SummaryReader::new_with_options(
        SummaryReaderOptions::default()
            .with_file_size(object.object_meta.size)
            .with_record_length_limit(MCAP_MAX_TOP_LEVEL_RECORD_BYTES),
    );
    let mut position = 0u64;
    let mut reading_summary = false;
    let mut summary_record_limits = None;
    while let Some(event) = reader.next_event() {
        let event = match event {
            Ok(event) => event,
            // Schema and Channel summary groups are independently optional. The official writer
            // can therefore repeat a schema-backed Channel without repeating its Schema; the
            // crate's SummaryReader cannot assemble that Channel, but the data section remains
            // self-contained and valid. Mark the summary unusable so the scan takes its normal
            // validated linear fallback instead of rejecting the file.
            Err(mcap::McapError::UnknownSchema(_, _)) => return Ok(None),
            Err(error) => {
                return Err(exec_datafusion_err!(
                    "read_mcap: invalid summary in {:?}: {error}",
                    object.source
                ));
            }
        };
        match event {
            SummaryReadEvent::SeekRequest(seek) => {
                position = resolve_seek(position, object.object_meta.size, seek, &object.source)?;
                reading_summary = summary_start != 0 && position == summary_start;
                summary_record_limits =
                    reading_summary.then(McapRecordLimitValidator::from_summary_start);
                reader.notify_seeked(position);
            }
            SummaryReadEvent::ReadRequest(need) => {
                let bytes = if position >= footer_start && position < object.object_meta.size {
                    let offset = usize::try_from(position - footer_start).map_err(|_| {
                        exec_datafusion_err!(
                            "read_mcap: footer offset does not fit this platform in {:?}",
                            object.source
                        )
                    })?;
                    footer.slice(offset..offset.saturating_add(need).min(footer.len()))
                } else if let Some(prefetched) = &prefetched {
                    let offset = position
                        .checked_sub(summary_start)
                        .and_then(|offset| usize::try_from(offset).ok())
                        .unwrap_or(usize::MAX);
                    if position >= summary_start && offset < prefetched.len() {
                        prefetched.slice(offset..offset.saturating_add(need).min(prefetched.len()))
                    } else {
                        read_range_with_metrics(
                            object,
                            position..position.saturating_add(need as u64),
                            metrics,
                        )
                        .await?
                    }
                } else {
                    let read_len = need as u64;
                    read_range_with_metrics(
                        object,
                        position..position.saturating_add(read_len),
                        metrics,
                    )
                    .await?
                };
                if reading_summary && expected_crc != 0 && !crc_prefetched && position < crc_end {
                    let hash_start = position.max(summary_start);
                    let hash_end = position.saturating_add(bytes.len() as u64).min(crc_end);
                    if hash_start < hash_end {
                        let start = (hash_start - position) as usize;
                        let end = (hash_end - position) as usize;
                        hasher.update(&bytes[start..end]);
                    }
                }
                if let Some(record_limits) = &mut summary_record_limits {
                    record_limits.observe(&bytes, &object.source)?;
                }
                reader.insert(bytes.len()).copy_from_slice(&bytes);
                reader.notify_read(bytes.len());
                position += bytes.len() as u64;
            }
        }
    }
    let summary = reader.finish();
    if summary.is_some() && expected_crc != 0 {
        let actual_crc = hasher.finalize();
        if actual_crc != expected_crc {
            return Err(exec_datafusion_err!(
                "read_mcap: summary CRC mismatch in {:?}: expected {expected_crc:#010x}, got {actual_crc:#010x}",
                object.source
            ));
        }
    }
    Ok(summary)
}

/// Read and validate immutable MCAP planning metadata once per registered object-store instance and
/// object version. Relation construction, `explain()`, and execution each plan independently;
/// without this cache they re-fetch the same footer/summary even though listing returned the same
/// strong version identity. Objects without a version or strong ETag bypass the cache; a
/// Last-Modified timestamp remains a conditional-read guard, not a cross-query identity.
pub(super) async fn read_validated_metadata_with_metrics(
    object: &McapObject,
    metrics: Option<&McapIoMetrics>,
) -> DFResult<Option<Arc<Summary>>> {
    let key = object.summary_cache_key();
    if let Some(cached) = key.as_ref().and_then(|key| MCAP_SUMMARY_CACHE.get(key)) {
        return Ok(cached.summary.clone());
    }

    validate_start_magic_with_metrics(object, metrics).await?;
    let summary = read_summary_with_metrics(object, metrics)
        .await?
        .map(Arc::new);
    if let Some(key) = key {
        MCAP_SUMMARY_CACHE.insert(
            key,
            Arc::new(CachedMcapMetadata {
                summary: summary.clone(),
            }),
        );
    }
    Ok(summary)
}

pub(super) fn resolve_seek(
    position: u64,
    size: u64,
    seek: SeekFrom,
    source: &str,
) -> DFResult<u64> {
    let next = match seek {
        SeekFrom::Start(value) => value as i128,
        SeekFrom::End(delta) => size as i128 + delta as i128,
        SeekFrom::Current(delta) => position as i128 + delta as i128,
    };
    if !(0..=size as i128).contains(&next) {
        return Err(exec_datafusion_err!(
            "read_mcap: invalid seek {seek:?} in {source:?}, an object of {size} bytes"
        ));
    }
    Ok(next as u64)
}

pub(super) async fn validate_start_magic_with_metrics(
    object: &McapObject,
    metrics: Option<&McapIoMetrics>,
) -> DFResult<()> {
    let magic = read_range_with_metrics(object, 0..mcap::MAGIC.len() as u64, metrics).await?;
    if magic.as_ref() != mcap::MAGIC {
        return Err(exec_datafusion_err!(
            "read_mcap: invalid leading magic in {:?}",
            object.source
        ));
    }
    Ok(())
}

pub(super) async fn read_header_with_metrics(
    object: &McapObject,
    metrics: Option<&McapIoMetrics>,
) -> DFResult<Arc<Header>> {
    let cache_key = object.summary_cache_key();
    if let Some(header) = cache_key
        .as_ref()
        .and_then(|key| MCAP_HEADER_CACHE.get(key))
    {
        return Ok(header);
    }
    let mut reader = LinearReader::new_with_options(
        LinearReaderOptions::default()
            .with_emit_chunks(true)
            .with_record_length_limit(MCAP_MAX_TOP_LEVEL_RECORD_BYTES),
    );
    let mut position = 0u64;
    loop {
        let event = reader.next_event().ok_or_else(|| {
            exec_datafusion_err!("read_mcap: {:?} has no Header record", object.source)
        })?;
        match event.map_err(|error| {
            exec_datafusion_err!("read_mcap: invalid header in {:?}: {error}", object.source)
        })? {
            LinearReadEvent::ReadRequest(need) => {
                const HEADER_READ_AHEAD: u64 = 4 * 1024;
                let bytes = read_range_with_metrics(
                    object,
                    position..position.saturating_add((need as u64).max(HEADER_READ_AHEAD)),
                    metrics,
                )
                .await?;
                reader.insert(bytes.len()).copy_from_slice(&bytes);
                reader.notify_read(bytes.len());
                position += bytes.len() as u64;
            }
            LinearReadEvent::Record { opcode, data } => {
                if opcode != op::HEADER {
                    return Err(exec_datafusion_err!(
                        "read_mcap: {:?} does not begin with a Header record",
                        object.source
                    ));
                }
                let mut offset = 0usize;
                for field in ["profile", "library"] {
                    let length_end = offset
                        .checked_add(4)
                        .filter(|end| *end <= data.len())
                        .ok_or_else(|| {
                            exec_datafusion_err!(
                                "read_mcap: truncated Header {field} length in {:?}",
                                object.source
                            )
                        })?;
                    let length = u32::from_le_bytes(
                        data[offset..length_end]
                            .try_into()
                            .expect("fixed Header string-length field"),
                    ) as usize;
                    offset = length_end
                        .checked_add(length)
                        .filter(|end| *end <= data.len())
                        .ok_or_else(|| {
                            exec_datafusion_err!(
                                "read_mcap: Header {field} length exceeds its record in {:?}",
                                object.source
                            )
                        })?;
                }
                if let Record::Header(header) =
                    mcap::parse_record(opcode, data).map_err(|error| {
                        exec_datafusion_err!(
                            "read_mcap: invalid header record in {:?}: {error}",
                            object.source
                        )
                    })?
                {
                    let header = Arc::new(header);
                    if let Some(key) = cache_key {
                        MCAP_HEADER_CACHE.insert(key, Arc::clone(&header));
                    }
                    return Ok(header);
                }
            }
        }
    }
}

pub(super) fn metadata_indexes_complete(summary: &Summary) -> bool {
    summary.stats.as_ref().is_some_and(|stats| {
        usize::try_from(stats.metadata_count)
            .is_ok_and(|count| count == summary.metadata_indexes.len())
    })
}

pub(super) fn validated_metadata_index_order(
    object: &McapObject,
    indexes: &[MetadataIndex],
) -> Option<Vec<MetadataIndex>> {
    let mut indexes = indexes.to_vec();
    indexes.sort_unstable_by_key(|index| index.offset);
    let mut previous_end = mcap::MAGIC.len() as u64;
    for index in &indexes {
        let end = index.offset.checked_add(index.length)?;
        if index.length < MCAP_RECORD_HEADER_LEN as u64
            || index.length
                > (MCAP_MAX_TOP_LEVEL_RECORD_BYTES as u64)
                    .saturating_add(MCAP_RECORD_HEADER_LEN as u64)
            || index.offset < previous_end
            || end
                > object
                    .object_meta
                    .size
                    .saturating_sub(mcap::MAGIC.len() as u64)
        {
            return None;
        }
        previous_end = end;
    }
    Some(indexes)
}

pub(super) fn parse_indexed_metadata_record(
    index: &MetadataIndex,
    bytes: &Bytes,
) -> Option<Metadata> {
    if bytes.len() as u64 != index.length || bytes.len() < 9 {
        return None;
    }
    let body_len = u64::from_le_bytes(bytes[1..9].try_into().expect("fixed record length"));
    if body_len.checked_add(9)? != index.length {
        return None;
    }
    let body_len = usize::try_from(body_len).ok()?;
    let body_end = 9usize.checked_add(body_len)?;
    let Record::Metadata(metadata) = mcap::parse_record(bytes[0], &bytes[9..body_end]).ok()? else {
        return None;
    };
    if metadata.name != index.name {
        return None;
    }
    Some(metadata)
}

pub(super) async fn read_indexed_file_metadata(
    object: &McapObject,
    indexes: &[MetadataIndex],
    metrics: Option<&McapIoMetrics>,
) -> DFResult<Option<Vec<Metadata>>> {
    let Some(indexes) = validated_metadata_index_order(object, indexes) else {
        return Ok(None);
    };
    let reads = futures::stream::iter(indexes.into_iter().enumerate())
        .map(|(order, index)| async move {
            let end = index.offset.checked_add(index.length).ok_or_else(|| {
                exec_datafusion_err!(
                    "read_mcap: metadata-index range overflows in {:?}",
                    object.source
                )
            })?;
            let _permit = Arc::clone(&MCAP_FILE_METADATA_READ_PERMITS)
                .acquire_owned()
                .await
                .expect("the static MCAP metadata semaphore is never closed");
            let bytes = read_range_with_metrics(object, index.offset..end, metrics).await?;
            Ok::<_, DataFusionError>((order, index, bytes))
        })
        .buffer_unordered(FILE_METADATA_READ_CONCURRENCY)
        .try_collect::<Vec<_>>()
        .await?;
    let mut records = Vec::with_capacity(reads.len());
    for (order, index, bytes) in reads {
        let Some(metadata) = parse_indexed_metadata_record(&index, &bytes) else {
            return Ok(None);
        };
        records.push((order, metadata));
    }
    records.sort_unstable_by_key(|(order, _)| *order);
    Ok(Some(
        records.into_iter().map(|(_, metadata)| metadata).collect(),
    ))
}

/// Validate Summary-known Chunk and Attachment extents in bounded parallel range reads.
///
/// These indexes are optional metadata and cannot be trusted merely because the Summary CRC is
/// valid: a contradictory index must not make the metadata scan skip a real Metadata record.
/// Reading each candidate's nine-byte top-level header proves both its opcode and complete record
/// length. The resulting extents can then be skipped without serially seeking through their bodies.
pub(super) async fn validated_linear_record_skips(
    object: &McapObject,
    summary: Option<&Summary>,
    metrics: Option<&McapIoMetrics>,
) -> DFResult<BTreeMap<u64, u64>> {
    let Some(summary) = summary else {
        return Ok(BTreeMap::new());
    };
    let mut candidates = BTreeMap::<u64, Option<(u64, u8)>>::new();
    let mut add_candidate = |start: u64, length: u64, opcode: u8| {
        let Some(end) = start.checked_add(length).filter(|end| {
            length >= MCAP_RECORD_HEADER_LEN as u64 && *end <= object.object_meta.size
        }) else {
            return;
        };
        candidates
            .entry(start)
            .and_modify(|known| {
                if *known != Some((end, opcode)) {
                    *known = None;
                }
            })
            .or_insert(Some((end, opcode)));
    };
    for chunk in &summary.chunk_indexes {
        add_candidate(chunk.chunk_start_offset, chunk.chunk_length, op::CHUNK);
    }
    for attachment in &summary.attachment_indexes {
        add_candidate(attachment.offset, attachment.length, op::ATTACHMENT);
    }
    let reads = futures::stream::iter(
        candidates
            .into_iter()
            .filter_map(|(start, candidate)| candidate.map(|(end, opcode)| (start, end, opcode))),
    )
    .map(|(start, end, opcode)| async move {
        let header_end = start + MCAP_RECORD_HEADER_LEN as u64;
        let _permit = Arc::clone(&MCAP_FILE_METADATA_READ_PERMITS)
            .acquire_owned()
            .await
            .expect("the static MCAP metadata semaphore is never closed");
        let header = read_range_with_metrics(object, start..header_end, metrics).await?;
        if header.len() != MCAP_RECORD_HEADER_LEN || header[0] != opcode {
            return Ok::<_, DataFusionError>(None);
        }
        let body_len = u64::from_le_bytes(
            header[1..MCAP_RECORD_HEADER_LEN]
                .try_into()
                .expect("fixed record header"),
        );
        Ok(body_len
            .checked_add(MCAP_RECORD_HEADER_LEN as u64)
            .filter(|length| start.checked_add(*length) == Some(end))
            .map(|_| (start, end)))
    })
    .buffer_unordered(FILE_METADATA_READ_CONCURRENCY)
    .try_collect::<Vec<_>>()
    .await?;
    let mut skips = BTreeMap::new();
    for (start, end) in reads.into_iter().flatten() {
        skips.insert(start, end);
    }
    Ok(skips)
}

pub(super) async fn read_linear_file_metadata(
    object: &McapObject,
    summary: Option<&Summary>,
    metrics: Option<&McapIoMetrics>,
) -> DFResult<Vec<Metadata>> {
    const INITIAL_READ_AHEAD: u64 = 64 * 1024;
    const LOCAL_MAX_READ_AHEAD: u64 = 1024 * 1024;
    const REMOTE_MAX_READ_AHEAD: u64 = 16 * 1024 * 1024;

    let record_skips = validated_linear_record_skips(object, summary, metrics).await?;
    let mut records = Vec::new();
    let mut position = mcap::MAGIC.len() as u64;
    let mut window = Bytes::new();
    let mut window_start = position;
    let mut read_ahead = INITIAL_READ_AHEAD;
    let max_read_ahead = if is_remote_source(&object.source) {
        REMOTE_MAX_READ_AHEAD
    } else {
        LOCAL_MAX_READ_AHEAD
    };
    while position < object.object_meta.size {
        if let Some(end) = record_skips.get(&position) {
            position = *end;
            continue;
        }

        let header_end = position
            .checked_add(MCAP_RECORD_HEADER_LEN as u64)
            .ok_or_else(|| {
                exec_datafusion_err!("read_mcap: record header overflows in {:?}", object.source)
            })?;
        let window_end = window_start.saturating_add(window.len() as u64);
        if position < window_start || header_end > window_end {
            // Never let speculative read-ahead cross into a validated large record that the
            // framing scan can skip. This preserves the bandwidth purpose of the index prepass.
            let ceiling = record_skips
                .range(header_end..)
                .next()
                .map_or(object.object_meta.size, |(start, _)| *start);
            let request_end = position
                .saturating_add(read_ahead.max(MCAP_RECORD_HEADER_LEN as u64))
                .min(ceiling.max(header_end))
                .min(object.object_meta.size);
            window = read_range_with_metrics(object, position..request_end, metrics).await?;
            window_start = position;
            let requested = request_end - position;
            if requested >= read_ahead
                && window.len() as u64 == requested
                && read_ahead < max_read_ahead
            {
                read_ahead = read_ahead.saturating_mul(2).min(max_read_ahead);
            }
        }
        let header_offset = usize::try_from(position - window_start).map_err(|_| {
            exec_datafusion_err!("read_mcap: record offset does not fit this platform")
        })?;
        let header_end_offset = header_offset
            .checked_add(MCAP_RECORD_HEADER_LEN)
            .filter(|end| *end <= window.len());
        let Some(header_end_offset) = header_end_offset else {
            return Err(exec_datafusion_err!(
                "read_mcap: truncated top-level record header at {position} in {:?}",
                object.source
            ));
        };
        let header = &window[header_offset..header_end_offset];
        let opcode = header[0];
        let body_len = u64::from_le_bytes(
            header[1..MCAP_RECORD_HEADER_LEN]
                .try_into()
                .expect("fixed record length"),
        );
        let body_start = header_end;
        let record_end = body_start.checked_add(body_len).ok_or_else(|| {
            exec_datafusion_err!("read_mcap: record length overflows in {:?}", object.source)
        })?;
        if record_end > object.object_meta.size {
            return Err(exec_datafusion_err!(
                "read_mcap: top-level record at {position} exceeds {:?}",
                object.source
            ));
        }

        if opcode == mcap::records::op::METADATA || opcode == mcap::records::op::DATA_END {
            if opcode == mcap::records::op::METADATA
                && body_len > MCAP_MAX_TOP_LEVEL_RECORD_BYTES as u64
            {
                return Err(exec_datafusion_err!(
                    "read_mcap: Metadata record at {position} in {:?} declares {body_len} bytes, exceeding the {}-byte top-level record safety limit",
                    object.source,
                    MCAP_MAX_TOP_LEVEL_RECORD_BYTES
                ));
            }
            let window_end = window_start.saturating_add(window.len() as u64);
            let body = if record_end <= window_end {
                let start = usize::try_from(body_start - window_start).map_err(|_| {
                    exec_datafusion_err!("read_mcap: record offset does not fit this platform")
                })?;
                let end = usize::try_from(record_end - window_start).map_err(|_| {
                    exec_datafusion_err!("read_mcap: record offset does not fit this platform")
                })?;
                window.slice(start..end)
            } else {
                read_range_with_metrics(object, body_start..record_end, metrics).await?
            };
            if body.len() as u64 != body_len {
                return Err(exec_datafusion_err!(
                    "read_mcap: truncated top-level record at {position} in {:?}",
                    object.source
                ));
            }
            match mcap::parse_record(opcode, &body).map_err(|error| {
                exec_datafusion_err!(
                    "read_mcap: invalid top-level record at {position} in {:?}: {error}",
                    object.source
                )
            })? {
                Record::Metadata(metadata) => records.push(metadata),
                Record::DataEnd(_) => return Ok(records),
                _ => unreachable!("the opcode check admits only Metadata and DataEnd records"),
            }
        }
        position = record_end;
    }
    Err(exec_datafusion_err!(
        "read_mcap: {:?} has no Data End record",
        object.source
    ))
}

#[derive(serde::Serialize)]
pub(super) struct FileMetadataJson<'a> {
    name: &'a str,
    metadata: &'a BTreeMap<String, String>,
}

pub(super) fn serialize_file_metadata(records: &[Metadata], source: &str) -> DFResult<Arc<str>> {
    let records = records
        .iter()
        .map(|record| FileMetadataJson {
            name: &record.name,
            metadata: &record.metadata,
        })
        .collect::<Vec<_>>();
    serde_json::to_string(&records)
        .map(Arc::<str>::from)
        .map_err(|error| {
            exec_datafusion_err!("read_mcap: could not serialize metadata from {source:?}: {error}")
        })
}

pub(super) async fn read_file_metadata_with_metrics(
    object: &McapObject,
    summary: Option<&Summary>,
    metrics: Option<&McapIoMetrics>,
) -> DFResult<Arc<str>> {
    let cache_key = object.summary_cache_key();
    if let Some(cached) = cache_key
        .as_ref()
        .and_then(|key| MCAP_FILE_METADATA_CACHE.get(key))
    {
        return Ok(cached);
    }

    let records =
        if let Some(summary) = summary.filter(|summary| metadata_indexes_complete(summary)) {
            match read_indexed_file_metadata(object, &summary.metadata_indexes, metrics).await? {
                Some(records) => records,
                None => read_linear_file_metadata(object, Some(summary), metrics).await?,
            }
        } else {
            read_linear_file_metadata(object, summary, metrics).await?
        };
    let json = serialize_file_metadata(&records, &object.source)?;
    if let Some(cache_key) = cache_key {
        MCAP_FILE_METADATA_CACHE.insert(cache_key, Arc::clone(&json));
    }
    Ok(json)
}

pub(super) fn summary_channels_complete(summary: &Summary) -> bool {
    let Some(stats) = &summary.stats else {
        return false;
    };
    let counted_messages: u128 = stats
        .channel_message_counts
        .values()
        .map(|count| *count as u128)
        .sum();
    counted_messages == stats.message_count as u128
        && stats
            .channel_message_counts
            .keys()
            .all(|id| summary.channels.contains_key(id))
}
