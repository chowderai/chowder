//! Resource limits enforced before MCAP readers allocate or decompress attacker-controlled data.

use super::*;

pub(super) const MCAP_RECORD_HEADER_LEN: usize = 9;
pub(super) const MCAP_CHUNK_UNCOMPRESSED_SIZE_OFFSET: usize = 16;
pub(super) const MCAP_CHUNK_COMPRESSION_LENGTH_OFFSET: usize = 28;
pub(super) const MCAP_CHUNK_FIXED_HEADER_LEN: usize = 32;
pub(super) const MCAP_CHUNK_COMPRESSED_SIZE_LEN: usize = 8;
pub(super) const MCAP_MIN_CHUNK_BODY_LEN: usize =
    MCAP_CHUNK_FIXED_HEADER_LEN + MCAP_CHUNK_COMPRESSED_SIZE_LEN;
/// An uncompressed Chunk prefix through `compressed_size`.
pub(super) const EMPTY_CHUNK_PREFIX_LEN: usize = MCAP_RECORD_HEADER_LEN + MCAP_MIN_CHUNK_BODY_LEN;

/// ChunkIndex fields through the byte length of `message_index_offsets`.
pub(super) const MCAP_CHUNK_INDEX_FIXED_PREFIX_LEN: usize = 4 * 8 + 4;
pub(super) const MCAP_CHUNK_INDEX_MAP_ENTRY_LEN: u64 = 2 + 8;
/// `message_index_length` followed by the compression-string byte length.
pub(super) const MCAP_CHUNK_INDEX_POST_MAP_PREFIX_LEN: usize = 8 + 4;
/// `compressed_size` and `uncompressed_size` follow the compression string.
pub(super) const MCAP_CHUNK_INDEX_TRAILING_FIXED_LEN: usize = 2 * 8;
pub(super) const MCAP_MIN_CHUNK_INDEX_BODY_LEN: usize = MCAP_CHUNK_INDEX_FIXED_PREFIX_LEN
    + MCAP_CHUNK_INDEX_POST_MAP_PREFIX_LEN
    + MCAP_CHUNK_INDEX_TRAILING_FIXED_LEN;

/// A Chunk is one decompression/allocation unit on indexed scans and can be decompressed by several
/// DataFusion partitions concurrently. The official writer's default is far below this ceiling;
/// 256 MiB still admits unusually large sensor frames without letting an untrusted header request
/// an effectively unbounded allocation.
pub(super) const MCAP_MAX_UNCOMPRESSED_CHUNK_BYTES: usize = 256 * 1024 * 1024;
/// Bound the stored side independently so a hostile ChunkIndex cannot drive a giant range read.
pub(super) const MCAP_MAX_STORED_CHUNK_BYTES: u64 = 256 * 1024 * 1024;
/// Message Index records describe rows in one bounded Chunk and should never need a larger range.
pub(super) const MCAP_MAX_MESSAGE_INDEX_BYTES: u64 = MCAP_MAX_STORED_CHUNK_BYTES;
/// Compression identifiers are currently empty, `lz4`, or `zstd`. Keep enough room for future
/// names while preventing a giant header read based on an attacker-controlled string length.
pub(super) const MCAP_MAX_COMPRESSION_NAME_BYTES: u64 = 64;
/// The Chunk body limit includes its bounded stored data and the largest permitted header.
pub(super) const MCAP_MAX_CHUNK_BODY_BYTES: u64 =
    MCAP_MAX_STORED_CHUNK_BYTES + MCAP_MIN_CHUNK_BODY_LEN as u64 + MCAP_MAX_COMPRESSION_NAME_BYTES;
pub(super) const MCAP_MAX_CHUNK_RECORD_BYTES: u64 =
    MCAP_RECORD_HEADER_LEN as u64 + MCAP_MAX_CHUNK_BODY_BYTES;
/// Upstream sans-I/O readers use this separate rail for non-Chunk records too. Keeping it distinct
/// makes changes to the decompressed-output policy independent of Attachment and summary limits.
pub(super) const MCAP_MAX_TOP_LEVEL_RECORD_BYTES: usize = MCAP_MAX_CHUNK_BODY_BYTES as usize;

/// Bound CPU/byte amplification as well as the absolute allocation. The additive allowance avoids
/// rejecting small, legitimately repetitive chunks (schemas and zero-heavy telemetry can compress
/// extremely well) while limiting what a tiny compressed payload can expand to.
pub(super) const MCAP_MAX_COMPRESSION_RATIO: u64 = 200;
pub(super) const MCAP_COMPRESSION_RATIO_ALLOWANCE_BYTES: u64 =
    MCAP_MAX_UNCOMPRESSED_CHUNK_BYTES as u64 / 4;

pub(super) fn validate_chunk_decompression_limits(
    uncompressed_size: u64,
    stored_size: u64,
    compressed: bool,
    source: &str,
) -> DFResult<usize> {
    let uncompressed_limit = MCAP_MAX_UNCOMPRESSED_CHUNK_BYTES as u64;
    if uncompressed_size > uncompressed_limit {
        return Err(exec_datafusion_err!(
            "read_mcap: chunk in {source:?} declares {uncompressed_size} uncompressed bytes, exceeding the {uncompressed_limit}-byte safety limit"
        ));
    }
    if stored_size > MCAP_MAX_STORED_CHUNK_BYTES {
        return Err(exec_datafusion_err!(
            "read_mcap: chunk in {source:?} declares {stored_size} stored bytes, exceeding the {MCAP_MAX_STORED_CHUNK_BYTES}-byte safety limit"
        ));
    }
    if compressed {
        let amplified_limit = stored_size
            .saturating_mul(MCAP_MAX_COMPRESSION_RATIO)
            .saturating_add(MCAP_COMPRESSION_RATIO_ALLOWANCE_BYTES)
            .min(uncompressed_limit);
        if uncompressed_size > amplified_limit {
            return Err(exec_datafusion_err!(
                "read_mcap: compressed chunk in {source:?} declares {uncompressed_size} uncompressed bytes from {stored_size} stored bytes, exceeding the {MCAP_MAX_COMPRESSION_RATIO}:1 compression-ratio safety limit (plus a {MCAP_COMPRESSION_RATIO_ALLOWANCE_BYTES}-byte small-chunk allowance)"
            ));
        }
    }
    usize::try_from(uncompressed_size).map_err(|_| {
        exec_datafusion_err!(
            "read_mcap: uncompressed chunk in {source:?} is too large for this platform"
        )
    })
}

/// Validate every ChunkIndex field that can influence a later allocation or range read.
pub(super) fn validate_chunk_index_limits(chunk: &ChunkIndex, source: &str) -> DFResult<usize> {
    let compression_len = u64::try_from(chunk.compression.len()).unwrap_or(u64::MAX);
    if compression_len > MCAP_MAX_COMPRESSION_NAME_BYTES {
        return Err(exec_datafusion_err!(
            "read_mcap: ChunkIndex compression name in {source:?} has {compression_len} bytes, exceeding the {MCAP_MAX_COMPRESSION_NAME_BYTES}-byte safety limit"
        ));
    }
    let expected = validate_chunk_decompression_limits(
        chunk.uncompressed_size,
        chunk.compressed_size,
        !chunk.compression.is_empty(),
        source,
    )?;
    if chunk.chunk_length > MCAP_MAX_CHUNK_RECORD_BYTES {
        return Err(exec_datafusion_err!(
            "read_mcap: ChunkIndex in {source:?} declares a {}-byte stored record, exceeding the {MCAP_MAX_CHUNK_RECORD_BYTES}-byte safety limit",
            chunk.chunk_length
        ));
    }
    let minimum_length = (MCAP_RECORD_HEADER_LEN as u64)
        .checked_add(MCAP_MIN_CHUNK_BODY_LEN as u64)
        .and_then(|length| length.checked_add(compression_len))
        .and_then(|length| length.checked_add(chunk.compressed_size))
        .ok_or_else(|| {
            exec_datafusion_err!("read_mcap: ChunkIndex record length overflows in {source:?}")
        })?;
    if chunk.chunk_length < minimum_length {
        return Err(exec_datafusion_err!(
            "read_mcap: ChunkIndex in {source:?} declares a {}-byte record, shorter than the {minimum_length} bytes required by its header and stored data",
            chunk.chunk_length
        ));
    }
    Ok(expected)
}

/// Validate ChunkIndex resource limits and object-store range before requesting bytes.
/// Fetched chunk/header agreement is checked later by indexed_chunk_records.
pub(super) fn validate_chunk_index_for_fetch(
    chunk: &ChunkIndex,
    object_size: u64,
    source: &str,
) -> DFResult<u64> {
    validate_chunk_index_limits(chunk, source)?;
    let end = chunk
        .chunk_start_offset
        .checked_add(chunk.chunk_length)
        .ok_or_else(|| exec_datafusion_err!("read_mcap: Chunk range overflows in {source:?}"))?;
    if end > object_size {
        return Err(exec_datafusion_err!(
            "read_mcap: ChunkIndex range {}..{end} exceeds the {object_size}-byte object in {source:?}",
            chunk.chunk_start_offset
        ));
    }
    Ok(end)
}

/// Validate the adjacent Message Index extent before a sparse scan or aggregate reads it.
pub(super) fn validate_message_index_for_fetch(
    chunk: &ChunkIndex,
    object_size: u64,
    source: &str,
) -> DFResult<Option<Range<u64>>> {
    if chunk.message_index_length > MCAP_MAX_MESSAGE_INDEX_BYTES {
        return Err(exec_datafusion_err!(
            "read_mcap: ChunkIndex in {source:?} declares {} message-index bytes, exceeding the {MCAP_MAX_MESSAGE_INDEX_BYTES}-byte safety limit",
            chunk.message_index_length
        ));
    }
    let start = chunk
        .chunk_start_offset
        .checked_add(chunk.chunk_length)
        .ok_or_else(|| {
            exec_datafusion_err!("read_mcap: message-index range overflows in {source:?}")
        })?;
    let end = start
        .checked_add(chunk.message_index_length)
        .ok_or_else(|| {
            exec_datafusion_err!("read_mcap: message-index range overflows in {source:?}")
        })?;
    if end > object_size {
        return Ok(None);
    }
    Ok(Some(start..end))
}
