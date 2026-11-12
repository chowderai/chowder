//! Native byte retrieval shared by source consumers and their Python bridges.
//!
//! This layer does not schedule sources or own query cancellation. The existing
//! store factory constructs clients; its validation connector retains the upstream
//! client rather than creating connections on the read path.
//! Callers bound their requested ranges and poll/drop these futures under their existing
//! execution owner. Local/object/Flight sources are fully native; custom Python
//! file-like sources enter Python only at native buffer refills.

use std::io;
use std::ops::Range;
use std::sync::{Arc, OnceLock};

use bytes::Bytes;
use futures::{stream, StreamExt};
use object_store::{GetResult, GetResultPayload, ObjectMeta, ObjectStore};

use crate::object_version::{pinned_get_options, validate_pinned_response};

mod buffered;
mod continuation;
mod digest;
mod http;
mod materialize;
pub(crate) use crate::object_version::{local_source_store, source_store};
pub(crate) use buffered::BufferedSourceReader;
pub(crate) use digest::SourceDigest;
pub(crate) use http::SourceConnector;
pub(crate) use materialize::{open_file_seekable, read_file_capped};
#[cfg(unix)]
mod local;
pub(crate) mod python;
mod transport;
pub(crate) use transport::error_to_python;
#[cfg(test)]
pub(crate) use transport::{test_gated_reader, Gate};
pub(crate) use transport::{NativeReadAt, RangeHints};

/// Storage choice only: scheduling, buffering and decoder ownership are shared.
#[derive(Clone)]
pub(crate) enum ByteSource {
    Object(ObjectSource),
    #[cfg(unix)]
    Local(Arc<local::LocalSource>),
    Transport(Arc<transport::RangeTransport>),
}

impl ByteSource {
    pub(crate) fn size(&self) -> u64 {
        match self {
            Self::Object(source) => source.size(),
            #[cfg(unix)]
            Self::Local(source) => source.size(),
            Self::Transport(source) => source.size(),
        }
    }

    /// A file on a local filesystem: any range is one cheap positioned read.
    /// Known network/FUSE filesystem identifiers are excluded; failed fstatfs and
    /// unknown platforms conservatively retain the local classification.
    pub(crate) fn is_local(&self) -> bool {
        #[cfg(unix)]
        if let Self::Local(source) = self {
            return !source.network();
        }
        false
    }

    /// Where the owner of this source prefetches advised ranges; local and
    /// object-store reads are already random-access and take no advice.
    pub(crate) fn range_hints(&self) -> Option<RangeHints> {
        match self {
            Self::Transport(source) => source.hints(),
            _ => None,
        }
    }

    pub(crate) fn validate(&self) -> io::Result<()> {
        match self {
            // Remote versions are checked on each actual range response; there
            // is no additional HEAD for bytes already fetched under that identity.
            Self::Object(_) => Ok(()),
            #[cfg(unix)]
            Self::Local(source) => source.validate(),
            // The client pins source identity; the transport validates each
            // received range. Do not add a remote HEAD or durable server cache.
            Self::Transport(_) => Ok(()),
        }
    }

    /// Blocking worker interface. The output slice is the allocation/read bound.
    pub(crate) fn read_into(
        &self,
        offset: u64,
        output: &mut [u8],
        stop: &tokio_util::sync::CancellationToken,
    ) -> io::Result<usize> {
        let cancelled = || io::Error::new(io::ErrorKind::Interrupted, "source read cancelled");
        if stop.is_cancelled() {
            return Err(cancelled());
        }
        self.validate()?;
        let length = (output.len() as u64).min(self.size().saturating_sub(offset)) as usize;
        if length == 0 {
            return Ok(0);
        }
        match self {
            Self::Object(source) => {
                let bytes = io_runtime().block_on(async {
                    tokio::select! {
                        biased;
                        _ = stop.cancelled() => Err(cancelled()),
                        result = source.read(offset..offset + length as u64) => result.map_err(io::Error::other),
                    }
                })?;
                output[..length].copy_from_slice(&bytes);
            }
            #[cfg(unix)]
            Self::Local(source) => source.read_exact_at(&mut output[..length], offset)?,
            Self::Transport(source) => source.read_exact_at(offset, &mut output[..length], stop)?,
        }
        if stop.is_cancelled() {
            return Err(cancelled());
        }
        Ok(length)
    }
}

/// Shared object-store runtime. Synchronous source consumers enter it only from
/// their existing blocking workers, never from a Tokio executor thread.
pub(crate) fn io_runtime() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("build remote object-store runtime")
    })
}

/// An immutable byte source, independent of listing and of any decoder cursor.
/// Clones retain the same client and listed identity; construction performs no I/O.
#[derive(Clone)]
pub(crate) struct ObjectSource {
    store: Arc<dyn ObjectStore>,
    meta: ObjectMeta,
}

impl ObjectSource {
    pub(crate) fn new(store: Arc<dyn ObjectStore>, meta: ObjectMeta) -> Self {
        Self { store, meta }
    }

    pub(crate) fn size(&self) -> u64 {
        self.meta.size
    }

    pub(crate) async fn read(&self, range: Range<u64>) -> object_store::Result<Bytes> {
        read_pinned_range(self.store.as_ref(), &self.meta, range).await
    }

    /// Complete encoded sources (e.g. an admitted image/PDF) need no Range
    /// support from an HTTP origin. Identity and exact body length still come
    /// from the listing; the reader owns its source-size admission policy.
    pub(crate) async fn read_all(&self) -> object_store::Result<Bytes> {
        open_pinned(self.store.as_ref(), &self.meta, 0..self.meta.size, false)
            .await?
            .bytes()
            .await
    }
}

fn invalid_range(message: &'static str) -> object_store::Error {
    object_store::Error::Generic {
        store: "source-range",
        source: std::io::Error::new(std::io::ErrorKind::InvalidData, message).into(),
    }
}

/// Read exactly the requested range from the listed version. The caller's range is
/// also the collection bound: never collect an entire object returned by an origin
/// that ignores Range. Transport-owned chunks are outside this collection bound.
pub(crate) async fn read_pinned_range(
    store: &dyn ObjectStore,
    meta: &ObjectMeta,
    range: Range<u64>,
) -> object_store::Result<Bytes> {
    get_pinned_range(store, meta, range).await?.bytes().await
}

/// A validated response for bounded range collection. Keeping collection distinct
/// from streaming preserves ObjectStore's single-read local-file fast path. Do
/// not expose `into_stream`: upstream's file stream uses 8 KiB reads and does not
/// reject a file truncated after opening, whereas its range collector does.
pub(crate) struct PinnedRange(GetResult);

impl PinnedRange {
    pub(crate) async fn bytes(self) -> object_store::Result<Bytes> {
        let expected = self.0.range.end - self.0.range.start;
        let bytes = self.0.bytes().await?;
        if bytes.len() as u64 != expected {
            return Err(invalid_range("source range body has an unexpected length"));
        }
        Ok(bytes)
    }
}

/// Open a validated response for later bounded collection. Async readers retain
/// their own polling, body retry policy and metrics; no task is spawned here.
pub(crate) async fn get_pinned_range(
    store: &dyn ObjectStore,
    meta: &ObjectMeta,
    range: Range<u64>,
) -> object_store::Result<PinnedRange> {
    open_pinned(store, meta, range, true).await
}

async fn open_pinned(
    store: &dyn ObjectStore,
    meta: &ObjectMeta,
    range: Range<u64>,
    send_range_header: bool,
) -> object_store::Result<PinnedRange> {
    if range.start > range.end || range.end > meta.size {
        return Err(invalid_range("range exceeds pinned source size"));
    }
    // Check addressability before issuing network I/O or allocating a buffer.
    usize::try_from(range.end - range.start)
        .map_err(|_| invalid_range("source range exceeds addressable memory"))?;
    // A complete-source read must still validate the listed identity, even
    // when size was zero. Otherwise a zero-byte object replaced since listing
    // would silently replay as empty. Empty *range* reads request no bytes.
    if range.is_empty() && send_range_header {
        return Ok(PinnedRange(GetResult {
            payload: GetResultPayload::Stream(stream::empty().boxed()),
            meta: meta.clone(),
            range,
            attributes: Default::default(),
        }));
    }
    let result = store
        .get_opts(
            &meta.location,
            pinned_get_options(meta).with_range(send_range_header.then(|| range.clone())),
        )
        .await?;
    collectable_range(result, meta, range)
}

fn collectable_range(
    result: GetResult,
    meta: &ObjectMeta,
    range: Range<u64>,
) -> object_store::Result<PinnedRange> {
    match &result.payload {
        GetResultPayload::File(..) => {
            validate_range_headers(&result, meta, &range)?;
            Ok(PinnedRange(result))
        }
        GetResultPayload::Stream(_) => {
            Ok(PinnedRange(validated_range_result(result, meta, range)?))
        }
    }
}

fn validate_range_headers(
    result: &GetResult,
    meta: &ObjectMeta,
    range: &Range<u64>,
) -> object_store::Result<()> {
    validate_pinned_response(meta, &result.meta)?;
    if result.range != *range {
        return Err(invalid_range("source returned an unexpected range"));
    }
    Ok(())
}

#[cfg(test)]
async fn collect_pinned_range(
    result: GetResult,
    meta: &ObjectMeta,
    range: Range<u64>,
) -> object_store::Result<Bytes> {
    validated_range_result(result, meta, range)?.bytes().await
}

/// Validate before collection, so upstream buffered readers can reuse their own
/// buffer/cursor machinery without trusting an origin's metadata or body length.
pub(crate) fn validated_range_result(
    result: GetResult,
    meta: &ObjectMeta,
    range: Range<u64>,
) -> object_store::Result<GetResult> {
    validate_range_headers(&result, meta, &range)?;
    validated_body(result, range)
}

/// DataFusion owns its scan identities and range selection. Validate the actual
/// request/response without inventing a listing snapshot or issuing another HEAD.
/// Keep local File payloads intact: CSV uses its native Read fast path (including
/// FIFOs), and Parquet owns its own seeking/collection. Network bodies share the
/// same streaming bounds as pinned media/text reads.
pub(crate) fn validated_request_result(
    result: GetResult,
    options: &object_store::GetOptions,
) -> object_store::Result<GetResult> {
    options.check_preconditions(&result.meta)?;
    if options.version.is_some() && options.version != result.meta.version {
        return Err(invalid_range("source returned an unexpected version"));
    }
    if options.head {
        return Ok(result);
    }
    let range = requested_range(options, result.meta.size, "source-range")?;
    if range != result.range {
        return Err(invalid_range("source returned an unexpected range"));
    }
    match &result.payload {
        GetResultPayload::File(..) => Ok(result),
        GetResultPayload::Stream(_) => validated_body(result, range),
    }
}

pub(crate) fn requested_range(
    options: &object_store::GetOptions,
    size: u64,
    store: &'static str,
) -> object_store::Result<Range<u64>> {
    Ok(options
        .range
        .as_ref()
        .map(|range| range.as_range(size))
        .transpose()
        .map_err(|source| object_store::Error::Generic {
            store,
            source: source.into(),
        })?
        .unwrap_or(0..size))
}

fn validated_body(result: GetResult, range: Range<u64>) -> object_store::Result<GetResult> {
    let length = range
        .end
        .checked_sub(range.start)
        .ok_or_else(|| invalid_range("invalid source range"))?;
    let expected = usize::try_from(length)
        .map_err(|_| invalid_range("source range exceeds addressable memory"))?;
    let file_backed = matches!(&result.payload, GetResultPayload::File(..));
    let attributes = result.attributes.clone();
    let returned_meta = result.meta.clone();
    let body = stream::try_unfold(
        (result.into_stream(), expected),
        move |(mut body, mut remaining)| async move {
            while let Some(chunk) = body.next().await {
                let chunk = chunk?;
                // ObjectStore's local stream reports zero-byte reads repeatedly
                // if a file shrinks after opening. For files (unlike network
                // streams), an empty read here is EOF, not a heartbeat. Reject
                // it without spinning or waiting for another source chunk.
                if file_backed && chunk.is_empty() && remaining != 0 {
                    return Err(invalid_range(
                        "source range body ended before requested length",
                    ));
                }
                if chunk.len() > remaining {
                    return Err(invalid_range("source range body exceeds requested length"));
                }
                remaining -= chunk.len();
                if !chunk.is_empty() {
                    return Ok(Some((chunk, (body, remaining))));
                }
            }
            if remaining != 0 {
                return Err(invalid_range(
                    "source range body ended before requested length",
                ));
            }
            Ok(None)
        },
    )
    .boxed();
    // Keep the upstream collector's single-chunk zero-copy path. It consumes
    // through EOF, so even a failure after the expected bytes is still observed.
    Ok(GetResult {
        payload: GetResultPayload::Stream(body),
        meta: returned_meta,
        range,
        attributes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    use futures::{stream, FutureExt};
    use object_store::{memory::InMemory, path::Path, GetResultPayload, ObjectStoreExt};

    fn meta() -> ObjectMeta {
        ObjectMeta {
            location: Path::from("video"),
            size: 10,
            e_tag: Some("v1".into()),
            version: None,
            last_modified: std::time::UNIX_EPOCH.into(),
        }
    }

    #[tokio::test]
    async fn empty_ranges_skip_io_but_complete_sources_still_validate_identity() {
        // No object exists: full-source validation must fail, while an empty
        // range is independent of remote existence.
        let mut metadata = meta();
        metadata.size = 0;
        let source = ObjectSource::new(Arc::new(InMemory::new()), metadata);
        assert!(source.read_all().await.is_err());
        assert!(source.read(0..0).await.unwrap().is_empty());
    }

    fn response(chunks: Vec<object_store::Result<Bytes>>) -> GetResult {
        GetResult {
            payload: GetResultPayload::Stream(stream::iter(chunks).boxed()),
            meta: meta(),
            range: 2..5,
            attributes: Default::default(),
        }
    }

    #[tokio::test]
    async fn tabular_requests_share_stream_validation_without_listing_or_prefetch() {
        use object_store::GetOptions;
        let options = GetOptions::new().with_range(Some(2..5));
        for payload in [b"ab".as_slice(), b"abcd"] {
            let result = validated_request_result(
                response(vec![Ok(Bytes::copy_from_slice(payload))]),
                &options,
            )
            .unwrap();
            assert!(result.bytes().await.is_err());
        }
        let bytes = Bytes::from_static(b"abc");
        let pointer = bytes.as_ptr();
        let result = validated_request_result(response(vec![Ok(bytes)]), &options).unwrap();
        assert_eq!(result.bytes().await.unwrap().as_ptr(), pointer);

        let polled = Arc::new(AtomicUsize::new(0));
        let poll_count = polled.clone();
        let mut result = response(vec![]);
        result.payload = GetResultPayload::Stream(
            stream::poll_fn(move |_| {
                poll_count.fetch_add(1, Ordering::SeqCst);
                std::task::Poll::Pending
            })
            .boxed(),
        );
        // Constructing and abandoning a response does not poll, spawn work or
        // fill a second buffer. The DataFusion consumer remains the poll owner.
        drop(validated_request_result(result, &options).unwrap());
        assert_eq!(polled.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn tabular_requests_reject_ignored_ranges_and_conditions_before_body_poll() {
        use object_store::GetOptions;
        let options = GetOptions::new().with_range(Some(2..5));
        let mut wrong = response(vec![]);
        wrong.range = 0..10;
        assert!(validated_request_result(wrong, &options).is_err());
        for options in [
            options.clone().with_if_match(Some("v2")),
            options.clone().with_version(Some("v2")),
            options.clone().with_if_none_match(Some("v1")),
        ] {
            assert!(validated_request_result(response(vec![]), &options).is_err());
        }
        // Keep upstream condition syntax, rather than hand-rolling ETag parsing.
        assert!(
            validated_request_result(response(vec![]), &options.with_if_match(Some("v0, v1")))
                .is_ok()
        );
        let mut head = response(vec![]);
        head.range = 0..0;
        assert!(validated_request_result(
            head,
            &GetOptions {
                head: true,
                ..Default::default()
            }
        )
        .is_ok());
    }

    #[tokio::test]
    async fn tabular_requests_reject_a_late_body_failure() {
        let result = validated_request_result(
            response(vec![
                Ok(Bytes::from_static(b"abc")),
                Err(invalid_range("late failure")),
            ]),
            &object_store::GetOptions::new().with_range(Some(2..5)),
        )
        .unwrap();
        assert!(result
            .bytes()
            .await
            .unwrap_err()
            .to_string()
            .contains("late failure"));
    }

    #[tokio::test]
    async fn single_chunk_is_zero_copy_and_split_chunks_are_exact() {
        let bytes = Bytes::from_static(b"abc");
        let pointer = bytes.as_ptr();
        let result = collect_pinned_range(response(vec![Ok(bytes)]), &meta(), 2..5)
            .await
            .unwrap();
        assert_eq!(result.as_ptr(), pointer);
        let result = collect_pinned_range(
            response(vec![
                Ok(Bytes::new()),
                Ok(Bytes::from_static(b"a")),
                Ok(Bytes::from_static(b"bc")),
            ]),
            &meta(),
            2..5,
        )
        .await
        .unwrap();
        assert_eq!(result, "abc");
    }

    #[tokio::test]
    async fn short_excess_and_late_failed_bodies_are_not_valid_data() {
        for chunks in [
            vec![Ok(Bytes::from_static(b"ab"))],
            vec![Ok(Bytes::from_static(b"abcd"))],
            vec![Ok(Bytes::from_static(b"abc")), Ok(Bytes::from_static(b"d"))],
            vec![
                Ok(Bytes::from_static(b"abc")),
                Err(invalid_range("late failure")),
            ],
        ] {
            assert!(collect_pinned_range(response(chunks), &meta(), 2..5)
                .await
                .is_err());
        }
    }

    #[tokio::test]
    async fn invalid_metadata_is_rejected_before_polling_body() {
        for mismatch in 0..3 {
            let mut result = response(vec![]);
            match mismatch {
                0 => result.meta.e_tag = Some("changed".into()),
                1 => result.meta.size += 1,
                _ => result.range = 0..10,
            }
            result.payload = GetResultPayload::Stream(
                stream::poll_fn(|_| panic!("invalid response body must not be polled")).boxed(),
            );
            assert!(collect_pinned_range(result, &meta(), 2..5).await.is_err());
        }
    }

    #[tokio::test]
    async fn oversized_response_stops_polling_immediately() {
        let polls = Arc::new(AtomicUsize::new(0));
        let count = polls.clone();
        let mut result = response(vec![]);
        result.payload = GetResultPayload::Stream(
            stream::poll_fn(move |_| {
                count.fetch_add(1, Ordering::Relaxed);
                std::task::Poll::Ready(Some(Ok(Bytes::from_static(b"abcd"))))
            })
            .boxed(),
        );
        assert!(collect_pinned_range(result, &meta(), 2..5).await.is_err());
        assert_eq!(polls.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn dropping_pending_read_drops_transport_without_background_work() {
        struct DropCount(Arc<AtomicUsize>);
        impl Drop for DropCount {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        let drops = Arc::new(AtomicUsize::new(0));
        let guard = DropCount(drops.clone());
        let mut result = response(vec![]);
        result.payload = GetResultPayload::Stream(
            stream::poll_fn(move |_| {
                let _keep_alive = &guard;
                std::task::Poll::Pending
            })
            .boxed(),
        );
        let pinned = meta();
        let mut read = Box::pin(collect_pinned_range(result, &pinned, 2..5));
        assert!(read.as_mut().now_or_never().is_none());
        assert_eq!(drops.load(Ordering::Relaxed), 0);
        drop(read);
        assert_eq!(drops.load(Ordering::Relaxed), 1);
    }

    #[tokio::test]
    async fn receiving_all_bytes_does_not_skip_a_pending_transport_completion() {
        let mut result = response(vec![]);
        result.payload = GetResultPayload::Stream(
            stream::iter([Ok(Bytes::from_static(b"abc"))])
                .chain(stream::pending())
                .boxed(),
        );
        assert!(collect_pinned_range(result, &meta(), 2..5)
            .now_or_never()
            .is_none());
    }

    #[tokio::test]
    async fn store_reads_retain_identity_and_reject_invalid_ranges() {
        let store = InMemory::new();
        let path = Path::from("video");
        store
            .put(&path, Bytes::from_static(b"0123456789").into())
            .await
            .unwrap();
        let pinned = store.head(&path).await.unwrap();
        assert_eq!(
            read_pinned_range(&store, &pinned, 2..5).await.unwrap(),
            "234"
        );
        assert!(read_pinned_range(&store, &pinned, 9..11).await.is_err());
        let reversed = Range { start: 5, end: 2 };
        assert!(read_pinned_range(&store, &pinned, reversed).await.is_err());
        assert!(read_pinned_range(&store, &pinned, 10..10)
            .await
            .unwrap()
            .is_empty());
        store
            .put(&path, Bytes::from_static(b"abcdefghij").into())
            .await
            .unwrap();
        assert!(matches!(
            read_pinned_range(&store, &pinned, 2..5).await,
            Err(object_store::Error::Precondition { .. })
        ));
    }

    #[tokio::test]
    async fn local_range_collection_keeps_file_fast_path_and_rejects_truncation() {
        use object_store::local::LocalFileSystem;
        let context = datafusion::execution::TaskContext::default();
        let file = context
            .runtime_env()
            .disk_manager
            .create_tmp_file("source validation test")
            .unwrap();
        let filename = file.path();
        std::fs::write(filename, b"0123456789").unwrap();
        let store = LocalFileSystem::new();
        let meta = store
            .head(&Path::from_filesystem_path(filename).unwrap())
            .await
            .unwrap();
        let result = get_pinned_range(&store, &meta, 2..9).await.unwrap();
        assert!(matches!(&result.0.payload, GetResultPayload::File(..)));
        assert_eq!(result.bytes().await.unwrap(), "2345678");
        let result = get_pinned_range(&store, &meta, 2..9).await.unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(filename)
            .unwrap()
            .set_len(4)
            .unwrap();
        assert!(result.bytes().await.is_err());
    }

    #[tokio::test]
    async fn complete_sources_use_the_same_identity_and_body_validation() {
        let store = Arc::new(InMemory::new());
        let path = Path::from("document");
        for content in [Bytes::new(), Bytes::from_static(b"document contents")] {
            store.put(&path, content.clone().into()).await.unwrap();
            let meta = store.head(&path).await.unwrap();
            let source = ObjectSource::new(store.clone(), meta);
            assert_eq!(source.read_all().await.unwrap(), content);
            store
                .put(&path, Bytes::from_static(b"replacement").into())
                .await
                .unwrap();
            assert!(source.read_all().await.is_err());
        }
    }

    #[tokio::test]
    async fn streaming_files_reject_truncation_instead_of_repeating_empty_reads() {
        use object_store::local::LocalFileSystem;
        let context = datafusion::execution::TaskContext::default();
        let file = context
            .runtime_env()
            .disk_manager
            .create_tmp_file("streaming source truncation test")
            .unwrap();
        std::fs::write(file.path(), b"0123456789").unwrap();
        let store = LocalFileSystem::new();
        let path = Path::from_filesystem_path(file.path()).unwrap();
        let meta = store.head(&path).await.unwrap();
        let upstream = store.get(&path).await.unwrap();
        let candidate =
            validated_range_result(store.get(&path).await.unwrap(), &meta, 0..10).unwrap();
        std::fs::OpenOptions::new()
            .write(true)
            .open(file.path())
            .unwrap()
            .set_len(4)
            .unwrap();

        // Reproduce the upstream behavior separately so this gate cannot pass
        // merely because the source happened to be read before it was truncated.
        let mut upstream = upstream.into_stream();
        assert_eq!(upstream.next().await.unwrap().unwrap(), "0123");
        assert!(upstream.next().await.unwrap().unwrap().is_empty());
        assert!(upstream.next().await.unwrap().unwrap().is_empty());
        let error = tokio::time::timeout(std::time::Duration::from_secs(1), candidate.bytes())
            .await
            .expect("truncated local stream did not terminate")
            .unwrap_err();
        assert!(error.to_string().contains("ended before requested length"));
    }
}
