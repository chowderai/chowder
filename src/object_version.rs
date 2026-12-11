//! Validated object-store views shared by native readers and DataFusion scans.

use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use async_trait::async_trait;
use bytes::Bytes;
use futures::{stream::BoxStream, TryStreamExt};
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
    PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions,
};

/// A validator strong enough to identify immutable object contents across query plans.
///
/// `Last-Modified` is intentionally excluded: many HTTP origins expose only one-second precision,
/// so a same-size replacement within that window must not inherit cached metadata.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) enum StrongObjectIdentity {
    Version(String),
    Etag(String),
}

fn strong_etag(meta: &ObjectMeta) -> Option<String> {
    // HTTP If-Match uses strong comparison. Sending a weak validator (W/...) is guaranteed not to
    // match on a conforming origin and a weak ETag is not a safe cross-query cache identity.
    meta.e_tag
        .as_ref()
        .filter(|etag| !etag.trim_start().starts_with("W/"))
        .cloned()
}

pub(crate) fn strong_object_identity(meta: &ObjectMeta) -> Option<StrongObjectIdentity> {
    meta.version
        .as_ref()
        .map(|version| StrongObjectIdentity::Version(version.clone()))
        .or_else(|| strong_etag(meta).map(StrongObjectIdentity::Etag))
}

/// Some HTTP origins ignore conditional headers. Validate the returned identity
/// too, before exposing bytes to a cacheable consumer. Missing response validators
/// are not evidence that the requested version was served.
pub(crate) fn validate_pinned_response(
    expected: &ObjectMeta,
    actual: &ObjectMeta,
) -> object_store::Result<()> {
    let matches = match strong_object_identity(expected) {
        Some(StrongObjectIdentity::Version(version)) => actual.version.as_ref() == Some(&version),
        Some(StrongObjectIdentity::Etag(etag)) => strong_etag(actual).as_ref() == Some(&etag),
        None => true, // Weak identities remain non-cacheable; preserve conditional-read fallback.
    };
    if expected.size != actual.size || !matches {
        return Err(object_store::Error::Precondition {
            path: expected.location.to_string(),
            source: "source response does not match its pinned identity".into(),
        });
    }
    Ok(())
}

/// Condition a read on the object validators discovered during listing.
///
/// Version IDs are strongest, ETags cover the common local/cloud case, and the modification time
/// is a best-effort guard for stores exposing neither. With no validator, reads remain
/// unpinned. Callers may add a byte range.
pub(crate) fn pinned_get_options(meta: &ObjectMeta) -> GetOptions {
    let strong_etag = strong_etag(meta);
    let mut options = GetOptions::new()
        .with_version(meta.version.clone())
        .with_if_match(strong_etag.clone());
    // object_store represents an absent Last-Modified header as the Unix epoch for stores where
    // that header is optional. Treat that sentinel as missing: sending
    // `If-Unmodified-Since: Thu, 01 Jan 1970 ...` would make every request to a conforming origin
    // fail with 412 instead of degrading to an unpinned read.
    let has_last_modified =
        meta.last_modified.timestamp() != 0 || meta.last_modified.timestamp_subsec_nanos() != 0;
    if meta.version.is_none() && strong_etag.is_none() && has_last_modified {
        options = options.with_if_unmodified_since(Some(meta.last_modified));
    }
    options
}

/// An object-store view retaining either the reader's GetOptions or one pin.
///
/// DataFusion's public [`datafusion_datasource_json::boundary_stream::AlignedBoundaryStream`]
/// owns its initial and overflow `get_opts` calls but does not accept base options. Passing this
/// view into it injects the same version conditions into every request while retaining the
/// upstream boundary implementation unchanged.
#[derive(Debug)]
struct SourceStore {
    inner: Arc<dyn ObjectStore>,
    reads: SourceReads,
}

#[derive(Debug)]
enum SourceReads {
    /// ObjectStore's local multi-range implementation opens the file once.
    LocalFile,
    /// Remote format readers supply their own GetOptions; validate each response.
    Requested,
    /// Azure listings can omit the quotes present on HEAD and range responses.
    Azure,
    /// Use strong ETags for anonymous current-object discovery.
    CurrentObject,
    /// Upstream helpers without base GetOptions inherit these listed identities. Reads of any
    /// other object are refused.
    Pinned(HashMap<Path, ObjectMeta>),
}

impl fmt::Display for SourceStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SourceStore({})", self.inner)
    }
}

/// Session-wide source validation below DataFusion's unchanged format readers.
/// No metadata cache, client, runtime or additional read is created here.
pub(crate) fn source_store(scheme: &str, inner: Arc<dyn ObjectStore>) -> Arc<dyn ObjectStore> {
    let reads = if crate::object_store_env::is_azure_scheme(scheme) {
        SourceReads::Azure
    } else {
        SourceReads::Requested
    };
    Arc::new(SourceStore { inner, reads })
}

/// Use strong ETags for anonymous S3 current objects to avoid requiring GetObjectVersion.
/// Select the identity before metadata reaches readers and caches. Explicit version
/// requests and objects without strong ETags retain version semantics.
pub(crate) fn current_object_store(inner: Arc<dyn ObjectStore>) -> Arc<dyn ObjectStore> {
    Arc::new(SourceStore {
        inner,
        reads: SourceReads::CurrentObject,
    })
}

/// Use the HTTP representation before deriving cache keys or sending If-Match.
/// Never promote weak validators or treat a wildcard as a content identity.
fn azure_meta(mut meta: ObjectMeta) -> ObjectMeta {
    if let Some(tag) = &meta.e_tag {
        if tag.is_empty() || tag == "*" {
            meta.e_tag = None;
        } else if !tag.starts_with('"') && !tag.trim_start().starts_with("W/") {
            meta.e_tag = Some(format!(r#""{tag}""#));
        }
    }
    meta
}

fn current_object_meta(mut meta: ObjectMeta) -> ObjectMeta {
    if strong_etag(&meta).is_some() {
        meta.version = None;
    }
    meta
}

pub(crate) fn local_source_store() -> Arc<dyn ObjectStore> {
    Arc::new(SourceStore {
        inner: Arc::new(object_store::local::LocalFileSystem::new()),
        reads: SourceReads::LocalFile,
    })
}

pub(crate) fn version_pinned_store(
    inner: Arc<dyn ObjectStore>,
    meta: ObjectMeta,
) -> Arc<dyn ObjectStore> {
    version_pinned_objects(inner, [meta])
}

/// Like [`version_pinned_store`], for several listed objects: each read is pinned to the
/// identity its object was listed with.
pub(crate) fn version_pinned_objects(
    inner: Arc<dyn ObjectStore>,
    metas: impl IntoIterator<Item = ObjectMeta>,
) -> Arc<dyn ObjectStore> {
    Arc::new(SourceStore {
        inner,
        reads: SourceReads::Pinned(
            metas
                .into_iter()
                .map(|meta| (meta.location.clone(), meta))
                .collect(),
        ),
    })
}

impl SourceStore {
    fn metadata_transform(&self, version: Option<&str>) -> Option<fn(ObjectMeta) -> ObjectMeta> {
        match self.reads {
            SourceReads::Azure => Some(azure_meta),
            SourceReads::CurrentObject if version.is_none() => Some(current_object_meta),
            _ => None,
        }
    }

    fn pinned_meta(&self, location: &Path) -> object_store::Result<Option<&ObjectMeta>> {
        let SourceReads::Pinned(metas) = &self.reads else {
            return Ok(None);
        };
        metas
            .get(location)
            .map(Some)
            .ok_or_else(|| object_store::Error::Generic {
                store: "version-pinned",
                source: format!("request for {location} does not match a pinned object").into(),
            })
    }

    fn pin(&self, location: &Path, mut options: GetOptions) -> object_store::Result<GetOptions> {
        let Some(meta) = self.pinned_meta(location)? else {
            return Ok(options);
        };
        let pinned = pinned_get_options(meta);
        options.version = pinned.version;
        options.if_match = pinned.if_match;
        options.if_unmodified_since = pinned.if_unmodified_since;
        Ok(options)
    }
}

#[async_trait]
#[deny(clippy::missing_trait_methods)]
impl ObjectStore for SourceStore {
    async fn put_opts(
        &self,
        location: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> object_store::Result<PutResult> {
        self.inner.put_opts(location, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        location: &Path,
        options: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        self.inner.put_multipart_opts(location, options).await
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        let options = self.pin(location, options)?;
        // Reject invalid pinned ranges before I/O, as the source interface does.
        let pinned = self.pinned_meta(location)?;
        let expected = pinned
            .map(|meta| crate::source_io::requested_range(&options, meta.size, "version-pinned"))
            .transpose()?;
        let mut result = self.inner.get_opts(location, options.clone()).await?;
        if let Some(transform) = self.metadata_transform(options.version.as_deref()) {
            result.meta = transform(result.meta);
        }
        if result.meta.location != *location {
            return Err(object_store::Error::Precondition {
                path: location.to_string(),
                source: "source returned a different object location".into(),
            });
        }
        let Some((meta, expected)) = pinned.zip(expected) else {
            return crate::source_io::validated_request_result(result, &options);
        };
        let head = options.head;
        if head {
            validate_pinned_response(meta, &result.meta)?;
            Ok(result)
        } else {
            crate::source_io::validated_range_result(result, meta, expected)
        }
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        if matches!(self.reads, SourceReads::LocalFile) {
            // Preserve backend-native multi-range I/O (notably LocalFileSystem's
            // single open/blocking task). The format reader owns these ranges;
            // upstream read_range rejects short files without copying/HEADs.
            return self.inner.get_ranges(location, ranges).await;
        }
        // The same coalescing/concurrency as ObjectStore's default, with each
        // response passing through shared validation before ranges are sliced.
        object_store::coalesce_ranges(
            ranges,
            |range| async move {
                self.get_opts(location, GetOptions::new().with_range(Some(range)))
                    .await?
                    .bytes()
                    .await
            },
            object_store::OBJECT_STORE_COALESCE_DEFAULT,
        )
        .await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let stream = self.inner.list(prefix);
        if let Some(transform) = self.metadata_transform(None) {
            Box::pin(stream.map_ok(transform))
        } else {
            stream
        }
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let stream = self.inner.list_with_offset(prefix, offset);
        if let Some(transform) = self.metadata_transform(None) {
            Box::pin(stream.map_ok(transform))
        } else {
            stream
        }
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        let mut result = self.inner.list_with_delimiter(prefix).await?;
        if let Some(transform) = self.metadata_transform(None) {
            result.objects = result.objects.into_iter().map(transform).collect();
        }
        Ok(result)
    }

    async fn copy_opts(
        &self,
        from: &Path,
        to: &Path,
        options: CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &Path,
        to: &Path,
        options: RenameOptions,
    ) -> object_store::Result<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use object_store::memory::InMemory;
    use object_store::ObjectStoreExt;

    fn meta(etag: Option<&str>, last_modified: std::time::SystemTime) -> ObjectMeta {
        ObjectMeta {
            location: Path::from("object"),
            last_modified: last_modified.into(),
            size: 1,
            e_tag: etag.map(str::to_string),
            version: None,
        }
    }

    #[test]
    fn azure_etags_are_quoted_once_without_promoting_weak_validators() {
        let normalize = |tag| azure_meta(meta(tag, std::time::SystemTime::UNIX_EPOCH));
        for tag in ["0xABC", r#""0xABC""#] {
            let blob = normalize(Some(tag));
            assert_eq!(
                pinned_get_options(&blob).if_match.as_deref(),
                Some(r#""0xABC""#)
            );
            assert_eq!(
                strong_object_identity(&blob),
                strong_object_identity(&normalize(Some(r#""0xABC""#)))
            );
        }
        for tag in [None, Some(""), Some("*"), Some(r#"W/"0xABC""#)] {
            let blob = normalize(tag);
            assert_eq!(strong_object_identity(&blob), None);
            assert_eq!(pinned_get_options(&blob).if_match, None);
        }
    }

    #[test]
    fn current_objects_use_strong_etags_without_discarding_other_validators() {
        for etag in [Some("\"strong\""), Some("W/\"weak\""), None] {
            let mut original = meta(etag, std::time::SystemTime::now());
            original.version = Some("version".into());
            let current = current_object_meta(original.clone());
            let options = pinned_get_options(&current);
            if etag == Some("\"strong\"") {
                assert_eq!(options.version, None);
                assert_eq!(options.if_match.as_deref(), etag);
                assert_eq!(
                    strong_object_identity(&current),
                    Some(StrongObjectIdentity::Etag("\"strong\"".into()))
                );
            } else {
                assert_eq!(options.version, original.version);
                assert_eq!(
                    strong_object_identity(&current),
                    strong_object_identity(&original)
                );
            }
        }
    }

    #[tokio::test]
    async fn session_source_store_retains_native_file_and_multirange_reads() {
        let task = datafusion::execution::TaskContext::default();
        let file = task
            .runtime_env()
            .disk_manager
            .create_tmp_file("source-store")
            .unwrap();
        std::fs::write(file.path(), b"0123456789").unwrap();
        let path = Path::from_filesystem_path(file.path()).unwrap();
        let store = local_source_store();
        let result = store.get(&path).await.unwrap();
        assert!(matches!(
            result.payload,
            object_store::GetResultPayload::File(..)
        ));
        assert_eq!(result.bytes().await.unwrap(), "0123456789");
        let result = store
            .get_opts(&path, GetOptions::new().with_range(Some(2..5)))
            .await
            .unwrap();
        assert!(matches!(
            result.payload,
            object_store::GetResultPayload::File(..)
        ));
        assert_eq!(result.bytes().await.unwrap(), "234");
        assert_eq!(
            store.get_ranges(&path, &[0..2, 7..10]).await.unwrap(),
            [Bytes::from_static(b"01"), Bytes::from_static(b"789")]
        );
        let beyond_end = 7..12;
        assert!(store
            .get_ranges(&path, std::slice::from_ref(&beyond_end))
            .await
            .is_err());
    }

    #[test]
    fn strong_etag_uses_if_match() {
        let options = pinned_get_options(&meta(Some("\"strong\""), std::time::SystemTime::now()));
        assert_eq!(options.if_match.as_deref(), Some("\"strong\""));
        assert!(options.if_unmodified_since.is_none());
    }

    #[test]
    fn returned_identity_must_match_even_if_origin_ignores_conditions() {
        let expected = meta(Some("\"v1\""), std::time::SystemTime::now());
        assert!(validate_pinned_response(&expected, &expected).is_ok());
        let mut actual = expected.clone();
        actual.e_tag = Some("\"v2\"".into());
        assert!(validate_pinned_response(&expected, &actual).is_err());
        actual.e_tag = None;
        assert!(validate_pinned_response(&expected, &actual).is_err());
        actual = expected.clone();
        actual.size += 1;
        assert!(validate_pinned_response(&expected, &actual).is_err());
    }

    #[test]
    fn version_response_is_not_replaced_by_matching_etag() {
        let mut expected = meta(Some("\"v1\""), std::time::SystemTime::now());
        expected.version = Some("immutable-version".into());
        let mut actual = expected.clone();
        assert!(validate_pinned_response(&expected, &actual).is_ok());
        actual.version = None;
        assert!(validate_pinned_response(&expected, &actual).is_err());
    }

    #[test]
    fn weak_etag_falls_back_to_modification_time() {
        let options = pinned_get_options(&meta(Some("W/\"weak\""), std::time::SystemTime::now()));
        assert!(options.if_match.is_none());
        assert!(options.if_unmodified_since.is_some());
    }

    #[test]
    fn missing_validators_do_not_send_the_epoch_sentinel() {
        let options = pinned_get_options(&meta(None, std::time::SystemTime::UNIX_EPOCH));
        assert!(options.version.is_none());
        assert!(options.if_match.is_none());
        assert!(options.if_unmodified_since.is_none());
    }

    #[test]
    fn weak_etag_does_not_fall_back_to_the_epoch_sentinel() {
        let options =
            pinned_get_options(&meta(Some("W/\"weak\""), std::time::SystemTime::UNIX_EPOCH));
        assert!(options.if_match.is_none());
        assert!(options.if_unmodified_since.is_none());
    }

    #[tokio::test]
    async fn version_pinned_store_rejects_a_changed_object_for_every_range() {
        let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let location = Path::from("object");
        inner
            .put(&location, Bytes::from_static(b"old contents").into())
            .await
            .expect("seed object");
        let meta = inner.head(&location).await.expect("listed metadata");
        let pinned = version_pinned_store(Arc::clone(&inner), meta);

        let first = pinned
            .get_range(&location, 0..3)
            .await
            .expect("unchanged object satisfies the listing validator");
        assert_eq!(first, Bytes::from_static(b"old"));

        inner
            .put(&location, Bytes::from_static(b"new contents").into())
            .await
            .expect("replace object");
        let error = pinned
            .get_range(&location, 4..8)
            .await
            .expect_err("a later range must not read a different object version");
        assert!(matches!(error, object_store::Error::Precondition { .. }));
    }

    #[tokio::test]
    async fn version_pinned_store_coalesces_get_ranges_without_losing_the_pin() {
        let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let location = Path::from("object");
        inner
            .put(&location, Bytes::from_static(b"old contents").into())
            .await
            .expect("seed object");
        let meta = inner.head(&location).await.expect("listed metadata");
        let pinned = version_pinned_store(Arc::clone(&inner), meta);

        let ranges = pinned
            .get_ranges(&location, &[0..3, 4..8])
            .await
            .expect("coalesced ranges satisfy the listing validator");
        assert_eq!(
            ranges,
            [Bytes::from_static(b"old"), Bytes::from_static(b"cont")]
        );

        inner
            .put(&location, Bytes::from_static(b"new contents").into())
            .await
            .expect("replace object");
        let error = pinned
            .get_ranges(&location, &[0..3, 4..8])
            .await
            .expect_err("coalesced ranges must retain the listing validator");
        assert!(matches!(error, object_store::Error::Precondition { .. }));
    }

    #[tokio::test]
    async fn pinned_store_preserves_head_full_offset_suffix_and_empty_reads() {
        use object_store::GetRange;
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("object");
        store
            .put(&path, Bytes::from_static(b"abcdef").into())
            .await
            .unwrap();
        let meta = store.head(&path).await.unwrap();
        let pinned = version_pinned_store(store.clone(), meta);
        assert_eq!(pinned.head(&path).await.unwrap().size, 6);
        for (range, expected) in [
            (None, "abcdef"),
            (Some(GetRange::Offset(2)), "cdef"),
            (Some(GetRange::Suffix(2)), "ef"),
            (Some(GetRange::Bounded(3..99)), "def"),
        ] {
            let result = pinned
                .get_opts(&path, GetOptions::new().with_range(range))
                .await
                .unwrap();
            assert_eq!(result.bytes().await.unwrap(), expected);
        }
        store.put(&path, Bytes::new().into()).await.unwrap();
        let meta = store.head(&path).await.unwrap();
        let pinned = version_pinned_store(store, meta);
        assert_eq!(pinned.head(&path).await.unwrap().size, 0);
        assert!(pinned
            .get(&path)
            .await
            .unwrap()
            .bytes()
            .await
            .unwrap()
            .is_empty());
    }

    #[tokio::test]
    async fn upstream_buffered_reader_preserves_native_seek_and_pinning() {
        use tokio::io::{AsyncReadExt, AsyncSeekExt};
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let path = Path::from("object");
        store
            .put(&path, Bytes::from_static(b"0123456789").into())
            .await
            .unwrap();
        let meta = store.head(&path).await.unwrap();
        let pinned = version_pinned_store(store.clone(), meta.clone());
        let mut reader = object_store::buffered::BufReader::with_capacity(pinned, &meta, 4);
        let mut bytes = [0; 2];
        reader.read_exact(&mut bytes).await.unwrap();
        assert_eq!(&bytes, b"01");
        reader.seek(std::io::SeekFrom::End(-3)).await.unwrap();
        reader.read_exact(&mut bytes).await.unwrap();
        assert_eq!(&bytes, b"78");
        reader.seek(std::io::SeekFrom::Start(100)).await.unwrap();
        assert_eq!(reader.read(&mut bytes).await.unwrap(), 0);
        store
            .put(&path, Bytes::from_static(b"abcdefghij").into())
            .await
            .unwrap();
        reader.seek(std::io::SeekFrom::Start(0)).await.unwrap();
        assert!(reader.read(&mut bytes).await.is_err());
    }
}
