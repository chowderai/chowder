//! Lazy object-store listing and identity-pinned byte retrieval for remote sources.
//!
//! Listing yields identity metadata; shared Source I/O retrieves bytes on demand, allowing
//! LIMIT to stop both listing and reads. Whole-source and ranged consumers share that authority.
//!
//! Blocking network waits release the GIL. Callers must run on the blob-feeder thread
//! outside any async runtime: these bare `block_on` calls do not check that precondition,
//! and nesting them inside an engine `block_on` panics.

use std::collections::HashMap;
use std::future::Future;
use std::sync::{Arc, Mutex};

use futures::stream::BoxStream;
use futures::StreamExt;
use globset::{GlobBuilder, GlobMatcher};
use object_store::path::Path as OsPath;
use object_store::{ObjectMeta, ObjectStore, ObjectStoreExt};
use percent_encoding::percent_decode_str;
use pyo3::exceptions::{PyStopIteration, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use url::{Position, Url};

use crate::object_store_env::{
    build_object_store_with_probe, is_cloud_anonymous_denial, store_err, DirectoryProbe,
};
use crate::source_io::python::ByteSourceHandle;
use crate::source_io::{io_runtime, ByteSource, ObjectSource};

type MetaStream = BoxStream<'static, object_store::Result<ObjectMeta>>;

/// Capture the calling execution's stop scope, not the lifetime of a reusable
/// source handle. Build the future after detaching: lazy listings may hold their
/// thread-local mutex guard across an await, without sending it between threads.
fn run_io<T: Send, F: Future<Output = PyResult<T>>>(
    py: Python<'_>,
    work: impl FnOnce() -> F + Send,
) -> PyResult<T> {
    let stop = crate::source_stop::current_signal(py)?;
    py.detach(|| {
        io_runtime().block_on(async {
            let work = work();
            if let Some(stop) = stop {
                tokio::select! {
                    biased;
                    _ = stop.cancelled() => Err(crate::query_cancel::PythonCancellation::Programmatic.into_pyerr()),
                    result = work => result,
                }
            } else {
                work.await
            }
        })
    })
}

/// Percent-DECODE a parsed URL path into the raw object key/glob. `Url::parse` percent-encodes
/// reserved characters (a space → `%20`, …); object_store's `Path` then treats a
/// literal `%20` as three characters and re-encodes the `%` (→ `%2520`), so a HEAD/GET of a key
/// with a space 404s. Decoding here hands object_store the RAW key — which its request layer then
/// encodes correctly — AND makes the glob matcher/prefix compare against the raw keys `list` yields
/// (with no metacharacter this is a no-op). A key containing # must arrive as %23: an unescaped # starts a URL fragment.
/// The one place new and is_dir turn a URL into a key.
fn decode_key(encoded_path: &str) -> PyResult<String> {
    percent_decode_str(encoded_path)
        .decode_utf8()
        .map(|k| k.into_owned())
        .map_err(|e| PyValueError::new_err(format!("bad percent-encoding in remote path: {e}")))
}

/// Preserve an existing storage key rather than re-encoding it as a new path
/// component. Path::from escapes `%`/`#` before the HTTP client escapes again.
/// Reject empty interior segments: normalizing `a//b` would read a different object.
fn parse_key(raw: &str) -> PyResult<OsPath> {
    OsPath::parse(raw).map_err(|e| PyValueError::new_err(format!("invalid object key: {e}")))
}

/// The longest literal (wildcard-free) directory prefix of the bucket-relative glob, narrowing
/// `ObjectStore::list`. E.g. `2024/reports/*.pdf` → `2024/reports/`; `*.pdf` → ``.
fn list_prefix(key_glob: &str) -> String {
    let first_meta = key_glob
        .find(['*', '?', '[', '{'])
        .unwrap_or(key_glob.len());
    match key_glob[..first_meta].rfind('/') {
        Some(slash) => key_glob[..=slash].to_string(),
        None => String::new(),
    }
}

/// Parse a remote `glob` into its object store, `scheme://authority`, and RAW (percent-decoded)
/// bucket-relative key. The ONE place a URL becomes a key — `new` (the source) and `is_dir` (the
/// stat) share the parse, the error string, `decode_key`, and the store build.
fn parse_glob(
    glob: &str,
    config: &HashMap<String, String>,
    probe: Option<Arc<DirectoryProbe>>,
) -> PyResult<(Arc<dyn ObjectStore>, String, String)> {
    let (scheme, authority, key) = parse_url(glob)?;
    let store = build_object_store_with_probe(&scheme, &authority, config, probe)?;
    Ok((store, authority, key))
}

fn missing_or_denied(error: &object_store::Error) -> bool {
    if matches!(
        error,
        object_store::Error::NotFound { .. } | object_store::Error::PermissionDenied { .. }
    ) {
        return true;
    }
    // Anonymous HTTP denials retain a typed PermissionDenied cause.
    let mut cause = std::error::Error::source(error);
    while let Some(error) = cause {
        if let Some(error) = error.downcast_ref::<std::io::Error>() {
            if error.kind() == std::io::ErrorKind::PermissionDenied {
                return true;
            }
            // io::Error::source can skip its immediate wrapped error.
            cause = error
                .get_ref()
                .map(|error| error as &(dyn std::error::Error + 'static));
        } else {
            cause = error.source();
        }
    }
    false
}

fn parse_url(glob: &str) -> PyResult<(String, String, String)> {
    let url = Url::parse(glob)
        .map_err(|e| PyValueError::new_err(format!("bad remote glob {glob:?}: {e}")))?;
    let scheme = url.scheme().to_string();
    let authority = url[..Position::BeforePath].to_string();
    let key = decode_key(url.path().trim_start_matches('/'))?;
    Ok((scheme, authority, key))
}

/// How `__next__` produces keys — a wildcard glob (lazy `list` + filter) or a single literal object.
enum Listing {
    /// A wildcard glob: pull a lazy `list` and keep keys the matcher accepts.
    Glob {
        stream: MetaStream,
        matcher: GlobMatcher,
    },
    /// A wildcard-free URI: exactly one object, HEAD'd on the first `__next__` (so it works on plain
    /// HTTP, which has no `list`). `None` once yielded.
    Literal(Option<OsPath>),
}

/// A lazy remote document source over object storage (see module docs).
#[pyclass(name = "RemoteSource", module = "chowder._native")]
pub(crate) struct RemoteSource {
    store: Arc<dyn ObjectStore>,
    /// `Mutex` only to satisfy the pyclass `Sync` bound (`BoxStream` is `Send`, not `Sync`); the
    /// guard is held across `.await` inside `block_on`, which runs on the calling (worker) thread,
    /// so it never crosses threads.
    listing: Mutex<Listing>,
    /// `scheme://authority` (e.g. `s3://docs`) — prepended to each key to form the full URI.
    authority: String,
}

#[pymethods]
impl RemoteSource {
    /// Parse `glob` → build the store (with `config`'s resolved credential keys applied) + the
    /// listing: a paginated `list` under the glob's literal prefix (wildcard pattern), or a one-shot
    /// HEAD target (wildcard-free URI). No network yet — both are driven lazily by `__next__`.
    #[new]
    #[pyo3(signature = (glob, config=None))]
    fn new(glob: String, config: Option<HashMap<String, String>>) -> PyResult<Self> {
        let config = config.unwrap_or_default();
        let (store, authority, key_glob) = parse_glob(&glob, &config, None)?;
        Self::from_parts(&glob, store, authority, &key_glob)
    }

    /// Resolve a cloud directory or literal object and reuse the probe's store for reading.
    #[staticmethod]
    #[pyo3(signature = (glob, config=None))]
    fn discover(
        py: Python<'_>,
        glob: String,
        config: Option<HashMap<String, String>>,
    ) -> PyResult<(Self, bool)> {
        let probe = Arc::new(DirectoryProbe::new());
        let (store, authority, key) =
            parse_glob(&glob, &config.unwrap_or_default(), Some(probe.clone()))?;
        let directory = probe_directory(py, &store, &authority, &glob, &key, &probe, true)?;
        probe.finish();
        let pattern = if directory {
            let key = key.trim_end_matches('/');
            if key.is_empty() {
                "**/*".to_owned()
            } else {
                format!("{key}/**/*")
            }
        } else {
            key
        };
        Ok((
            Self::from_parts(&glob, store, authority, &pattern)?,
            directory,
        ))
    }

    /// Bind an already resolved, concrete URL without interpreting its filename
    /// as a glob. HF owns enumeration, so names containing `[` or `*` are literal.
    #[staticmethod]
    #[pyo3(signature = (url, config=None))]
    fn from_url(url: String, config: Option<HashMap<String, String>>) -> PyResult<Self> {
        let (store, authority, key) = parse_glob(&url, &config.unwrap_or_default(), None)?;
        if key.is_empty() {
            return Err(PyValueError::new_err("remote URL has no object key"));
        }
        Ok(Self {
            store,
            listing: Mutex::new(Listing::Literal(Some(parse_key(&key)?))),
            authority,
        })
    }

    /// Detect a directory by listing its children; bucket roots are always directories.
    ///
    /// Listed children take precedence over an object at the same key. For paths
    /// without a trailing slash, a recorded LIST denial can fall back to HEAD for object-only access.
    #[staticmethod]
    #[pyo3(signature = (glob, config=None))]
    fn is_dir(
        py: Python<'_>,
        glob: String,
        config: Option<HashMap<String, String>>,
    ) -> PyResult<bool> {
        let probe = Arc::new(DirectoryProbe::new());
        let (store, authority, key) =
            parse_glob(&glob, &config.unwrap_or_default(), Some(probe.clone()))?;
        probe_directory(py, &store, &authority, &glob, &key, &probe, false)
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    /// The next object whose key matches the glob →
    /// `(uri, size, etag, version, last_modified_ns)`; `StopIteration` at the end. The full
    /// identity tuple lets native readers pin every range request to the object that was listed.
    /// Pulls `list` lazily, skipping non-matching keys; GETs nothing (the caller fetches on demand).
    // The listing guard is held across `.await`, but `block_on` drives the future on THIS (worker)
    // thread — it never migrates — so the guard never crosses threads (see module docs).
    #[allow(clippy::await_holding_lock)]
    fn __next__(&self, py: Python<'_>) -> PyResult<ListedObject> {
        let next = run_io(py, || async {
            let mut listing = self.listing.lock().expect("remote listing mutex poisoned");
            match &mut *listing {
                Listing::Glob { stream, matcher } => loop {
                    match stream.next().await {
                        Some(Ok(meta)) => {
                            let key = meta.location.as_ref();
                            if matcher.is_match(key) {
                                let uri = format!("{}/{}", self.authority, key);
                                return Ok(Some(listed_object(uri, &meta)));
                            }
                        }
                        Some(Err(e)) => return Err(store_err(e)),
                        None => return Ok(None),
                    }
                },
                Listing::Literal(slot) => match slot.take() {
                    Some(key) => {
                        let meta = self.store.head(&key).await.map_err(store_err)?;
                        let uri = format!("{}/{}", self.authority, key.as_ref());
                        Ok(Some(listed_object(uri, &meta)))
                    }
                    None => Ok(None),
                },
            }
        })?;
        next.ok_or_else(|| PyStopIteration::new_err(()))
    }

    /// Materialize an admitted complete source using its listed identity and
    /// the shared native body validator. No extra HEAD or per-read client.
    fn get_pinned<'py>(
        &self,
        py: Python<'py>,
        listed: ListedObject,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let source = self.object_source(listed)?;
        let bytes = run_io(py, || async { source.read_all().await.map_err(store_err) })?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// Convert an external URL to the raw URI yielded by this source's listing.
    /// Resolve/encode once at the control-plane boundary, never per byte read.
    fn uri_from_url(&self, url: String) -> PyResult<String> {
        let (_, authority, key) = parse_url(&url)?;
        if authority != self.authority {
            return Err(PyValueError::new_err(format!(
                "url {url:?} is not under {:?}",
                self.authority
            )));
        }
        Ok(format!("{authority}/{key}"))
    }

    /// Fresh metadata for one listed/raw URI, reusing this source's client.
    /// Does not advance or lock the listing; independent opens remain concurrent.
    fn head(&self, py: Python<'_>, uri: String) -> PyResult<ListedObject> {
        let path = self.key_path(&uri)?;
        run_io(py, || async {
            let meta = self.store.head(&path).await.map_err(store_err)?;
            Ok(listed_object(uri, &meta))
        })
    }

    /// Retain a native client and immutable identity once, not on every decoder read.
    /// The tuple is exactly one listing result. No HEAD, GET or worker is created.
    fn open_byte_source(&self, listed: ListedObject) -> PyResult<ByteSourceHandle> {
        Ok(ByteSourceHandle::new(ByteSource::Object(
            self.object_source(listed)?,
        )))
    }
}

/// For a reader, defer an unresolved anonymous LIST refusal to the actual directory
/// scan, where credential refresh is enabled again.
fn probe_directory(
    py: Python<'_>,
    store: &Arc<dyn ObjectStore>,
    authority: &str,
    glob: &str,
    key: &str,
    probe: &DirectoryProbe,
    scan_if_denied: bool,
) -> PyResult<bool> {
    let key = key.trim_end_matches('/');
    if key.is_empty() {
        return Ok(true);
    }
    let prefix = parse_key(key)?;
    run_io(py, || async {
        let mut stream = store.list(Some(&prefix));
        let error = match stream.next().await {
            Some(Ok(_)) => return Ok(true),
            None => return Ok(false),
            Some(Err(error)) => error,
        };
        let anonymous = is_cloud_anonymous_denial(&error);
        if !glob.ends_with('/')
            && probe.denied.load(std::sync::atomic::Ordering::Relaxed)
            && (authority.starts_with("s3://") || anonymous)
        {
            match store.head(&prefix).await {
                Ok(_) => return Ok(false),
                // A missing or denied marker must not replace the directory's listing error.
                Err(head) if missing_or_denied(&head) => {}
                Err(head) => return Err(store_err(head)),
            }
        }
        if scan_if_denied && anonymous {
            return Ok(true);
        }
        Err(store_err(error))
    })
}

impl RemoteSource {
    fn from_parts(
        glob: &str,
        store: Arc<dyn ObjectStore>,
        authority: String,
        key_glob: &str,
    ) -> PyResult<Self> {
        if key_glob.is_empty() {
            return Err(PyValueError::new_err(format!(
                "remote glob {glob:?} has no object key/pattern after the bucket"
            )));
        }
        // A wildcard-free URI is one object: HEAD+GET it directly (no `list`, so it works on plain
        // HTTP too). Only a pattern needs `list` + matcher.
        let listing = if key_glob.contains(['*', '?', '[', '{']) {
            // `literal_separator(true)` = local `glob.glob` semantics: `*`/`?` don't cross `/`
            // (so `*.pdf` ≠ `a/b.pdf`), but `**` still spans directories (`2024/**/*.pdf`).
            let matcher = GlobBuilder::new(key_glob)
                .literal_separator(true)
                .build()
                .map_err(|e| PyValueError::new_err(format!("bad glob pattern {key_glob:?}: {e}")))?
                .compile_matcher();
            let prefix = list_prefix(key_glob);
            let prefix = (!prefix.is_empty())
                .then(|| parse_key(&prefix))
                .transpose()?;
            Listing::Glob {
                stream: store.list(prefix.as_ref()),
                matcher,
            }
        } else {
            Listing::Literal(Some(parse_key(key_glob)?))
        };
        Ok(Self {
            store,
            listing: Mutex::new(listing),
            authority,
        })
    }

    fn object_source(&self, listed: ListedObject) -> PyResult<ObjectSource> {
        let (uri, size, etag, version, last_modified_ns) = listed;
        let meta = ObjectMeta {
            location: self.key_path(&uri)?,
            size,
            e_tag: etag,
            version,
            last_modified: (std::time::UNIX_EPOCH
                + std::time::Duration::from_nanos(last_modified_ns.unwrap_or(0)))
            .into(),
        };
        Ok(ObjectSource::new(self.store.clone(), meta))
    }
}

type ListedObject = (String, u64, Option<String>, Option<String>, Option<u64>);

fn listed_object(uri: String, meta: &ObjectMeta) -> ListedObject {
    let last_modified_ns = meta
        .last_modified
        .timestamp_nanos_opt()
        .and_then(|ns| u64::try_from(ns).ok())
        .filter(|&ns| ns != 0);
    (
        uri,
        meta.size,
        meta.e_tag.clone(),
        meta.version.clone(),
        last_modified_ns,
    )
}

impl RemoteSource {
    /// The object_store `Path` for `uri`, which must be under this source's `scheme://authority`.
    /// Shared by metadata lookup and pinned source construction for one bucket-scoping check.
    fn key_path(&self, uri: &str) -> PyResult<OsPath> {
        let key = uri
            .strip_prefix(&self.authority)
            .and_then(|key| key.strip_prefix('/'))
            .ok_or_else(|| {
                PyValueError::new_err(format!("uri {uri:?} is not under {:?}", self.authority))
            })?;
        parse_key(key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_fallback_preserves_transient_errors_and_recognizes_typed_denials() {
        for kind in [
            std::io::ErrorKind::PermissionDenied,
            std::io::ErrorKind::TimedOut,
            std::io::ErrorKind::ConnectionReset,
        ] {
            let error = object_store::Error::Generic {
                store: "S3",
                source: std::io::Error::other(std::io::Error::new(kind, "provider error")).into(),
            };
            assert_eq!(
                missing_or_denied(&error),
                kind == std::io::ErrorKind::PermissionDenied
            );
        }
        for error in [
            object_store::Error::NotFound {
                path: "folder".into(),
                source: "missing".into(),
            },
            object_store::Error::PermissionDenied {
                path: "folder".into(),
                source: "denied".into(),
            },
        ] {
            assert!(missing_or_denied(&error));
        }
    }

    #[test]
    fn decode_key_percent_decodes_reserved_chars() {
        // `Url::parse` encodes a space → `%20`; decoding gives the RAW key so object_store's `Path`
        // encodes it exactly ONCE (a HEAD of `%2520` was the 404 bug this fixes).
        assert_eq!(
            decode_key("reports/sample%20document.pdf").unwrap(),
            "reports/sample document.pdf"
        );
        assert_eq!(decode_key("a%23b/c%2Bd.pdf").unwrap(), "a#b/c+d.pdf");
    }

    #[test]
    fn decode_key_is_noop_without_encoding() {
        assert_eq!(
            decode_key("2024/reports/q3.pdf").unwrap(),
            "2024/reports/q3.pdf"
        );
        assert_eq!(decode_key("dir/**/*.pdf").unwrap(), "dir/**/*.pdf");
    }

    #[test]
    fn source_key_requires_an_exact_authority_boundary() {
        let source = RemoteSource {
            store: Arc::new(object_store::memory::InMemory::new()),
            listing: Mutex::new(Listing::Literal(None)),
            authority: "s3://bucket".into(),
        };
        assert_eq!(source.key_path("s3://bucket/a b").unwrap().as_ref(), "a b");
        assert_eq!(
            source
                .uri_from_url("s3://bucket/a%20b%2520".into())
                .unwrap(),
            "s3://bucket/a b%20"
        );
        assert_eq!(
            source.key_path("s3://bucket/a b%20").unwrap().as_ref(),
            "a b%20"
        );
        assert!(source.uri_from_url("s3://bucket-other/a".into()).is_err());
        assert!(source.key_path("s3://bucket-other/a").is_err());
        assert!(source.key_path("s3://bucket@other/a").is_err());
        assert!(source.key_path("s3://bucket").is_err());
    }
}
