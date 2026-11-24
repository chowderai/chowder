//! Lazy credential discovery and unsigned reads for GCS and Azure.

use std::error::Error;
use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::{self, BoxStream, StreamExt, TryStreamExt};
use object_store::azure::AzureCredentialProvider;
use object_store::client::{
    HttpClient, HttpConnector, HttpError, HttpErrorKind, HttpRequest, HttpResponse, HttpService,
};
use object_store::gcp::GcpCredentialProvider;
use object_store::path::Path;
use object_store::{
    ClientOptions, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result,
};
use reqwest::{Method, StatusCode};
use tokio::sync::OnceCell;

use crate::source_io::SourceConnector;

#[derive(Debug, Clone, Copy)]
pub(super) enum Cloud {
    Gcs,
    Azure,
}

#[derive(Debug, Clone)]
pub(super) enum CloudConnector {
    GcsMetadata {
        absences: Arc<AtomicUsize>,
        default_endpoint: bool,
    },
    AzureMetadata {
        default_endpoint: bool,
    },
    Unsigned(Cloud, Option<Arc<AtomicBool>>),
}

impl HttpConnector for CloudConnector {
    fn connect(&self, options: &ClientOptions) -> Result<HttpClient> {
        let direct = match self {
            Self::GcsMetadata {
                default_endpoint, ..
            }
            | Self::AzureMetadata { default_endpoint } => *default_endpoint,
            Self::Unsigned(..) => false,
        };
        // The default metadata service is link-local. Keep its traffic off the
        // storage proxy and bound the time spent connecting on machines outside the cloud.
        let metadata = if direct {
            let client = reqwest::Client::builder()
                .no_proxy()
                .redirect(reqwest::redirect::Policy::none())
                .connect_timeout(Duration::from_secs(1))
                .timeout(Duration::from_secs(30))
                .build()
                .map_err(|error| object_store::Error::Generic {
                    store: "cloud metadata",
                    source: Box::new(error),
                })?;
            Some(HttpClient::new(client))
        } else {
            None
        };
        Ok(HttpClient::new(CloudService {
            inner: SourceConnector.connect(options)?,
            policy: self.clone(),
            metadata,
        }))
    }
}

#[derive(Debug)]
struct CloudService {
    inner: HttpClient,
    policy: CloudConnector,
    metadata: Option<HttpClient>,
}

#[derive(Debug)]
struct NoMetadataCredentials;

impl fmt::Display for NoMetadataCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("no credentials were available from the metadata service")
    }
}

impl Error for NoMetadataCredentials {}

fn no_metadata_credentials() -> HttpError {
    HttpError::new(HttpErrorKind::Decode, NoMetadataCredentials)
}

fn metadata_unreachable(error: &HttpError) -> bool {
    error.kind() == HttpErrorKind::Connect
        || error
            .source()
            .and_then(|cause| cause.downcast_ref::<reqwest::Error>())
            .is_some_and(reqwest::Error::is_connect)
}

#[async_trait]
impl HttpService for CloudService {
    async fn call(&self, request: HttpRequest) -> std::result::Result<HttpResponse, HttpError> {
        let read = matches!(*request.method(), Method::GET | Method::HEAD);
        let list = request.uri().query().is_some_and(|query| {
            url::form_urlencoded::parse(query.as_bytes()).any(|(key, value)| {
                matches!((&*key, &*value), ("comp", "list") | ("list-type", "2"))
            })
        });
        let gcs_metadata = request.headers().contains_key("metadata-flavor");
        let azure_metadata = request.headers().contains_key("metadata");
        let client = if gcs_metadata || azure_metadata {
            self.metadata.as_ref().unwrap_or(&self.inner)
        } else {
            &self.inner
        };
        let result = client.execute(request).await;
        match &self.policy {
            CloudConnector::GcsMetadata {
                absences,
                default_endpoint,
            } if gcs_metadata => {
                let absent = match &result {
                    Err(error) => *default_endpoint && metadata_unreachable(error),
                    Ok(response) => {
                        response.status() == StatusCode::NOT_FOUND
                            && response
                                .headers()
                                .get("metadata-flavor")
                                .is_some_and(|v| v == "Google")
                    }
                };
                if absent {
                    absences.fetch_add(1, Ordering::Relaxed);
                    return Err(no_metadata_credentials());
                }
            }
            CloudConnector::AzureMetadata { default_endpoint } if azure_metadata => match result {
                Err(ref error) if *default_endpoint && metadata_unreachable(error) => {
                    return Err(no_metadata_credentials())
                }
                Ok(response) if response.status() == StatusCode::BAD_REQUEST => {
                    let (parts, body) = response.into_parts();
                    let bytes = body.bytes().await?;
                    if serde_json::from_slice::<serde_json::Value>(&bytes).is_ok_and(|body| {
                        body["error"] == "invalid_request"
                            && body["error_description"] == "Identity not found"
                    }) {
                        return Err(no_metadata_credentials());
                    }
                    return Ok(HttpResponse::from_parts(parts, bytes.into()));
                }
                _ => {}
            },
            _ => {}
        }

        let response = result?;
        if let CloudConnector::Unsigned(cloud, denied) = &self.policy {
            let code = response.headers().get("x-ms-error-code");
            let protected = matches!(
                response.status(),
                StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN
            ) || (matches!(cloud, Cloud::Azure)
                && code.is_some_and(|code| {
                    code == "PublicAccessNotPermitted"
                        || (response.status() == StatusCode::NOT_FOUND
                            && code == "ResourceNotFound")
                }));
            if read && protected {
                if let Some(denied) = denied.as_ref().filter(|_| list) {
                    denied.store(true, Ordering::Relaxed);
                }
                let help = match cloud {
                    Cloud::Gcs => "configure Google Cloud Application Default Credentials",
                    Cloud::Azure => {
                        "configure Azure storage credentials or sign in with `az login`"
                    }
                };
                let message = format!(
                    "Anonymous access was denied (HTTP {}). This location may require authentication. To read private data, {help}.",
                    response.status(),
                );
                return Err(HttpError::new(
                    HttpErrorKind::Decode,
                    std::io::Error::new(std::io::ErrorKind::PermissionDenied, message),
                ));
            }
        }
        Ok(response)
    }
}

#[derive(Debug, Clone)]
pub(super) enum Discovery {
    Gcs(GcpCredentialProvider, Arc<AtomicUsize>),
    Azure(AzureCredentialProvider),
    AzureCli(AzureCredentialProvider),
}

impl Discovery {
    async fn has_credentials(&self) -> Result<bool> {
        let result = match self {
            Self::Gcs(provider, absences) => {
                absences.store(0, Ordering::Relaxed);
                provider.get_credential().await.map(|_| ())
            }
            Self::Azure(provider) | Self::AzureCli(provider) => {
                provider.get_credential().await.map(|_| ())
            }
        };
        let Err(error) = result else { return Ok(true) };
        let mut cause = error.source();
        while let Some(source) = cause {
            if source.is::<NoMetadataCredentials>() {
                // ObjectStore retries GCS discovery at a second address. Both
                // addresses must report absence before we can use unsigned reads.
                return match self {
                    Self::Gcs(_, absences) if absences.load(Ordering::Relaxed) < 2 => {
                        Err(object_store::Error::Generic {
                            store: "GCS",
                            source: format!("GCS metadata credential discovery failed at one of its two endpoints: {error}").into(),
                        })
                    }
                    _ => Ok(false),
                };
            }
            if matches!(self, Self::AzureCli(_))
                && source
                    .to_string()
                    .lines()
                    .any(|line| line.ends_with("ERROR: Please run 'az login' to setup account."))
            {
                return Ok(false);
            }
            cause = source.source();
        }
        Err(error)
    }
}

/// Resolve once per store, on the first read. Explicit credentials and writes use the
/// original signed store. A successful discovery decision lasts for the life of the store.
#[derive(Debug, Clone)]
pub(super) struct CloudReads {
    signed: Arc<dyn ObjectStore>,
    unsigned: Arc<dyn ObjectStore>,
    discovery: Discovery,
    signed_reads: Arc<OnceCell<bool>>,
}

impl CloudReads {
    pub(super) fn new(
        signed: impl ObjectStore,
        unsigned: impl ObjectStore,
        discovery: Discovery,
    ) -> Self {
        Self {
            signed: Arc::new(signed),
            unsigned: Arc::new(unsigned),
            discovery,
            signed_reads: Arc::new(OnceCell::new()),
        }
    }

    async fn read_store(&self) -> Result<&Arc<dyn ObjectStore>> {
        let signed = self
            .signed_reads
            .get_or_try_init(|| self.discovery.has_credentials())
            .await?;
        Ok(if *signed {
            &self.signed
        } else {
            &self.unsigned
        })
    }
}

impl fmt::Display for CloudReads {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.signed)
    }
}

#[async_trait]
#[deny(clippy::missing_trait_methods)]
impl ObjectStore for CloudReads {
    async fn get_opts(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
        self.read_store().await?.get_opts(location, options).await
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
        self.read_store().await?.get_ranges(location, ranges).await
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        let prefix = prefix.cloned();
        let store = self.clone();
        stream::once(async move {
            store
                .read_store()
                .await
                .map(|inner| inner.list(prefix.as_ref()))
        })
        .try_flatten()
        .boxed()
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, Result<ObjectMeta>> {
        let prefix = prefix.cloned();
        let offset = offset.clone();
        let store = self.clone();
        stream::once(async move {
            store
                .read_store()
                .await
                .map(|inner| inner.list_with_offset(prefix.as_ref(), &offset))
        })
        .try_flatten()
        .boxed()
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
        self.read_store().await?.list_with_delimiter(prefix).await
    }

    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> Result<PutResult> {
        self.signed.put_opts(path, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        options: PutMultipartOptions,
    ) -> Result<Box<dyn MultipartUpload>> {
        self.signed.put_multipart_opts(path, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        self.signed.delete_stream(locations)
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> Result<()> {
        self.signed.copy_opts(from, to, options).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> Result<()> {
        self.signed.rename_opts(from, to, options).await
    }
}
