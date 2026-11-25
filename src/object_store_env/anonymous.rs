//! Lazy credential discovery and unsigned reads for GCS and Azure.

use std::error::Error;
use std::fmt;
use std::future::Future;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use futures::stream::{self, BoxStream, StreamExt, TryStreamExt};
use object_store::azure::AzureCredentialProvider;
use object_store::client::{
    HttpClient, HttpConnector, HttpError, HttpErrorKind, HttpRequest, HttpRequestBody,
    HttpResponse, HttpService,
};
use object_store::gcp::GcpCredentialProvider;
use object_store::path::Path;
use object_store::{
    ClientOptions, CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta,
    ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult, RenameOptions, Result,
};
use reqwest::{header::SERVER, Method, StatusCode};
use tokio::sync::OnceCell;

use super::DirectoryProbe;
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

fn google_metadata(response: &HttpResponse) -> bool {
    response
        .headers()
        .get("metadata-flavor")
        .is_some_and(|value| value == "Google")
}

async fn foreign_metadata(
    cloud: Cloud,
    origin: Option<&str>,
    client: &HttpClient,
    response: &HttpResponse,
) -> bool {
    let Some(origin) = origin else { return false };
    // Provider outages and throttling are still failures. Inspect only replies
    // that the wrong service may return for a credential URL it cannot serve.
    if !matches!(
        response.status(),
        StatusCode::BAD_REQUEST
            | StatusCode::UNAUTHORIZED
            | StatusCode::FORBIDDEN
            | StatusCode::NOT_FOUND
    ) {
        return false;
    }
    if google_metadata(response) {
        return matches!(cloud, Cloud::Azure);
    }
    if response
        .headers()
        .get(SERVER)
        .is_some_and(|value| value.as_bytes().eq_ignore_ascii_case(b"EC2ws"))
    {
        return true;
    }

    // A foreign service needn't identify itself on an unrecognized credential
    // URL. Check the same origin using a discovery URL that returns no token.
    let (path, header, value) = match cloud {
        Cloud::Gcs => ("/metadata/versions", "metadata", "true"),
        Cloud::Azure => ("/", "metadata-flavor", "Google"),
    };
    let mut probe = HttpRequest::new(HttpRequestBody::empty());
    *probe.uri_mut() = format!("{origin}{path}")
        .parse()
        .expect("fixed metadata probe URL");
    probe
        .headers_mut()
        .insert(header, value.parse().expect("fixed metadata probe header"));
    let recognized = async {
        let Ok(reply) = client.execute(probe).await else {
            return false;
        };
        if reply.status() != StatusCode::OK {
            return false;
        }
        match cloud {
            Cloud::Gcs => {
                let Ok(body) = reply.into_body().bytes().await else {
                    return false;
                };
                serde_json::from_slice::<serde_json::Value>(&body).is_ok_and(|body| {
                    body["apiVersions"].as_array().is_some_and(|versions| {
                        !versions.is_empty() && versions.iter().all(serde_json::Value::is_string)
                    })
                })
            }
            Cloud::Azure => google_metadata(&reply),
        }
    };
    tokio::time::timeout(Duration::from_secs(1), recognized)
        .await
        .unwrap_or(false)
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
        let origin = match request.uri().host() {
            Some("169.254.169.254") => Some("http://169.254.169.254"),
            Some("metadata.google.internal") => Some("http://metadata.google.internal"),
            _ => None,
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
                        (response.status() == StatusCode::NOT_FOUND && google_metadata(response))
                            || (*default_endpoint
                                && foreign_metadata(Cloud::Gcs, origin, client, response).await)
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
                Ok(response) => {
                    let response = if response.status() == StatusCode::BAD_REQUEST {
                        let (parts, body) = response.into_parts();
                        let bytes = body.bytes().await?;
                        if serde_json::from_slice::<serde_json::Value>(&bytes).is_ok_and(|body| {
                            body["error"] == "invalid_request"
                                && body["error_description"] == "Identity not found"
                        }) {
                            return Err(no_metadata_credentials());
                        }
                        HttpResponse::from_parts(parts, bytes.into())
                    } else {
                        response
                    };
                    if *default_endpoint
                        && foreign_metadata(Cloud::Azure, origin, client, &response).await
                    {
                        return Err(no_metadata_credentials());
                    }
                    return Ok(response);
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
                return Err(HttpError::new(
                    HttpErrorKind::Decode,
                    std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        AnonymousDenied {
                            cloud: *cloud,
                            status: response.status(),
                        },
                    ),
                ));
            }
        }
        Ok(response)
    }
}

#[derive(Debug)]
struct AnonymousDenied {
    cloud: Cloud,
    status: StatusCode,
}

impl fmt::Display for AnonymousDenied {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let help = match self.cloud {
            Cloud::Gcs => "configure Google Cloud Application Default Credentials",
            Cloud::Azure => "configure Azure storage credentials or sign in with `az login`",
        };
        write!(
            f,
            "Anonymous access was denied (HTTP {}). This location may require authentication. To read private data, {help}.",
            self.status,
        )
    }
}

impl Error for AnonymousDenied {}

pub(crate) fn is_cloud_anonymous_denial(error: &object_store::Error) -> bool {
    let mut cause = error.source();
    while let Some(error) = cause {
        if error.is::<AnonymousDenied>() {
            return true;
        }
        // io::Error::source skips the wrapped error if it has no source of its own.
        cause = match error.downcast_ref::<std::io::Error>() {
            Some(error) => error.get_ref().map(|inner| inner as &(dyn Error + 'static)),
            None => error.source(),
        };
    }
    false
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

#[derive(Debug, Clone)]
pub(super) struct SignedCloud {
    pub(super) store: Arc<dyn ObjectStore>,
    pub(super) discovery: Option<Discovery>,
}

impl SignedCloud {
    pub(super) fn new(store: impl ObjectStore, discovery: Option<Discovery>) -> Self {
        Self {
            store: Arc::new(store),
            discovery,
        }
    }

    async fn has_credentials(&self) -> Result<bool> {
        match &self.discovery {
            Some(discovery) => discovery.has_credentials().await,
            None => Ok(true), // The signed builder found an explicit credential source.
        }
    }
}

enum RefreshError {
    NoCredentials,
    Provider(object_store::Error),
}

/// Cache the initial decision. After an unsigned denial, refresh the credential chain
/// once for that operation and retain any newly authenticated store for subsequent reads.
#[derive(Clone)]
pub(super) struct CloudReads {
    signed: SignedCloud,
    unsigned: Arc<dyn ObjectStore>,
    rebuild_signed: Arc<dyn Fn() -> Result<SignedCloud> + Send + Sync>,
    directory_probe: Option<Arc<DirectoryProbe>>,
    signed_reads: Arc<OnceCell<bool>>,
    refreshed: Arc<OnceCell<Arc<dyn ObjectStore>>>,
}

impl CloudReads {
    pub(super) fn new(
        signed: SignedCloud,
        unsigned: impl ObjectStore,
        directory_probe: Option<Arc<DirectoryProbe>>,
        rebuild_signed: impl Fn() -> Result<SignedCloud> + Send + Sync + 'static,
    ) -> Self {
        Self {
            signed,
            unsigned: Arc::new(unsigned),
            rebuild_signed: Arc::new(rebuild_signed),
            directory_probe,
            signed_reads: Arc::new(OnceCell::new()),
            refreshed: Arc::new(OnceCell::new()),
        }
    }

    async fn read_store(&self) -> Result<Arc<dyn ObjectStore>> {
        if let Some(signed) = self.refreshed.get() {
            return Ok(signed.clone());
        }
        let signed = self
            .signed_reads
            .get_or_try_init(|| self.signed.has_credentials())
            .await?;
        Ok(if *signed {
            self.signed.store.clone()
        } else {
            self.unsigned.clone()
        })
    }

    async fn refresh_after_denial(
        &self,
        denial: object_store::Error,
    ) -> Result<&Arc<dyn ObjectStore>> {
        match self
            .refreshed
            .get_or_try_init(|| async {
                let signed = (self.rebuild_signed)().map_err(RefreshError::Provider)?;
                if signed
                    .has_credentials()
                    .await
                    .map_err(RefreshError::Provider)?
                {
                    Ok(signed.store)
                } else {
                    Err(RefreshError::NoCredentials)
                }
            })
            .await
        {
            Ok(signed) => Ok(signed),
            Err(RefreshError::NoCredentials) => Err(denial),
            Err(RefreshError::Provider(error)) => Err(error),
        }
    }

    async fn read<T, F>(&self, operation: impl Fn(Arc<dyn ObjectStore>) -> F) -> Result<T>
    where
        F: Future<Output = Result<T>>,
    {
        match operation(self.read_store().await?).await {
            Err(denial) if is_cloud_anonymous_denial(&denial) => {
                operation(self.refresh_after_denial(denial).await?.clone()).await
            }
            result => result,
        }
    }

    fn list_from(
        &self,
        prefix: Option<Path>,
        offset: Option<Path>,
    ) -> BoxStream<'static, Result<ObjectMeta>> {
        let store = self.clone();
        stream::once(async move {
            let initial = store.read_store().await?;
            let listing = match offset.as_ref() {
                Some(offset) => initial.list_with_offset(prefix.as_ref(), offset),
                None => initial.list(prefix.as_ref()),
            };
            // An object can be public even when listing its container is denied.
            // The literal-object HEAD can refresh if access is denied there too.
            if !Arc::ptr_eq(&initial, &store.unsigned)
                || store
                    .directory_probe
                    .as_ref()
                    .is_some_and(|probe| probe.active.load(Ordering::Relaxed))
            {
                return Ok(listing);
            }
            Ok::<_, object_store::Error>(
                stream::try_unfold(
                    (store, prefix, offset, listing, false),
                    |(store, prefix, offset, mut listing, mut retried)| async move {
                        let item = match listing.next().await {
                            Some(Err(denial)) if !retried && is_cloud_anonymous_denial(&denial) => {
                                let signed = store.refresh_after_denial(denial).await?;
                                // Resume after the last emitted key to avoid duplicating a page.
                                listing = match offset.as_ref() {
                                    Some(offset) => {
                                        signed.list_with_offset(prefix.as_ref(), offset)
                                    }
                                    None => signed.list(prefix.as_ref()),
                                };
                                retried = true;
                                listing.next().await
                            }
                            item => item,
                        };
                        Ok::<_, object_store::Error>(item.transpose()?.map(|item| {
                            let next_offset = (!retried).then(|| item.location.clone());
                            (item, (store, prefix, next_offset, listing, retried))
                        }))
                    },
                )
                .boxed(),
            )
        })
        .try_flatten()
        .boxed()
    }

    fn write_store(&self) -> &Arc<dyn ObjectStore> {
        self.refreshed.get().unwrap_or(&self.signed.store)
    }
}

impl fmt::Debug for CloudReads {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CloudReads")
            .field("signed", &self.signed.store)
            .finish_non_exhaustive()
    }
}

impl fmt::Display for CloudReads {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.signed.store)
    }
}

#[async_trait]
#[deny(clippy::missing_trait_methods)]
impl ObjectStore for CloudReads {
    async fn get_opts(&self, location: &Path, options: GetOptions) -> Result<GetResult> {
        self.read(|store| {
            let options = options.clone();
            async move { store.get_opts(location, options).await }
        })
        .await
    }

    async fn get_ranges(&self, location: &Path, ranges: &[Range<u64>]) -> Result<Vec<Bytes>> {
        self.read(|store| async move { store.get_ranges(location, ranges).await })
            .await
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, Result<ObjectMeta>> {
        self.list_from(prefix.cloned(), None)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, Result<ObjectMeta>> {
        self.list_from(prefix.cloned(), Some(offset.clone()))
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> Result<ListResult> {
        self.read(|store| async move { store.list_with_delimiter(prefix).await })
            .await
    }

    async fn put_opts(
        &self,
        path: &Path,
        payload: PutPayload,
        options: PutOptions,
    ) -> Result<PutResult> {
        self.write_store().put_opts(path, payload, options).await
    }

    async fn put_multipart_opts(
        &self,
        path: &Path,
        options: PutMultipartOptions,
    ) -> Result<Box<dyn MultipartUpload>> {
        self.write_store().put_multipart_opts(path, options).await
    }

    fn delete_stream(
        &self,
        locations: BoxStream<'static, Result<Path>>,
    ) -> BoxStream<'static, Result<Path>> {
        self.write_store().delete_stream(locations)
    }

    async fn copy_opts(&self, from: &Path, to: &Path, options: CopyOptions) -> Result<()> {
        self.write_store().copy_opts(from, to, options).await
    }

    async fn rename_opts(&self, from: &Path, to: &Path, options: RenameOptions) -> Result<()> {
        self.write_store().rename_opts(from, to, options).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::Mutex;

    const GCS_TOKEN: &str = "/computeMetadata/v1/instance/service-accounts/default/token";
    const AZURE_TOKEN: &str = "/metadata/identity/oauth2/token";

    #[derive(Debug, Clone)]
    struct Peer(Arc<Mutex<VecDeque<(&'static str, HttpResponse)>>>);

    #[async_trait]
    impl HttpService for Peer {
        async fn call(&self, request: HttpRequest) -> std::result::Result<HttpResponse, HttpError> {
            let (path, response) = self
                .0
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected request");
            assert_eq!(request.uri().host(), Some("169.254.169.254"));
            assert_eq!(request.uri().path(), path);
            assert_eq!(request.method(), Method::GET);
            if path == "/" {
                assert_eq!(request.headers()["metadata-flavor"], "Google");
                assert!(request.uri().query().is_none());
            }
            if path == "/metadata/versions" {
                assert_eq!(request.headers()["metadata"], "true");
                assert!(request.uri().query().is_none());
            }
            Ok(response)
        }
    }

    fn reply(
        status: u16,
        header: Option<(&'static str, &'static str)>,
        body: &str,
    ) -> HttpResponse {
        let mut reply = HttpResponse::new(body.to_owned().into());
        *reply.status_mut() = StatusCode::from_u16(status).unwrap();
        if let Some((key, value)) = header {
            reply.headers_mut().insert(key, value.parse().unwrap());
        }
        reply
    }

    async fn credential_request(
        cloud: Cloud,
        default_endpoint: bool,
        response: HttpResponse,
        probe: Option<HttpResponse>,
    ) -> std::result::Result<HttpResponse, HttpError> {
        let absences = Arc::new(AtomicUsize::new(0));
        let (path, header, value, probe_path, policy) = match cloud {
            Cloud::Gcs => (
                GCS_TOKEN,
                "metadata-flavor",
                "Google",
                "/metadata/versions",
                CloudConnector::GcsMetadata {
                    absences: absences.clone(),
                    default_endpoint,
                },
            ),
            Cloud::Azure => (
                AZURE_TOKEN,
                "metadata",
                "true",
                "/",
                CloudConnector::AzureMetadata { default_endpoint },
            ),
        };
        let replies = std::iter::once((path, response))
            .chain(probe.map(|response| (probe_path, response)))
            .collect();
        let peer = Peer(Arc::new(Mutex::new(replies)));
        let client = HttpClient::new(peer.clone());
        let service = CloudService {
            inner: client.clone(),
            policy,
            metadata: default_endpoint.then_some(client),
        };
        let mut request = HttpRequest::new(HttpRequestBody::empty());
        *request.uri_mut() = format!("http://169.254.169.254{path}?credential=query")
            .parse()
            .unwrap();
        request.headers_mut().insert(header, value.parse().unwrap());
        let result = service.call(request).await;
        assert!(
            peer.0.lock().unwrap().is_empty(),
            "expected the peer to receive all requests"
        );
        if matches!(cloud, Cloud::Gcs) {
            assert_eq!(
                absences.load(Ordering::Relaxed),
                usize::from(result.is_err())
            );
        }
        result
    }

    fn assert_absent(result: std::result::Result<HttpResponse, HttpError>) {
        let error = result.unwrap_err();
        assert!(error.source().unwrap().is::<NoMetadataCredentials>());
    }

    #[tokio::test]
    async fn ec2_metadata_rejections_allow_both_providers_to_use_unsigned_reads() {
        for cloud in [Cloud::Gcs, Cloud::Azure] {
            for status in [401, 404] {
                let response = reply(status, Some(("server", "EC2ws")), "");
                assert_absent(credential_request(cloud, true, response, None).await);
            }
        }
    }

    #[tokio::test]
    async fn confirms_foreign_azure_and_google_services_with_credential_free_probes() {
        let azure = reply(200, None, r#"{"apiVersions":["2025-04-07"]}"#);
        assert_absent(
            credential_request(Cloud::Gcs, true, reply(400, None, ""), Some(azure)).await,
        );

        let google = reply(200, Some(("metadata-flavor", "Google")), "");
        assert_absent(
            credential_request(Cloud::Azure, true, reply(404, None, ""), Some(google)).await,
        );

        let no_identity = reply(
            400,
            None,
            r#"{"error":"invalid_request","error_description":"Identity not found"}"#,
        );
        assert_absent(credential_request(Cloud::Azure, true, no_identity, None).await);

        let google = reply(403, Some(("metadata-flavor", "Google")), "");
        assert_absent(credential_request(Cloud::Azure, true, google, None).await);
    }

    #[tokio::test]
    async fn preserves_signed_responses_outages_and_explicit_metadata_failures() {
        for cloud in [Cloud::Gcs, Cloud::Azure] {
            let explicit = reply(401, Some(("server", "EC2ws")), "auth");
            let result = credential_request(cloud, false, explicit, None)
                .await
                .unwrap();
            assert_eq!(result.status(), StatusCode::UNAUTHORIZED);

            for status in [200, 429, 503] {
                let result =
                    credential_request(cloud, true, reply(status, None, "original body"), None)
                        .await
                        .unwrap();
                assert_eq!(result.status().as_u16(), status);
                assert_eq!(result.into_body().bytes().await.unwrap(), "original body");
            }

            let unknown = reply(200, None, r#"{"unrelated":"response"}"#);
            let result = credential_request(
                cloud,
                true,
                reply(404, None, "original failure"),
                Some(unknown),
            )
            .await
            .unwrap();
            assert_eq!(result.status(), StatusCode::NOT_FOUND);
            assert_eq!(
                result.into_body().bytes().await.unwrap(),
                "original failure"
            );
        }
    }
}
