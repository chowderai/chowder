//! Shared object-store construction for native readers.
//!
//! Resolve scheme and authority once, applying explicit per-build credentials over
//! `from_env()`. This keeps reader credentials, schemes and HTTP policy aligned without
//! mutating process-global environment variables.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use datafusion::common::{internal_datafusion_err, Result as DFResult};
use datafusion::execution::object_store::{DefaultObjectStoreRegistry, ObjectStoreRegistry};
use object_store::azure::{AzureConfigKey, MicrosoftAzureBuilder};
use object_store::gcp::{GoogleCloudStorageBuilder, GoogleConfigKey};
use object_store::{ObjectStore, RetryConfig};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::PyErr;
use url::{Position, Url};

mod anonymous;
mod s3;

pub(crate) use anonymous::is_cloud_anonymous_denial;
use anonymous::{Cloud, CloudConnector, CloudReads, Discovery, SignedCloud};

fn enabled(value: Option<String>) -> bool {
    value.is_some_and(|value| {
        matches!(
            value.to_ascii_lowercase().as_str(),
            "true" | "1" | "on" | "yes" | "y"
        )
    })
}

fn gcs_adc_exists() -> object_store::Result<bool> {
    let (home, relative) = if cfg!(windows) {
        ("APPDATA", "gcloud/application_default_credentials.json")
    } else {
        (
            "HOME",
            ".config/gcloud/application_default_credentials.json",
        )
    };
    let Some(home) = std::env::var_os(home) else {
        return Ok(false);
    };
    std::path::Path::new(&home)
        .join(relative)
        .try_exists()
        .map_err(|error| object_store::Error::Generic {
            store: "GCS",
            source: format!(
                "could not check for Google Cloud Application Default Credentials: {error}"
            )
            .into(),
        })
}

fn gcs_signed(builder: GoogleCloudStorageBuilder) -> object_store::Result<SignedCloud> {
    let explicit = [
        GoogleConfigKey::ServiceAccount,
        GoogleConfigKey::ServiceAccountKey,
        GoogleConfigKey::ApplicationCredentials,
    ]
    .iter()
    .any(|key| builder.get_config_value(key).is_some())
        || gcs_adc_exists()?;
    if explicit {
        return Ok(SignedCloud::new(builder.build()?, None));
    }
    let absences = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let default_endpoint = ["GCE_METADATA_HOST", "GCE_METADATA_ROOT", "GCE_METADATA_IP"]
        .iter()
        .all(|key| std::env::var_os(key).is_none());
    let signed = builder
        .with_http_connector(CloudConnector::GcsMetadata {
            absences: absences.clone(),
            default_endpoint,
        })
        .build()?;
    let discovery = Discovery::Gcs(signed.credentials().clone(), absences);
    Ok(SignedCloud::new(signed, Some(discovery)))
}

fn azure_signed(mut builder: MicrosoftAzureBuilder) -> object_store::Result<SignedCloud> {
    let explicit = [
        AzureConfigKey::Token,
        AzureConfigKey::AccessKey,
        AzureConfigKey::SasKey,
        AzureConfigKey::ClientId,
        AzureConfigKey::ClientSecret,
        AzureConfigKey::AuthorityId,
        AzureConfigKey::FederatedTokenFile,
        AzureConfigKey::ObjectId,
        AzureConfigKey::MsiResourceId,
        AzureConfigKey::FabricTokenServiceUrl,
        AzureConfigKey::FabricWorkloadHost,
        AzureConfigKey::FabricSessionToken,
        AzureConfigKey::FabricClusterIdentifier,
    ]
    .iter()
    .any(|key| builder.get_config_value(key).is_some())
        || enabled(builder.get_config_value(&AzureConfigKey::UseEmulator))
        || std::env::var_os("IDENTITY_HEADER").is_some();
    if explicit {
        return Ok(SignedCloud::new(builder.build()?, None));
    }
    let cli = enabled(builder.get_config_value(&AzureConfigKey::UseAzureCli));
    if !cli {
        let default_endpoint = builder
            .get_config_value(&AzureConfigKey::MsiEndpoint)
            .is_none();
        builder = builder.with_http_connector(CloudConnector::AzureMetadata { default_endpoint });
    }
    let signed = builder.build()?;
    let discovery = if cli {
        Discovery::AzureCli(signed.credentials().clone())
    } else {
        Discovery::Azure(signed.credentials().clone())
    };
    Ok(SignedCloud::new(signed, Some(discovery)))
}

/// Azure ABFS URLs carry the container in the username. DataFusion's default registry
/// ignores userinfo, which would route multiple containers on one account to the same store.
#[derive(Default)]
pub(crate) struct SourceStoreRegistry {
    default: DefaultObjectStoreRegistry,
    azure: RwLock<HashMap<String, Arc<dyn ObjectStore>>>,
}

impl std::fmt::Debug for SourceStoreRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SourceStoreRegistry")
            .finish_non_exhaustive()
    }
}

pub(crate) fn is_azure_scheme(scheme: &str) -> bool {
    matches!(scheme, "az" | "azure" | "abfs" | "abfss" | "adl")
}

fn azure_container_authority(url: &Url) -> Option<&str> {
    (is_azure_scheme(url.scheme()) && !url.username().is_empty())
        .then(|| &url[..Position::BeforePath])
}

impl ObjectStoreRegistry for SourceStoreRegistry {
    fn register_store(
        &self,
        url: &Url,
        store: Arc<dyn ObjectStore>,
    ) -> Option<Arc<dyn ObjectStore>> {
        match azure_container_authority(url) {
            Some(authority) => self
                .azure
                .write()
                .unwrap()
                .insert(authority.to_owned(), store),
            None => self.default.register_store(url, store),
        }
    }

    fn deregister_store(&self, url: &Url) -> DFResult<Arc<dyn ObjectStore>> {
        match azure_container_authority(url) {
            Some(authority) => self
                .azure
                .write()
                .unwrap()
                .remove(authority)
                .ok_or_else(|| {
                    internal_datafusion_err!("No suitable object store found for {authority}")
                }),
            None => self.default.deregister_store(url),
        }
    }

    fn get_store(&self, url: &Url) -> DFResult<Arc<dyn ObjectStore>> {
        match azure_container_authority(url) {
            Some(authority) => self
                .azure
                .read()
                .unwrap()
                .get(authority)
                .cloned()
                .ok_or_else(|| {
                    internal_datafusion_err!("No suitable object store found for {authority}")
                }),
            None => self.default.get_store(url),
        }
    }
}

/// Map an object_store error — a build failure (credential/config) or a runtime
/// `list`/`get`/`head`/range — to Python `OSError` (`PyIOError`).
///
/// The exception CLASS is this seam's contract, not a detail: `RemoteSource` backs Python file
/// objects (`_ObjectStoreReader`) and blob feeds whose per-file resilience boundaries catch
/// `OSError` — the documented skip-a-bad-file-with-a-warning policy, matching what local files and
/// `hf://` (requests/fsspec, whose errors subclass `OSError`) naturally raise. Mapping to any other
/// class silently voids every one of those guards: the error escapes the per-file `except OSError`
/// and aborts (or, pre-C1, hung) the whole query while the identical local failure is skipped.
/// Listing and store-build failures still fail LOUD — no per-file guard wraps construction or the
/// lister, so those abort the query as they should. One class, one seam, decided here once.
pub(crate) fn store_err(e: object_store::Error) -> PyErr {
    PyIOError::new_err(format!("object-store: {e}"))
}

/// Retry transient failures up to three times within a bounded window.
/// The budget exceeds object_store's default 30-second request timeout so a
/// single timeout does not exhaust it before retries can run.
fn interactive_retry() -> RetryConfig {
    RetryConfig {
        max_retries: 3,
        retry_timeout: Duration::from_secs(2 * 60),
        ..Default::default()
    }
}

/// Build a store for `scheme://authority` from `from_env()` (AWS_*/IAM, GOOGLE_*/ADC, AZURE_*; http
/// derives `allow_http` from the scheme), with `config` (resolved credential config keys) applied on
/// top. No network — `from_env`/`with_config` read settings and `build` constructs the client.
pub(crate) fn build_object_store(
    scheme: &str,
    authority: &str,
    config: &HashMap<String, String>,
) -> Result<Arc<dyn ObjectStore>, PyErr> {
    build_object_store_with_probe(scheme, authority, config, None)
}

/// Track the optional directory probe before handing the store to a reader.
pub(crate) struct DirectoryProbe {
    pub(crate) denied: Arc<AtomicBool>,
    active: AtomicBool,
}

impl DirectoryProbe {
    pub(crate) fn new() -> Self {
        Self {
            denied: Arc::new(AtomicBool::new(false)),
            active: AtomicBool::new(true),
        }
    }

    pub(crate) fn finish(&self) {
        self.active.store(false, Ordering::Relaxed);
    }
}

/// Record listing denials eligible for the directory probe’s literal-object fallback.
pub(crate) fn build_object_store_with_probe(
    scheme: &str,
    authority: &str,
    config: &HashMap<String, String>,
    probe: Option<Arc<DirectoryProbe>>,
) -> Result<Arc<dyn ObjectStore>, PyErr> {
    use object_store::aws::{AmazonS3Builder, AmazonS3ConfigKey};
    use object_store::http::HttpBuilder;
    macro_rules! cloud_builder_factory {
        ($b:ty, $k:ty) => {{
            let authority = authority.to_owned();
            let options = config
                .iter()
                .map(|(key, value)| {
                    key.parse::<$k>()
                        .map(|key| (key, value.clone()))
                        .map_err(|error| {
                            PyValueError::new_err(format!(
                                "object-store config key {key:?}: {error}"
                            ))
                        })
                })
                .collect::<Result<Vec<_>, _>>()?;
            move || {
                let mut builder = <$b>::from_env()
                    .with_url(&authority)
                    .with_http_connector(crate::source_io::SourceConnector)
                    .with_retry(interactive_retry());
                for (key, value) in &options {
                    builder = builder.with_config(*key, value.as_str());
                }
                builder
            }
        }};
    }
    let denied = probe.as_ref().map(|probe| probe.denied.clone());
    Ok(match scheme {
        "s3" => {
            let mut builder = AmazonS3Builder::from_env()
                .with_url(authority)
                .with_http_connector(crate::source_io::SourceConnector)
                .with_retry(interactive_retry());
            for (key, value) in config {
                if key.starts_with("chowder_s3_") {
                    continue;
                }
                let key = key
                    .parse::<AmazonS3ConfigKey>()
                    .map_err(|error| PyValueError::new_err(format!("S3 config key: {error}")))?;
                builder = builder.with_config(key, value);
            }
            let anonymous = if enabled(builder.get_config_value(&AmazonS3ConfigKey::SkipSignature))
            {
                use object_store::{aws::AwsCredential, StaticCredentialProvider};
                let region = builder
                    .get_config_value(&AmazonS3ConfigKey::Region)
                    .unwrap_or_else(|| "us-east-1".into());
                let custom_endpoint = builder
                    .get_config_value(&AmazonS3ConfigKey::Endpoint)
                    .is_some()
                    || builder
                        .get_config_value(&AmazonS3ConfigKey::S3Endpoint)
                        .is_some();
                // Ignore even partial/stale environment credentials when signing is disabled.
                builder = builder.with_credentials(Arc::new(StaticCredentialProvider::new(
                    AwsCredential {
                        key_id: String::new(),
                        secret_key: String::new(),
                        token: None,
                    },
                )));
                Some(s3::AnonymousS3Policy {
                    bucket: authority.trim_start_matches("s3://").to_owned(),
                    initial_region: region,
                    discover_region: !custom_endpoint,
                    forced: config.get("chowder_s3_anonymous").map(String::as_str)
                        != Some("fallback"),
                    reader: config
                        .get("chowder_s3_reader")
                        .cloned()
                        .unwrap_or_else(|| "S3 source".into()),
                })
            } else {
                None
            };
            let current_object = anonymous.is_some();
            if current_object || denied.is_some() {
                builder = builder.with_http_connector(s3::S3Connector {
                    anonymous,
                    probe: denied,
                });
            }
            let store: Arc<dyn ObjectStore> = Arc::new(builder.build().map_err(store_err)?);
            if current_object {
                crate::object_version::current_object_store(store)
            } else {
                store
            }
        }
        "gs" => {
            let configure = cloud_builder_factory!(GoogleCloudStorageBuilder, GoogleConfigKey);
            let builder = configure();
            let unsigned = CloudConnector::Unsigned(Cloud::Gcs, denied);
            if enabled(builder.get_config_value(&GoogleConfigKey::SkipSignature)) {
                return Ok(Arc::new(
                    builder
                        .with_http_connector(unsigned)
                        .build()
                        .map_err(store_err)?,
                ));
            }
            let signed = gcs_signed(builder.clone()).map_err(store_err)?;
            if signed.discovery.is_none() {
                return Ok(signed.store);
            }
            let unsigned = builder
                .with_skip_signature(true)
                .with_http_connector(unsigned)
                .build()
                .map_err(store_err)?;
            Arc::new(CloudReads::new(signed, unsigned, probe, move || {
                gcs_signed(configure())
            }))
        }
        // Mirror engine/_backends._AZURE_SCHEMES so every routed Azure spelling is accepted.
        scheme if is_azure_scheme(scheme) => {
            let configure = cloud_builder_factory!(MicrosoftAzureBuilder, AzureConfigKey);
            let builder = configure();
            let unsigned = CloudConnector::Unsigned(Cloud::Azure, denied);
            if enabled(builder.get_config_value(&AzureConfigKey::SkipSignature)) {
                return Ok(Arc::new(
                    builder
                        .with_http_connector(unsigned)
                        .build()
                        .map_err(store_err)?,
                ));
            }
            let signed = azure_signed(builder.clone()).map_err(store_err)?;
            if signed.discovery.is_none() {
                return Ok(signed.store);
            }
            let unsigned = builder
                .with_skip_signature(true)
                .with_http_connector(unsigned)
                .build()
                .map_err(store_err)?;
            Arc::new(CloudReads::new(signed, unsigned, probe, move || {
                azure_signed(configure())
            }))
        }
        "http" | "https" => {
            // object_store is https-only by default; a plain-http endpoint (MinIO, an internal
            // mirror) needs allow_http. The cloud builders read this from the env chain
            // (AWS_ALLOW_HTTP, …); the HTTP store has no env, so derive it from the scheme.
            let mut opts = object_store::ClientOptions::new().with_allow_http(scheme == "http");
            // Apply HTTP bearer credentials through config, without environment mutation.
            // The authority-scoped store sends them only to that host.
            if let Some(token) = config.get("bearer_token") {
                use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION};
                let mut value = HeaderValue::from_str(&format!("Bearer {token}"))
                    .map_err(|e| PyValueError::new_err(format!("invalid bearer token: {e}")))?;
                value.set_sensitive(true); // keep the token out of logs/debug
                let mut headers = HeaderMap::new();
                headers.insert(AUTHORIZATION, value);
                opts = opts.with_default_headers(headers);
            }
            Arc::new(
                HttpBuilder::new()
                    .with_url(authority)
                    .with_http_connector(crate::source_io::SourceConnector)
                    .with_client_options(opts)
                    .with_retry(interactive_retry())
                    .build()
                    .map_err(store_err)?,
            )
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unsupported scheme {other:?} (expected s3/gs/az/abfs[s]/http(s))"
            )))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_window_allows_retries_after_the_default_request_timeout() {
        let retry = interactive_retry();
        assert_eq!(retry.max_retries, 3);
        assert_eq!(retry.retry_timeout, Duration::from_secs(120));
        assert!(retry.retry_timeout > Duration::from_secs(30));
    }
}
