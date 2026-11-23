//! Shared object-store construction for native readers.
//!
//! Resolve scheme and authority once, applying explicit per-build credentials over
//! `from_env()`. This keeps reader credentials, schemes and HTTP policy aligned without
//! mutating process-global environment variables.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use object_store::{ObjectStore, RetryConfig};
use pyo3::exceptions::{PyIOError, PyValueError};
use pyo3::PyErr;

mod s3;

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

/// Retry policy for Chowder's interactive engine: three retries within a bounded window.
/// The retry window must exceed object_store's 30-second
/// default whole-request timeout; otherwise one timed-out attempt exhausts a 30-second retry budget
/// before the configured retries can happen. This is for genuine TRANSIENT failures (S3 `503
/// SlowDown` throttling, timeouts, etc.); a missing-credentials read does NOT reach here —
/// credentials are resolved eagerly up front (`engine/_backends._resolve_remote_config`,
/// botocore's full chain). A true no-creds case explicitly disables signing, so the store
/// never performs a second IMDS probe.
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

/// A directory probe can distinguish a denied S3 LIST from other failures without parsing
/// object_store's private retry-error strings or modifying signed request/response semantics.
pub(crate) fn build_object_store_with_probe(
    scheme: &str,
    authority: &str,
    config: &HashMap<String, String>,
    denied: Option<Arc<std::sync::atomic::AtomicBool>>,
) -> Result<Arc<dyn ObjectStore>, PyErr> {
    use object_store::aws::{AmazonS3Builder, AmazonS3ConfigKey};
    use object_store::azure::{AzureConfigKey, MicrosoftAzureBuilder};
    use object_store::gcp::{GoogleCloudStorageBuilder, GoogleConfigKey};
    use object_store::http::HttpBuilder;
    // Google/Azure share builder setup; S3 additionally configures anonymous reads below.
    macro_rules! from_env_store {
        ($b:ty, $k:ty) => {{
            let mut builder = <$b>::from_env()
                .with_url(authority)
                .with_http_connector(crate::source_io::SourceConnector)
                .with_retry(interactive_retry());
            for (key, value) in config {
                let parsed = key.parse::<$k>().map_err(|e| {
                    PyValueError::new_err(format!("object-store config key {key:?}: {e}"))
                })?;
                builder = builder.with_config(parsed, value.as_str());
            }
            Arc::new(builder.build().map_err(store_err)?)
        }};
    }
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
            let anonymous = if builder
                .get_config_value(&AmazonS3ConfigKey::SkipSignature)
                .as_deref()
                .is_some_and(|value| {
                    matches!(
                        value.to_ascii_lowercase().as_str(),
                        "true" | "1" | "on" | "yes" | "y"
                    )
                }) {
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
        "gs" => from_env_store!(GoogleCloudStorageBuilder, GoogleConfigKey),
        // Mirror engine/_backends._AZURE_SCHEMES so every routed Azure spelling is accepted.
        "az" | "abfs" | "abfss" | "adl" | "azure" => {
            from_env_store!(MicrosoftAzureBuilder, AzureConfigKey)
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
