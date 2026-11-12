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
/// botocore's full chain) and a true no-creds case fails fast in Python before the store is ever
/// built, so there is no IMDS probe.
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
    use object_store::aws::{AmazonS3Builder, AmazonS3ConfigKey};
    use object_store::azure::{AzureConfigKey, MicrosoftAzureBuilder};
    use object_store::gcp::{GoogleCloudStorageBuilder, GoogleConfigKey};
    use object_store::http::HttpBuilder;
    // s3/gs/az share `from_env().with_url().with_retry()` + applying `config` via their own
    // `ConfigKey` — only the builder/key types differ.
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
        "s3" => from_env_store!(AmazonS3Builder, AmazonS3ConfigKey),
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
