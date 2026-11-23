//! Anonymous S3 reads retain upstream signing, retries, and source range validation.
//! Only unsigned GET/HEAD requests may change regional endpoints, once per operation.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use async_trait::async_trait;
use object_store::client::{
    HttpClient, HttpConnector, HttpError, HttpErrorKind, HttpRequest, HttpRequestBody,
    HttpResponse, HttpService,
};
use object_store::ClientOptions;
use reqwest::{header::AUTHORIZATION, Method, StatusCode};
use url::Url;

type RegionKey = (String, String);
static REGIONS: OnceLock<Mutex<HashMap<RegionKey, String>>> = OnceLock::new();

fn listing_request(request: &HttpRequest) -> bool {
    request.method() == Method::GET
        && request.uri().query().is_some_and(|query| {
            url::form_urlencoded::parse(query.as_bytes())
                .any(|(key, value)| key == "list-type" && value == "2")
        })
}

/// One transport boundary for S3-only response policy. Signed requests retain the
/// upstream client; unsigned reads additionally use the optional anonymous policy.
#[derive(Debug, Clone)]
pub(super) struct S3Connector {
    pub anonymous: Option<AnonymousS3Policy>,
    pub probe: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

impl HttpConnector for S3Connector {
    fn connect(&self, options: &ClientOptions) -> object_store::Result<HttpClient> {
        Ok(HttpClient::new(S3Service {
            inner: crate::source_io::SourceConnector.connect(options)?,
            anonymous: self.anonymous.clone(),
            probe: self.probe.clone(),
        }))
    }
}

#[derive(Debug)]
struct S3Service {
    inner: HttpClient,
    anonymous: Option<AnonymousS3Policy>,
    probe: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

#[derive(Debug, Clone)]
pub(super) struct AnonymousS3Policy {
    pub bucket: String,
    pub initial_region: String,
    pub discover_region: bool,
    pub forced: bool,
    pub reader: String,
}

impl AnonymousS3Policy {
    fn key(&self) -> RegionKey {
        (self.bucket.clone(), self.initial_region.clone())
    }

    fn region(&self) -> Option<String> {
        self.discover_region
            .then(|| {
                REGIONS
                    .get_or_init(Default::default)
                    .lock()
                    .unwrap()
                    .get(&self.key())
                    .cloned()
            })
            .flatten()
    }

    fn remember(&self, region: &str) {
        let mut regions = REGIONS.get_or_init(Default::default).lock().unwrap();
        // Bound process-wide addressing metadata; no credentials or negative results are cached.
        if regions.len() >= 256 {
            regions.clear();
        }
        regions.insert(self.key(), region.to_owned());
    }

    fn denied(&self) -> HttpError {
        let reason = if self.forced {
            "AWS_SKIP_SIGNATURE=true forced anonymous access"
        } else {
            "No AWS credentials found, so Chowder tried anonymous access"
        };
        let forced_help = if self.forced {
            " Unset AWS_SKIP_SIGNATURE to use credentials."
        } else {
            ""
        };
        HttpError::new(
            HttpErrorKind::Decode,
            std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!(
                    "{}: {reason}, and s3://{} denied it. To read private objects, configure \
                     credentials with `aws configure`, `aws sso login`, or AWS_ACCESS_KEY_ID and \
                     AWS_SECRET_ACCESS_KEY.{forced_help}",
                    self.reader, self.bucket,
                ),
            ),
        )
    }
}

// GET (including ListObjects) and HEAD have empty bodies. Rebuild only these unsigned requests;
// copying a signed request to another host would invalidate its signature and leak credentials.
fn read_request(request: &HttpRequest) -> HttpRequest {
    let mut copy = HttpRequest::new(HttpRequestBody::empty());
    *copy.method_mut() = request.method().clone();
    *copy.uri_mut() = request.uri().clone();
    *copy.version_mut() = request.version();
    *copy.headers_mut() = request.headers().clone();
    copy
}

fn regional_request(request: &mut HttpRequest, region: &str, bucket: &str) -> bool {
    if region.is_empty()
        || region.len() > 64
        || !region
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
    {
        return false;
    }
    let Ok(mut url) = Url::parse(&request.uri().to_string()) else {
        return false;
    };
    let Some(host) = url.host_str() else {
        return false;
    };
    let suffix = if host.ends_with(".amazonaws.com.cn") {
        "amazonaws.com.cn"
    } else if host.ends_with(".amazonaws.com") {
        "amazonaws.com"
    } else {
        return false;
    };
    // Bucket names can themselves contain "s3." or ".s3.". Use the configured bucket,
    // checking virtual hosting before the service-host spelling.
    let virtual_hosted = host.starts_with(&format!("{bucket}.s3."));
    if !virtual_hosted && !host.starts_with("s3.") {
        return false;
    }
    let host = if virtual_hosted {
        format!("{bucket}.s3.{region}.{suffix}")
    } else {
        format!("s3.{region}.{suffix}")
    };
    if url.set_host(Some(&host)).is_err() {
        return false;
    }
    let Ok(uri) = url.as_str().parse() else {
        return false;
    };
    *request.uri_mut() = uri;
    request.headers_mut().remove(reqwest::header::HOST);
    true
}

#[async_trait]
impl HttpService for S3Service {
    async fn call(&self, mut request: HttpRequest) -> Result<HttpResponse, HttpError> {
        // Credential requests use this connector too. Only ListObjectsV2 denials
        // authorize the directory probe's HEAD fallback.
        let listing = listing_request(&request);
        let unsigned_read = !request.headers().contains_key(AUTHORIZATION)
            && matches!(*request.method(), Method::GET | Method::HEAD);
        let anonymous = self.anonymous.as_ref().filter(|_| unsigned_read);
        let response = if let Some(policy) = anonymous {
            if let Some(region) = policy.region() {
                regional_request(&mut request, &region, &policy.bucket);
            }
            let mut retry = read_request(&request);
            let mut response = self.inner.execute(request).await?;
            if policy.discover_region
                && matches!(
                    response.status(),
                    StatusCode::MOVED_PERMANENTLY | StatusCode::BAD_REQUEST | StatusCode::FORBIDDEN
                )
            {
                if let Some(region) = response
                    .headers()
                    .get("x-amz-bucket-region")
                    .and_then(|v| v.to_str().ok())
                    .map(str::to_owned)
                {
                    let previous = retry.uri().clone();
                    if regional_request(&mut retry, &region, &policy.bucket)
                        && *retry.uri() != previous
                    {
                        // A 403 region hint is addressing information, not evidence
                        // that an object is private. Retry without requiring ListBucket.
                        policy.remember(&region);
                        response = self.inner.execute(retry).await?;
                    }
                }
            }
            response
        } else {
            self.inner.execute(request).await?
        };
        // Observe only the final response: a regional retry may have recovered
        // from an initial 403. Signed responses are returned unchanged.
        if response.status() == StatusCode::FORBIDDEN {
            if let Some(probe) = self.probe.as_ref().filter(|_| listing) {
                probe.store(true, std::sync::atomic::Ordering::Relaxed);
            }
            if let Some(policy) = anonymous {
                return Err(policy.denied());
            }
        }
        // Preserve 404/NoSuchBucket and transient provider failures.
        Ok(response)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::BodyExt;
    use object_store::client::HttpResponseBody;
    use std::sync::Arc;

    #[derive(Debug)]
    struct Peer {
        requests: Arc<Mutex<Vec<String>>>,
        status: StatusCode,
    }

    #[async_trait]
    impl HttpService for Peer {
        async fn call(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
            let mut calls = self.requests.lock().unwrap();
            calls.push(request.uri().to_string());
            let body =
                http_body_util::Full::new(bytes::Bytes::new()).map_err(|never| match never {});
            let mut response = HttpResponse::new(HttpResponseBody::new(body));
            *response.status_mut() = if calls.len() == 1 {
                self.status
            } else {
                StatusCode::OK
            };
            response
                .headers_mut()
                .insert("x-amz-bucket-region", "us-west-2".parse().unwrap());
            Ok(response)
        }
    }

    fn policy(bucket: &str) -> AnonymousS3Policy {
        AnonymousS3Policy {
            bucket: bucket.into(),
            initial_region: "us-east-1".into(),
            discover_region: true,
            forced: false,
            reader: "read_images".into(),
        }
    }

    #[tokio::test]
    async fn access_probe_preserves_response_and_records_only_forbidden() {
        for status in [StatusCode::FORBIDDEN, StatusCode::SERVICE_UNAVAILABLE] {
            let denied = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let service = S3Service {
                inner: HttpClient::new(Peer {
                    requests: Arc::new(Mutex::new(Vec::new())),
                    status,
                }),
                anonymous: None,
                probe: Some(denied.clone()),
            };
            let mut req = request("https://s3.us-east-1.amazonaws.com/bucket?list-type=2");
            *req.method_mut() = Method::GET;
            req.headers_mut()
                .insert(AUTHORIZATION, "signed".parse().unwrap());
            let response = service.call(req).await.unwrap();
            assert_eq!(response.status(), status);
            assert_eq!(
                denied.load(std::sync::atomic::Ordering::Relaxed),
                status == StatusCode::FORBIDDEN
            );
        }
    }

    #[tokio::test]
    async fn access_probe_ignores_credential_and_non_listing_denials() {
        for (method, uri) in [
            (
                Method::GET,
                "https://sts.us-east-1.amazonaws.com/?Action=AssumeRole",
            ),
            (Method::GET, "http://169.254.170.2/credentials"),
            (Method::PUT, "http://169.254.169.254/latest/api/token"),
            (
                Method::GET,
                "http://169.254.169.254/latest/meta-data/iam/security-credentials/",
            ),
            (
                Method::HEAD,
                "https://s3.us-east-1.amazonaws.com/bucket/key",
            ),
        ] {
            let denied = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let service = S3Service {
                inner: HttpClient::new(Peer {
                    requests: Arc::new(Mutex::new(Vec::new())),
                    status: StatusCode::FORBIDDEN,
                }),
                anonymous: None,
                probe: Some(denied.clone()),
            };
            let mut req = request(uri);
            *req.method_mut() = method;
            assert_eq!(
                service.call(req).await.unwrap().status(),
                StatusCode::FORBIDDEN
            );
            assert!(!denied.load(std::sync::atomic::Ordering::Relaxed), "{uri}");
        }
    }

    #[tokio::test]
    async fn anonymous_probe_records_only_denied_listings() {
        for (method, uri, expected) in [
            (
                Method::HEAD,
                "https://s3.us-east-1.amazonaws.com/bucket/key",
                false,
            ),
            (
                Method::GET,
                "https://s3.us-east-1.amazonaws.com/bucket?list-type=2",
                true,
            ),
            (
                Method::GET,
                "https://sts.us-east-1.amazonaws.com/?Action=AssumeRole",
                false,
            ),
        ] {
            let denied = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let mut policy = policy("anonymous-probe");
            policy.discover_region = false;
            let service = S3Service {
                inner: HttpClient::new(Peer {
                    requests: Arc::new(Mutex::new(Vec::new())),
                    status: StatusCode::FORBIDDEN,
                }),
                anonymous: Some(policy),
                probe: Some(denied.clone()),
            };
            let mut req = request(uri);
            *req.method_mut() = method;
            assert!(service.call(req).await.is_err());
            assert_eq!(
                denied.load(std::sync::atomic::Ordering::Relaxed),
                expected,
                "{uri}"
            );
        }
    }

    fn request(uri: &str) -> HttpRequest {
        let mut request = HttpRequest::new(HttpRequestBody::empty());
        *request.method_mut() = Method::HEAD;
        *request.uri_mut() = uri.parse().unwrap();
        request
    }

    #[tokio::test]
    async fn retries_region_hints_once_and_remembers_addressing() {
        for (index, status) in [
            StatusCode::MOVED_PERMANENTLY,
            StatusCode::BAD_REQUEST,
            StatusCode::FORBIDDEN,
        ]
        .into_iter()
        .enumerate()
        {
            let calls = Arc::new(Mutex::new(Vec::new()));
            let denied = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let service = S3Service {
                inner: HttpClient::new(Peer {
                    requests: calls.clone(),
                    status,
                }),
                anonymous: Some(policy(&format!("region-unit-{index}"))),
                probe: Some(denied.clone()),
            };
            let uri = "https://s3.us-east-1.amazonaws.com/bucket?list-type=2&prefix=key%20name";
            for _ in 0..2 {
                let mut req = request(uri);
                *req.method_mut() = Method::GET;
                assert!(service.call(req).await.unwrap().status().is_success());
            }
            assert!(
                !denied.load(std::sync::atomic::Ordering::Relaxed),
                "a recovered region redirect must not count as an access denial"
            );
            let calls = calls.lock().unwrap();
            assert_eq!(calls.len(), 3);
            assert_eq!(calls[0], uri);
            assert_eq!(calls[1], uri.replace("us-east-1", "us-west-2"));
            assert_eq!(calls[2], calls[1]);
        }
    }

    #[tokio::test]
    async fn custom_endpoints_and_signed_requests_are_not_rewritten() {
        for signed in [false, true] {
            let calls = Arc::new(Mutex::new(Vec::new()));
            let mut policy = policy("custom-unit");
            policy.discover_region = signed;
            let service = S3Service {
                inner: HttpClient::new(Peer {
                    requests: calls.clone(),
                    status: StatusCode::MOVED_PERMANENTLY,
                }),
                anonymous: Some(policy),
                probe: None,
            };
            let uri = if signed {
                "https://s3.us-east-1.amazonaws.com/bucket/key"
            } else {
                "http://localhost:9000/bucket/key"
            };
            let mut req = request(uri);
            if signed {
                req.headers_mut()
                    .insert(AUTHORIZATION, "signed".parse().unwrap());
            }
            assert_eq!(
                service.call(req).await.unwrap().status(),
                StatusCode::MOVED_PERMANENTLY
            );
            assert_eq!(calls.lock().unwrap().len(), 1);
            assert_eq!(calls.lock().unwrap()[0], uri);
        }
    }

    #[test]
    fn denial_diagnostics_distinguish_modes_and_name_reader_without_keys() {
        let mut policy = policy("private-bucket");
        let fallback = policy.denied().to_string();
        assert!(fallback.contains("read_images: No AWS credentials found"));
        assert!(fallback.contains("s3://private-bucket"));
        assert!(!fallback.contains("AWS_SKIP_SIGNATURE"));
        policy.forced = true;
        let forced = policy.denied().to_string();
        assert!(forced.contains("AWS_SKIP_SIGNATURE=true forced anonymous"));
        assert!(!forced.contains("No AWS credentials found"));
        assert!(forced.contains("Unset AWS_SKIP_SIGNATURE"));
    }

    #[test]
    fn regional_addresses_preserve_keys_and_reject_untrusted_hosts_or_regions() {
        for bucket in ["s3.foo", "my.s3.data", "normal-bucket"] {
            let mut req = request(&format!("https://{bucket}.s3.us-east-1.amazonaws.com/key"));
            assert!(regional_request(&mut req, "us-west-2", bucket));
            assert_eq!(
                req.uri().to_string(),
                format!("https://{bucket}.s3.us-west-2.amazonaws.com/key")
            );
        }
        let mut req = request("https://bucket.s3.us-east-1.amazonaws.com/key%25?versionId=123");
        assert!(regional_request(&mut req, "us-west-2", "bucket"));
        assert_eq!(
            req.uri().to_string(),
            "https://bucket.s3.us-west-2.amazonaws.com/key%25?versionId=123"
        );
        assert!(!regional_request(&mut req, "evil.example/path", "bucket"));
        assert!(!regional_request(
            &mut request("https://minio.example/key"),
            "us-west-2",
            "bucket"
        ));
    }
}
