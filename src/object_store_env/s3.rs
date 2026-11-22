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

#[derive(Debug, Clone)]
pub(super) struct AnonymousS3Connector {
    pub bucket: String,
    pub initial_region: String,
    pub discover_region: bool,
    pub forced: bool,
    pub reader: String,
}

impl HttpConnector for AnonymousS3Connector {
    fn connect(&self, options: &ClientOptions) -> object_store::Result<HttpClient> {
        Ok(HttpClient::new(AnonymousS3Service {
            inner: crate::source_io::SourceConnector.connect(options)?,
            policy: self.clone(),
        }))
    }
}

#[derive(Debug)]
struct AnonymousS3Service {
    inner: HttpClient,
    policy: AnonymousS3Connector,
}

impl AnonymousS3Connector {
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
        HttpError::new(
            HttpErrorKind::Decode,
            std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!(
                    "{}: {reason}, and s3://{} denied it. To read private objects, configure \
                     credentials with `aws configure`, `aws sso login`, or AWS_ACCESS_KEY_ID and \
                     AWS_SECRET_ACCESS_KEY. If anonymous access was forced, unset AWS_SKIP_SIGNATURE \
                     to use credentials.",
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

fn regional_request(request: &mut HttpRequest, region: &str) -> bool {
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
    let prefix = if host.starts_with("s3.") || host == "s3.amazonaws.com" {
        "s3"
    } else if let Some((bucket, _)) = host.split_once(".s3.") {
        bucket
    } else {
        return false;
    };
    let host = if prefix == "s3" {
        format!("s3.{region}.{suffix}")
    } else {
        format!("{prefix}.s3.{region}.{suffix}")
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
impl HttpService for AnonymousS3Service {
    async fn call(&self, mut request: HttpRequest) -> Result<HttpResponse, HttpError> {
        let unsigned_read = !request.headers().contains_key(AUTHORIZATION)
            && matches!(*request.method(), Method::GET | Method::HEAD);
        if !unsigned_read {
            return self.inner.execute(request).await;
        }
        if let Some(region) = self.policy.region() {
            regional_request(&mut request, &region);
        }
        let mut retry = read_request(&request);
        let mut response = self.inner.execute(request).await?;
        if self.policy.discover_region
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
                if regional_request(&mut retry, &region) && *retry.uri() != previous {
                    // A 403 region hint is addressing information, not proof that the object
                    // is private. Retry the object itself without requiring ListBucket access.
                    self.policy.remember(&region);
                    response = self.inner.execute(retry).await?;
                }
            }
        }
        if response.status() == StatusCode::FORBIDDEN {
            return Err(self.policy.denied());
        }
        // In particular, keep 404/NoSuchBucket and transient provider failures unchanged.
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

    fn policy(bucket: &str) -> AnonymousS3Connector {
        AnonymousS3Connector {
            bucket: bucket.into(),
            initial_region: "us-east-1".into(),
            discover_region: true,
            forced: false,
            reader: "read_images".into(),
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
            let service = AnonymousS3Service {
                inner: HttpClient::new(Peer {
                    requests: calls.clone(),
                    status,
                }),
                policy: policy(&format!("region-unit-{index}")),
            };
            let uri = "https://s3.us-east-1.amazonaws.com/bucket/key%20name?versionId=123";
            assert!(service
                .call(request(uri))
                .await
                .unwrap()
                .status()
                .is_success());
            service.call(request(uri)).await.unwrap();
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
            policy.discover_region = false;
            let service = AnonymousS3Service {
                inner: HttpClient::new(Peer {
                    requests: calls.clone(),
                    status: StatusCode::MOVED_PERMANENTLY,
                }),
                policy,
            };
            let mut req = request("http://localhost:9000/bucket/key");
            if signed {
                req.headers_mut()
                    .insert(AUTHORIZATION, "signed".parse().unwrap());
            }
            assert_eq!(
                service.call(req).await.unwrap().status(),
                StatusCode::MOVED_PERMANENTLY
            );
            assert_eq!(calls.lock().unwrap().len(), 1);
        }
    }

    #[test]
    fn denial_diagnostics_distinguish_modes_and_name_reader_without_keys() {
        let mut policy = policy("private-bucket");
        let fallback = policy.denied().to_string();
        assert!(fallback.contains("read_images: No AWS credentials found"));
        assert!(fallback.contains("s3://private-bucket"));
        policy.forced = true;
        let forced = policy.denied().to_string();
        assert!(forced.contains("AWS_SKIP_SIGNATURE=true forced anonymous"));
        assert!(!forced.contains("No AWS credentials found"));
    }

    #[test]
    fn regional_addresses_preserve_keys_and_reject_untrusted_hosts_or_regions() {
        let mut req = request("https://bucket.s3.us-east-1.amazonaws.com/key%25?versionId=123");
        assert!(regional_request(&mut req, "us-west-2"));
        assert_eq!(
            req.uri().to_string(),
            "https://bucket.s3.us-west-2.amazonaws.com/key%25?versionId=123"
        );
        assert!(!regional_request(&mut req, "evil.example/path"));
        assert!(!regional_request(
            &mut request("https://minio.example/key"),
            "us-west-2"
        ));
    }
}
