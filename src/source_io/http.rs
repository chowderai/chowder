//! A protocol check at ObjectStore's existing HTTP connector seam.
//!
//! ObjectStore 0.13 ignores Content-Range for requests without Range, normalizing
//! an unsolicited 206 prefix into a smaller complete object. Once GetResult is
//! produced, the source validator cannot distinguish it from a valid full GET.
//! Its body-resume path also skips range-header validation. Reject malformed
//! ranges here on every attempt, before that information is lost. Everything else—including
//! TLS, pooling, credentials, redirects, streaming and retries—stays upstream.

use async_trait::async_trait;
use object_store::client::{
    HttpClient, HttpConnector, HttpError, HttpErrorKind, HttpRequest, HttpResponse, HttpService,
    ReqwestConnector,
};
use object_store::{ClientOptions, GetRange};
use reqwest::{
    header::{CONTENT_RANGE, RANGE},
    Method, StatusCode,
};

#[derive(Debug)]
pub(crate) struct SourceConnector;

impl HttpConnector for SourceConnector {
    fn connect(&self, options: &ClientOptions) -> object_store::Result<HttpClient> {
        // Build the same upstream client once, not once per request.
        Ok(HttpClient::new(SourceHttpService {
            inner: ReqwestConnector::default().connect(options)?,
        }))
    }
}

#[derive(Debug)]
struct SourceHttpService {
    inner: HttpClient,
}

#[async_trait]
impl HttpService for SourceHttpService {
    async fn call(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
        let full_get = request.method() == Method::GET && !request.headers().contains_key(RANGE);
        let range = (request.method() == Method::GET)
            .then(|| request.headers().get(RANGE).cloned())
            .flatten();
        let response = self.inner.execute(request).await?;
        if full_get && response.status() == StatusCode::PARTIAL_CONTENT {
            return Err(HttpError::new(
                HttpErrorKind::Decode, // malformed response, not a retryable disconnect
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "unexpected partial source response without a Range request",
                ),
            ));
        }
        // Error statuses belong to upstream authentication/retry handling. A
        // successful ranged response must describe the requested bytes, even
        // when it is an internal body resume invisible to GetResult consumers.
        if let Some(range) = range.filter(|_| response.status().is_success()) {
            let matches = range
                .to_str()
                .ok()
                .zip(
                    response
                        .headers()
                        .get(CONTENT_RANGE)
                        .and_then(|value| value.to_str().ok()),
                )
                .is_some_and(|(request, actual)| range_matches(request, actual));
            if response.status() != StatusCode::PARTIAL_CONTENT || !matches {
                return Err(HttpError::new(
                    HttpErrorKind::Decode,
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "source returned an unexpected HTTP range",
                    ),
                ));
            }
        }
        Ok(response)
    }
}

fn range_matches(request: &str, actual: &str) -> bool {
    // ObjectStore's ContentRange parser is private. Reuse its public GetRange
    // bounds semantics; only HTTP syntax is decoded at this connector boundary.
    let parse = || -> Option<bool> {
        let (actual, size) = actual.trim().strip_prefix("bytes ")?.split_once('/')?;
        let size = size.parse::<u64>().ok()?;
        let (first, last) = actual.split_once('-')?;
        let actual = first.parse::<u64>().ok()?..last.parse::<u64>().ok()?.checked_add(1)?;
        let (first, last) = request.trim().strip_prefix("bytes=")?.split_once('-')?;
        let requested = match (first, last) {
            ("", last) => GetRange::Suffix(last.parse().ok()?),
            (first, "") => GetRange::Offset(first.parse().ok()?),
            (first, last) => {
                GetRange::Bounded(first.parse().ok()?..last.parse::<u64>().ok()?.checked_add(1)?)
            }
        };
        Some(requested.as_range(size).ok()? == actual)
    };
    parse() == Some(true)
}

#[cfg(test)]
mod tests {
    use super::range_matches;

    #[test]
    fn validates_bounded_open_and_suffix_ranges_without_overflow() {
        for request in ["bytes=8-15", "bytes=8-", "bytes=-8"] {
            assert!(range_matches(request, "bytes 8-15/16"));
            assert!(!range_matches(request, "bytes 0-7/16"));
        }
        assert!(range_matches("bytes=8-100", "bytes 8-15/16"));
        assert!(!range_matches(
            "bytes=0-18446744073709551615",
            "bytes 0-7/8"
        ));
        assert!(!range_matches(
            "bytes=0-7",
            "bytes 0-18446744073709551615/8"
        ));
        assert!(!range_matches("bytes=0-7", "bytes */8"));
    }
}
