//! The client's HTTP layer, below tonic's gRPC decoding, on every remote Flight call.
//!
//! - Preserve intermediary HTTP failures before tonic decodes a gRPC body.
//! - Record which statuses arrived on the wire: a `grpc-status` in a trailers-only response's
//!   headers or in a response's trailers gets [`WIRE_STATUS_MARKER`] beside it, which tonic keeps
//!   as the status's metadata. Only those statuses are a server's refusal
//!   ([`super::remote_status::is_server_sent`]); every status tonic or Chowder makes lacks it.
//!
//! No retries here. Callers retain their existing request/retry policy.

use super::remote_status::WIRE_STATUS_MARKER;
use http_body::Frame;
use http_body_util::BodyExt;

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use tonic::body::Body;
use tonic::codegen::{http, Service};
use tonic::transport::Channel;
use tonic::{Code, Status};

#[derive(Clone)]
pub(crate) struct HttpStatusChannel(pub(crate) Channel);

impl Service<http::Request<Body>> for HttpStatusChannel {
    type Response = http::Response<Body>;
    type Error = tonic::transport::Error;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.0.poll_ready(cx)
    }

    fn call(&mut self, request: http::Request<Body>) -> Self::Future {
        let response = self.0.call(request);
        Box::pin(async move { response.await.map(normalize) })
    }
}

/// Chowder's own markers (`x-chowder-starting`, `x-chowder-wire-status`, ...) live in this
/// header namespace; tonic copies a peer's headers into a status's metadata, so a peer's
/// headers in it are never trusted.
const INTERNAL_MARKERS: &str = "x-chowder-";

/// Mark `headers` (a response's headers or its trailers) as carrying a status from the wire
/// exactly when they hold a `grpc-status`, after dropping every internal marker the peer sent.
fn mark_wire_status(headers: &mut http::HeaderMap) {
    let forged: Vec<_> = headers
        .keys()
        .filter(|name| name.as_str().starts_with(INTERNAL_MARKERS))
        .cloned()
        .collect();
    for name in forged {
        headers.remove(name);
    }
    if headers.contains_key("grpc-status") {
        headers.insert(WIRE_STATUS_MARKER, http::HeaderValue::from_static("1"));
    }
}

/// `response` with every `grpc-status` it carries on the wire marked, in its headers
/// (trailers-only) and in its trailers; its data is untouched.
fn observe(response: http::Response<Body>) -> http::Response<Body> {
    let (mut parts, body) = response.into_parts();
    mark_wire_status(&mut parts.headers);
    let body = body.map_frame(|frame| match frame.into_trailers() {
        Ok(mut trailers) => {
            mark_wire_status(&mut trailers);
            Frame::trailers(trailers)
        }
        Err(frame) => frame,
    });
    http::Response::from_parts(parts, Body::new(body))
}

fn normalize(response: http::Response<Body>) -> http::Response<Body> {
    // Explicit gRPC status always takes precedence. A normal streaming response keeps its body
    // and terminal trailers; its wire statuses are marked.
    if response.headers().contains_key("grpc-status") || response.status() == http::StatusCode::OK {
        return observe(response);
    }
    // https://grpc.github.io/grpc/core/md_doc_http-grpc-status-mapping.html
    let code = match response.status().as_u16() {
        400 => Code::Internal,
        401 => Code::Unauthenticated,
        403 => Code::PermissionDenied,
        404 => Code::Unimplemented,
        429 | 502 | 503 | 504 => Code::Unavailable,
        _ => Code::Unknown,
    };
    // Do not decode or log a proxy's arbitrary error body (which may be HTML or
    // JSON). Dropping it also avoids buffering an unbounded intermediary payload.
    let message = format!("Flight intermediary returned HTTP {}", response.status());
    // Only a gateway's 502/503/504 means "starting"; 429 and the rest are final. Either way
    // Chowder made this status (no `grpc-status` arrived), so it is never a server's refusal.
    let status = match response.status().as_u16() {
        502..=504 => super::remote_status::starting_status(message),
        _ => Status::new(code, message),
    };
    status.into_http()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intermediary_status_uses_grpc_mapping_without_decoding_body() {
        for (http_code, grpc_code) in [
            (400, Code::Internal),
            (401, Code::Unauthenticated),
            (403, Code::PermissionDenied),
            (404, Code::Unimplemented),
            (429, Code::Unavailable),
            (502, Code::Unavailable),
            (503, Code::Unavailable),
            (504, Code::Unavailable),
            (500, Code::Unknown),
        ] {
            let response = http::Response::builder()
                .status(http_code)
                .header("content-type", "application/json")
                .body(Body::empty())
                .unwrap();
            let response = normalize(response);
            assert_eq!(
                Status::from_header_map(response.headers()).unwrap().code(),
                grpc_code
            );
        }
    }

    #[test]
    fn only_gateway_failures_are_marked_starting() {
        for (http_code, starting) in [
            (502, true),
            (503, true),
            (504, true),
            (429, false),
            (500, false),
        ] {
            let response = http::Response::builder()
                .status(http_code)
                .body(Body::empty())
                .unwrap();
            let status = Status::from_header_map(normalize(response).headers()).unwrap();
            assert_eq!(
                super::super::remote_status::is_starting(&status),
                starting,
                "{http_code}"
            );
        }
    }

    #[test]
    fn explicit_grpc_status_and_success_are_unchanged() {
        for code in [200, 503] {
            let response = http::Response::builder()
                .status(code)
                .header("grpc-status", "7")
                .header("x-marker", "preserved")
                .body(Body::empty())
                .unwrap();
            let response = normalize(response);
            assert_eq!(response.status().as_u16(), code);
            assert_eq!(response.headers()["x-marker"], "preserved");
            assert_eq!(response.headers()["grpc-status"], "7");
        }
        let response = normalize(http::Response::new(Body::empty()));
        assert!(!response.headers().contains_key("grpc-status"));
    }

    #[test]
    fn only_a_grpc_status_on_the_wire_is_marked() {
        // Trailers-only: the status is in the headers.
        let response = http::Response::builder()
            .header("grpc-status", "14")
            .header(WIRE_STATUS_MARKER, "forged")
            .body(Body::empty())
            .unwrap();
        let status = Status::from_header_map(normalize(response).headers()).unwrap();
        assert!(super::super::remote_status::is_server_sent(&status));
        assert_eq!(status.metadata().get(WIRE_STATUS_MARKER).unwrap(), "1");
        // A synthesized intermediary status and a peer's forged marker without a status are not.
        let response = http::Response::builder()
            .status(403)
            .header(WIRE_STATUS_MARKER, "forged")
            .body(Body::empty())
            .unwrap();
        let status = Status::from_header_map(normalize(response).headers()).unwrap();
        assert!(!super::super::remote_status::is_server_sent(&status));
        let mut headers = http::HeaderMap::new();
        headers.insert(WIRE_STATUS_MARKER, http::HeaderValue::from_static("forged"));
        mark_wire_status(&mut headers);
        assert!(headers.is_empty());
        // A peer's starting marker beside a real status: the status stays the server's refusal.
        let response = http::Response::builder()
            .header("grpc-status", "14")
            .header(super::super::remote_status::STARTING_MARKER, "1")
            .header("x-chowder-anything", "1")
            .header("x-other", "kept")
            .body(Body::empty())
            .unwrap();
        let status = Status::from_header_map(normalize(response).headers()).unwrap();
        assert!(super::super::remote_status::is_server_sent(&status));
        assert!(!super::super::remote_status::is_starting(&status));
        assert!(status.metadata().get("x-chowder-anything").is_none());
        assert_eq!(status.metadata().get("x-other").unwrap(), "kept");
    }

    #[tokio::test]
    async fn trailers_with_a_grpc_status_are_marked_and_others_are_not() {
        for (status, marked) in [(Some("7"), true), (None, false)] {
            let mut trailers = http::HeaderMap::new();
            trailers.insert("x-proxy", http::HeaderValue::from_static("done"));
            if let Some(status) = status {
                trailers.insert("grpc-status", http::HeaderValue::from_static(status));
            }
            let frames: Vec<Result<Frame<bytes::Bytes>, std::io::Error>> = vec![
                Ok(Frame::data(bytes::Bytes::from_static(b"data"))),
                Ok(Frame::trailers(trailers)),
            ];
            let body = Body::new(http_body_util::StreamBody::new(futures::stream::iter(
                frames,
            )));
            let response = normalize(http::Response::new(body));
            let collected = response.into_body().collect().await.unwrap();
            let trailers = collected.trailers().expect("trailers").clone();
            assert_eq!(trailers.contains_key(WIRE_STATUS_MARKER), marked);
        }
    }
}
