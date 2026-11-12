//! A remote server's refusal, kept structured from the gRPC status to the Python error.
//!
//! A Flight server refuses a request with a gRPC status. Its message may carry a machine-readable
//! code before the human-readable text: `CODE: message`, where `CODE` is upper snake case with at
//! least one underscore (`PLAN_INACTIVE: subscribe to continue`). Servers built on pyarrow often
//! prefix the exception class (`FlightUnauthorizedError: …`); on a deliberate refusal (a coded
//! message, or a Flight error class) that prefix is transport noise and is dropped, while an
//! unexpected failure (`TypeError: …`) keeps it. Chowder keeps the status, the code and the
//! message as data so the caller sees one typed error whose text is the server's message, while
//! the full chain stays available for debugging. Only a status the server sent is a refusal: one
//! the transport made for its own failure, or Chowder made for a starting server, is not.

use arrow_flight::error::FlightError;
use datafusion::arrow::error::ArrowError;
use datafusion::common::DataFusionError;
use std::fmt;

/// Metadata Chowder puts on an `Unavailable` it makes itself for "the server is starting": an
/// intermediary's HTTP 502/503/504 without a gRPC status. A peer cannot forge it: the client's
/// HTTP layer drops every `x-chowder-` header a response carries.
pub(crate) const STARTING_MARKER: &str = "x-chowder-starting";

/// Whether `status` means "the endpoint is starting, try again" — a transport signal, never
/// a server's answer. Two kinds: an `Unavailable` Chowder synthesized from an intermediary's
/// HTTP 502/503/504, and an `Unavailable` the transport raised
/// before any response (a refused or reset connection; tonic keeps that error as the status's
/// source). A status the server itself sent — `Unavailable` included — carries neither and is
/// final: its message is the server's reason, so it reaches the caller at once.
pub(crate) fn is_starting(status: &tonic::Status) -> bool {
    status.code() == tonic::Code::Unavailable
        && (status.metadata().contains_key(STARTING_MARKER)
            || std::error::Error::source(status).is_some())
}

/// Metadata the client's HTTP layer ([`super::http_status::HttpStatusChannel`]) puts beside a
/// `grpc-status` that actually arrived on the wire, in a trailers-only response's headers or in
/// a response's trailers. tonic builds a status from those headers with
/// `Status::from_header_map`, which keeps every other header as the status's metadata; every
/// status tonic or Chowder makes itself (a decoding or protocol error, a missing `grpc-status`
/// mapped from the HTTP status, a transport failure, a starting signal) has none.
pub(crate) const WIRE_STATUS_MARKER: &str = "x-chowder-wire-status";

/// Whether the server sent `status` — the only statuses that are refusals: a `grpc-status`
/// the client's HTTP layer saw on the wire. Lacking a source is not evidence: tonic also makes
/// source-less statuses for local protocol errors (a stream that ended without trailers, a
/// body that is not gRPC framing).
pub(crate) fn is_server_sent(status: &tonic::Status) -> bool {
    status.metadata().contains_key(WIRE_STATUS_MARKER)
        && std::error::Error::source(status).is_none()
        && !status.metadata().contains_key(STARTING_MARKER)
}

/// `status` as though its `grpc-status` arrived on the wire (tests of refusal handling).
#[cfg(test)]
pub(crate) fn on_the_wire(mut status: tonic::Status) -> tonic::Status {
    status.metadata_mut().insert(
        WIRE_STATUS_MARKER,
        tonic::metadata::MetadataValue::from_static("1"),
    );
    status
}

/// An `Unavailable` that Chowder makes for a server that is still starting.
pub(crate) fn starting_status(message: impl Into<String>) -> tonic::Status {
    let mut status = tonic::Status::unavailable(message);
    status.metadata_mut().insert(
        STARTING_MARKER,
        tonic::metadata::MetadataValue::from_static("1"),
    );
    status
}

/// A refusal received from a remote server, with where Chowder received it.
#[derive(Debug, Clone)]
pub(crate) struct RemoteStatus {
    /// What Chowder was doing ("data lease refused", "Flight AI stream", ...).
    pub(crate) context: String,
    pub(crate) code: tonic::Code,
    /// The server's machine-readable code, when its message carries one.
    pub(crate) server_code: Option<String>,
    /// The server's human-readable message, without transport prefixes or the code.
    pub(crate) message: String,
    /// The status message exactly as received.
    pub(crate) raw: String,
    /// The full chain this refusal arrived with, when it crossed a boundary that rebuilt it
    /// (a Python source re-raising Chowder's own refusal); its display then shows the chain.
    pub(crate) chain: Option<String>,
}

impl RemoteStatus {
    pub(crate) fn new(context: impl Into<String>, status: &tonic::Status) -> Self {
        let raw = status.message().to_string();
        let (server_code, message) = parse_message(&raw);
        Self {
            context: context.into(),
            code: status.code(),
            server_code,
            message,
            raw,
            chain: None,
        }
    }

    /// The gRPC status name (`PERMISSION_DENIED`).
    pub(crate) fn status_name(&self) -> &'static str {
        status_name(self.code)
    }

    /// The text a caller sees: the server's message, or the status name when it sent none.
    pub(crate) fn user_message(&self) -> String {
        if self.message.is_empty() {
            self.status_name().to_string()
        } else {
            self.message.clone()
        }
    }
}

impl fmt::Display for RemoteStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(chain) = &self.chain {
            return f.write_str(chain);
        }
        if self.context.is_empty() {
            write!(f, "{}: {}", self.status_name(), self.raw)
        } else {
            write!(f, "{}: {}: {}", self.context, self.status_name(), self.raw)
        }
    }
}

impl std::error::Error for RemoteStatus {}

/// A terminal failure shared across tasks (one error, many rows and the query's own failure
/// signal). Keeps the remote refusal it came from, so each receiver rebuilds the same typed
/// error rather than a flattened string.
#[derive(Debug, Clone)]
pub(crate) struct TerminalError {
    pub(crate) message: String,
    pub(crate) remote: Option<RemoteStatus>,
}

impl TerminalError {
    pub(crate) fn of(error: &DataFusionError) -> Self {
        Self {
            message: error.to_string(),
            remote: find_remote_status(error),
        }
    }

    pub(crate) fn message(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            remote: None,
        }
    }

    pub(crate) fn to_datafusion(&self) -> DataFusionError {
        match &self.remote {
            Some(remote) => DataFusionError::External(Box::new(remote.clone())),
            None => DataFusionError::Execution(self.message.clone()),
        }
    }
}

impl fmt::Display for TerminalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

/// The DataFusion error for a request that ended with `status`: a server's refusal keeps its
/// structure to the caller; a status the transport or Chowder made is an ordinary execution
/// error that names where it happened.
pub(crate) fn remote_status_error(
    context: impl Into<String>,
    status: &tonic::Status,
) -> DataFusionError {
    let context = context.into();
    if is_server_sent(status) {
        return DataFusionError::External(Box::new(RemoteStatus::new(context, status)));
    }
    client_status_error(&context, status)
}

/// The execution error for a status the transport or Chowder made: where, then what.
pub(crate) fn client_status_error(context: &str, status: &tonic::Status) -> DataFusionError {
    let message = match status.message() {
        "" => status.code().description(),
        message => message,
    };
    datafusion::common::exec_datafusion_err!("{context}: {message}")
}

/// A Flight client error: a server status stays structured; anything else is an execution error.
pub(crate) fn flight_error(context: &str, error: FlightError) -> DataFusionError {
    match error {
        FlightError::Tonic(status) => remote_status_error(context, &status),
        error => match find_in_dyn(&error) {
            Some(remote) => DataFusionError::External(Box::new(remote)),
            None => datafusion::common::exec_datafusion_err!("{context}: {error}"),
        },
    }
}

/// The remote refusal anywhere in `error`'s chain, if it has one.
pub(crate) fn find_remote_status(error: &DataFusionError) -> Option<RemoteStatus> {
    match error {
        DataFusionError::Context(_, source) | DataFusionError::Diagnostic(_, source) => {
            find_remote_status(source)
        }
        DataFusionError::Shared(source) => find_remote_status(source),
        DataFusionError::Collection(errors) => errors.iter().find_map(find_remote_status),
        DataFusionError::ArrowError(error, _) => find_in_arrow(error),
        DataFusionError::External(source) => find_in_dyn(source.as_ref()),
        _ => None,
    }
}

pub(crate) fn find_remote_status_in_arrow(error: &ArrowError) -> Option<RemoteStatus> {
    find_in_arrow(error)
}

/// The remote refusal in any value a remote call fails with: a [`DataFusionError`],
/// [`ArrowError`], [`FlightError`], [`tonic::Status`], [`TerminalError`] or [`RemoteStatus`],
/// however wrapped. Every
/// boundary that turns a failure into a caller's error asks this, so no call site's error type
/// can bypass the typed refusal.
pub(crate) fn find_remote_status_in(value: &dyn std::any::Any) -> Option<RemoteStatus> {
    if let Some(error) = value.downcast_ref::<DataFusionError>() {
        return find_remote_status(error);
    }
    if let Some(error) = value.downcast_ref::<ArrowError>() {
        return find_in_arrow(error);
    }
    if let Some(error) = value.downcast_ref::<FlightError>() {
        return find_in_dyn(error);
    }
    if let Some(status) = value.downcast_ref::<tonic::Status>() {
        return find_in_dyn(status);
    }
    if let Some(error) = value.downcast_ref::<TerminalError>() {
        return error.remote.clone();
    }
    value.downcast_ref::<RemoteStatus>().cloned()
}

fn find_in_arrow(error: &ArrowError) -> Option<RemoteStatus> {
    match error {
        ArrowError::ExternalError(source) => find_in_dyn(source.as_ref()),
        _ => None,
    }
}

fn find_in_dyn(source: &(dyn std::error::Error + 'static)) -> Option<RemoteStatus> {
    if let Some(status) = source.downcast_ref::<RemoteStatus>() {
        return Some(status.clone());
    }
    match source.downcast_ref::<FlightError>() {
        Some(FlightError::Tonic(status)) => {
            return is_server_sent(status).then(|| RemoteStatus::new("", status))
        }
        Some(FlightError::ExternalError(source)) => return find_in_dyn(source.as_ref()),
        Some(FlightError::Arrow(error)) => return find_in_arrow(error),
        _ => {}
    }
    if let Some(status) = source.downcast_ref::<tonic::Status>() {
        return is_server_sent(status).then(|| RemoteStatus::new("", status));
    }
    if let Some(error) = source.downcast_ref::<DataFusionError>() {
        return find_remote_status(error);
    }
    if let Some(error) = source.downcast_ref::<ArrowError>() {
        return find_in_arrow(error);
    }
    None
}

/// Split a status message into the server's code (if any) and its human-readable message.
fn parse_message(raw: &str) -> (Option<String>, String) {
    let raw = raw.trim();
    let coded = |text: &str| {
        text.split_once(": ")
            .filter(|(head, _)| is_server_code(head))
            .map(|(head, tail)| (Some(head.to_string()), tail.trim().to_string()))
    };
    // pyarrow servers prefix the raised exception's class name. On a deliberate refusal (a
    // `CODE: message`, or a Flight error class, which only names the status) it is transport
    // noise; on anything else (`TypeError: ...`, an unexpected server failure) it says what
    // went wrong, so it stays.
    if let Some((head, tail)) = raw.split_once(": ") {
        if is_exception_class(head) {
            let tail = tail.trim_start();
            if let Some(coded) = coded(tail) {
                return coded;
            }
            if head.starts_with("Flight") {
                return (None, tail.to_string());
            }
            return (None, raw.to_string());
        }
    }
    coded(raw).unwrap_or_else(|| (None, raw.to_string()))
}

fn is_exception_class(word: &str) -> bool {
    !word.is_empty()
        && word.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && word.chars().next().is_some_and(|c| c.is_ascii_alphabetic())
        && (word.ends_with("Error") || word.ends_with("Exception"))
}

/// Upper snake case with at least one underscore, so ordinary words ("ERROR") never match.
fn is_server_code(word: &str) -> bool {
    word.contains('_')
        && word.chars().next().is_some_and(|c| c.is_ascii_uppercase())
        && !word.ends_with('_')
        && word
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
}

pub(crate) fn status_name(code: tonic::Code) -> &'static str {
    use tonic::Code;
    match code {
        Code::Ok => "OK",
        Code::Cancelled => "CANCELLED",
        Code::Unknown => "UNKNOWN",
        Code::InvalidArgument => "INVALID_ARGUMENT",
        Code::DeadlineExceeded => "DEADLINE_EXCEEDED",
        Code::NotFound => "NOT_FOUND",
        Code::AlreadyExists => "ALREADY_EXISTS",
        Code::PermissionDenied => "PERMISSION_DENIED",
        Code::ResourceExhausted => "RESOURCE_EXHAUSTED",
        Code::FailedPrecondition => "FAILED_PRECONDITION",
        Code::Aborted => "ABORTED",
        Code::OutOfRange => "OUT_OF_RANGE",
        Code::Unimplemented => "UNIMPLEMENTED",
        Code::Internal => "INTERNAL",
        Code::Unavailable => "UNAVAILABLE",
        Code::DataLoss => "DATA_LOSS",
        Code::Unauthenticated => "UNAUTHENTICATED",
    }
}

pub(crate) fn code_from_name(name: &str) -> Option<tonic::Code> {
    use tonic::Code;
    Some(match name {
        "OK" => Code::Ok,
        "CANCELLED" => Code::Cancelled,
        "UNKNOWN" => Code::Unknown,
        "INVALID_ARGUMENT" => Code::InvalidArgument,
        "DEADLINE_EXCEEDED" => Code::DeadlineExceeded,
        "NOT_FOUND" => Code::NotFound,
        "ALREADY_EXISTS" => Code::AlreadyExists,
        "PERMISSION_DENIED" => Code::PermissionDenied,
        "RESOURCE_EXHAUSTED" => Code::ResourceExhausted,
        "FAILED_PRECONDITION" => Code::FailedPrecondition,
        "ABORTED" => Code::Aborted,
        "OUT_OF_RANGE" => Code::OutOfRange,
        "UNIMPLEMENTED" => Code::Unimplemented,
        "INTERNAL" => Code::Internal,
        "UNAVAILABLE" => Code::Unavailable,
        "DATA_LOSS" => Code::DataLoss,
        "UNAUTHENTICATED" => Code::Unauthenticated,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_coded_message_keeps_the_code_and_drops_transport_prefixes() {
        let status = tonic::Status::permission_denied(
            "FlightUnauthorizedError: PLAN_INACTIVE: this account has no active plan; subscribe to continue",
        );
        let remote = RemoteStatus::new("data lease refused", &status);
        assert_eq!(remote.server_code.as_deref(), Some("PLAN_INACTIVE"));
        assert_eq!(
            remote.user_message(),
            "this account has no active plan; subscribe to continue"
        );
        assert_eq!(remote.status_name(), "PERMISSION_DENIED");
        assert!(remote
            .to_string()
            .starts_with("data lease refused: PERMISSION_DENIED: "));
    }

    #[test]
    fn an_uncoded_message_is_the_message() {
        for (raw, code, message) in [
            ("bad token", None, "bad token"),
            ("ERROR: disk full", None, "ERROR: disk full"),
            // A deliberate refusal drops the class; an unexpected failure keeps it.
            (
                "ValueError: no such thing",
                None,
                "ValueError: no such thing",
            ),
            (
                "TypeError: 'NoneType' is not iterable",
                None,
                "TypeError: 'NoneType' is not iterable",
            ),
            (
                "FlightUnauthorizedError: access revoked",
                None,
                "access revoked",
            ),
            (
                "ValueError: BAD_INPUT: no such thing",
                Some("BAD_INPUT"),
                "no such thing",
            ),
            ("RATE_LIMITED: slow down", Some("RATE_LIMITED"), "slow down"),
            ("", None, ""),
        ] {
            let (parsed_code, parsed) = parse_message(raw);
            assert_eq!(parsed_code.as_deref(), code, "{raw}");
            assert_eq!(parsed, message, "{raw}");
        }
        let empty = RemoteStatus::new("", &tonic::Status::unauthenticated(""));
        assert_eq!(empty.user_message(), "UNAUTHENTICATED");
    }

    #[test]
    fn a_refusal_is_found_through_every_wrapper() {
        let status = on_the_wire(tonic::Status::resource_exhausted(
            "QUOTA_EXCEEDED: out of credits",
        ));
        let wrapped = DataFusionError::Context(
            "while reading".into(),
            Box::new(DataFusionError::ArrowError(
                Box::new(ArrowError::ExternalError(Box::new(remote_status_error(
                    "Flight AI stream",
                    &status,
                )))),
                None,
            )),
        );
        let found = find_remote_status(&wrapped).expect("refusal");
        assert_eq!(found.server_code.as_deref(), Some("QUOTA_EXCEEDED"));
        assert_eq!(found.code, tonic::Code::ResourceExhausted);
        let flight = DataFusionError::External(Box::new(FlightError::Tonic(Box::new(status))));
        assert_eq!(
            find_remote_status(&flight).unwrap().message,
            "out of credits"
        );
        assert!(find_remote_status(&DataFusionError::Execution("plain".into())).is_none());
    }

    #[test]
    fn only_transport_signals_are_starting() {
        assert!(is_starting(&starting_status(
            "Flight intermediary returned HTTP 503"
        )));
        // A refused or reset connection: tonic keeps the transport error as the source.
        let mut sourced = tonic::Status::unavailable("tcp connect error");
        sourced.set_source(std::sync::Arc::new(std::io::Error::new(
            std::io::ErrorKind::ConnectionRefused,
            "connection refused",
        )));
        assert!(is_starting(&sourced));
        // The server's own Unavailable, with its reason, is final.
        assert!(!is_starting(&tonic::Status::unavailable(
            "document lane capacity is full"
        )));
        assert!(!is_starting(&tonic::Status::permission_denied(
            "PLAN_INACTIVE: no plan"
        )));
        let mut other = tonic::Status::internal("boom");
        other.metadata_mut().insert(
            STARTING_MARKER,
            tonic::metadata::MetadataValue::from_static("1"),
        );
        assert!(!is_starting(&other), "only Unavailable is ever starting");
    }

    #[test]
    fn every_status_name_round_trips() {
        for code in 0..=16 {
            let code = tonic::Code::from_i32(code);
            assert_eq!(code_from_name(status_name(code)), Some(code));
        }
    }

    #[test]
    fn a_refusal_is_found_in_every_error_a_remote_call_returns() {
        use std::sync::Arc;
        let status = || {
            on_the_wire(tonic::Status::permission_denied(
                "PLAN_INACTIVE: subscribe to continue",
            ))
        };
        let in_datafusion = || remote_status_error("data lease refused", &status());
        let values: Vec<(&str, Box<dyn std::any::Any>)> = vec![
            ("tonic status", Box::new(status())),
            ("flight", Box::new(FlightError::Tonic(Box::new(status())))),
            (
                "flight external",
                Box::new(FlightError::ExternalError(Box::new(in_datafusion()))),
            ),
            (
                "flight arrow",
                Box::new(FlightError::Arrow(ArrowError::ExternalError(Box::new(
                    in_datafusion(),
                )))),
            ),
            ("datafusion", Box::new(in_datafusion())),
            (
                "datafusion context",
                Box::new(in_datafusion().context("while streaming")),
            ),
            (
                "datafusion shared",
                Box::new(DataFusionError::Shared(Arc::new(in_datafusion()))),
            ),
            (
                "datafusion over flight",
                Box::new(DataFusionError::External(Box::new(FlightError::Tonic(
                    Box::new(status()),
                )))),
            ),
            (
                "arrow external",
                Box::new(ArrowError::ExternalError(Box::new(in_datafusion()))),
            ),
            ("terminal", Box::new(TerminalError::of(&in_datafusion()))),
            ("remote", Box::new(RemoteStatus::new("", &status()))),
        ];
        for (name, value) in values {
            let remote = find_remote_status_in(value.as_ref())
                .unwrap_or_else(|| panic!("{name}: no refusal found"));
            assert_eq!(remote.code, tonic::Code::PermissionDenied, "{name}");
            assert_eq!(
                remote.server_code.as_deref(),
                Some("PLAN_INACTIVE"),
                "{name}"
            );
            assert_eq!(remote.user_message(), "subscribe to continue", "{name}");
        }
        // A message, or an error with no status anywhere, is not a refusal.
        assert!(find_remote_status_in(&"plain".to_string()).is_none());
        assert!(find_remote_status_in(&FlightError::protocol("bad frame")).is_none());
        assert!(find_remote_status_in(&TerminalError::message("plain")).is_none());
    }

    #[test]
    fn only_a_status_the_server_sent_is_a_refusal() {
        // tonic keeps a transport failure (an h2 or I/O error) as the status's source.
        let mut transport = tonic::Status::unknown("h2 protocol error: error reading a body");
        transport.set_source(std::sync::Arc::new(std::io::Error::other(
            "connection reset",
        )));
        let starting = starting_status("Flight intermediary returned HTTP 503");
        // A source-less status tonic makes for a local protocol error: no wire evidence.
        let truncated = tonic::Status::unknown(
            "protocol error: missing grpc-status trailer, stream was terminated without a final status",
        );
        for status in [on_the_wire(transport), starting, truncated] {
            assert!(!is_server_sent(&status));
            assert!(find_remote_status_in(&status).is_none());
            let flight = FlightError::Tonic(Box::new(status.clone()));
            assert!(find_remote_status_in(&flight).is_none());
            let error = remote_status_error("media exchange", &status);
            assert!(find_remote_status(&error).is_none());
            assert!(error.to_string().contains("media exchange: "), "{error}");
        }
        assert!(is_server_sent(&on_the_wire(tonic::Status::unavailable(
            "capacity is full"
        ))));
        assert!(!is_server_sent(&tonic::Status::unavailable(
            "capacity is full"
        )));
    }
}
