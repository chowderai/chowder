//! SQL error types and normalization across DataFusion and Arrow boundaries.

use datafusion::arrow::error::ArrowError;
use datafusion::common::DataFusionError;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use crate::flight::remote_status::{find_remote_status, find_remote_status_in_arrow, RemoteStatus};
use crate::query_cancel::{PythonCancellation, QueryCancellation};

pyo3::create_exception!(
    chowder._native,
    QueryCancelledError,
    pyo3::exceptions::PyInterruptedError
);
pyo3::create_exception!(chowder._native, SQLError, PyRuntimeError);
pyo3::create_exception!(chowder._native, SQLPlanningError, SQLError);
pyo3::create_exception!(chowder._native, SQLExecutionError, SQLError);
#[derive(Clone, Copy)]
pub(crate) enum SqlErrorPhase {
    Planning,
    Execution,
}

impl SqlErrorPhase {
    fn new_err(self, message: String) -> PyErr {
        match self {
            Self::Planning => SQLPlanningError::new_err(message),
            Self::Execution => SQLExecutionError::new_err(message),
        }
    }
}

fn nonempty_error_message(message: String, fallback: impl FnOnce() -> String) -> String {
    let message = message.trim();
    if message.is_empty() {
        fallback().trim().to_string()
    } else {
        message.to_string()
    }
}

pub(super) fn arrow_error_message(error: &ArrowError) -> String {
    let message = match error {
        ArrowError::ExternalError(source) => {
            if let Some(error) = source.downcast_ref::<DataFusionError>() {
                return datafusion_error_message(error);
            }
            if let Some(error) = source.downcast_ref::<ArrowError>() {
                return arrow_error_message(error);
            }
            source.to_string()
        }
        ArrowError::NotYetImplemented(message)
        | ArrowError::CastError(message)
        | ArrowError::MemoryError(message)
        | ArrowError::ParseError(message)
        | ArrowError::SchemaError(message)
        | ArrowError::ComputeError(message)
        | ArrowError::ArithmeticOverflow(message)
        | ArrowError::CsvError(message)
        | ArrowError::JsonError(message)
        | ArrowError::AvroError(message)
        | ArrowError::IpcError(message)
        | ArrowError::InvalidArgumentError(message)
        | ArrowError::ParquetError(message)
        | ArrowError::CDataInterface(message) => message.clone(),
        ArrowError::IoError(message, _) => message.clone(),
        ArrowError::DivideByZero => "division by zero".to_string(),
        ArrowError::DictionaryKeyOverflowError => {
            "dictionary key is larger than its key type".to_string()
        }
        ArrowError::RunEndIndexOverflowError => "run-end encoded array index overflow".to_string(),
        ArrowError::OffsetOverflowError(offset) => {
            format!("offset overflow at {offset}")
        }
    };
    nonempty_error_message(message, || error.to_string())
}

fn datafusion_error_message(error: &DataFusionError) -> String {
    let message = match error {
        DataFusionError::Context(context, source) => {
            format!("{context}\ncaused by\n{}", datafusion_error_message(source))
        }
        DataFusionError::Diagnostic(_, source) => datafusion_error_message(source),
        DataFusionError::Collection(errors) => errors
            .iter()
            .map(datafusion_error_message)
            .collect::<Vec<_>>()
            .join("\n"),
        DataFusionError::Shared(source) => datafusion_error_message(source),
        DataFusionError::ArrowError(error, _) => arrow_error_message(error),
        DataFusionError::SQL(parser, _) => {
            let rendered = parser.to_string();
            rendered
                .strip_prefix("sql parser error: ")
                .unwrap_or(&rendered)
                .to_string()
        }
        DataFusionError::External(source) => {
            if let Some(error) = source.downcast_ref::<DataFusionError>() {
                return datafusion_error_message(error);
            }
            if let Some(error) = source.downcast_ref::<ArrowError>() {
                return arrow_error_message(error);
            }
            source.to_string()
        }
        _ => error.message().into_owned(),
    };
    nonempty_error_message(message, || error.strip_backtrace())
}

/// Preserve one public error contract across SQL planning and physical execution. Cancellation
/// markers cross several DataFusion error boundaries as text; only the owning cancelled token may
/// translate them back to their original Python interruption type. Ordinary failures use a typed
/// phase and expose the useful message without DataFusion's nested variant labels.
pub(super) fn map_query_error(
    error: &DataFusionError,
    cancellation: &QueryCancellation,
    phase: SqlErrorPhase,
) -> PyErr {
    let rendered = error.strip_backtrace();
    if PythonCancellation::from_cancelled_message(&rendered, cancellation).is_some() {
        cancellation.take_pyerr()
    } else if let Some(remote) = find_remote_status(error) {
        remote_status_pyerr(phase, &remote, datafusion_error_message(error))
    } else {
        phase.new_err(datafusion_error_message(error))
    }
}

/// An Arrow stream error as the public SQL error, keeping a remote refusal structured.
pub(super) fn map_stream_error(error: &ArrowError) -> PyErr {
    match find_remote_status_in_arrow(error) {
        Some(remote) => remote_status_pyerr(
            SqlErrorPhase::Execution,
            &remote,
            arrow_error_message(error),
        ),
        None => SQLExecutionError::new_err(arrow_error_message(error)),
    }
}

/// A remote server's refusal as one typed SQL error: its message is the server's message,
/// `status` names the gRPC status and `code` is the server's code (or `None`). The full chain
/// Chowder received is the error's `__cause__`.
pub(crate) fn remote_status_pyerr(
    phase: SqlErrorPhase,
    remote: &RemoteStatus,
    chain: String,
) -> PyErr {
    let error = phase.new_err(remote.user_message());
    Python::attach(|py| {
        let value = error.value(py);
        // Attribute writes on a fresh exception instance cannot fail in practice; a failure
        // would only lose the structured fields, never the error itself.
        let _ = value.setattr("status", remote.status_name());
        let _ = value.setattr("code", remote.server_code.clone());
        error.set_cause(py, Some(PyRuntimeError::new_err(chain)));
    });
    error
}

/// The remote refusal a Python error carries, when it is one Chowder raised.
pub(crate) fn remote_status_of(py: Python<'_>, error: &PyErr) -> Option<RemoteStatus> {
    let value = error.value(py);
    if !value.is_instance_of::<SQLError>() {
        return None;
    }
    let status: Option<String> = value.getattr("status").ok()?.extract().ok()?;
    let code = crate::flight::remote_status::code_from_name(&status?)?;
    let server_code: Option<String> = value.getattr("code").ok()?.extract().ok()?;
    let message = value.str().ok()?.to_string();
    // Keep the chain Chowder first received (the error's cause) for debugging.
    let chain = error.cause(py).map(|cause| cause.to_string()).map(|cause| {
        cause
            .strip_prefix("RuntimeError: ")
            .unwrap_or(&cause)
            .to_string()
    });
    Some(RemoteStatus {
        context: String::new(),
        code,
        server_code,
        raw: message.clone(),
        message,
        chain,
    })
}
#[cfg(test)]
mod error_mapping_tests {
    use super::*;
    use crate::query_cancel::CANCELLED_MARKER;
    use datafusion::sql::sqlparser::parser::ParserError;

    #[test]
    fn structural_error_messages_preserve_context_and_remove_variant_labels() {
        let arrow = DataFusionError::ArrowError(
            Box::new(ArrowError::ParseError(
                "Error parsing timestamp from 'nope'".into(),
            )),
            None,
        );
        assert_eq!(
            datafusion_error_message(&arrow),
            "Error parsing timestamp from 'nope'"
        );

        let parser = DataFusionError::SQL(
            Box::new(ParserError::ParserError(
                "Expected: an SQL statement".into(),
            )),
            None,
        )
        .context("UPDATE operation on table 'items'");
        assert_eq!(
            datafusion_error_message(&parser),
            "UPDATE operation on table 'items'\ncaused by\nExpected: an SQL statement"
        );

        let payload_prefix =
            DataFusionError::External(Box::new(std::io::Error::other("IO error: disk is full")));
        assert_eq!(
            datafusion_error_message(&payload_prefix),
            "IO error: disk is full"
        );

        let empty = DataFusionError::Execution(String::new());
        assert_eq!(datafusion_error_message(&empty), "Execution error:");

        let internal =
            datafusion_error_message(&DataFusionError::Internal("broken invariant".into()));
        assert!(internal.contains("DataFusion's code"));
    }

    #[test]
    fn query_error_mapping_is_typed_normalized_and_restores_cancellation() {
        Python::initialize();
        let cancellation = QueryCancellation::default();
        let planning = map_query_error(
            &DataFusionError::Plan("optimizer failed".into()),
            &cancellation,
            SqlErrorPhase::Planning,
        );
        Python::attach(|py| {
            assert!(planning.is_instance_of::<SQLPlanningError>(py));
            assert!(planning.is_instance_of::<SQLError>(py));
            assert!(planning.is_instance_of::<PyRuntimeError>(py));
            assert_eq!(
                planning.value(py).str().unwrap().to_string_lossy(),
                "optimizer failed"
            );
        });

        let execution = map_query_error(
            &DataFusionError::Execution("source failed".into()),
            &cancellation,
            SqlErrorPhase::Execution,
        );
        Python::attach(|py| {
            assert!(execution.is_instance_of::<SQLExecutionError>(py));
            assert!(execution.is_instance_of::<SQLError>(py));
            assert_eq!(
                execution.value(py).str().unwrap().to_string_lossy(),
                "source failed"
            );
        });

        cancellation.cancel();
        let cancelled = map_query_error(
            &DataFusionError::Execution(format!("DataFusion external error: {CANCELLED_MARKER}")),
            &cancellation,
            SqlErrorPhase::Execution,
        );
        Python::attach(|py| {
            assert!(cancelled.is_instance_of::<QueryCancelledError>(py));
        });
    }
}
