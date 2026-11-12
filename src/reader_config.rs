//! Native carrier for the engine's source-admission request.
//!
//! DataFusion session extensions preserve this independently of query partition
//! count. Reader implementations apply it at their existing execution boundary.

use datafusion::execution::config::SessionConfig;
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ReaderConfig {
    pub(crate) source_concurrency: NonZeroUsize,
}

impl Default for ReaderConfig {
    fn default() -> Self {
        Self {
            source_concurrency: NonZeroUsize::new(4).unwrap(),
        }
    }
}

impl ReaderConfig {
    pub(crate) fn from_session(config: &SessionConfig) -> Self {
        config
            .get_extension::<Self>()
            .map(|value| *value)
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn source_request_survives_session_cloning_without_changing_partitions() {
        let config = SessionConfig::new()
            .with_target_partitions(16)
            .with_extension(Arc::new(ReaderConfig {
                source_concurrency: NonZeroUsize::new(2).unwrap(),
            }));
        let query = config.clone();
        assert_eq!(
            ReaderConfig::from_session(&query).source_concurrency.get(),
            2
        );
        assert_eq!(query.target_partitions(), 16);
        assert_eq!(
            ReaderConfig::from_session(&SessionConfig::new())
                .source_concurrency
                .get(),
            4
        );
    }
}
