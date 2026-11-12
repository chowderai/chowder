// CHOWDER PATCH: name-resolution switch — this whole file is Chowder's.

//! Chowder's session options, namespace `chowder`.
//!
//! `SET chowder.sql.name_resolution_extensions = false` makes this binder resolve names exactly as
//! stock DataFusion: no lateral column aliases, no nested paths on outer columns, no dot field
//! access on expression results. A session without the extension registered behaves as `true`.
//! See Chowder's vendor/datafusion-sql/PROVENANCE.txt.
//!
//! `SET chowder.num_gpus = N` asks for N GPUs for each GPU stage of this session's later queries on
//! a remote location (1 to [`MAX_NUM_GPUS`]); `RESET chowder.num_gpus` returns to the Engine's
//! value. See Chowder's src/flight/reservation.rs.

use std::any::Any;

use datafusion_common::config::{ConfigEntry, ConfigExtension, ConfigOptions, ExtensionOptions};
use datafusion_common::{Result, config_err};

const KEY: &str = "sql.name_resolution_extensions";
const NUM_GPUS: &str = "num_gpus";
/// The most GPUs one GPU stage may ask for: the protocol bound. Servers apply their own limits.
pub const MAX_NUM_GPUS: u64 = 64;

/// Chowder's session options, namespace `chowder`.
#[derive(Debug, Clone)]
pub struct ChowderSqlOptions {
    /// When false, names resolve exactly as in stock DataFusion (all Chowder fallbacks off).
    pub name_resolution_extensions: bool,
    /// GPUs for each GPU stage of a query, set by `SET chowder.num_gpus`; `None` defers to the
    /// Engine's `num_gpus`, then the server's default.
    pub num_gpus: Option<u64>,
    /// Whether the session runs on a remote location: only then does `num_gpus` apply. Fixed when
    /// the session is built; not an option.
    remote: bool,
}

impl Default for ChowderSqlOptions {
    fn default() -> Self {
        Self {
            name_resolution_extensions: true,
            num_gpus: None,
            remote: false,
        }
    }
}

impl ChowderSqlOptions {
    /// The options of a session on a remote location (`remote`) or an in-process one.
    pub fn for_session(remote: bool) -> Self {
        Self {
            remote,
            ..Self::default()
        }
    }

    /// Return `chowder.<key>` to its default (`RESET chowder.<key>`).
    pub fn reset(&mut self, key: &str) -> Result<()> {
        match key {
            KEY => self.name_resolution_extensions = true,
            NUM_GPUS => self.num_gpus = None,
            _ => return config_err!("unknown option chowder.{key}; known: {}", known()),
        }
        Ok(())
    }
}

fn known() -> String {
    format!("chowder.{KEY}, chowder.{NUM_GPUS}")
}

/// Parse a `num_gpus` value: an integer from 1 to [`MAX_NUM_GPUS`], named in every error.
pub fn parse_num_gpus(value: &str) -> Result<u64> {
    match value.trim().parse::<u64>() {
        Ok(n) if (1..=MAX_NUM_GPUS).contains(&n) => Ok(n),
        _ => config_err!(
            "chowder.{NUM_GPUS}: expected an integer from 1 to {MAX_NUM_GPUS}, got {value:?}"
        ),
    }
}

impl ExtensionOptions for ChowderSqlOptions {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn cloned(&self) -> Box<dyn ExtensionOptions> {
        Box::new(self.clone())
    }

    fn set(&mut self, key: &str, value: &str) -> Result<()> {
        match key {
            KEY => {
                self.name_resolution_extensions = value.parse().map_err(|e| {
                    datafusion_common::DataFusionError::Configuration(format!(
                        "chowder.{KEY}: expected true or false, got {value:?}: {e}"
                    ))
                })?;
            }
            NUM_GPUS => {
                if !self.remote {
                    return config_err!("num_gpus applies to a remote location");
                }
                self.num_gpus = Some(parse_num_gpus(value)?);
            }
            _ => return config_err!("unknown option chowder.{key}; known: {}", known()),
        }
        Ok(())
    }

    fn entries(&self) -> Vec<ConfigEntry> {
        vec![
            ConfigEntry {
                key: format!("chowder.{KEY}"),
                value: Some(self.name_resolution_extensions.to_string()),
                description: "When false, SQL names resolve exactly as in stock DataFusion: no \
                              lateral column aliases, nested paths on outer columns, or \
                              expr.field access.",
            },
            ConfigEntry {
                key: format!("chowder.{NUM_GPUS}"),
                value: self.num_gpus.map(|n| n.to_string()),
                description: "GPUs for each GPU stage of a query on a remote location, 1 to 64. \
                              Unset uses the Engine's num_gpus, then the server's default.",
            },
        ]
    }
}

impl ConfigExtension for ChowderSqlOptions {
    const PREFIX: &'static str = "chowder";
}

/// Whether Chowder's name-resolution fallbacks are on for a session's options.
pub(crate) fn enabled(options: &ConfigOptions) -> bool {
    options
        .extensions
        .get::<ChowderSqlOptions>()
        .is_none_or(|o| o.name_resolution_extensions)
}

/// The session's `chowder.num_gpus`, when set.
pub fn num_gpus(options: &ConfigOptions) -> Option<u64> {
    options
        .extensions
        .get::<ChowderSqlOptions>()
        .and_then(|o| o.num_gpus)
}
