//! One authoritative durable-result cache.
//!
//! LMDB is the catalog and the inline value plane. Large streaming payloads are encoded into
//! cache-owned files, but a file is a hit only while a live LMDB descriptor points to it. This is
//! intentionally the local analogue of Redis metadata/inline values plus object-storage blobs.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, Weak};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use heed::types::Bytes;
use heed::{env_closing_event, Database, Env, EnvOpenOptions};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};

mod catalog;
mod core;
mod entry;
mod external;
mod inline;
mod inline_staging;
mod key;
mod maintenance;
mod policy;
mod python;

use catalog::{open_catalog, CatalogHandle};
use entry::{
    classify_entry, decode_entry, CatalogCounters, Entry, EntryVerdict, ExternalDescriptor,
    InlineCandidate, InlineReadProbe, ObservedEntry, Placement, ResultKind, Storage,
};
#[cfg(test)]
use external::publish_immutable_with;
use external::{
    cleanup_stale_files, safe_relative_path, unlink_after_commit, unlink_with_failures,
};
use key::{now_ms, recency_key};
use maintenance::KindSnapshot;
use policy::{
    accounting_in_txn, budget_in_txn, compute_accounting, get_u64, live_bytes_in_txn,
    put_accounting, put_u64, recompute_accounting,
};

pub(crate) use core::ResultCacheCore;
pub(crate) use entry::{EntryKey, InlineHit};
pub(crate) use inline_staging::InlineStaging;
pub(crate) use key::framed_key;
pub(crate) use python::ResultCache;

#[cfg(test)]
mod tests;

const KEY_FORMAT_VERSION: u8 = 1;
const ENTRY_FORMAT_VERSION: u8 = 1;
const CATALOG_LAYOUT_VERSION: u64 = 1;
const LOW_WATER_NUM: u64 = 9;
const LOW_WATER_DEN: u64 = 10;
#[cfg(not(test))]
const MAX_PENDING_TOUCHES: usize = 4_096;
#[cfg(test)]
const MAX_PENDING_TOUCHES: usize = 8;
#[cfg(not(test))]
const MAP_SIZE_64: usize = 16usize << 30; // sparse virtual ceiling; not resident memory
#[cfg(test)]
const MAP_SIZE_64: usize = 8usize << 20;
const MAP_SIZE_32: usize = 1usize << 30;
const META_BUDGET: &[u8] = b"budget-bytes";
const META_CATALOG_LAYOUT: &[u8] = b"catalog-layout-version";
const META_KEY_FORMAT: &[u8] = b"key-format-version";
const META_ACCOUNTING: &[u8] = b"accounting-v1";
const ORPHAN_GRACE: Duration = Duration::from_secs(24 * 60 * 60);
const METADATA_UTF8_CODEC: &str = "metadata-utf8-v1";
const ARROW_IPC_STREAM_CODEC: &str = "arrow-ipc-stream-v1";
static PUBLICATION_COUNTER: AtomicU64 = AtomicU64::new(0);
