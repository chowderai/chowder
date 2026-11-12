use super::*;

pub(crate) type EntryKey = [u8; 32];
pub(super) type InlineReadProbe = (Vec<Option<InlineCandidate>>, Option<String>);
pub(super) type ExternalDescriptor = (PathBuf, u64, String, String);

#[derive(Clone)]
pub(crate) struct InlineHit {
    pub(crate) value: Vec<u8>,
    pub(crate) observed_descriptor: Vec<u8>,
}

pub(super) struct ObservedEntry {
    pub(super) key: EntryKey,
    pub(super) descriptor: Vec<u8>,
}

pub(super) struct InlineCandidate {
    pub(super) key: EntryKey,
    pub(super) value: Option<Vec<u8>>,
    pub(super) payload_bytes: u64,
    pub(super) payload_checksum: String,
    pub(super) observed_descriptor: Vec<u8>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub(super) struct CatalogCounters {
    pub(super) entries: u64,
    pub(super) live_bytes: u64,
    pub(super) inline_bytes: u64,
    pub(super) external_bytes: u64,
    pub(super) kinds: HashMap<String, KindSnapshot>,
}

impl CatalogCounters {
    pub(super) fn add(&mut self, entry: &Entry) {
        self.entries = self.entries.saturating_add(1);
        self.live_bytes = self.live_bytes.saturating_add(entry.payload_bytes);
        match &entry.storage {
            Storage::Inline => {
                self.inline_bytes = self.inline_bytes.saturating_add(entry.payload_bytes)
            }
            Storage::External { .. } => {
                self.external_bytes = self.external_bytes.saturating_add(entry.payload_bytes)
            }
        }
        let kind = self
            .kinds
            .entry(entry.kind.label().to_string())
            .or_default();
        kind.entries = kind.entries.saturating_add(1);
        kind.bytes = kind.bytes.saturating_add(entry.payload_bytes);
    }

    pub(super) fn remove(&mut self, entry: &Entry) {
        self.entries = self.entries.saturating_sub(1);
        self.live_bytes = self.live_bytes.saturating_sub(entry.payload_bytes);
        match &entry.storage {
            Storage::Inline => {
                self.inline_bytes = self.inline_bytes.saturating_sub(entry.payload_bytes)
            }
            Storage::External { .. } => {
                self.external_bytes = self.external_bytes.saturating_sub(entry.payload_bytes)
            }
        }
        let label = entry.kind.label();
        if let Some(kind) = self.kinds.get_mut(label) {
            kind.entries = kind.entries.saturating_sub(1);
            kind.bytes = kind.bytes.saturating_sub(entry.payload_bytes);
            if kind.entries == 0 {
                self.kinds.remove(label);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ResultKind {
    Ai,
    Document,
    Transcript,
    Media,
    Metadata,
}

impl ResultKind {
    pub(super) fn from_external_namespace(namespace: Option<&str>) -> Option<Self> {
        match namespace {
            None | Some("document") => Some(Self::Document),
            Some("transcript") => Some(Self::Transcript),
            Some("media") => Some(Self::Media),
            Some(_) => None,
        }
    }

    pub(super) fn label(self) -> &'static str {
        match self {
            Self::Ai => "ai",
            Self::Document => "document",
            Self::Transcript => "transcript",
            Self::Media => "media",
            Self::Metadata => "metadata",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(super) enum Storage {
    Inline,
    External { relative_path: String },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Entry {
    #[serde(rename = "format_version")]
    pub(super) entry_format_version: u8,
    pub(super) kind: ResultKind,
    pub(super) codec: String,
    pub(super) storage: Storage,
    pub(super) payload_bytes: u64,
    pub(super) payload_checksum: String,
    pub(super) created_ms: u64,
    pub(super) accessed_ms: u64,
}

pub(super) enum EntryVerdict {
    Compatible(Entry),
    Stale,
    Corrupt(String),
}

#[derive(Clone, Copy)]
pub(super) enum Placement {
    Inline,
    External,
}

pub(super) fn decode_entry(encoded: &[u8]) -> EntryVerdict {
    let entry = match serde_json::from_slice::<Entry>(encoded) {
        Ok(entry) => entry,
        Err(error) => {
            return EntryVerdict::Corrupt(format!("invalid result-cache descriptor: {error}"));
        }
    };
    if entry.entry_format_version != ENTRY_FORMAT_VERSION {
        return EntryVerdict::Stale;
    }
    if !crate::content_hash::is_sha256_hex(&entry.payload_checksum) {
        return EntryVerdict::Corrupt("invalid result-cache payload checksum".to_string());
    }
    if let Storage::External { relative_path } = &entry.storage {
        if safe_relative_path(relative_path).is_none() {
            return EntryVerdict::Corrupt("invalid external result-cache locator".to_string());
        }
    }
    EntryVerdict::Compatible(entry)
}

pub(super) fn classify_entry(
    encoded: &[u8],
    expected_kind: ResultKind,
    expected_codec: &str,
    expected_placement: Placement,
) -> EntryVerdict {
    let entry = match decode_entry(encoded) {
        EntryVerdict::Compatible(entry) => entry,
        verdict => return verdict,
    };
    if entry.kind != expected_kind {
        return EntryVerdict::Corrupt(
            "result-cache key kind does not match its descriptor".to_string(),
        );
    }
    if entry.codec != expected_codec {
        return EntryVerdict::Stale;
    }
    let placement_matches = matches!(
        (expected_placement, &entry.storage),
        (Placement::Inline, Storage::Inline) | (Placement::External, Storage::External { .. })
    );
    if !placement_matches {
        return EntryVerdict::Corrupt(
            "result-cache descriptor placement does not match its keyspace".to_string(),
        );
    }
    EntryVerdict::Compatible(entry)
}

impl Entry {
    pub(super) fn external_path(&self, root: &Path) -> Option<PathBuf> {
        let Storage::External { relative_path } = &self.storage else {
            return None;
        };
        safe_relative_path(relative_path).map(|relative| root.join(relative))
    }
}
