"""Shared extension-to-source-kind mapping for SQL path routing and directory expansion.

Bare paths infer their source kind; explicit readers expand directories using the
reader's kind. Keep this module free of producer dependencies to avoid import cycles.
"""

from __future__ import annotations

IMAGE_EXTS = frozenset({"jpg", "jpeg", "png", "webp", "gif", "bmp", "tif", "tiff"})
VIDEO_EXTS = frozenset({"mp4", "mov", "mkv", "webm", "avi", "m4v"})
AUDIO_EXTS = frozenset({"mp3", "wav", "flac", "m4a", "aac", "ogg", "oga", "opus", "wma"})
DOCUMENT_EXTS = frozenset({"pdf"})
TEXT_EXTS = frozenset({"txt", "log"})
# .json and .jsonl both use NDJSON: one JSON value per line (read_json).
JSON_EXTS = frozenset({"json", "jsonl"})
CSV_EXTS = frozenset({"csv"})  # header row → typed columns, native CsvFormat (read_csv)
PARQUET_EXTS = frozenset({"parquet"})  # columnar; typed schema + row-group stats (read_parquet)
MCAP_EXTS = frozenset({"mcap"})  # indexed multimodal message container (native read_mcap)

EXTS_BY_KIND = {
    "image": IMAGE_EXTS,
    "video": VIDEO_EXTS,
    "audio": AUDIO_EXTS,
    "document": DOCUMENT_EXTS,
    "text": TEXT_EXTS,
    "json": JSON_EXTS,
    "csv": CSV_EXTS,
    "parquet": PARQUET_EXTS,
    "mcap": MCAP_EXTS,
}

# Keep irregular SQL function names centralized for routing and diagnostics.
READ_FN_BY_KIND = {
    "document": "read_documents",
    "image": "read_images",
    "video": "read_videos",
    "audio": "read_audio",
    "text": "read_text",
    "json": "read_json",
    "csv": "read_csv",
    "parquet": "read_parquet",
    "mcap": "read_mcap",
}

# Keep this in lockstep with Rust's `NATIVE_TVFS`.
NATIVE_KINDS = frozenset({"text", "json", "csv", "parquet", "mcap"})

# Share phase names between producers and physical LIMIT reporting.
SOURCE_PROGRESS_PHASE_IDS = {
    "document": "source.documents",
    "image": "source.read.image",
    "video": "source.read.video",
    "audio": "source.read.audio",
}

# Media keeps source ownership on the client and can offload incremental decoding
# and transcription over Flight; see
# src/flight/mod.rs, "Media and document sources".
MEDIA_KINDS = frozenset({"video", "audio"})
