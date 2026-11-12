"""Minimal GGUF metadata reader — a model's **embedding length**, shape, and classifier contract.

A Boolean classifier GGUF also carries its serving contract under ``chowder.classifier.*``
(:func:`classifier_contract_of`; written by ``tools/convert_boolean_classifier.py``).

``embed`` returns a ``fixed_size_list<float32, N>`` whose ``N`` is the model's embedding
dimension. ``N`` is **not** hardcoded: it is read from the GGUF the ``llama-server`` loads —
the same file, so the plan-time declared ``N`` is guaranteed to equal the runtime vector
width (the Arrow C-Data FFI import schema-checks them). The dimension lives in the GGUF
header as ``<arch>.embedding_length`` (e.g. ``qwen3.embedding_length``), where ``<arch>`` is
``general.architecture``.

This is a tiny, dependency-free reader of the GGUF **header only** (magic + version + the
metadata key/value section, which precedes the tensor data). It does NOT load weights: shape parsing
reads selected scalar keys and seeks past unrelated arrays. Classifier
contract parsing materializes its required strings/arrays, including tokenizer data.
Neither path reads tensor weights. The parser itself remains dependency-free; the path
wrapper reuses Chowder's filesystem-identity and keyed-lock helpers so stable headers are parsed
once. The GGUF spec is stable and llama.cpp owns it; we read only the scalar keys we need.

Spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md (v2/v3, little-endian).
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass
from functools import lru_cache
from typing import BinaryIO

from chowder._keyed_lock import KeyedLocks
from chowder.runtime.artifact_identity import FileIdentitySnapshot, snapshot_local_file

_GGUF_MAGIC = b"GGUF"

# GGUF metadata value types (the `gguf_metadata_value_type` enum), little-endian.
_UINT8, _INT8, _UINT16, _INT16, _UINT32, _INT32, _FLOAT32, _BOOL = range(8)
_STRING, _ARRAY, _UINT64, _INT64, _FLOAT64 = range(8, 13)

# Fixed-width scalar types → (struct format, byte size). ARRAY / STRING are variable.
_FIXED: dict[int, tuple[str, int]] = {
    _UINT8: ("<B", 1),
    _INT8: ("<b", 1),
    _UINT16: ("<H", 2),
    _INT16: ("<h", 2),
    _UINT32: ("<I", 4),
    _INT32: ("<i", 4),
    _FLOAT32: ("<f", 4),
    _BOOL: ("<?", 1),
    _UINT64: ("<Q", 8),
    _INT64: ("<q", 8),
    _FLOAT64: ("<d", 8),
}

_ARCH_KEY = "general.architecture"
_EMB_SUFFIX = ".embedding_length"
_SHAPE_SUFFIXES = (
    _EMB_SUFFIX,
    ".block_count",
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.key_length",
    ".attention.value_length",
)


class GgufError(ValueError):
    """Raised when a file isn't a parseable GGUF or lacks the embedding-length metadata."""


@dataclass(frozen=True, slots=True)
class GgufModelMetadata:
    """Small scalar subset used by the advisory local-runtime cost model."""

    architecture: str | None
    embedding_length: int | None
    block_count: int | None
    head_count: int | None
    kv_head_count: int | None
    key_length: int | None
    value_length: int | None


def _require_bytes(f: BinaryIO, n: int) -> None:
    # Check remaining bytes before read(n), which preallocates and could OOM on a
    # corrupt u64 length. Report a GgufError instead of leaking MemoryError.
    # Use seek rather than fstat to support BytesIO.
    pos = f.tell()
    remaining = f.seek(0, os.SEEK_END) - pos
    f.seek(pos)
    if n > remaining:
        raise GgufError(f"truncated GGUF header (wanted {n} bytes, {remaining} remain)")


def _read(f: BinaryIO, n: int) -> bytes:
    _require_bytes(f, n)
    data = f.read(n)
    if len(data) != n:
        raise GgufError(f"truncated GGUF header (wanted {n} bytes, read {len(data)})")
    return data


def _skip(f: BinaryIO, n: int) -> None:
    _require_bytes(f, n)
    f.seek(n, os.SEEK_CUR)


def _u32(f: BinaryIO) -> int:
    return int(struct.unpack("<I", _read(f, 4))[0])


def _u64(f: BinaryIO) -> int:
    return int(struct.unpack("<Q", _read(f, 8))[0])


def _gstr(f: BinaryIO) -> str:
    """A GGUF string: u64 length + UTF-8 bytes."""
    return _read(f, _u64(f)).decode("utf-8", "replace")


def _skip_value(f: BinaryIO, vtype: int, *, retain: bool) -> object | None:
    """Read a scalar value, or **seek past** an array/string we don't need (returns ``None``).

    Only architecture and model-shape scalar keys
    are ever materialized by the caller; everything else is skipped without allocating — an
    array's elements are advanced over with one ``seek`` (fixed-width) or a per-element length
    walk (strings)."""
    if vtype in _FIXED:
        fmt, size = _FIXED[vtype]
        value: object = struct.unpack(fmt, _read(f, size))[0]
        return value
    if vtype == _STRING:
        if retain:
            return _gstr(f)
        _skip(f, _u64(f))
        return None
    if vtype == _ARRAY:
        elem_type = _u32(f)
        count = _u64(f)
        if elem_type in _FIXED:
            _skip(f, _FIXED[elem_type][1] * count)
        elif elem_type == _STRING:
            for _ in range(count):
                _skip(f, _u64(f))
        else:
            raise GgufError(f"unsupported GGUF array element type {elem_type}")
        return None
    raise GgufError(f"unsupported GGUF metadata value type {vtype}")


def _read_scalars(f: BinaryIO) -> dict[str, object]:
    if _read(f, 4) != _GGUF_MAGIC:
        raise GgufError("not a GGUF file (bad magic)")
    version = _u32(f)
    if version not in (2, 3):
        raise GgufError(f"unsupported GGUF version {version} (need 2 or 3)")
    _u64(f)  # tensor_count — unused
    kv_count = _u64(f)

    values: dict[str, object] = {}
    for _ in range(kv_count):
        key = _gstr(f)
        retain = key == _ARCH_KEY or key.endswith(_SHAPE_SUFFIXES)
        value = _skip_value(f, _u32(f), retain=retain)
        if retain and value is not None:
            values[key] = value
    return values


def read_model_metadata(f: BinaryIO) -> GgufModelMetadata:
    """Read the scalar model-shape metadata needed for advisory memory estimation."""
    values = _read_scalars(f)
    arch_value = values.get(_ARCH_KEY)
    arch = arch_value if isinstance(arch_value, str) else None

    def integer(suffix: str) -> int | None:
        if arch is not None:
            value = values.get(f"{arch}{suffix}")
            if isinstance(value, int):
                return value
        matches = [
            value
            for key, value in values.items()
            if key.endswith(suffix) and isinstance(value, int)
        ]
        return matches[0] if len(matches) == 1 else None

    return GgufModelMetadata(
        architecture=arch,
        embedding_length=integer(_EMB_SUFFIX),
        block_count=integer(".block_count"),
        head_count=integer(".attention.head_count"),
        kv_head_count=integer(".attention.head_count_kv"),
        key_length=integer(".attention.key_length"),
        value_length=integer(".attention.value_length"),
    )


def _embedding_length(metadata: GgufModelMetadata) -> int:
    if metadata.embedding_length is not None:
        return metadata.embedding_length
    raise GgufError(f"GGUF metadata carries no embedding length (arch={metadata.architecture!r})")


def read_embedding_length(f: BinaryIO) -> int:
    """The model's embedding dimension from a GGUF header stream (positioned at byte 0).

    Reads ``general.architecture`` and ``<arch>.embedding_length`` from the metadata KV
    section through the model-shape parser, which also reads other scalar shape keys
    and skips unrelated metadata. Raises :class:`GgufError` if the file isn't a GGUF
    or carries no embedding-length key — the caller turns that into a clear "can't resolve the
    embedding dimension" error (``embed`` never silently degrades to a variable-width list)."""
    return _embedding_length(read_model_metadata(f))


def embedding_length_of(path: str) -> int:
    """The embedding dimension of the GGUF at ``path`` (cached by file identity)."""
    return _embedding_length(model_metadata_of(path))


@lru_cache(maxsize=32)
def _model_metadata_unchanged(
    snapshot: FileIdentitySnapshot,
) -> GgufModelMetadata:
    """Parse one stable filesystem snapshot once.

    The metadata itself depends only on the file bytes.  The snapshot makes replacement or
    mutation of the path a clean cache miss. Only :func:`model_metadata_of` may call this helper,
    after applying the racy-file guard.
    """

    with snapshot.path.open("rb") as stream:
        return read_model_metadata(stream)


_METADATA_PARSE_LOCKS = KeyedLocks[FileIdentitySnapshot]()


def model_metadata_of(path: str) -> GgufModelMetadata:
    """Advisory model-shape metadata from the GGUF, memoized by filesystem identity.

    Candidate cost varies with runtime configuration, but the GGUF shape does not.  A stable model
    is therefore parsed once across every candidate and Engine in this process.  A new path,
    replacement inode, size change, or timestamp change invalidates the memo.  Young and
    future-stamped files bypass it to avoid the same coarse-timestamp collision as git's
    ``racy-clean`` case.
    """

    snapshot = snapshot_local_file(path, label="GGUF")
    if not snapshot.memoizable():
        with snapshot.path.open("rb") as stream:
            return read_model_metadata(stream)
    # functools.lru_cache intentionally permits duplicate function execution on concurrent misses.
    # The keyed lock extends its atomicity across the parse without serializing distinct files.
    with _METADATA_PARSE_LOCKS.hold(snapshot):
        return _model_metadata_unchanged(snapshot)


CLASSIFIER_PREFIX = "chowder.classifier."


def _read_value(f: BinaryIO, vtype: int) -> object:
    """Materialize one value: a scalar, a string, or an array of either (one level deep)."""
    if vtype in _FIXED or vtype == _STRING:
        return _skip_value(f, vtype, retain=True)
    if vtype == _ARRAY:
        elem_type = _u32(f)
        count = _u64(f)
        if elem_type not in _FIXED and elem_type != _STRING:
            raise GgufError(f"unsupported GGUF array element type {elem_type}")
        return [_skip_value(f, elem_type, retain=True) for _ in range(count)]
    raise GgufError(f"unsupported GGUF metadata value type {vtype}")


def read_classifier_contract(f: BinaryIO) -> dict[str, object] | None:
    """The ``chowder.classifier.*`` keys of a Boolean classifier GGUF (prefix stripped), or ``None``
    when the model declares no classifier contract (a generative Boolean model).

    Every other key is skipped as in :func:`read_model_metadata`; only the contract's own values,
    including its embedded tokenizer, are materialized."""
    if _read(f, 4) != _GGUF_MAGIC:
        raise GgufError("not a GGUF file (bad magic)")
    version = _u32(f)
    if version not in (2, 3):
        raise GgufError(f"unsupported GGUF version {version} (need 2 or 3)")
    _u64(f)  # tensor_count — unused
    kv_count = _u64(f)
    contract: dict[str, object] = {}
    for _ in range(kv_count):
        key = _gstr(f)
        vtype = _u32(f)
        if key.startswith(CLASSIFIER_PREFIX):
            contract[key.removeprefix(CLASSIFIER_PREFIX)] = _read_value(f, vtype)
        else:
            _skip_value(f, vtype, retain=False)
    return contract or None


@lru_cache(maxsize=8)
def _classifier_contract_unchanged(
    snapshot: FileIdentitySnapshot,
) -> dict[str, object] | None:
    with snapshot.path.open("rb") as stream:
        return read_classifier_contract(stream)


def classifier_contract_of(path: str) -> dict[str, object] | None:
    """The classifier contract of the GGUF at ``path``, memoized by filesystem identity."""
    snapshot = snapshot_local_file(path, label="GGUF")
    if not snapshot.memoizable():
        with snapshot.path.open("rb") as stream:
            return read_classifier_contract(stream)
    with _METADATA_PARSE_LOCKS.hold(snapshot):
        return _classifier_contract_unchanged(snapshot)
