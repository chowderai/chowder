"""Shared little-endian GGUF v3 fixture writer for inference mocks and header-reader tests.

Encodes magic, version, strings and metadata tags consistently across fixtures.
See https://github.com/ggml-org/ggml/blob/master/python/chowder/llm/gguf_meta.py.
"""

from __future__ import annotations

import struct
from pathlib import Path

_UINT32 = 4
_FLOAT32 = 6
_STRING = 8
_ARRAY = 9


def gguf_string(s: str) -> bytes:
    """A GGUF string: u64 length + UTF-8 bytes."""
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_string(key: str, val: str) -> bytes:
    return gguf_string(key) + struct.pack("<I", _STRING) + gguf_string(val)


def kv_u32(key: str, val: int) -> bytes:
    return gguf_string(key) + struct.pack("<I", _UINT32) + struct.pack("<I", val)


def kv_str_array(key: str, vals: list[str]) -> bytes:
    body = struct.pack("<I", _STRING) + struct.pack("<Q", len(vals))
    body += b"".join(gguf_string(v) for v in vals)
    return gguf_string(key) + struct.pack("<I", _ARRAY) + body


def kv_f32_array(key: str, vals: list[float]) -> bytes:
    body = struct.pack("<I", _FLOAT32) + struct.pack("<Q", len(vals))
    body += b"".join(struct.pack("<f", v) for v in vals)
    return gguf_string(key) + struct.pack("<I", _ARRAY) + body


def gguf_bytes(kvs: list[bytes], *, version: int = 3, tensor_count: int = 0) -> bytes:
    """A complete GGUF file: header (magic + version + tensor/kv counts) followed by the encoded
    metadata key/value entries ``kvs`` (no tensor data)."""
    header = b"GGUF" + struct.pack("<I", version)
    header += struct.pack("<Q", tensor_count) + struct.pack("<Q", len(kvs))
    return header + b"".join(kvs)


def write_minimal_gguf(path: Path, embedding_length: int = 1024, arch: str = "qwen3") -> None:
    """Write a VALID minimal GGUF (``general.architecture`` + ``<arch>.embedding_length``, no
    tensors) reporting ``embedding_length`` — so ``resolve_embed_dim`` reads a real dimension off
    the mock's dummy model instead of choking on a stub byte string. The dimension must match the
    width the mock's embed callback returns, or every row is a dimension-mismatch error."""
    path.write_bytes(
        gguf_bytes(
            [
                kv_string("general.architecture", arch),
                kv_u32(f"{arch}.embedding_length", embedding_length),
            ]
        )
    )
