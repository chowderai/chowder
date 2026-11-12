"""PR274: block-read, cancellation and key-identity regressions."""

import random
import zlib

import pytest
from chowder import Engine
from chowder._native import RemoteSource
from chowder.pdf._pdfium import page_count, page_count_path


def object_stream_pdf(compressed):
    # Put the page tree after >1 MiB of deterministic, poorly compressible data.
    filler = random.Random(274).randbytes(1_500_000).hex().encode()
    objects = [
        (4, b"<" + filler + b">"),
        (1, b"<< /Type /Catalog /Pages 2 0 R >>"),
        (2, b"<< /Type /Pages /Kids [3 0 R 6 0 R 7 0 R] /Count 3 >>"),
        *[(n, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] >>") for n in (3, 6, 7)],
    ]
    header, body = bytearray(), bytearray()
    for number, data in objects:
        header += f"{number} {len(body)} ".encode()
        body += data + b"\n"
    raw = header + b"\n" + body
    data = zlib.compress(raw) if compressed else raw
    assert len(data) > 1024 * 1024
    out = bytearray(b"%PDF-1.5\n")
    object_offset = len(out)
    filter_spec = " /Filter /FlateDecode" if compressed else ""
    out += (
        (
            f"5 0 obj\n<< /Type /ObjStm /N 6 /First {len(header) + 1} "
            f"/Length {len(data)}{filter_spec} >>\nstream\n"
        ).encode()
        + data
        + b"\nendstream\nendobj\n"
    )
    xref_offset = len(out)
    indices = {number: index for index, (number, _) in enumerate(objects)}
    rows = []
    for number in range(9):
        if number in indices:
            kind, field, generation = 2, 5, indices[number]
        elif number in (5, 8):
            kind, field, generation = 1, object_offset if number == 5 else xref_offset, 0
        else:
            kind, field, generation = 0, 0, 0
        rows.append(bytes([kind]) + field.to_bytes(4, "big") + bytes([generation]))
    xref = b"".join(rows)
    out += (
        (
            f"8 0 obj\n<< /Type /XRef /Size 9 /W [1 4 1] /Root 1 0 R "
            f"/Length {len(xref)} >>\nstream\n"
        ).encode()
        + xref
        + b"\nendstream\nendobj\n"
    )
    out += f"startxref\n{xref_offset}\n%%EOF\n".encode()
    return bytes(out)


@pytest.mark.parametrize("compressed", [False, True])
def test_large_pdf_object_stream_count_matches_byte_reader(tmp_path, compressed):
    payload = object_stream_pdf(compressed)
    path = tmp_path / "large-object-stream.pdf"
    path.write_bytes(payload)
    assert page_count(payload) == 3
    assert page_count_path(path) == 3
    with Engine(progress=False, cache_dir=str(tmp_path / "cache")) as engine:
        assert engine.sql(f"SELECT count(*) AS n FROM read_documents('{path}')").to_arrow_table()[
            "n"
        ].to_pylist() == [3]


def test_remote_empty_key_segment_is_rejected_without_normalization():
    with pytest.raises(ValueError, match=r"invalid object key.*empty path segment"):
        RemoteSource.from_url("http://127.0.0.1:1/reports//q3.pdf")
