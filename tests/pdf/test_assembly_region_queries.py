"""Real text queries prove orphan/rotation recovery cannot re-read neighboring content."""

from __future__ import annotations

from chowder._native import (
    build_orphan_text_block,
    build_rotated_text_blocks,
    partition_rotated_chars,
)
from chowder.pdf.text import (
    detect_text_lines,
    extract_page_tokens,
    extract_region_text,
    open_page_text,
)
from chowder.pdf.types import BBoxPx


def _pdf(operations: str) -> bytes:
    stream = operations.encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 400] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.7\n")
    offsets = []
    for i, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(out)


def test_orphan_paragraph_reads_its_lines_without_their_neighbor() -> None:
    pdf = _pdf(
        "BT /F1 12 Tf 1 0 0 1 50 300 Tm (NEIGHBOR) Tj ET\n"
        "BT /F1 12 Tf 1 0 0 1 400 300 Tm (TAIL) Tj ET\n"
        "BT /F1 12 Tf 1 0 0 1 50 275 Tm (CONTINUATION) Tj ET\n"
    )
    ctx = open_page_text(pdf, 72.0)
    try:
        chars, w, h = extract_page_tokens(pdf, 72.0, session=ctx.session)
        owned = [c for c in chars if c.bbox[0] > 390 or c.bbox[1] > 110]
        lines = detect_text_lines(owned, (0.0, 0.0), BBoxPx((0.0, 0.0, w, h)))
        assert len(lines) == 2
        block = build_orphan_text_block(list(reversed(lines)), ctx)
        assert block is not None
        assert block.text == "TAIL\nCONTINUATION"
        assert block.source == "text_extract"
        # Prove this fixture discriminates per-line queries from a tempting union-bbox query.
        assert "NEIGHBOR" in extract_region_text(ctx, block.bbox_px)
    finally:
        ctx.close()


def test_rotated_margin_runs_do_not_read_the_body_between_them() -> None:
    pdf = _pdf(
        "BT /F1 12 Tf 0 1 -1 0 20 100 Tm (LEFT) Tj ET\n"
        "BT /F1 12 Tf 1 0 0 1 250 115 Tm (BODY) Tj ET\n"
        "BT /F1 12 Tf 0 1 -1 0 570 100 Tm (RIGHT) Tj ET\n"
    )
    ctx = open_page_text(pdf, 72.0)
    try:
        chars, _, _ = extract_page_tokens(pdf, 72.0, session=ctx.session)
        _, rotated = partition_rotated_chars(chars)
        assert len(rotated) >= len("LEFTRIGHT")
        blocks = build_rotated_text_blocks(rotated, ctx)
        assert {block.text for block in blocks} == {"LEFT", "RIGHT"}
        union = BBoxPx(
            (
                min(c.bbox[0] for c in rotated),
                min(c.bbox[1] for c in rotated),
                max(c.bbox[2] for c in rotated),
                max(c.bbox[3] for c in rotated),
            )
        )
        assert "BODY" in extract_region_text(ctx, union)
    finally:
        ctx.close()
