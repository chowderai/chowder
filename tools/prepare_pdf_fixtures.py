"""Generate deterministic Chowder-authored PDF regression inputs without external assets.

Run: python tools/prepare_pdf_fixtures.py tests/data
Only Python's standard library is required. No fonts are embedded: /Helvetica
is a PDF base font resolved by the reader. All visible prose and RGB pixels are
synthetic. These fixtures test structure and geometry, not historical corpus quality.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _stream(content: bytes, entries: bytes = b"") -> bytes:
    return (
        b"<< "
        + entries
        + b" /Length "
        + str(len(content)).encode()
        + b" >>\nstream\n"
        + content
        + b"\nendstream"
    )


def pdf_bytes(
    pages: int,
    *,
    width: float = 612,
    height: float = 792,
    crop: bool = False,
    identifiers: bool = False,
    images: bool = False,
) -> bytes:
    objects: list[bytes] = [b"", b"", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for index in range(pages):
        page_id = len(objects) + 1
        content_id = page_id + 1
        kids.append(f"{page_id} 0 R")
        box = b" /CropBox [30 30 597 804]" if crop else b""
        resource = b"/Font << /F1 3 0 R >>"
        drawing = b"q 0.2 0.5 0.8 rg 40 740 40 20 re f Q\n"
        if images:
            # Two nested Form XObjects surround nine individually encoded image XObjects.
            outer, inner = content_id + 1, content_id + 2
            first_image = content_id + 3
            resource += f" /XObject << /Outer {outer} 0 R >>".encode()
            drawing += b"q /Outer Do Q\n"
            inner_content = b""
            image_entries = []
            image_objects = []
            for n in range(9):
                image_entries.append(f"/I{n} {first_image + n} 0 R")
                inner_content += f"q 40 0 0 30 {50 + (n % 3) * 100} {100 + (n // 3) * 100} cm /I{n} Do Q\n".encode()
                image_objects.append(
                    _stream(
                        bytes([20 + n * 20, 200 - n * 10, 100]) * 4,
                        b"/Type /XObject /Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB /BitsPerComponent 8",
                    )
                )
            extra = [
                _stream(
                    b"/Inner Do",
                    f"/Type /XObject /Subtype /Form /Matrix [1 0 0 1 10 20] /BBox [0 0 {width} {height}] /Resources << /XObject << /Inner {inner} 0 R >> >>".encode(),
                ),
                _stream(
                    inner_content,
                    f"/Type /XObject /Subtype /Form /Matrix [0.5 0 0 0.5 30 40] /BBox [0 0 {width} {height}] /Resources << /XObject << {' '.join(image_entries)} >> >>".encode(),
                ),
                *image_objects,
            ]
        else:
            extra = []
        if identifiers:
            lines = [
                "Chowder synthetic audit identifiers stay in one paragraph.",
                "audit_api_message_emit_udf records MYSQL_AUDIT_MESSAGE_CLASS.",
                "MYSQL_AUDIT_MESSAGE_USER and MYSQL_AUDIT_MESSAGE_INTERNAL",
                "follow audit_log filtering rules in this authored test paragraph.",
            ]
            drawing += (
                b"BT /F1 10 Tf 14 TL 50 700 Td\n"
                + b"\nT*\n".join(f"({line}) Tj".encode() for line in lines)
                + b"\nET"
            )
        else:
            for column, x in enumerate((45, 330)):
                lines = [
                    f"Chowder page {index + 1} column {column + 1} line {line + 1:02d}."
                    for line in range(24)
                ]
                drawing += (
                    f"BT /F1 10 Tf 14 TL {x} 700 Td\n".encode()
                    + b"\nT*\n".join(f"({line}) Tj".encode() for line in lines)
                    + b"\nET\n"
                )
        objects += [
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} {height}] /Resources << ".encode()
            + resource
            + f" >> /Contents {content_id} 0 R".encode()
            + box
            + b" >>",
            _stream(drawing),
            *extra,
        ]
    objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objects[1] = f"<< /Type /Pages /Count {pages} /Kids [{' '.join(kids)}] >>".encode()
    result = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]
    for n, obj in enumerate(objects, 1):
        offsets.append(len(result))
        result.extend(f"{n} 0 obj\n".encode() + obj + b"\nendobj\n")
    xref = len(result)
    result.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode())
    for offset in offsets[1:]:
        result.extend(f"{offset:010d} 00000 n \n".encode())
    result.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return bytes(result)


def fixtures() -> dict[str, bytes]:
    return {
        "synthetic-text-one-page.pdf": pdf_bytes(1),
        "synthetic-text-10-pages.pdf": pdf_bytes(10, width=594.96, height=841.92),
        "synthetic-text-67-pages.pdf": pdf_bytes(67),
        "synthetic-cropbox-7-pages.pdf": pdf_bytes(7, width=627, height=834, crop=True),
        "synthetic-identifiers-one-page.pdf": pdf_bytes(1, identifiers=True),
        "synthetic-nested-images-one-page.pdf": pdf_bytes(1, images=True),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in fixtures().items():
        (args.output / name).write_bytes(data)


if __name__ == "__main__":
    main()
