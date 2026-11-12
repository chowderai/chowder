"""Pages with a ``/Rotate`` entry must parse the same as their unrotated twin.

pdfium's RENDERER applies ``/Rotate`` — a 90-rotated page rasterizes landscape and
``page.get_size()`` reports swapped dims — but ``get_cropbox()`` does not. So a rotation-blind
pt->px maps text into the UNROTATED frame while the layout model sees the ROTATED bitmap, and
chowder's four-sensor join would collapse: text and layout regions would live in frames whose
dimensions differ (595x842 vs 842x595 for a quarter turn).

At regression introduction, a survey found no ``/Rotate`` in 752 tests/data pages or
the 200-document bench. These synthetic pages provide explicit rotated-frame coverage
that the surveyed upright corpus lacked.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import pytest
from chowder.pdf.coords import PageCoords, pt_to_px, px_to_pt
from chowder.pdf.types import BBoxPt, PageClass, TriageDecision

from tests.pdf._helpers import stub_triage_artifacts

_LINES = [
    "Quarterly Revenue Summary",
    "Northwest division exceeded",
    "targets by fourteen percent",
    "across all product lines",
    "with sustained growth",
]


def _sideways_rotated_pdf(lines: list[str]) -> bytes:
    """A minimal one-page PDF whose text is drawn SIDEWAYS (a 90-CCW text matrix) under
    ``/Rotate 90``, so the rendered page reads UPRIGHT — the real-world shape, unlike turning an
    already-upright page (which just makes it unreadable to every model)."""
    ops = [f"BT /F1 24 Tf 0 1 -1 0 {520 - i * 45} 90 Tm ({ln}) Tj ET" for i, ln in enumerate(lines)]
    stream = zlib.compress("\n".join(ops).encode())
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Rotate 90 "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length "
        + str(len(stream)).encode()
        + b" /Filter /FlateDecode >>\nstream\n"
        + stream
        + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.7\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def test_rotated_page_parses_without_loss_or_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SMOKE guard on a real-shaped rotated page: content authored SIDEWAYS with ``/Rotate 90`` so
    it DISPLAYS upright (a landscape table in a portrait document — the actual reason /Rotate
    exists). The page must parse and keep all of its text.

    NOTE ON WHAT THIS DOES AND DOESN'T PROVE. It is a smoke guard, not a both-directions proof:
    it passes with and without the rotation-aware transform. Four attempts to build a
    DISCRIMINATING end-to-end case all failed, and the reasons are worth recording:
      * Synthetically rotating an existing upright page displays it SIDEWAYS, which the layout
        model genuinely cannot read (27 regions upright vs 19-24 with degraded labels rotated) —
        that tests model robustness, not the coordinate frame.
      * A hand-built rotated page routes FAST, where no layout model runs and there is no
        cross-sensor join to break.
      * Forced through the HYBRID chain, a sparse page yields ONE region covering everything, so
        a frame mismatch loses nothing.
      * The emitted ``bbox`` is in POINTS and ``px_to_pt`` exactly inverts ``pt_to_px``, so the
        round trip cancels — the mismatch is only observable in the intermediate PIXEL frame.
    The transform itself IS proven, by the pure tests below. See ``coords.PageCoords.rotation``.
    """
    import chowder
    from chowder.pdf.stages import triage as triage_mod

    stub_triage_artifacts(monkeypatch, tmp_path)
    monkeypatch.setattr(
        triage_mod,
        "_classify_or_render_held",
        lambda _page, _session, **_kwargs: TriageDecision(
            label=PageClass.FAST,
            source="cnn",
            routing_prob=0.0,
            threshold=0.5,
            model_version="test",
        ),
    )

    pdf = tmp_path / "sideways.pdf"
    pdf.write_bytes(_sideways_rotated_pdf(_LINES))
    with chowder.Engine(progress=False) as engine:
        out = engine.sql(f"SELECT content FROM read_documents('{pdf}')").to_arrow_table()
    text = (out.column("content")[0].as_py() or "").lower().replace("\n", " ")
    missing = [ln for ln in _LINES if ln.lower() not in text]
    assert not missing, f"a /Rotate 90 page lost content: {missing}"


def _coords(rotation: int) -> PageCoords:
    # A deliberately NON-square CropBox with a non-zero origin: a square box or a (0,0) origin
    # would mask an axis swap or a translation error.
    return PageCoords(cropbox=(10.0, 20.0, 210.0, 320.0), dpi=144.0, rotation=rotation)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_pt_px_round_trip_is_exact_under_every_rotation(rotation: int) -> None:
    coords = _coords(rotation)
    original = BBoxPt((30.0, 60.0, 130.0, 260.0))
    back = px_to_pt(pt_to_px(original, coords), coords)
    for got, want in zip(back, original, strict=True):
        assert abs(got - want) < 1e-6, f"rotation {rotation}: {back} != {original}"


@pytest.mark.parametrize(
    ("rotation", "expect_w", "expect_h"),
    [(0, 200.0, 300.0), (90, 300.0, 200.0), (180, 200.0, 300.0), (270, 300.0, 200.0)],
)
def test_rendered_dims_swap_for_quarter_turns(
    rotation: int, expect_w: float, expect_h: float
) -> None:
    """The rendered frame's dimensions must match what pdfium rasterizes — swapped for 90/270.
    Every page-dimension consumer (fast_parse's page_w_px/page_h_px, the boilerplate band ruler)
    reads these, so a wrong swap silently mis-bands every block on a turned page."""
    coords = _coords(rotation)
    assert (coords.rendered_w_pt, coords.rendered_h_pt) == (expect_w, expect_h)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_transformed_bbox_stays_inside_the_rendered_frame(rotation: int) -> None:
    """A bbox covering the whole CropBox must map exactly onto the whole rendered frame — this
    is what proves text and the layout bitmap share one coordinate space."""
    coords = _coords(rotation)
    full_page = BBoxPt((10.0, 20.0, 210.0, 320.0))
    left, top, right, bottom = pt_to_px(full_page, coords)
    assert (left, top) == pytest.approx((0.0, 0.0), abs=1e-6)
    assert (right, bottom) == pytest.approx(
        (coords.rendered_w_pt * coords.scale, coords.rendered_h_pt * coords.scale), abs=1e-6
    )


def test_unrotated_transform_is_unchanged_by_the_rotation_support() -> None:
    """Rotation zero must reduce to the original two-subtraction formula for
    these synthetic bbox comparisons."""
    coords = _coords(0)
    scale, (crop_l, crop_b, _, _) = coords.scale, coords.cropbox
    for bbox in (BBoxPt((30.0, 60.0, 130.0, 260.0)), BBoxPt((10.0, 20.0, 210.0, 320.0))):
        pdf_l, pdf_b, pdf_r, pdf_t = bbox
        legacy = (
            (pdf_l - crop_l) * scale,
            (coords.crop_h_pt - (pdf_t - crop_b)) * scale,
            (pdf_r - crop_l) * scale,
            (coords.crop_h_pt - (pdf_b - crop_b)) * scale,
        )
        assert pt_to_px(bbox, coords) == pytest.approx(legacy, abs=1e-9)
