# /// script
# requires-python = ">=3.13"
# dependencies = [
#   # Torch 2.9 makes the dynamo exporter + external-data behavior used below explicit and stable.
#   "torch>=2.9,<3",
#   "torchvision>=0.24",
#   # transformers 4.50 introduced a StrictDataclass-backed config
#   # validator that trips on TATR's ``dilation=None`` field (known
#   # upstream incompat). Use the 4.46-to-before-4.50 compatibility range
#   # for TATR-v1.1-All's HF config.
#   "transformers>=4.46,<4.50",
#   "huggingface_hub<0.26",
#   # The detection variant (microsoft/table-transformer-detection)
#   # uses a timm-backed ResNet-18 backbone. The structure variant
#   # uses HF's own backbone and doesn't need timm, but having it
#   # installed is harmless.
#   "timm>=1.0",
#   "onnx>=1.16",
#   "onnxruntime>=1.19",
#   "onnxscript>=0.1.0",
#   "pillow>=10",
#   "numpy>=1.26",
# ]
# ///
"""One-off: convert Microsoft TATR-v1.1-All (structure) → ONNX.

TATR = Microsoft's Table Transformer. v1.1-All is the strongest
structure-recognition variant, trained on PubTables-1M + FinTabNet.c
+ a synthetic data release. It detects six classes inside a table
image crop:

  0. table
  1. table column
  2. table row
  3. table column header
  4. table projected row header
  5. table spanning cell

HuggingFace hosts a transformers-compatible copy at
``microsoft/table-transformer-structure-recognition-v1.1-all``. We
load that, export to ONNX via ``torch.onnx.export`` with dynamic
batch + height + width axes, verify parity against the PyTorch
model on a random input, and save the ONNX + a sidecar meta.json
so ``TableStage`` can reconstruct preprocessing/postprocessing
without loading the HF config at runtime.

Runtime stays pure onnxruntime — ``transformers`` / ``torch`` are
only dev-time deps for this conversion.

Run with uv (installs deps into an ephemeral venv):

    uv run tools/convert_tatr_to_onnx.py \\
        --output /tmp/chowder-tatr/tatr_structure_v1_1_all.onnx

Pattern: convert, verify, write graph + external data + metadata. Publish the complete bundle to
Chowder's pinned TATR artifact repository; model artifacts do not belong in the Python package.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

_log = logging.getLogger("convert_tatr_to_onnx")


_DEFAULT_MODEL_ID = "microsoft/table-transformer-structure-recognition-v1.1-all"

# Maximum absolute Torch/ONNX output difference accepted by the conversion check.
_PARITY_TOLERANCE = 1e-4


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-id",
        default=_DEFAULT_MODEL_ID,
        help=f"HuggingFace model ID (default: {_DEFAULT_MODEL_ID}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help=("Output .onnx path. A sidecar .meta.json with the same stem is written next to it."),
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help=(
            "ONNX opset version. 17 supports the transformer layers TATR "
            "uses cleanly; lower opsets may fail on attention ops."
        ),
    )
    parser.add_argument(
        "--sample-height",
        type=int,
        default=800,
        help=(
            "Height (px) for the parity-check sample input. Also the "
            "exported model's dummy axis anchor — runtime can still "
            "pass any height (dynamic axes)."
        ),
    )
    parser.add_argument(
        "--sample-width",
        type=int,
        default=800,
        help="Width (px) for the parity-check sample input.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Heavy imports deferred so --help is instant.
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from transformers import (
        AutoImageProcessor,
        TableTransformerForObjectDetection,
    )

    _log.info("Loading %s from HuggingFace...", args.model_id)
    processor = AutoImageProcessor.from_pretrained(args.model_id)
    model = TableTransformerForObjectDetection.from_pretrained(args.model_id)
    model.eval()

    # Capture the id2label map + preprocessing params before we lose
    # the HF wrappers. The stage will use these at runtime.
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    _log.info("Model loaded. %d classes: %s", len(id2label), list(id2label.values()))

    # TATR's image processor uses a shortest-edge target of 800
    # with a longest-edge cap of 1333 in the fallback and
    # normalizes with ImageNet stats. We capture both so the runtime
    # stage doesn't need transformers.
    # Note: DetrImageProcessor uses `size["shortest_edge"]` /
    # `size["longest_edge"]` — read both if present, fall back to
    # single-axis.
    try:
        size = processor.size
        shortest_edge = int(size.get("shortest_edge", 800))
        longest_edge = int(size.get("longest_edge", 1333))
    except Exception:
        shortest_edge, longest_edge = 800, 1333

    image_mean = [float(x) for x in processor.image_mean]
    image_std = [float(x) for x in processor.image_std]

    _log.info(
        "Preprocessing: shortest_edge=%d longest_edge=%d mean=%s std=%s",
        shortest_edge,
        longest_edge,
        image_mean,
        image_std,
    )

    # Trace a representative (batch, 3, H, W) input.
    sample = torch.randn(1, 3, args.sample_height, args.sample_width)

    _log.info(
        "Running torch model on sample (1, 3, %d, %d)...",
        args.sample_height,
        args.sample_width,
    )
    with torch.no_grad():
        torch_out = model(pixel_values=sample)
    torch_logits = torch_out.logits.detach().numpy()
    torch_boxes = torch_out.pred_boxes.detach().numpy()
    _log.info(
        "torch output shapes: logits=%s pred_boxes=%s",
        torch_logits.shape,
        torch_boxes.shape,
    )

    _log.info("Exporting to ONNX opset %d → %s", args.opset, args.output)
    dynamic_axes = {
        "pixel_values": {0: "batch", 2: "height", 3: "width"},
        "logits": {0: "batch"},
        "pred_boxes": {0: "batch"},
    }

    class _Wrapper(torch.nn.Module):
        """Minimal wrapper so ``torch.onnx.export`` sees a clean
        forward signature (pixel_values → (logits, pred_boxes))
        instead of the HF ModelOutput shape."""

        def __init__(self, m: TableTransformerForObjectDetection) -> None:
            super().__init__()
            self.m = m

        def forward(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out = self.m(pixel_values=pixel_values)
            return out.logits, out.pred_boxes

    wrapped = _Wrapper(model)
    wrapped.eval()

    torch.onnx.export(
        wrapped,
        (sample,),
        str(args.output),
        input_names=["pixel_values"],
        output_names=["logits", "pred_boxes"],
        dynamic_axes=dynamic_axes,
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=True,
        external_data=True,
    )

    external_data = args.output.with_suffix(f"{args.output.suffix}.data")
    if not external_data.is_file():
        raise RuntimeError(
            "TATR export did not produce the required external-data sidecar at "
            f"{external_data}; do not publish an incomplete deployment bundle"
        )

    onnx_model = onnx.load(str(args.output))
    onnx.checker.check_model(onnx_model)
    size_mb = args.output.stat().st_size / (1024 * 1024)
    data_size_mb = external_data.stat().st_size / (1024 * 1024)
    _log.info("ONNX graph + external data written: %.1f MB + %.1f MB", size_mb, data_size_mb)

    _log.info("Running parity check (onnxruntime)...")
    sess = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    onnx_outputs = sess.run(None, {"pixel_values": sample.numpy().astype(np.float32)})
    onnx_logits, onnx_boxes = onnx_outputs[0], onnx_outputs[1]

    logits_delta = float(np.max(np.abs(torch_logits - onnx_logits)))
    boxes_delta = float(np.max(np.abs(torch_boxes - onnx_boxes)))
    _log.info(
        "Parity: max|Δlogits|=%.2e max|Δboxes|=%.2e (tolerance=%.0e)",
        logits_delta,
        boxes_delta,
        _PARITY_TOLERANCE,
    )
    if logits_delta > _PARITY_TOLERANCE or boxes_delta > _PARITY_TOLERANCE:
        _log.error(
            "Parity failed. ONNX model diverges from PyTorch beyond "
            "tolerance. Do NOT ship this .onnx — TableStage would "
            "produce different detections than the PyTorch reference."
        )
        return 1
    _log.info("Parity OK.")

    meta_path = args.output.with_suffix(".meta.json")
    meta = {
        "model_id": args.model_id,
        "model_version": args.output.stem,
        "opset": args.opset,
        "num_classes": len(id2label),
        "id2label": id2label,
        "preprocessing": {
            "shortest_edge": shortest_edge,
            "longest_edge": longest_edge,
            "image_mean": image_mean,
            "image_std": image_std,
            "rescale_factor": 1.0 / 255.0,
        },
        "input_name": "pixel_values",
        "output_names": ["logits", "pred_boxes"],
        "parity_tolerance": _PARITY_TOLERANCE,
        "parity_max_abs_logits": logits_delta,
        "parity_max_abs_boxes": boxes_delta,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    _log.info("Sidecar meta written: %s", meta_path)

    _log.info("Done. %s ready for TableStage.", args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
