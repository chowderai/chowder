"""Operational status for the PDF pipeline's model-specific acceleration policy.

Provider detection remains in the domain-neutral :mod:`chowder.accel` module. Resolving an
``OnnxRuntimeConfig`` for Heron and reporting the Apple-Silicon MNN OCR runtime are PDF policy, so
this status adapter belongs on the PDF side of that boundary and is consumed by ``Engine.status``.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import chowder.accel as accel
from chowder.model_runtime import OnnxRuntimeConfig

if TYPE_CHECKING:
    from chowder.onnx.planning import OnnxRuntimeState


def acceleration_status(
    onnx_runtime: OnnxRuntimeState | OnnxRuntimeConfig | None = None,
) -> dict[str, object]:
    """Return configured and effective PDF accelerator state for diagnostics.

    Effective Heron and OCR backends are available after their first inference; before that each is
    reported as ``not_loaded`` rather than guessed from provider availability.
    """
    resolved = None
    if onnx_runtime is None:
        return acceleration_status(OnnxRuntimeConfig())
    else:
        from chowder.onnx.planning import OnnxRuntimeState
        from chowder.pdf.onnx_contracts import OnnxOperation, OnnxWorkload

        if isinstance(onnx_runtime, OnnxRuntimeState):
            state = onnx_runtime
            function_plan = state.resolved(OnnxOperation.READ_DOCUMENTS)
            if function_plan is None:
                first = state.config.providers[0] if state.config.providers else None
                requested_mode = (
                    os.environ.get(accel.ACCEL_ENV_VAR, "auto").strip().lower() or "auto"
                )
                selected = (
                    {
                        "CoreMLExecutionProvider": "coreml",
                        "CUDAExecutionProvider": "cuda",
                        "CPUExecutionProvider": "cpu",
                    }[first]
                    if first is not None
                    else requested_mode
                )
                return {
                    "mode": "explicit" if first is not None else requested_mode,
                    "available_providers": None,
                    "heron": {"requested": selected, "effective": "not_loaded"},
                    "onnx_runtime": {
                        "requested": state.config.requested(),
                        "resolved": None,
                        "source": "template",
                        "fingerprint": None,
                    },
                }
        else:
            state = OnnxRuntimeState(onnx_runtime)
            function_plan = state.resolve(OnnxOperation.READ_DOCUMENTS)
        layout = function_plan.workload(OnnxWorkload.DOCUMENT_LAYOUT)
        ocr_plan = function_plan.workload(OnnxWorkload.DOCUMENT_OCR)
        resolved = layout.backend_config
        available = function_plan.runtime.available_providers
        selected = {
            "CoreMLExecutionProvider": "coreml",
            "CUDAExecutionProvider": "cuda",
        }.get(resolved.providers[0], "cpu")
        # Native code owns the session-cache projection and canonicalizes this plan-bearing JSON
        # before lookup. Python must not duplicate that identity logic.
        status_key = layout.native_json
    from chowder._native import heron_acceleration_status

    raw = heron_acceleration_status(status_key)
    if raw is None:
        heron: dict[str, object] = {
            "requested": selected,
            "effective": "not_loaded",
        }
    else:
        (
            requested,
            effective,
            compute_units,
            shape_mode,
            partitions,
            nodes_supported,
            nodes_total,
            fallback_reason,
        ) = raw
        heron = {
            "requested": requested,
            "effective": effective,
            "compute_units": compute_units,
            "shape_mode": shape_mode,
            "partitions": partitions,
            "nodes_supported": nodes_supported,
            "nodes_total": nodes_total,
            "coverage": (
                nodes_supported / nodes_total
                if nodes_supported is not None and nodes_total
                else None
            ),
            "fallback_reason": fallback_reason,
        }
    status: dict[str, object] = {
        "mode": (
            "explicit"
            if resolved is not None and resolved.explicit_providers
            else os.environ.get(accel.ACCEL_ENV_VAR, "auto").strip().lower() or "auto"
        ),
        "available_providers": list(available),
        # The machine fact next to the wheel fact: with ``onnxruntime-gpu`` as the sole Linux
        # x86-64 distribution, CPU-only boxes still LIST the CUDA provider; a zero here is why
        # automatic policy resolved to CPU there.
        "cuda_device_count": accel._cuda_device_count(),
        "heron": heron,
    }
    if resolved is not None:
        status["onnx_runtime"] = resolved.status()
        from chowder._native import mnn_ocr_status
        from chowder.pdf.stages.ocr import _use_mnn_engine

        ocr = mnn_ocr_status(ocr_plan.fingerprint)
        if ocr is None:
            requested_ocr = "mnn" if _use_mnn_engine(ocr_plan) else "onnx_runtime"
            ocr = {"requested": requested_ocr, "effective": "not_loaded"}
        status["ocr"] = ocr
    return status


__all__ = ["acceleration_status"]
