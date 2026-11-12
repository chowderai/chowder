"""Typed workload contracts for the ONNX-backed document pipeline.

The public operation is ``read_documents``.  The identities below are private scheduling and
observability details, not configuration keys.  Every managed artifact that can change output is
represented by its release-catalog SHA-256 so exact planning does not need to download conditional
models.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Final, Literal

from chowder.pdf.model_download import (
    LAYOUT_CONFIG,
    LAYOUT_GRAPH,
    OCR_DETECTOR,
    OCR_DETECTOR_MNN,
    OCR_DICTIONARY,
    OCR_RECOGNIZER,
    OCR_RECOGNIZER_MNN,
    TABLE_TATR,
    TRIAGE_GRAPH,
    TRIAGE_THRESHOLD,
    catalog_sha256,
)


class OnnxOperation(StrEnum):
    READ_DOCUMENTS = "read_documents"


class OnnxWorkload(StrEnum):
    DOCUMENT_TRIAGE = "document_triage"
    DOCUMENT_LAYOUT = "document_layout"
    DOCUMENT_OCR = "document_ocr"
    DOCUMENT_TABLE_STRUCTURE = "document_table_structure"


PdfOnnxModel = Literal["triage", "heron", "tatr", "ocr"]


@dataclass(frozen=True, slots=True)
class ManagedArtifactIdentity:
    name: str
    sha256: str

    def status(self) -> dict[str, str]:
        return {"name": self.name, "sha256": self.sha256}


@dataclass(frozen=True, slots=True)
class ConservativeScheduling:
    session_concurrency: int
    stage_window: int
    batch_size: int | None = None


@dataclass(frozen=True, slots=True)
class OnnxWorkloadContract:
    operation: OnnxOperation
    workload: OnnxWorkload
    model: PdfOnnxModel
    contract_version: int
    artifacts: tuple[ManagedArtifactIdentity, ...]
    scheduling: ConservativeScheduling
    conditional: bool
    cuda_scheduling: ConservativeScheduling | None = None
    """Measured profile a plan adopts when CUDA is the resolved provider; ``None`` keeps
    ``scheduling``. The conservative profile exists to avoid oversubscribing CPU pools; a CUDA
    session spends its time on the device, where a second session overlaps the first."""


def _identity(name: str, target_id: str, role: str | None = None) -> ManagedArtifactIdentity:
    return ManagedArtifactIdentity(name, catalog_sha256(target_id, role))


READ_DOCUMENTS_CONTRACTS: Final = (
    OnnxWorkloadContract(
        operation=OnnxOperation.READ_DOCUMENTS,
        workload=OnnxWorkload.DOCUMENT_TRIAGE,
        model="triage",
        contract_version=1,
        artifacts=(
            _identity("triage-cnn-graph", TRIAGE_GRAPH),
            _identity("triage-cnn-threshold", TRIAGE_THRESHOLD),
        ),
        scheduling=ConservativeScheduling(session_concurrency=1, stage_window=1, batch_size=32),
        conditional=False,
    ),
    OnnxWorkloadContract(
        operation=OnnxOperation.READ_DOCUMENTS,
        workload=OnnxWorkload.DOCUMENT_LAYOUT,
        model="heron",
        contract_version=1,
        artifacts=(
            _identity("layout-heron-graph", LAYOUT_GRAPH),
            _identity("layout-heron-config", LAYOUT_CONFIG),
        ),
        scheduling=ConservativeScheduling(session_concurrency=1, stage_window=1),
        # Two CUDA sessions avoid the measured single-session layout bottleneck
        # under concurrent assembly.
        cuda_scheduling=ConservativeScheduling(session_concurrency=2, stage_window=2),
        conditional=True,
    ),
    OnnxWorkloadContract(
        operation=OnnxOperation.READ_DOCUMENTS,
        workload=OnnxWorkload.DOCUMENT_OCR,
        model="ocr",
        contract_version=2,
        artifacts=(
            _identity("ppocrv5-det", OCR_DETECTOR),
            _identity("ppocrv5-det-mnn", OCR_DETECTOR_MNN),
            _identity("ppocrv5-rec-en", OCR_RECOGNIZER),
            _identity("ppocrv5-rec-en-mnn", OCR_RECOGNIZER_MNN),
            _identity("ppocrv5-rec-en-dict", OCR_DICTIONARY),
        ),
        scheduling=ConservativeScheduling(session_concurrency=1, stage_window=1),
        # Four shared CUDA sessions for detector shapes and recognizer buckets that are not
        # pinned, so those runs do not queue on one session lock. Pinned sessions are never
        # evicted (``src/model_cache.rs``, ``SessionPool``).
        cuda_scheduling=ConservativeScheduling(session_concurrency=4, stage_window=1),
        conditional=True,
    ),
    OnnxWorkloadContract(
        operation=OnnxOperation.READ_DOCUMENTS,
        workload=OnnxWorkload.DOCUMENT_TABLE_STRUCTURE,
        model="tatr",
        contract_version=1,
        artifacts=(
            _identity("tatr-graph", TABLE_TATR, "graph"),
            _identity("tatr-external-data", TABLE_TATR, "external-data"),
            _identity("tatr-metadata", TABLE_TATR, "metadata"),
        ),
        scheduling=ConservativeScheduling(session_concurrency=1, stage_window=1),
        conditional=True,
    ),
)

ONNX_OPERATION_WORKLOADS: Final = MappingProxyType(
    {OnnxOperation.READ_DOCUMENTS: READ_DOCUMENTS_CONTRACTS}
)
ONNX_WORKLOAD_CONTRACTS: Final = MappingProxyType(
    {contract.workload: contract for contract in READ_DOCUMENTS_CONTRACTS}
)


__all__ = [
    "ONNX_OPERATION_WORKLOADS",
    "ONNX_WORKLOAD_CONTRACTS",
    "READ_DOCUMENTS_CONTRACTS",
    "ConservativeScheduling",
    "ManagedArtifactIdentity",
    "OnnxOperation",
    "OnnxWorkload",
    "OnnxWorkloadContract",
    "PdfOnnxModel",
]
