"""Type stubs for the compiled ``chowder._native`` extension.

Explicit declarations keep native data-model and engine interfaces checked by mypy.
Module-level ``__getattr__`` permits undeclared leaf entry points; runtime parity tests
verify every explicit export.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
from PIL.Image import Image as PILImage

from chowder.pdf.types import (
    BBoxPt,
    BBoxPx,
    BlockKind,
    ContentSource,
    LayoutLabel,
    OCRTargetReason,
    PageClass,
    PageRoute,
    TableLabel,
    TriageSource,
)

_QUERY_INTERRUPTED_MARKER: str
_QUERY_CANCELLED_MARKER: str
_QUERY_CANCEL_POLL_S: float
_MEDIA_READ_SIZE: int
_MEDIA_READAHEAD: int
_MEDIA_RESULT_CREDITS: int
_IMAGE_PREPARATION: str
HERON_CENTROID_SLACK_PX: float

def confidence_method() -> str: ...

class AiServingRuntime:
    def __init__(self, api_key: str | None = None, *, max_inflight: int | None = None) -> None: ...

class BatchProgress:
    def __init__(self) -> None: ...
    def snapshot(self) -> int: ...

class ServedModelFiles:
    """A served route's model files, read and verified once at startup."""

    def __init__(
        self,
        *,
        tokenizer: bytes | None = None,
        tokenizer_sha256: str | None = None,
        chat_template: str | None = None,
        template_is_config: bool = False,
        tokenizer_config: str | None = None,
        classifier_contract: dict[str, Any] | None = None,
    ) -> None: ...
    @property
    def classifies(self) -> bool: ...

def boolean_batch(
    base_url: str,
    questions: list[str | None],
    documents: list[str | None],
    concurrency: int = 1,
    cancel_check: Callable[[], bool] | None = None,
    progress: BatchProgress | None = None,
    *,
    runtime: AiServingRuntime,
    dialect: str = "llama.cpp",
    served_model: str | None = None,
    batch_rows: int = 1,
    batch_requests: int = 1,
    files: ServedModelFiles | None = None,
) -> dict[str, Any]: ...
def infer_batch(
    base_url: str,
    questions: list[str | None],
    documents: list[str | None],
    json_schema: str | None = None,
    concurrency: int = 1,
    cancel_check: Callable[[], bool] | None = None,
    image_documents: list[bytes | None] | None = None,
    progress: BatchProgress | None = None,
    *,
    runtime: AiServingRuntime,
    dialect: str = "llama.cpp",
    served_model: str | None = None,
    batch_rows: int = 1,
    batch_requests: int = 1,
    files: ServedModelFiles | None = None,
) -> dict[str, Any]: ...
def embed_batch(
    base_url: str,
    texts: list[str | None],
    normalize: bool,
    prompt_contract: str,
    concurrency: int = 1,
    cancel_check: Callable[[], bool] | None = None,
    images: list[bytes | None] | None = None,
    *,
    runtime: AiServingRuntime,
    dialect: str = "llama.cpp",
    served_model: str | None = None,
    batch_rows: int = 1,
    batch_requests: int = 1,
    files: ServedModelFiles | None = None,
) -> dict[str, Any]: ...
def prompt_list_conformance(
    base_url: str,
    served_model: str,
    files: ServedModelFiles,
    cancel_check: Callable[[], bool] | None = None,
    *,
    runtime: AiServingRuntime,
) -> tuple[bool, str] | None: ...
def pdfium_sanitize_text(text: str) -> str: ...
def remap_symbol_font_text(text: str, chars: Sequence[TextToken]) -> str: ...
def format_sql_types(schema: pa.Schema) -> list[str]: ...
def flight_wire_version() -> int: ...
def llama_server_build(binary: str) -> int | None: ...
def llama_server_looks_like_oom(error: str) -> bool: ...
def onnx_runtime_identity() -> str: ...
def configure_onnx_runtime_library(path: str) -> None: ...
def onnx_runtime_status() -> str: ...
def whisper_runtime_identity() -> str: ...
def configure_whisper_runtime(
    runtime_dir: str | None = None, cuda_backend: str | None = None
) -> None:
    """Freeze runtime paths; identical calls succeed and conflicting calls raise."""
    ...

def whisper_runtime_status() -> str: ...
def remote_whisper_capability(endpoint: str, token: str | None = None) -> str: ...
def whisper_model_resident(launch_plan: str) -> bool: ...
def preload_whisper_model(model_path: str, launch_plan: str) -> None: ...
def transcribe_openai(
    base_url: str,
    model: str,
    pcm_f32le: bytes,
    language: str | None = None,
    cancel_check: Callable[[], bool] | None = None,
    *,
    runtime: AiServingRuntime,
) -> list[tuple[float, float, str]]: ...
def plan_speech(
    base_url: str,
    model: str,
    pcm_f32le: bytes,
    cancel_check: Callable[[], bool] | None = None,
    *,
    runtime: AiServingRuntime,
) -> list[tuple[int, int]]: ...
def transcribe_span(
    base_url: str,
    model: str,
    pcm_f32le: bytes,
    language: str | None = None,
    cancel_check: Callable[[], bool] | None = None,
    *,
    runtime: AiServingRuntime,
) -> list[tuple[float, float, str]]: ...
def transcribe(
    pcm_f32le: bytes,
    model_path: str,
    language: str | None = None,
    n_threads: int | None = None,
    launch_plan: str | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> list[tuple[float, float, str]]: ...
def native_media_window_supported() -> bool: ...

class NativeMediaSession:
    @property
    def detected_language(self) -> str | None: ...
    def __init__(
        self,
        model_path: str,
        launch_plan: str,
        language: str | None = None,
        n_threads: int | None = None,
    ) -> None: ...
    def run(
        self,
        pcm_f32le: bytes,
        offset_samples: int,
        end_of_source: bool,
        cancel_check: Callable[[], bool] | None = None,
    ) -> tuple[list[tuple[float, float, str]], int]: ...
    def close(self) -> None: ...

class ModelMemoryError(RuntimeError): ...
class MnnInferenceError(RuntimeError): ...
class QueryCancelledError(InterruptedError): ...

class SQLError(RuntimeError):
    status: str | None
    code: str | None

class SQLPlanningError(SQLError): ...
class SQLExecutionError(SQLError): ...

class MnnOCRRuntime:
    def __init__(
        self,
        runtime_path: str,
        det_path: str,
        rec_path: str,
        dict_path: str,
        *,
        plan_fingerprint: str = "direct",
    ) -> None: ...
    def __call__(
        self, rgb: bytes, width: int, height: int
    ) -> list[tuple[tuple[float, float, float, float], str, float]]: ...

def mnn_ocr_status(fingerprint: str) -> dict[str, Any] | None: ...

ExternalResultNamespace = Literal["document", "transcript", "media"]

class ResultCache:
    def __init__(
        self,
        root: str | Path,
        budget_bytes: int | None = None,
        *,
        budget_explicit: bool = True,
    ) -> None: ...
    @staticmethod
    def attach(root: str | Path, budget_bytes: int | None = None) -> ResultCache: ...
    def lookup_external(
        self, namespace: ExternalResultNamespace | None, version: int, digest: str
    ) -> tuple[Path, int, str, str] | None: ...
    def new_staging_path(self) -> Path | None: ...
    def register_external(
        self,
        namespace: ExternalResultNamespace | None,
        version: int,
        digest: str,
        path: str | Path,
        payload: tuple[int, str],
    ) -> bool: ...
    def retire_external_if_locator(
        self,
        namespace: ExternalResultNamespace | None,
        version: int,
        digest: str,
        expected_locator: str,
    ) -> None: ...
    def hint_get(self, namespace: str, identity: str) -> str | None: ...
    def hint_put(self, namespace: str, identity: str, value: str) -> None: ...
    def flush_recency(self) -> None: ...
    def status_json(self) -> str: ...
    def clear_json(self) -> str: ...

class _QueryCancelToken:
    @property
    def progress_id(self) -> int: ...
    def __init__(self) -> None: ...
    def is_set(self) -> bool: ...
    def cancel(self) -> None: ...

class _QueryExecution:
    @property
    def progress_id(self) -> int: ...
    def is_set(self) -> bool: ...
    def udf_progress_snapshot(
        self,
    ) -> dict[str, list[int]]: ...
    def remote_ai_dispatched(self) -> bool: ...

def current_execution_id() -> int | None: ...
def _capture_current_cancel_token() -> _QueryCancelToken | None: ...

class QueryStream:
    @property
    def schema(self) -> Any: ...
    @property
    def closed(self) -> bool: ...
    def __iter__(self) -> Iterator[Any]: ...
    def __next__(self) -> Any: ...
    def __arrow_c_stream__(self, requested_schema: object | None = None) -> object: ...
    def close(self) -> None: ...

class ModelLease:
    def release(self) -> None: ...
    @property
    def released(self) -> bool: ...

class LocalModelManager:
    def __init__(self, idle_seconds: float | None = None) -> None: ...
    def pin(
        self,
        name: str,
        spec_factory: Callable[[], Any],
        *,
        vision: bool = False,
    ) -> tuple[str, ModelLease, int]: ...
    def resident_models(self) -> list[str]: ...
    def runtime_status(self) -> dict[str, dict[str, Any]]: ...
    def resident_satisfies(self, name: str, *, vision: bool = False) -> bool: ...
    def _total_in_use(self) -> int: ...
    def _stderr_tail(self, name: str) -> list[str]: ...
    def _reap_idle(self) -> None: ...
    def close(self) -> None: ...

class ScanHints:
    @property
    def partition(self) -> int: ...
    @property
    def partition_count(self) -> int: ...
    def __init__(
        self,
        columns: list[str] | None = None,
        limit: int | None = None,
        budget: Any = None,
        filters: list[tuple[str, str, Any]] | None = None,
    ) -> None: ...
    @property
    def columns(self) -> list[str] | None: ...
    @property
    def limit(self) -> int | None: ...
    @property
    def budget(self) -> Any: ...
    @property
    def filters(self) -> list[tuple[str, str, Any]] | None: ...
    @property
    def progress(self) -> ScanProgress | None: ...

class ScanProgress:
    def bind_phase(self, phase_id: str) -> None: ...

class PyGenProvider:
    def __init__(
        self,
        schema: Any,
        factory: Callable[[ScanHints], Iterable[Any]],
        count_probe: Callable[[], int | None] | None = None,
        pushdown_cols: list[str] | None = None,
        source_phase_id: str | None = None,
        max_partitions: int = 1,
    ) -> None: ...
    def with_gpu_stage(
        self,
        stage: str,
        free_columns: list[str] | None = None,
        needs: Callable[[], bool] | None = None,
    ) -> PyGenProvider: ...

class _QueryPlan:
    @property
    def display_schema(self) -> list[tuple[str, str]]: ...

class ChowderSession:
    def __init__(
        self,
        source_registry: Any,
        ai_functions: list[Any],
        budget_factory: Callable[[], Any],
        result_cache: ResultCache,
        progress_enabled: bool = True,
        embed_normalize: bool = True,
        compute_endpoint: str | None = None,
        compute_token: str | None = None,
        source_concurrency: int | None = None,
        num_gpus: int | None = None,
    ) -> None: ...
    def knn_index_builds(self) -> int: ...
    def target_partitions(self) -> int: ...
    def remote_capabilities(self) -> str | None: ...
    def media_flight_transport(self) -> _MediaFlightTransport | None: ...
    def begin_query(self) -> _QueryExecution: ...
    def sql(
        self,
        query: str,
        execution: _QueryExecution | None = None,
        on_eager_execution: Callable[[], None] | None = None,
    ) -> tuple[QueryStream, bool, bool, NativeSourceProgress, _QueryPlan | None]: ...
    def execute_plan(
        self,
        plan: _QueryPlan,
        execution: _QueryExecution | None = None,
    ) -> tuple[QueryStream, bool, bool, NativeSourceProgress]: ...
    def interrupt(self) -> int: ...
    def close(self) -> int: ...
    def reclaim_generators(self) -> None: ...
    def table_references(self, query: str) -> list[str]: ...
    def physical_plan_string(self, query: str) -> str: ...
    def physical_plan_string_for(
        self,
        plan: _QueryPlan,
        execution: _QueryExecution | None = None,
    ) -> str: ...
    def register_table(self, name: str, provider: PyGenProvider) -> None: ...
    def register_view(self, name: str, plan: _QueryPlan, replace: bool) -> None: ...
    def register_memtable(self, name: str, reader: Any) -> None: ...
    def register_listing(
        self,
        name: str,
        paths: list[str],
        format: str,
        file_extension: str,
        file_schema: Any,
        partition_schema: Any,
        execution: _QueryExecution | None = None,
        *,
        partition_values: Any = None,
    ) -> None: ...
    def bind_object_store(self, url: str, execution: _QueryExecution) -> None: ...
    def register_object_store(self, url: str, config: dict[str, str] | None = None) -> None: ...
    def deregister_table(self, name: str) -> None: ...

class NativeSourceProgress:
    def snapshot(self) -> dict[str, tuple[int, int, int, int, int]]: ...

class RemoteSource:
    @staticmethod
    def discover(glob: str, config: dict[str, str] | None = None) -> tuple[RemoteSource, bool]: ...
    def __init__(self, glob: str, config: dict[str, str] | None = None) -> None: ...
    @staticmethod
    def from_url(url: str, config: dict[str, str] | None = None) -> RemoteSource: ...
    @staticmethod
    def is_dir(glob: str, config: dict[str, str] | None = None) -> bool: ...
    def __iter__(self) -> RemoteSource: ...
    def __next__(self) -> tuple[str, int, str | None, str | None, int | None]: ...
    def get_pinned(self, listed: tuple[str, int, str | None, str | None, int | None]) -> bytes: ...
    def uri_from_url(self, url: str) -> str: ...
    def head(self, uri: str) -> tuple[str, int, str | None, str | None, int | None]: ...
    def open_byte_source(
        self, listed: tuple[str, int, str | None, str | None, int | None]
    ) -> _ByteSource: ...

class _ByteSource:
    def _retire_transport(self) -> None: ...
    @staticmethod
    def _from_range_transport(size: int, read_at: Callable[[int, int], bytes]) -> _ByteSource: ...
    @staticmethod
    def from_fd(fd: int, *, strict_identity: bool = True) -> _ByteSource: ...
    @property
    def size(self) -> int: ...
    @property
    def is_local(self) -> bool: ...
    def validate(self) -> None: ...
    def close(self) -> None: ...
    def read_at(self, offset: int, length: int) -> bytes: ...
    def open_reader(
        self, readahead: int, *, digest: _SourceDigest | None = None
    ) -> _ByteSourceReader: ...
    def open_audio(
        self, origin_s: float, readahead: int, *, digest: _SourceDigest | None = None
    ) -> _AudioReader: ...
    def probe_audio(
        self, readahead: int, *, digest: _SourceDigest | None = None
    ) -> tuple[float | None, float] | None: ...
    def open_video(
        self,
        window_s: float,
        readahead: int,
        *,
        threads: int = 4,
        content: bool = True,
        grid_range: tuple[int, int | None] = (0, None),
        limit: int | None = None,
        digest: _SourceDigest | None = None,
        lanes: bool = False,
        range_hints: bool = False,
    ) -> _VideoReader: ...

class _VideoCodecError(RuntimeError): ...

class _McapPacketFrame:
    @property
    def pts(self) -> int | None: ...
    @property
    def width(self) -> int: ...
    @property
    def height(self) -> int: ...
    def encode_jpeg(self) -> bytes: ...

class _McapPacketDecoder:
    def __init__(self, codec: str) -> None: ...
    def decode_message(
        self, payload: bytes, token: int
    ) -> tuple[list[_McapPacketFrame], str | None]: ...
    def finish(self) -> tuple[list[_McapPacketFrame], str | None]: ...

class _VideoReader:
    def __iter__(self) -> _VideoReader: ...
    def __next__(self) -> tuple[bytes, int, int | None, float, float | None]: ...
    @property
    def has_video(self) -> bool: ...
    @property
    def audio_present(self) -> bool: ...
    @property
    def duration_s(self) -> float | None: ...
    @property
    def origin_s(self) -> float | None: ...
    @property
    def dimensions(self) -> tuple[int, int] | None: ...
    def take_warning(self) -> str | None: ...
    @property
    def decoder_lanes(self) -> int: ...
    @property
    def decoder_sessions(self) -> tuple[int, int] | None: ...
    def close(self) -> None: ...

class _AudioCodecError(RuntimeError): ...

def _audio_decoder_identity() -> tuple[str, int, int, int, int, int, str]: ...
def _video_encoder_identity() -> tuple[str, str, int, str]: ...

class _AudioReader:
    def __iter__(self) -> _AudioReader: ...
    def __next__(self) -> bytes: ...
    def close(self) -> None: ...

class _SourceDigest:
    def __init__(self, size: int) -> None: ...
    @property
    def covered(self) -> int: ...
    def observe(self, offset: int, data: bytes) -> None: ...
    def observed(self) -> str | None: ...
    def verified(self) -> str | None: ...
    def install_verified(self, fresh: _SourceDigest) -> str: ...

class _NativeFlightConnection:
    def __init__(
        self,
        location: str,
        token: str | None = None,
        *,
        ca_pem: str | None = None,
        server_name: str | None = None,
    ) -> None: ...
    def capabilities(self) -> str: ...
    def wait_ready(self, timeout_s: float) -> str: ...
    def parse(self, command: str, schema: pa.Schema) -> _ParseFlightExchange: ...
    def close(self) -> None: ...

class _MediaFlightTransport:
    @property
    def max_file_bytes(self) -> int | None: ...
    def capabilities(self) -> str: ...
    def parse(self, command: str, schema: pa.Schema) -> _ParseFlightExchange: ...
    def exchange(
        self,
        source: _ByteSource,
        command: str,
        schema: pa.Schema,
        *,
        digest: _SourceDigest | None = None,
    ) -> _MediaFlightExchange: ...
    def document_lane(self, lane: int) -> _DocumentLane: ...
    def document_scan(self, command: str, schema: pa.Schema) -> _ParseFlightExchange | None: ...
    def document_window(self) -> int | None: ...
    def media_window(self) -> int | None: ...
    def media_units(self) -> int | None: ...
    def media_staged(self) -> bool: ...
    def media_lease(self) -> Any: ...

class _DocumentLane:
    @property
    def transport(self) -> _NativeFlightConnection: ...
    def release(self) -> None: ...

class _ParseFlightExchange:
    def read(self) -> pa.RecordBatch | str: ...
    def send_source(self, source: pa.RecordBatch) -> None: ...
    def add_lane(self, connection: _NativeFlightConnection, source_concurrency: int) -> None: ...
    def finish_sources(self) -> None: ...
    def close(self) -> None: ...

class _MediaFlightExchange:
    @property
    def source_touched(self) -> bool: ...
    def read_chunk(self) -> tuple[pa.RecordBatch | None, bytes | None]: ...
    def acknowledge(self) -> None: ...
    def close(self) -> None: ...

class _ByteSourceReader:
    def read(self, length: int) -> bytes: ...
    def seek(self, offset: int, whence: int = 0) -> int: ...
    def tell(self) -> int: ...
    def close(self) -> None: ...

class _SourceStopToken:
    def __init__(self, parent: Any = None) -> None: ...
    def set(self) -> None: ...
    def is_set(self) -> bool: ...

class QuotaFlusher:
    def __init__(
        self,
        render: Callable[[], Any],
        advance: Callable[[int], Any],
        *,
        max_batch_rows: int,
        limit: int | None = None,
    ) -> None: ...
    def note(self, pending: int) -> tuple[Any | None, bool]: ...
    def flush(self, pending: int) -> Any | None: ...
    def remaining(self, pending: int) -> int | None: ...

class TextLines:
    def __init__(self, reader: Any, chunk_size: int, content: bool) -> None: ...
    def __iter__(self) -> TextLines: ...
    def __next__(self) -> str: ...

class TextLineScan:
    def __init__(self, schema: pa.Schema, flusher: QuotaFlusher) -> None: ...
    def start_file(self, name: str, lines: TextLines, ceiling: int | None = None) -> None: ...
    def __iter__(self) -> TextLineScan: ...
    def __next__(self) -> Any: ...
    def flush(self) -> Any | None: ...
    @property
    def done(self) -> bool: ...

def _test_image_files_read(reset: bool) -> int: ...
def _test_image_tasks_in_flight() -> int: ...

class ImageFileScan:
    def __init__(
        self,
        paths: list[str],
        schema: pa.Schema,
        content: bool,
        needs_probe: bool,
        limit: int | None,
        max_batch_rows: int,
        max_bytes: int,
        size_low: int,
        size_high: int | None,
        settle: Callable[[str], Any] | None,
        source_concurrency: int = 4,
    ) -> None: ...
    def __iter__(self) -> ImageFileScan: ...
    def __next__(self) -> Any: ...
    def close(self) -> None: ...

class CacheReplayPass:
    def __init__(
        self,
        path: str,
        proj: list[str],
        cache_dir: str | Path | None,
        max_bytes: int,
    ) -> None: ...
    def __iter__(self) -> CacheReplayPass: ...
    def __next__(self) -> tuple[str, Any | None]: ...
    @property
    def missed(self) -> bool: ...

class ParseUnitFeed:
    def __init__(
        self,
        paths: list[str],
        index: dict[str, tuple[str, str]],
        budget: RowBudget | None,
        page_ceiling: int | None,
        max_bytes: int,
    ) -> None: ...
    def __iter__(self) -> ParseUnitFeed: ...
    def __next__(self) -> WorkUnit[bytes]: ...

class DocumentSourceFeed:
    def __init__(self, input: Iterable[Any], source_concurrency: int) -> None: ...
    def __iter__(self) -> DocumentSourceFeed: ...
    def __next__(self) -> WorkUnit[Any]: ...
    @property
    def active_sources(self) -> int: ...
    def close(self) -> None: ...

def release_document_source(unit: WorkUnit[Any]) -> None: ...

class PipelineAdmission:
    def __init__(self, capacity: int) -> None: ...
    def acquire(self, blocking: bool = True) -> PipelinePermit | None: ...
    @property
    def available(self) -> int: ...

class PipelinePermit:
    def close(self) -> None: ...

class WorkerSlots:
    def __init__(self, capacity: int) -> None: ...
    @property
    def available(self) -> int: ...
    @property
    def capacity(self) -> int: ...
    def shrink_to(self, capacity: int) -> None: ...

class DrivePipeline:
    def __init__(
        self,
        items: Iterator[Any],
        index: dict[str, tuple[str, str]],
        spool: Any,
        proj: list[str],
        cache_dir: str | Path | None,
        max_batch_rows: int,
        on_doc: Callable[[str, int], None] | None,
        source_done: bool,
    ) -> None: ...
    def __iter__(self) -> DrivePipeline: ...
    def __next__(self) -> Any: ...

class SkeletonBatches:
    @staticmethod
    def from_count(
        source: str, pages_total: int, proj: list[str], limit: int | None, max_batch_rows: int
    ) -> SkeletonBatches: ...
    def __init__(
        self,
        paths: list[str],
        proj: list[str],
        limit: int | None,
        max_batch_rows: int,
        max_bytes: int,
    ) -> None: ...
    def __iter__(self) -> SkeletonBatches: ...
    def __next__(self) -> tuple[str, Any | None]: ...

class PageTextSession:
    def __init__(self, lib_path: str, pdf_bytes: bytes) -> None: ...
    def region_text(self, l: float, b: float, r: float, t: float) -> str: ...
    def region_texts(self, rects: Sequence[tuple[float, float, float, float]]) -> list[str]: ...
    def frame(self) -> tuple[tuple[float, float, float, float], int]: ...
    def stats(self) -> tuple[int, int, float, float, int, int, float, float]: ...
    def render(self, scale: float) -> tuple[int, int, bytes]: ...
    def image_rects(self) -> list[tuple[float, float, float, float]]: ...
    def text_tokens(self, dpi: float) -> tuple[list[TextToken], int, int]: ...
    def close(self) -> None: ...

class _NativeFlightServer:
    def __init__(
        self,
        address: str,
        handler: Any,
        *,
        tls_identity: tuple[bytes, bytes] | None = None,
        allow_network: bool = False,
        max_message_bytes: int = 67_108_864,
    ) -> None: ...
    @property
    def port(self) -> int: ...
    def front_end_refusals(self, count: int) -> None: ...
    @property
    def front_end_refused(self) -> int: ...
    def front_end_fault(self, method: str, fault: str) -> None: ...
    def wait(self, grace_s: float = 10.0, retire: bool = True) -> None: ...
    def begin_shutdown(self, grace_s: float | None = None) -> None: ...
    def shutdown(self, grace_s: float = 10.0) -> None: ...

class _NativeBatchExchange:
    def configure_deadline(self, remaining_s: float) -> None:
        """Tighten the exchange deadline; managed servers supply their admission budget."""
    def statistics(self) -> dict[str, int]:
        """``input_bytes``, ``input_rows`` (every received frame, including those consumed
        inside ``read_source``) and ``output_rows``. Lock-free and readable from another thread
        while ``read_source`` blocks, so a server can bound silence from the last frame."""
    def read_source(self, max_bytes: int) -> pa.RecordBatch: ...
    @property
    def schema(self) -> pa.Schema: ...
    def read_chunk(self) -> tuple[pa.RecordBatch | None, bytes | None]: ...
    def begin(self, schema: pa.Schema) -> None: ...
    def write_batch(self, batch: pa.RecordBatch) -> None: ...
    def write_metadata(self, bytes: bytes) -> None: ...
    def write_with_metadata(self, batch: pa.RecordBatch, metadata: bytes) -> None: ...
    def is_cancelled(self) -> bool: ...

class _NativeMediaExchange:
    def configure(self, remaining_s: float, max_upload_bytes: int) -> None: ...
    def statistics(self) -> dict[str, int | float]: ...
    def is_cancelled(self) -> bool: ...
    def source(self) -> _ByteSource: ...
    def write_batch(self, batch: pa.RecordBatch) -> None: ...
    def write_metadata(self, bytes: bytes) -> None: ...

def __getattr__(name: str) -> Any: ...
def run_native_stage(stage: Any, stream: Iterable[Any]) -> Iterator[Any]:
    """Drive a Stage's native implementation (``__native_stage__``) over ``stream``.

    Declared rather than left to ``__getattr__`` because every ported Stage's ``run()`` returns
    this — through the fallback it resolves to a *variable*, which mypy won't call. ``stage`` is
    the Stage object itself (the native side reads ``__native_stage__``, ``stage_name``, ``_config``
    and, for the model stages, the per-item methods off it).
    """

def grid_bounds(
    filters: list[tuple[str, str, Any]] | None, window_s: float
) -> tuple[int, int | None]:
    """Sampling-grid index range for a pushed structural predicate (`src/pushdown_bounds.rs`).

    Declared here rather than left to `__getattr__` because `_grid_bounds` returns it directly from
    a typed signature, and the fallback's `Any` defeats `--strict`'s no-any-return check.
    """

def demote_alphaless_headings(blocks: Sequence[ContentBlock]) -> list[ContentBlock]:
    """Demote alphaless headings with no alpha-bearing neighbour.

    Implemented in `src/pdf/layout/block_passes.rs`.
    """

def demote_sentence_like_headings(blocks: Sequence[ContentBlock]) -> list[ContentBlock]:
    """Demote headings that read as paragraph sentences (`src/pdf/layout/block_passes.rs`)."""

def demote_list_marker_lead_in_headings(blocks: Sequence[ContentBlock]) -> list[ContentBlock]:
    """Demote lowercase-lettered list lead-ins promoted to headings.

    Implemented in `src/pdf/layout/block_passes.rs`.
    """

def demote_bare_date_headings(blocks: Sequence[ContentBlock]) -> list[ContentBlock]:
    """Demote a LONE bare-date heading; two or more are structural.

    Implemented in `src/pdf/layout/block_passes.rs`.
    """

def demote_table_lead_in_headings(blocks: Sequence[ContentBlock]) -> list[ContentBlock]:
    """Demote a heading whose reading-order successor is a table.

    Implemented in `src/pdf/layout/block_passes.rs`.
    """

def demote_colon_terminated_caps_headings(
    blocks: Sequence[ContentBlock],
) -> list[ContentBlock]:
    """Demote short all-caps colon-terminated field labels (`src/pdf/layout/block_passes.rs`)."""

def drop_orphan_list_marker_blocks(blocks: Sequence[ContentBlock]) -> list[ContentBlock]:
    """Drop blocks that are only a list-marker glyph (`src/pdf/layout/block_passes.rs`)."""

def demote_code_blocks_with_prose_content(
    blocks: Sequence[ContentBlock],
) -> list[ContentBlock]:
    """Demote `code` blocks whose contents are prose (`src/pdf/layout/block_passes.rs`)."""

def split_multi_heading_blocks(blocks: Sequence[ContentBlock]) -> list[ContentBlock]:
    """Split a header holding several heading lines into one per line.

    Implemented in `src/pdf/layout/block_passes.rs`.
    """

def split_multi_line_page_band_blocks(
    blocks: Sequence[ContentBlock],
) -> list[ContentBlock]:
    """Split a multi-line page header/footer into one block per line.

    Implemented in `src/pdf/layout/block_passes.rs`.
    """

def merge_page_band_rows(blocks: Sequence[ContentBlock]) -> list[ContentBlock]:
    """Merge page-band cells sharing a visual row into one block.

    Implemented in `src/pdf/layout/block_passes.rs`.
    """

def promote_blocks_to_headings_native(
    blocks: Sequence[ContentBlock], lines: Sequence[TextLine]
) -> list[ContentBlock]:
    """Promote body blocks the heading classifier flagged (`src/pdf/layout/heading_score.rs`).

    `lines` are the page's visible `TextLine`s; the native side reads their tokens directly.
    """

def detect_text_lines(
    chars: Sequence[TextToken],
    table_offset: tuple[float, float],
    table_bbox: tuple[float, float, float, float],
    *,
    line_overlap: float = 0.5,
) -> list[TextLine]:
    """Cluster the chars inside a table into visual lines, CROP coords.

    Implemented in `src/pdf/layout/text_lines.rs`.
    """

def table_content_from_text(
    raw: TableStructureResult,
    det: LayoutDetection,
    chars_in_region: Sequence[TextToken],
    text_ctx: Any,
    crop_bbox: tuple[float, float, float, float],
    table_offset: tuple[float, float],
) -> TableContent:
    """The pdfium-text table path end to end (`src/pdf/table/pipeline.rs`).

    `text_ctx` is a `chowder.pdf.text.PageTextCtx`; its session answers the cell text queries.
    """

def table_content_from_ocr(
    raw: TableStructureResult,
    ocr_tokens: Sequence[TextToken],
    crop_bbox: tuple[float, float, float, float],
    table_offset: tuple[float, float],
) -> TableContent | None:
    """The OCR-fallback table path after the OCR call; `None` when there are no tokens."""

def table_content_from_column_separators(
    band: Sequence[TextToken],
    band_lines: Sequence[TextLine],
    col_separators: Sequence[float],
    table_bbox: tuple[float, float, float, float],
    page_width_px: int,
    page_height_px: int,
    text_ctx: Any,
) -> TableContent:
    """The orphan-band grid: explicit column separators, rows from the band's lines, no TATR."""

def rescue_overmerged_text_lines(
    text_lines: Sequence[TextLine],
    chars_in_region: Sequence[TextToken],
    target_rows: int,
    *,
    table_offset: tuple[float, float],
    crop_bbox: tuple[float, float, float, float],
) -> list[TextLine]:
    """Re-detect lines at stricter overlaps when fewer lines than TATR rows were found."""

def derive_column_separators(
    result: TableStructureResult,
    text_lines: Sequence[TextLine],
    *,
    layout_table_bbox: tuple[float, float, float, float] | None = None,
    column_separator_tolerance_px: float = 15.0,
    column_validation_min_gap_frac: float = 0.5,
    column_validation_gap_threshold_px: float = 3.0,
    validate_columns: bool = True,
    skip_leader_dots: bool = True,
    reject_intra_word_separators: bool = False,
) -> list[float]:
    """Phase A: validated column-separator x-coords (`src/pdf/table/column_separators.rs`)."""

def validate_column_separators(
    col_seps: Sequence[float],
    text_lines: Sequence[TextLine],
    *,
    min_lines_with_gap_frac: float = 0.5,
    gap_threshold_px: float = 3.0,
    skip_leader_dots: bool = True,
    reject_intra_word_separators: bool = False,
) -> list[float]:
    """The separator validator alone: crossing vote, dot-leader skip, intra-word veto."""

def merge_text_lines_by_stream_order(
    text_lines: Sequence[TextLine],
    chars_in_table: Sequence[TextToken],
    *,
    col_separators: Sequence[float],
    table_offset: tuple[float, float],
) -> list[TextLine]:
    """The pdfium-path row merge (`src/pdf/table/merge_stream_order.rs`)."""

def merge_text_lines_by_tatr_rows(
    text_lines: Sequence[TextLine],
    tatr_row_detections: Sequence[TableDetection],
    *,
    row_confidence_threshold: float = 0.5,
    nms_iou_threshold: float = 0.5,
) -> list[TextLine]:
    """The OCR-path row merge by TATR row band (`src/pdf/table/merge_tatr_rows.rs`)."""

def rescue_undersegmented_merged_lines(
    merged_lines: Sequence[TextLine],
    text_lines: Sequence[TextLine],
    tatr_row_detections: Sequence[TableDetection],
    *,
    row_confidence_threshold: float = 0.5,
    max_overlap_frac: float = 0.05,
) -> list[TextLine]:
    """Split merged lines at TATR row boundaries inside them (`src/pdf/table/rescue_rows.rs`)."""

def snap_lines_to_tatr_bands(
    merged_lines: Sequence[TextLine],
    high_conf_rows: Sequence[TableDetection],
) -> list[TextLine]:
    """Align merged text-lines to confident TATR row bands (`src/pdf/table/table_lines.rs`)."""

def build_grid(
    result: TableStructureResult,
    text_lines: Sequence[TextLine],
    *,
    col_separators: Sequence[float] | None = None,
    layout_table_bbox: tuple[float, float, float, float] | None = None,
    column_separator_tolerance_px: float = 15.0,
    column_validation_min_gap_frac: float = 0.5,
    column_validation_gap_threshold_px: float = 3.0,
    span_min_overlap: float = 0.5,
    validate_columns: bool = True,
) -> TableGrid:
    """Phase B: the cell grid from merged lines and separators (`src/pdf/table/build_grid.rs`)."""

def assign_text_to_grid(
    ctx: Any,
    page_chars: Sequence[TextToken],
    table_offset: tuple[float, float],
    grid: TableGrid,
) -> TokenAssignment:
    """Centroid-assign pdfium chars to cells; cell text via the page text session."""

def assign_ocr_tokens_to_grid(
    ocr_tokens: Sequence[TextToken],
    table_offset: tuple[float, float],
    grid: TableGrid,
) -> TokenAssignment:
    """Centroid-assign OCR tokens to cells; cell text is the tokens in `(y, x)` order."""

def assign_grid_indices(
    tokens: Sequence[TextToken],
    table_offset: tuple[float, float],
    grid: TableGrid,
) -> list[int]:
    """Per token: `-2` outside the table, `-1` in no cell, else the cell index."""

def absorb_marker_only_rows(
    grid: TableGrid, cell_text: Mapping[tuple[int, int], str]
) -> Mapping[tuple[int, int], str]:
    """Fold a thin marker-only row into the previous row's first cell.

    Implemented in `src/pdf/table/absorb_markers.rs`.
    """

def partition_chars_by_region(
    regions: Sequence[tuple[float, float, float, float]],
    chars: Sequence[TextToken],
) -> list[int]:
    """Region index per char, `-1` for orphan (`src/pdf/parse/page_partition.rs`)."""

def partition_spans_by_region(
    regions: Sequence[tuple[float, float, float, float]],
    span_bboxes: Sequence[tuple[float, float, float, float]],
) -> list[int]:
    """Region index per OCR span, `-1` for unclaimed (`src/pdf/parse/page_partition.rs`)."""

def count_chars_in_bboxes(
    chars: Sequence[TextToken],
    bboxes: Sequence[tuple[float, float, float, float]],
) -> int:
    """How many chars have their centroid inside any of `bboxes`.

    Implemented in `src/pdf/parse/page_partition.rs`.
    """

def line_style_changed(
    prev: TextLine,
    curr: TextLine,
    min_size_ratio: float = 1.2,
    min_weight_step: int = 100,
) -> bool:
    """Whether the typographic style changed between two lines.

    Implemented in `src/pdf/parse/page_geometry.rs`.
    """

def cluster_lines_to_paragraphs(
    lines: Sequence[TextLine],
    gap_factor: float = 1.5,
    min_size_ratio: float = 1.2,
    min_weight_step: int = 100,
) -> list[list[TextLine]]:
    """Paragraph clusters of lines (`src/pdf/parse/page_geometry.rs`)."""

def partition_by_y_gaps(
    chars: Sequence[TextToken], *, min_gap_ratio: float
) -> list[list[TextToken]]:
    """Bands of chars separated by a vertical gap (`src/pdf/layout/segmentation.rs`)."""

def partition_by_x_gaps(
    chars: Sequence[TextToken], *, min_gap_ratio: float
) -> list[list[TextToken]]:
    """Columns of chars separated by a horizontal gap (`src/pdf/layout/segmentation.rs`)."""

def split_chars_into_cells(
    chars: Sequence[TextToken], *, y_gap_ratio: float, x_gap_ratio: float
) -> list[list[TextToken]]:
    """y-gap bands, each split into x-gap cells (`src/pdf/layout/segmentation.rs`)."""

def orphan_band_is_table(
    band: Sequence[TextToken],
    page_bbox: tuple[float, float, float, float],
    config: Any,
) -> tuple[list[list[TextToken]], list[TextLine]] | None:
    """The orphan-table gate: `(columns, band_lines)` when the band reads as a grid.

    `config` is an `AssemblyConfig`. Implemented in `src/pdf/assembly/orphans.rs`.
    """

def orphan_band_table_block(
    band: Sequence[TextToken],
    page_bbox: tuple[float, float, float, float],
    page_width_px: int,
    page_height_px: int,
    text_ctx: Any,
    config: Any,
) -> tuple[ContentBlock, int] | None:
    """The gate plus the grid: the `table` block and the chars it credited to cells."""

def build_orphan_text_block(cluster: Sequence[TextLine], text_ctx: Any) -> ContentBlock | None:
    """One `text` block over a paragraph cluster, read line by line.

    Implemented in `src/pdf/assembly/orphans.rs`.
    """

def recover_orphans(
    orphan_chars: Sequence[TextToken],
    page_bbox: tuple[float, float, float, float],
    page_width_px: int,
    page_height_px: int,
    text_ctx: Any,
    config: Any,
) -> tuple[list[ContentBlock], list[TextLine], int]:
    """Orphan chars into blocks: `(new_blocks, orphan_lines, n_table_orphan_chars)`."""

def px_to_pt(
    bbox_px: tuple[float, float, float, float],
    scale: float,
    crop_l: float,
    crop_b: float,
    crop_w_pt: float,
    crop_h_pt: float,
    rotation: int,
) -> tuple[float, float, float, float]:
    """Page-pixel bbox to PDF points, all four rotations (`src/pdf/layout/ocr_spans.rs`)."""

def ocr_rows_for_region(
    region_bbox: tuple[float, float, float, float],
    ocr_spans_in_page: Sequence[tuple[tuple[float, float, float, float], str]],
    *,
    tol: float = 0.0,
) -> list[list[tuple[tuple[float, float, float, float], str]]]:
    """The spans whose centroid lies in the region, grouped into reading-order rows.

    Implemented in `src/pdf/assembly/blocks.rs`.
    """

def group_ocr_spans_into_rows(
    spans: Sequence[tuple[tuple[float, float, float, float], str]],
) -> list[list[tuple[tuple[float, float, float, float], str]]]:
    """Spans clustered into reading-order rows by y-overlap (`src/pdf/assembly/blocks.rs`)."""

def orphan_ocr_span_blocks(
    blocks: Sequence[ContentBlock],
    ocr_spans_in_page: Sequence[tuple[tuple[float, float, float, float], str]],
    coords: Any,
) -> list[ContentBlock]:
    """OCR spans claimed by no block become `text` blocks; `coords` is a `PageCoords`."""

def normalize_blocks(
    blocks: Sequence[ContentBlock],
    *,
    page_lines: Sequence[TextLine],
    page_width_px: int,
    page_height_px: int,
    hybrid: bool,
) -> list[ContentBlock]:
    """The ordered block-normalization pass chain (`src/pdf/assembly/blocks.rs`)."""

def normalize_block_passes(hybrid: bool) -> list[str]:
    """The ordered pass names `normalize_blocks` runs for a route (`src/pdf/assembly/blocks.rs`)."""

def build_blocks(
    layout: LayoutResult,
    bitmap_rects: BitmapRects,
    page_chars: Sequence[TextToken],
    text_ctx: Any,
    ocr_spans_in_page: Sequence[tuple[tuple[float, float, float, float], str]],
    page_width_px: int,
    page_height_px: int,
    config: Any,
    table_block: Callable[[LayoutDetection, list[TextToken]], ContentBlock],
) -> tuple[list[ContentBlock], int, int]:
    """The four-sensor join for one page: `(blocks, n_chars_assigned, n_chars_unassigned)`.

    `text_ctx` is a `PageTextCtx`, `config` an `AssemblyConfig`; table regions come back through
    `table_block`. Implemented in `src/pdf/assembly/blocks.rs`.
    """

def tight_bbox_of_chars(
    chars: Sequence[TextToken],
) -> tuple[float, float, float, float] | None:
    """Union of the chars' tight bboxes (`src/pdf/parse/page_geometry.rs`)."""

def is_degenerate_bbox(bbox: tuple[float, float, float, float], max_dim_px: float) -> bool:
    """Whether either dimension is at or below `max_dim_px` (`src/pdf/parse/page_geometry.rs`)."""

def deviation_from_horizontal(angle: float) -> float:
    """Smallest absolute deviation from horizontal, in `[0, pi]`.

    Implemented in `src/pdf/parse/page_geometry.rs`.
    """

def partition_rotated_chars(
    chars: Sequence[TextToken], tolerance_rad: float = ...
) -> tuple[list[TextToken], list[TextToken]]:
    """`(horizontal, rotated)` by text-matrix angle (`src/pdf/assembly/rotated.rs`)."""

def rotated_char_runs(
    cluster: Sequence[TextToken], gap_factor: float = ...
) -> list[list[TextToken]]:
    """Spatially contiguous runs of a rotated cluster (`src/pdf/assembly/rotated.rs`)."""

def build_rotated_text_blocks(
    rotated_chars: Sequence[TextToken], text_ctx: Any
) -> list[ContentBlock]:
    """One `text` block per rotated run, read over the run's own bbox.

    Implemented in `src/pdf/assembly/rotated.rs`.
    """

def has_minimum_readable_chars(chars: Sequence[TextToken], minimum: int) -> bool:
    """At least `minimum` chars that survived pdfium sanitization.

    Implemented in `src/pdf/parse/page_geometry.rs`.
    """

def is_redundant_to_layout_text(
    rect: tuple[float, float, float, float],
    detections: Sequence[LayoutDetection],
    min_count: int,
) -> bool:
    """Whether enough text-region centroids fall inside `rect`.

    Implemented in `src/pdf/parse/page_geometry.rs`.
    """

def bbox_area(bbox: tuple[float, float, float, float]) -> float:
    """Area, clamped to 0 for degenerate bboxes (`src/pdf/layout/bbox.rs`)."""

def bbox_overlap(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> float:
    """Intersection area of two bboxes (`src/pdf/layout/bbox.rs`)."""

def contains_centroid_of(
    outer: tuple[float, float, float, float],
    inner: tuple[float, float, float, float],
    tol: float = 0.0,
) -> bool:
    """Whether `inner`'s centroid lies inside `outer`, padded by `tol`.

    Implemented in `src/pdf/layout/bbox.rs`.
    """

def is_covered_by_layout_union(
    rect: tuple[float, float, float, float],
    layout_bboxes: Sequence[tuple[float, float, float, float]],
    threshold: float,
) -> bool:
    """Whether summed layout-bbox intersections cover enough of `rect` (`src/pdf/layout/bbox.rs`).
    Overlapping boxes can contribute the same area more than once."""

def sha256_of_file(path: Path) -> str:
    """Streaming SHA-256 of a file, GIL released (`src/pdf/parse/parse_cache.rs`)."""

def sha256_of_bytes(data: bytes) -> str:
    """SHA-256 of an in-memory buffer (`src/pdf/parse/parse_cache.rs`)."""

def is_sha256_hex(s: str) -> bool:
    """Whether `s` is a well-formed lowercase SHA-256 hex digest.

    Implemented in `src/pdf/parse/parse_cache.rs`.
    """

def all_chars_look_like_overlay(chars: list[tuple[int | None, str | None]]) -> bool:
    """Whether every char is an invisible OCR overlay (`src/pdf/layout/ocr_targeting.rs`)."""

def overlay_is_ocr_readable(texts: list[str]) -> bool:
    """Whether an overlay's script is one the recognizer can read.

    Implemented in `src/pdf/layout/ocr_targeting.rs`.
    """

def gather_line_groups_native(
    groups: Sequence[Sequence[int]], chars: Sequence[TextToken], table_l: float, table_t: float
) -> list[TextLine]:
    """Char-index groups into crop-coord `TextLine`s (`src/pdf/layout/text_lines.rs`)."""

def regions_with_text_coverage(
    regions: Sequence[tuple[float, float, float, float]], chars: Sequence[TextToken]
) -> list[bool]:
    """Per region, whether any char centroid falls inside it, within 1 px; one call per page.

    Implemented in `src/pdf/layout/ocr_targeting.rs`.
    """

def filter_spans_overlapping_chars(
    span_bboxes: Sequence[tuple[float, float, float, float]],
    char_bboxes: Sequence[tuple[float, float, float, float]],
    ox: float,
    oy: float,
) -> list[int]:
    """Indices of OCR spans that hit no pdfium char (`src/pdf/layout/ocr_spans.rs`)."""

def group_spans_into_rows(
    span_bboxes: Sequence[tuple[float, float, float, float]],
) -> list[list[int]]:
    """Span indices clustered into reading-order rows by y-overlap.

    Implemented in `src/pdf/layout/ocr_spans.rs`.
    """

def join_text_spans(texts: list[str]) -> str:
    """Strip-and-join span texts on Python's whitespace rules (`src/pdf/layout/ocr_spans.rs`).

    Declared rather than left to `__getattr__`: `_join_text_spans` returns it from a typed
    signature, where the fallback's `Any` trips `--strict`.
    """

def window_count(duration_s: float, window_s: float) -> int:
    """Rows a `duration_s`-second file yields at `window_s` (`src/media_grid.rs`).

    Declared for the same reason as `grid_bounds`: `_window_count` returns it directly from a typed
    signature, where the `__getattr__` fallback's `Any` trips `--strict`.
    """

def grid_index_span(n: int, grid_range: tuple[int, int | None]) -> tuple[int, int]:
    """`(start, stop)` grid indices surviving a pushed range (`src/media_grid.rs`)."""

class AudioWindows(Iterator[tuple[str, int, int, float, float, float, Any]]):
    def __iter__(self) -> AudioWindows: ...
    def __next__(self) -> tuple[str, int, int, float, float, float, Any]: ...

def audio_windows(
    duration_s: float,
    window_s: float,
    source: str,
    buckets: dict[int, list[Any]] | None,
    grid_range: tuple[int, int | None],
) -> AudioWindows:
    """Lazy audio windows; allocate only rows pulled by the consumer (`src/media_grid.rs`)."""

def size_bounds(filters: list[tuple[str, str, Any]] | None) -> tuple[int, int | None]:
    """`size_bytes` byte range for a pushed predicate (`src/pushdown_bounds.rs`). Declared for the
    same reason as `grid_bounds`."""

class RowBudget:
    """A native per-stream row quota backed by ``Mutex`` + ``Condvar``.

    Declared because Python modules use it in type annotations; an undeclared native name resolves
    via ``__getattr__`` to a *variable*, which mypy rejects in type position.
    """

    def __init__(self, total: int, *, growable: bool = False) -> None: ...
    @property
    def growable(self) -> bool: ...
    @property
    def remaining(self) -> int: ...
    @property
    def exhausted(self) -> bool: ...
    @property
    def spent(self) -> bool: ...
    def take(self, n: int) -> int: ...
    def grant(self, n: int) -> None: ...
    def refund(self, n: int) -> None: ...
    def wait_until_available(self, timeout: float) -> bool: ...

class TextToken:
    """A pdfium text fragment with its bbox in PAGE-image coords.

    Implemented in ``src/pdf/parse/parse_types.rs``. ``sanitized`` marks a geometry-only
    placeholder whose unsafe source text was removed;
    OCR coverage decisions exclude those placeholders.
    See ``chowder.pdf.types`` for the full two-bbox-flavor design rationale.
    """

    @property
    def bbox(self) -> BBoxPx: ...
    @property
    def text(self) -> str: ...
    @property
    def bbox_loose(self) -> BBoxPx | None: ...
    @property
    def font_weight(self) -> int | None: ...
    @property
    def font_name(self) -> str | None: ...
    @property
    def angle(self) -> float: ...
    @property
    def text_render_mode(self) -> int | None: ...
    @property
    def sanitized(self) -> bool: ...
    def __init__(
        self,
        bbox: BBoxPx,
        text: str,
        bbox_loose: BBoxPx | None = None,
        font_weight: int | None = None,
        font_name: str | None = None,
        angle: float = 0.0,
        text_render_mode: int | None = None,
        sanitized: bool = False,
    ) -> None: ...
    def replace(self, **changes: Any) -> TextToken: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class TextLine:
    """One visible text line in a table region (chars clustered by baseline).

    Native (``src/pdf/parse/parse_types.rs``). See ``chowder.pdf.types`` for why ``tokens`` is
    required.
    """

    @property
    def bbox(self) -> BBoxPx: ...
    @property
    def chars(self) -> tuple[BBoxPx, ...]: ...
    @property
    def tokens(self) -> tuple[TextToken, ...]: ...
    def __init__(
        self,
        bbox: BBoxPx,
        chars: tuple[BBoxPx, ...],
        tokens: tuple[TextToken, ...],
    ) -> None: ...
    def replace(self, **changes: Any) -> TextLine: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class TableCell:
    """One cell of a derived ``TableGrid``; ``row_end``/``col_end`` are exclusive.

    Native (``src/pdf/parse/parse_types.rs``).
    """

    @property
    def row_start(self) -> int: ...
    @property
    def row_end(self) -> int: ...
    @property
    def col_start(self) -> int: ...
    @property
    def col_end(self) -> int: ...
    @property
    def bbox(self) -> BBoxPx: ...
    @property
    def is_column_header(self) -> bool: ...
    @property
    def is_section_header(self) -> bool: ...
    @property
    def is_spanning(self) -> bool: ...
    def __init__(
        self,
        row_start: int,
        row_end: int,
        col_start: int,
        col_end: int,
        bbox: BBoxPx,
        is_column_header: bool = False,
        is_section_header: bool = False,
        is_spanning: bool = False,
    ) -> None: ...
    def replace(self, **changes: Any) -> TableCell: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class TableGrid:
    """The table-grid algorithm's final output: an ``n_rows x n_cols`` cell grid.

    Native (``src/pdf/parse/parse_types.rs``). See ``docs/design/table-grid.md``.
    """

    @property
    def n_rows(self) -> int: ...
    @property
    def n_cols(self) -> int: ...
    @property
    def row_separators(self) -> tuple[float, ...]: ...
    @property
    def col_separators(self) -> tuple[float, ...]: ...
    @property
    def cells(self) -> tuple[TableCell, ...]: ...
    @property
    def table_bbox(self) -> BBoxPx: ...
    @property
    def image_width(self) -> int: ...
    @property
    def image_height(self) -> int: ...
    def __init__(
        self,
        n_rows: int,
        n_cols: int,
        row_separators: tuple[float, ...],
        col_separators: tuple[float, ...],
        cells: tuple[TableCell, ...],
        table_bbox: BBoxPx,
        image_width: int,
        image_height: int,
    ) -> None: ...
    def replace(self, **changes: Any) -> TableGrid: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class TriageDecision:
    """``TriageStage``'s output; lands on ``WorkUnit.metadata['triage']``.

    Implemented in ``src/pdf/parse/parse_types.rs``.
    """

    @property
    def label(self) -> PageClass: ...
    @property
    def source(self) -> TriageSource: ...
    @property
    def routing_prob(self) -> float | None: ...
    @property
    def threshold(self) -> float | None: ...
    @property
    def model_version(self) -> str | None: ...
    def __init__(
        self,
        label: PageClass,
        source: TriageSource,
        routing_prob: float | None = None,
        threshold: float | None = None,
        model_version: str | None = None,
    ) -> None: ...
    def replace(self, **changes: Any) -> TriageDecision: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class ImagePayload:
    """A payload carrying a single image for image-consuming stages.

    Implemented in ``src/pdf/parse/parse_types.rs``.
    """

    @property
    def data(self) -> PILImage: ...
    def __init__(
        self,
        data: PILImage,
    ) -> None: ...
    def replace(self, **changes: Any) -> ImagePayload: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class LayoutDetection:
    """One raw detection from the layout model (render-pixel coords).

    Implemented in ``src/pdf/parse/parse_types.rs``.
    """

    @property
    def label(self) -> LayoutLabel: ...
    @property
    def bbox(self) -> BBoxPx: ...
    @property
    def confidence(self) -> float: ...
    def __init__(
        self,
        label: LayoutLabel,
        bbox: BBoxPx,
        confidence: float,
    ) -> None: ...
    def replace(self, **changes: Any) -> LayoutDetection: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class LayoutResult:
    """``LayoutStage``'s output: raw detections + the source image's dimensions.

    Implemented in ``src/pdf/parse/parse_types.rs``.
    """

    @property
    def detections(self) -> tuple[LayoutDetection, ...]: ...
    @property
    def image_width(self) -> int: ...
    @property
    def image_height(self) -> int: ...
    def __init__(
        self,
        detections: tuple[LayoutDetection, ...],
        image_width: int,
        image_height: int,
    ) -> None: ...
    def replace(self, **changes: Any) -> LayoutResult: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class TextExtractResult:
    """``TextExtractStage``'s output: one ``TextToken`` per retained geometry-bearing glyph.

    Implemented in ``src/pdf/parse/parse_types.rs``.
    """

    @property
    def chars(self) -> tuple[TextToken, ...]: ...
    @property
    def page_width_px(self) -> int: ...
    @property
    def page_height_px(self) -> int: ...
    @property
    def render_dpi(self) -> float: ...
    def __init__(
        self,
        chars: tuple[TextToken, ...],
        page_width_px: int,
        page_height_px: int,
        render_dpi: float,
    ) -> None: ...
    def replace(self, **changes: Any) -> TextExtractResult: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class BitmapRect:
    """One image XObject bbox on the page, in both coord systems.

    Implemented in ``src/pdf/parse/parse_types.rs``.
    """

    @property
    def bbox_pt(self) -> BBoxPt: ...
    @property
    def bbox_px(self) -> BBoxPx: ...
    def __init__(
        self,
        bbox_pt: BBoxPt,
        bbox_px: BBoxPx,
    ) -> None: ...
    def replace(self, **changes: Any) -> BitmapRect: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class BitmapRects:
    """``BitmapRectsStage``'s output. Bbox-only, anchored to the page render.

    Implemented in ``src/pdf/parse/parse_types.rs``.
    """

    @property
    def rects(self) -> tuple[BitmapRect, ...]: ...
    @property
    def page_width_px(self) -> int: ...
    @property
    def page_height_px(self) -> int: ...
    @property
    def render_dpi(self) -> float: ...
    def __init__(
        self,
        rects: tuple[BitmapRect, ...],
        page_width_px: int,
        page_height_px: int,
        render_dpi: float,
    ) -> None: ...
    def replace(self, **changes: Any) -> BitmapRects: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class OCRTarget:
    """One region the OCR-targeting rule selected, plus the reason tag that fired.

    Implemented in ``src/pdf/parse/parse_types.rs``.
    """

    @property
    def bbox_px(self) -> BBoxPx: ...
    @property
    def reason(self) -> OCRTargetReason: ...
    def __init__(
        self,
        bbox_px: BBoxPx,
        reason: OCRTargetReason,
    ) -> None: ...
    def replace(self, **changes: Any) -> OCRTarget: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class OCRSpan:
    """One recognized text span (axis-aligned envelope of the detection polygon).

    Implemented in ``src/pdf/parse/parse_types.rs``.
    """

    @property
    def text(self) -> str: ...
    @property
    def bbox(self) -> BBoxPx: ...
    @property
    def confidence(self) -> float: ...
    def __init__(
        self,
        text: str,
        bbox: BBoxPx,
        confidence: float,
    ) -> None: ...
    def replace(self, **changes: Any) -> OCRSpan: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class OCRResult:
    """``OCRStage``'s output: a flat tuple of spans + the source image's dimensions.

    Implemented in ``src/pdf/parse/parse_types.rs``.
    """

    @property
    def spans(self) -> tuple[OCRSpan, ...]: ...
    @property
    def image_width(self) -> int: ...
    @property
    def image_height(self) -> int: ...
    def __init__(
        self,
        spans: tuple[OCRSpan, ...],
        image_width: int,
        image_height: int,
    ) -> None: ...
    def replace(self, **changes: Any) -> OCRResult: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class TableDetection:
    """One raw TATR detection; ``bbox`` is in the table CROP's coords.

    Implemented in ``src/pdf/parse/parse_types.rs``.
    """

    @property
    def label(self) -> TableLabel: ...
    @property
    def bbox(self) -> BBoxPx: ...
    @property
    def confidence(self) -> float: ...
    def __init__(
        self,
        label: TableLabel,
        bbox: BBoxPx,
        confidence: float,
    ) -> None: ...
    def replace(self, **changes: Any) -> TableDetection: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class TableStructureResult:
    """``TableStage``'s output: all detections across the six TATR classes.

    Implemented in ``src/pdf/parse/parse_types.rs``.
    """

    @property
    def detections(self) -> tuple[TableDetection, ...]: ...
    @property
    def image_width(self) -> int: ...
    @property
    def image_height(self) -> int: ...
    def __init__(
        self,
        detections: tuple[TableDetection, ...],
        image_width: int,
        image_height: int,
    ) -> None: ...
    def replace(self, **changes: Any) -> TableStructureResult: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class Page:
    """One page of a PDF as a standalone single-page PDF.

    Implemented in ``src/pdf/parse/parse_types.rs``.
    """

    @property
    def pdf_bytes(self) -> bytes: ...
    def __init__(
        self,
        pdf_bytes: bytes,
    ) -> None: ...
    def replace(self, **changes: Any) -> Page: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class TokenAssignment:
    """The result of assigning pdfium chars to a ``TableGrid``'s cells.

    Implemented in ``src/pdf/parse/parse_types.rs``.
    """

    @property
    def cell_text(self) -> Mapping[tuple[int, int], str]: ...
    @property
    def unassigned(self) -> tuple[TextToken, ...]: ...
    @property
    def n_chars_in_table(self) -> int: ...
    @property
    def n_chars_in_cells(self) -> int: ...
    def __init__(
        self,
        cell_text: Mapping[tuple[int, int], str],
        unassigned: tuple[TextToken, ...],
        n_chars_in_table: int,
        n_chars_in_cells: int,
    ) -> None: ...
    def replace(self, **changes: Any) -> TokenAssignment: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class TableContent:
    """The structured table carried alongside a ``ContentBlock(kind='table')``.

    Implemented in ``src/pdf/parse/parse_types.rs``.
    """

    @property
    def grid(self) -> TableGrid: ...
    @property
    def cell_text(self) -> Mapping[tuple[int, int], str]: ...
    @property
    def n_chars_in_cells(self) -> int: ...
    @property
    def n_chars_unassigned(self) -> int: ...
    def __init__(
        self,
        grid: TableGrid,
        cell_text: Mapping[tuple[int, int], str],
        n_chars_in_cells: int,
        n_chars_unassigned: int,
    ) -> None: ...
    def replace(self, **changes: Any) -> TableContent: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class ContentBlock:
    """One piece of extracted page content.

    Implemented in ``src/pdf/parse/parse_types.rs``.
    """

    @property
    def kind(self) -> BlockKind: ...
    @property
    def text(self) -> str: ...
    @property
    def bbox(self) -> BBoxPt: ...
    @property
    def bbox_px(self) -> BBoxPx: ...
    @property
    def source(self) -> ContentSource: ...
    @property
    def confidence(self) -> float | None: ...
    @property
    def table(self) -> TableContent | None: ...
    @property
    def repeated_boilerplate(self) -> bool: ...
    def __init__(
        self,
        kind: BlockKind,
        text: str,
        bbox: BBoxPt,
        bbox_px: BBoxPx,
        source: ContentSource = "none",
        confidence: float | None = None,
        table: TableContent | None = None,
        repeated_boilerplate: bool = False,
    ) -> None: ...
    def replace(self, **changes: Any) -> ContentBlock: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class PageResult:
    """Per-page extraction output.

    Implemented in ``src/pdf/parse/parse_types.rs``.
    """

    @property
    def content(self) -> tuple[ContentBlock, ...]: ...
    @property
    def worker_id(self) -> str: ...
    @property
    def elapsed_s(self) -> float: ...
    @property
    def page_width_px(self) -> int: ...
    @property
    def page_height_px(self) -> int: ...
    @property
    def render_dpi(self) -> float: ...
    @property
    def n_chars_in_page(self) -> int: ...
    @property
    def n_chars_assigned(self) -> int: ...
    @property
    def n_chars_unassigned(self) -> int: ...
    @property
    def route(self) -> PageRoute | Literal[""]: ...
    @property
    def error(self) -> str | None: ...
    def __init__(
        self,
        content: Sequence[ContentBlock] = ...,
        worker_id: str = "",
        elapsed_s: float = 0.0,
        page_width_px: int = 0,
        page_height_px: int = 0,
        render_dpi: float = 0.0,
        n_chars_in_page: int = 0,
        n_chars_assigned: int = 0,
        n_chars_unassigned: int = 0,
        route: PageRoute | Literal[""] = "",
        error: str | None = None,
    ) -> None: ...
    def replace(self, **changes: Any) -> PageResult: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class DocumentEnvelope:
    """The final per-document output, assembled from per-page results.

    Implemented in ``src/pdf/parse/parse_types.rs``.
    """

    @property
    def doc_id(self) -> str: ...
    @property
    def page_count(self) -> int: ...
    @property
    def pages(self) -> tuple[PageResult, ...]: ...
    @property
    def incomplete(self) -> bool: ...
    @property
    def page_offset(self) -> int: ...
    @property
    def pages_total(self) -> int | None: ...
    @property
    def source_unit_id(self) -> str | None: ...
    @property
    def shard_index(self) -> int | None: ...
    def __init__(
        self,
        doc_id: str,
        page_count: int,
        pages: Sequence[PageResult] = ...,
        incomplete: bool = False,
        page_offset: int = 0,
        pages_total: int | None = None,
        source_unit_id: str | None = None,
        shard_index: int | None = None,
    ) -> None: ...
    def replace(self, **changes: Any) -> DocumentEnvelope: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

def render_block_markdown_native(
    block: ContentBlock, table_format: str = "markdown"
) -> str | None: ...
def render_page_blocks_native(
    page: PageResult, table_format: str = "markdown"
) -> tuple[list[str], str]: ...
def render_document_markdown_native(
    env: DocumentEnvelope,
    page_separator: str = "\n\n",
    table_format: str = "markdown",
) -> str: ...

class WorkUnit[T]:
    """The generic carrier through the streaming pipeline.

    Implemented in ``src/pdf/parse/parse_types.rs``.
    Declared ``Generic`` here because ``WorkUnit[Page]`` is used across ~80 sites — without it
    every one of them silently becomes ``Any``. See ``chowder.pipeline.work_unit``.
    """

    @property
    def payload(self) -> T: ...
    @property
    def parent_id(self) -> str: ...
    @property
    def sequence(self) -> int: ...
    @property
    def total_in_parent(self) -> int: ...
    @property
    def metadata(self) -> dict[str, Any]: ...
    @property
    def unit_id(self) -> str: ...
    def __init__(
        self,
        payload: T,
        parent_id: str,
        sequence: int = 0,
        total_in_parent: int = 1,
        metadata: dict[str, Any] | None = None,
        unit_id: str | None = None,
    ) -> None: ...
    def replace(self, **changes: Any) -> WorkUnit[Any]: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class ErrorEnvelope[T]:
    """A failed item wrapped with its exception, for transparent downstream flow.

    Native (``src/pdf/parse/parse_types.rs``). See ``chowder.pipeline.errors``.
    """

    @property
    def item(self) -> T: ...
    @property
    def exception(self) -> BaseException: ...
    @property
    def stage_name(self) -> str: ...
    def __init__(self, item: T, exception: BaseException, stage_name: str) -> None: ...
    def replace(self, **changes: Any) -> ErrorEnvelope[Any]: ...
    def __hash__(self) -> int: ...
    def __eq__(self, other: object) -> bool: ...

class _PythonWorker:
    def is_alive(self) -> bool: ...
    def is_current(self) -> bool: ...
    def join(self, timeout: float | None = None) -> None: ...

def _start_python_worker(
    callback: Callable[[], None], shutdown: Callable[[], None], name: str
) -> _PythonWorker: ...
