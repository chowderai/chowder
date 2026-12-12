"""Configurable DataFusion engine with lazy Arrow query results.

Read-only SQL returns a re-runnable ``Relation``; side-effecting SQL returns a single-use
``StatementResult``. Source readers and SQL AI functions share the native planner and
streaming operators. Module imports stay light; engine dependencies load on use.

Usage and execution contracts: ``python/chowder/engine/_engine.py``.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
import weakref
from collections.abc import Callable, Iterable, Mapping
from functools import cache, partial
from typing import TYPE_CHECKING, Any

from chowder._cache import _maintenance as _cache_maintenance
from chowder._cache._maintenance import CacheClearSnapshot as CacheClearSnapshot
from chowder._cancel import (
    bind_cancel_token,
    raise_if_cancelled,
    reset_cancel_token,
)
from chowder._config import env_flag, env_nonblank
from chowder._embed_config import EmbedConfig
from chowder._progress import ProgressMode
from chowder._sql import quote_sql_string
from chowder.engine._native_scan import (
    _dataset_has_scan_options,
    _exports_zero_copy,
    _is_pyarrow_dataset,
    _native_file_spec,
    _pyarrow_dataset_provider,
    _pyarrow_scanner_provider,
    _to_arrow_table,
)
from chowder.engine._relation import Relation, SqlResult, StatementResult, _ResultBase
from chowder.llm.workloads import WorkloadId
from chowder.model_runtime import LocalRuntimeConfig
from chowder.reader_config import ReaderConfig, normalize_reader_config

if TYPE_CHECKING:
    import pyarrow as pa

    from chowder._native import QueryStream, _QueryExecution
    from chowder.ai_envelope import ModelProvenance
    from chowder.llm.model_spec import ModelProvenanceResolver


# Include each scheme’s credential environment in the fingerprint: an env-resolved
# chain returns an empty config, so the dict alone cannot detect token rotation.
_CRED_ENV_PREFIX = {"s3": "AWS_", "gs": "GOOGLE_", "az": "AZURE_", "abfss": "AZURE_"}


def _config_fingerprint(config: dict[str, str], scheme: str | None = None) -> str:
    """A change-token for the EFFECTIVE credential material of a store registration: the resolved
    config plus the scheme's credential env-var family (see ``_CRED_ENV_PREFIX``). Hashed so no
    secret is retained in the registration cache; equality means "same creds, skip the store
    rebuild" (``_register_native_source_stores``)."""
    import hashlib

    material: list[tuple[str, str]] = sorted(config.items())
    prefix = _CRED_ENV_PREFIX.get(scheme or "")
    if prefix:
        material += sorted((k, v) for k, v in os.environ.items() if k.startswith(prefix))
    return hashlib.sha256(repr(material).encode()).hexdigest()


def _native_source_uris(query: str, kinds: frozenset[str]) -> set[str]:
    """Extract native source URIs for ``kinds`` from function args and extension-routed literals."""
    import re

    from chowder.arrow._source_kinds import EXTS_BY_KIND, READ_FN_BY_KIND

    if not kinds:
        return set()
    fn_alt = "|".join(re.escape(READ_FN_BY_KIND[kind]) for kind in sorted(kinds))
    extensions = sorted(set().union(*(EXTS_BY_KIND[kind] for kind in kinds)), key=len, reverse=True)
    ext_alt = "|".join(re.escape(extension) for extension in extensions)
    uris = set(re.findall(rf"""(?:{fn_alt})\(\s*['"]([^'"]+)['"]""", query, re.IGNORECASE))
    uris.update(
        re.findall(
            rf"""['"]([a-zA-Z][a-zA-Z0-9+.-]*://[^'"]+\.(?:{ext_alt}))['"]""",
            query,
        )
    )
    return uris


@cache
def _reserved_names() -> frozenset[str]:
    """Names that are chowder SQL functions, never auto-captured as in-scope tables (a local
    variable
    named ``read_text`` must not shadow the UDTF).

    The source half is DERIVED from ``READ_FN_BY_KIND`` — the kind map is the single spelling of a
    reader's name, so a new source kind is reserved the day it registers. The AI functions have no
    kind map to derive from, so they stay literal. ``_source_kinds`` is import-light by design (just
    frozensets — no pyarrow/pdf/av), and the read is cached, so this costs nothing per query."""
    from chowder.arrow._source_kinds import READ_FN_BY_KIND

    return frozenset(READ_FN_BY_KIND.values()) | {"embed", "infer"}


class _WeakRelationIdentity:
    """Weak identity for a Relation-backed registration lease.

    The native view owns the result's bound logical plan, so the lease map only needs identity for
    capture deduplication. Holding the Python result strongly here can create a self-lease cycle
    in the notebook idiom ``df = engine.sql("SELECT ... FROM df")``: the result's finalizer must
    release the same lease that keeps it alive.
    """

    __slots__ = ("_ref",)

    def __init__(self, result: Relation) -> None:
        self._ref = weakref.ref(result)

    def get(self) -> Relation | None:
        return self._ref()


def _leased_object(identity: Any) -> Any:
    """Resolve the object used for lease identity comparisons."""
    if isinstance(identity, _WeakRelationIdentity):
        return identity.get()
    return identity


def _announced_pin(
    host: Any,
    progress: Any,
    key: str,
    provenance_resolver: ModelProvenanceResolver,
    *,
    vision: bool = False,
) -> Any:
    """Resolve and pin one exact cold spec, narrated only when it really loads a model.

    The llama-server arm of the one loader rule (:func:`chowder._progress.announce_load`): announce
    from the code that performs the load, and enter the bracket only when a load is happening.
    Residency moved into the native manager, so the second half of that rule is answered by ASKING
    it (``resident_satisfies``) rather than by control flow — the same shape whisper uses for its
    process cache, and for the same reason: the cache that owns
    residency is the only honest source, and a mirror in Python is drift waiting to happen. Asking
    also gets the text→vision upgrade right, which a ``resident_models()`` membership test would
    narrate backwards: resident by name, yet a genuine reload.

    The single-flight checks residency before resolving anything.  On a cold miss, one model spec
    is resolved and its provenance is derived from that exact object; the native manager receives
    a constant factory over the same object instead of invoking the heavyweight resolver again.
    Warm pins clone a native lease and reuse the provenance established by their cold lifecycle.
    If a resident disappears between the fast check and native acquisition, the fallback factory
    still resolves exactly once for that newly cold lifecycle.
    """
    from chowder._progress import acquire_once
    from chowder.runtime.artifact_reference import (
        ArtifactReference,
        LocalArtifactReference,
        artifact_group,
    )

    resolved: tuple[Any, ModelProvenance] | None = None
    route = key.partition(":")[0]

    def resolve_with_progress() -> tuple[Any, ModelProvenance]:
        from chowder.llm.managed_binary import managed_binary_progress
        from chowder.runtime.artifact_progress import announcing_artifact_downloads

        with (
            managed_binary_progress(progress),
            announcing_artifact_downloads(progress, route=route),
        ):
            return provenance_resolver.resolve_spec()

    def resolve_for_cold_load() -> Any:
        nonlocal resolved
        if resolved is None:
            resolved = resolve_with_progress()
        return resolved[0]

    def label() -> ArtifactReference:
        resolve_for_cold_load()
        assert resolved is not None
        spec = resolved[0]
        references = getattr(spec, "artifact_references", ())
        if not references:
            # Direct unmanaged specs have only paths; retain their spellings, not cache layout.
            references = (LocalArtifactReference.from_path(spec.gguf_path),)
            projector = getattr(getattr(spec, "contract", None), "mmproj", None)
            if projector is not None:
                references += (LocalArtifactReference.from_path(projector),)
        return artifact_group(references)

    value = acquire_once(
        progress,
        label=label,
        lock_key=(id(host), key),
        # Residency keys distinguish concrete local models. Progress reports the stable SQL
        # function route instead of leaking that internal topology.
        route=route,
        resident=lambda: host.resident_satisfies(key, vision=vision),
        acquire=lambda: host.pin(key, resolve_for_cold_load, vision=vision),
    )
    provenance = resolved[1] if resolved is not None else provenance_resolver.cached_provenance
    if provenance is None:
        # A fresh spec cannot prove the identity of an already-loaded resident. Never stamp
        # its output with newly resolved provenance; release our lease and reject the state.
        value[1].release()
        raise RuntimeError("resident model has no established provenance; recreate the engine")
    return (*value, provenance)


def _boolean_pin_factory(
    host: Any,
    provenance_resolver: ModelProvenanceResolver,
    progress: Any = None,
) -> Any:
    """Build the local Boolean pin ``() -> provenance + lease + classifier contract``.

    ``provenance_resolver`` must be built with the classifier contract as its ``companion``: the
    contract maps the GGUF and model hash to the classifier contract and is evaluated during the
    cold load, beside the hash. The pin appends that captured contract, or ``None``, as a seventh
    element for the Rust transport. A warm pin reuses it: model, hash and contract always describe
    the same resident.

    Provenance is refreshed once per cold lifecycle and reused by warm pins. The envelope's
    ``model_id`` is derived from the GGUF's full internal ``model_hash``, which keys the persistent
    results cache (``src/ai/memo.rs``: "model-versioned — a model swap is a clean miss"). Hashing is
    memoized by filesystem snapshot, so repeated pins normally reuse it without rereading an
    unchanged artifact. Module-level + explicit leaf args (host / provenance resolver — never the
    Engine) so the callable the Rust session holds can't form an Engine reference cycle."""

    def pin() -> Any:
        url, lease, concurrency, provenance = _announced_pin(
            host, progress, "infer:bool", provenance_resolver
        )
        contract = provenance_resolver.cached_companion
        return url, lease, provenance.model, provenance.model_hash, None, concurrency, contract

    return pin


def _managed_vision_provenance_resolver(
    model_fn: Any,
    text_resolver: ModelProvenanceResolver,
) -> tuple[ModelProvenanceResolver, Callable[[], None]]:
    """Build the managed vision resolver and seed text identity from its shared main GGUF.

    A vision-first resident already loaded the exact main weights that a subsequent text pin will
    use. After the vision pin succeeds, remembering their main-only provenance keeps that text pin
    genuinely warm: it needs neither a second runtime-plan resolution nor a second model-spec
    construction merely to stamp the envelope. The success boundary matters: an upgrade timeout
    leaves the old text resident in place, so a merely attempted vision spec must not replace its
    provenance.
    """
    from chowder.llm.model_spec import ModelProvenanceResolver

    resolver = ModelProvenanceResolver(
        lambda: model_fn(vision=True), companion=text_resolver.companion_factory
    )

    def commit_main_provenance() -> None:
        main = resolver.cached_main_provenance
        if main is None:
            raise RuntimeError("successful vision pin did not resolve main-model provenance")
        text_resolver.remember_provenance(main, resolver.cached_companion)

    return resolver, commit_main_provenance


def _multimodal_pin_factory(
    host: Any,
    name: str,
    model_fn: Any,
    provenance_resolver: ModelProvenanceResolver,
    progress: Any = None,
) -> Any:
    """Build a managed multimodal pin ``(vision=False) -> provenance + lease``.

    The resolver's ``companion`` (the embed dimension) is also derived for the vision form, and
    :func:`resident_companion` exposes the value captured by a resident's cold load, so planning a
    query on a warm model never rereads its file.

    A vision pin appends a seventh element, the resident spec's image geometry
    (``(factor, min_pixels, max_pixels)``, or ``None`` when its contract declares none), captured
    with its provenance; text pins return six."""
    # Constructing the resolver stores only the callable: projector resolution remains lazy until
    # the first vision pin while the closure itself needs no mutable first-use state.
    vision_provenance_resolver, commit_vision_provenance = _managed_vision_provenance_resolver(
        model_fn, provenance_resolver
    )

    def pin(vision: bool = False) -> Any:
        resolver = vision_provenance_resolver if vision else provenance_resolver
        url, lease, concurrency, provenance = _announced_pin(
            host, progress, name, resolver, vision=vision
        )
        if not vision:
            return url, lease, provenance.model, provenance.model_hash, None, concurrency
        commit_vision_provenance()
        # A vision pin appends its model's image geometry (or None) for the Rust transport, which
        # prepares each image to it before sending (src/ai/image_prep.rs).
        geometry = resolver.cached_image_geometry
        return url, lease, provenance.model, provenance.model_hash, None, concurrency, geometry

    def resident_companion() -> object:
        """The companion captured by the resident's cold load, or ``None`` when the model is not
        resident (the caller then derives it from the file the next cold load will use)."""
        if not host.resident_satisfies(name):
            return None
        return provenance_resolver.cached_companion

    pin.resident_companion = resident_companion  # type: ignore[attr-defined]
    return pin


def _infer_pin_factory(
    host: Any,
    infer_model: Any,
    provenance_resolver: ModelProvenanceResolver,
    progress: Any = None,
) -> Any:
    """The vision-aware infer pin.

    A vision call (infer over an image) requests the mmproj projector, so the host upgrades the
    resident server IN PLACE (the single-copy text→vision swap; residency is name-keyed, so text +
    vision never run as parallel copies). Output provenance remains dependency-accurate: text
    inference depends only on the main GGUF, while image inference also depends on the projector
    and therefore uses their domain-separated composite content hash.

    The upgrade is also the case that makes ``_announced_pin``'s vision-aware residency check
    matter: it is a real load — respawn with ``--mmproj`` — behind a name that is already resident,
    so it narrates only because the pin requests the vision capability."""
    return _multimodal_pin_factory(host, "infer", infer_model, provenance_resolver, progress)


def _embed_pin_factory(
    host: Any,
    embed_model: Any,
    provenance_resolver: ModelProvenanceResolver,
    progress: Any = None,
) -> Any:
    """Vision-aware pin for the managed multimodal embedder.

    It is the embedding peer of :func:`_infer_pin_factory`: text and image calls share the resident
    name ``embed``; the first image call upgrades that server in place with ``--mmproj``.
    """
    return _multimodal_pin_factory(host, "embed", embed_model, provenance_resolver, progress)


# The most GPUs one GPU stage may ask for: the protocol bound (servers apply their own limits).
MAX_NUM_GPUS = 64


def _resolve_compute_location(
    location: str | None, remote: bool | None, token: str | None
) -> tuple[str | None, str | None]:
    """The engine's remote endpoint and credential, decided once so Python and Rust agree.

    An explicit ``location`` is remote. Otherwise ``remote`` (else ``CHOWDER_REMOTE``) opts in,
    and remote compute requires an endpoint in ``CHOWDER_API_URL``. The credential is
    ``token``, else ``CHOWDER_API_TOKEN``. ``(None, None)`` is a local engine, whatever else is
    configured."""
    if remote is not None and type(remote) is not bool:
        raise ValueError(f"remote must be True or False, got {remote!r}")
    if location is not None and location.strip():
        if remote is False:
            raise ValueError("location= selects a remote engine; remote=False contradicts it")
        endpoint: str | None = location
    elif remote if remote is not None else env_flag("CHOWDER_REMOTE"):
        endpoint = env_nonblank("CHOWDER_API_URL")
        if endpoint is None:
            raise ValueError(
                "Remote compute requires an endpoint. "
                "Set CHOWDER_API_URL or pass location= to chowder.Engine()."
            )
    else:
        return None, None
    if token is None or not token.strip():
        token = env_nonblank("CHOWDER_API_TOKEN")
    return endpoint, token


def _validate_num_gpus(num_gpus: object, *, remote: bool) -> None:
    """``Engine(num_gpus=...)``: an ``int`` (never a ``bool``) from 1 to 64, on a remote engine."""
    if num_gpus is None:
        return
    if type(num_gpus) is not int or not 1 <= num_gpus <= MAX_NUM_GPUS:
        raise ValueError(f"num_gpus must be an integer from 1 to {MAX_NUM_GPUS}, got {num_gpus!r}")
    if not remote:
        raise ValueError("num_gpus applies to a remote location")


class Engine:
    """chowder's own DataFusion SQL engine, and the handle that runs it.

    Starting it builds a ``SessionContext`` (engine-wide fan-out, with the streaming
    sources and AI operators protected as single-partition islands — a round-robin's
    pull-ahead reader would defeat the ``WHERE … LIMIT`` parse short-circuit, so
    ``StripStreamingRepartitionRule`` strips it over streaming scans while tabular
    plans keep DataFusion's full parallelism), registers ``read_documents`` (table
    function) and the AI scalar UDFs (``infer``/``embed``), backed by one native
    ``LocalModelManager`` that spawns + keeps resident the ``llama-server``(s) on demand. The
    handle is the whole interface: ``engine.sql(...)`` runs SQL (where the AI functions
    live) and ``engine.read_documents(...)`` is the source-loader method.

    General query construction and catalog mutation are not thread-safe on the shared
    ``SessionContext``; for concurrent query submission give each thread its own ``Engine``.
    :meth:`interrupt` is explicitly thread-safe so a UI or worker thread can stop the active query.
    ``cache_dir`` selects the complete durable result-cache root;
    ``embed_config`` shapes embedding output; model selection belongs to runtime configuration;
    ``progress`` controls progress reporting
    (all keyword-only — see ``__init__``).

    ``Engine()`` runs locally by default. Set ``remote=True`` or ``CHOWDER_REMOTE=1`` to enable
    remote compute. Set ``CHOWDER_API_URL`` unless you pass ``location=``. An explicit
    ``location=`` enables remote compute for that engine and takes precedence over the
    environment URL. Document parsing and inference run on the server, while SQL planning stays
    local.
    """

    def __init__(
        self,
        *,
        cache_dir: str | None = None,
        location: str | None = None,
        remote: bool | None = None,
        num_gpus: int | None = None,
        token: str | None = None,
        embed_config: EmbedConfig | None = None,
        local_runtime: LocalRuntimeConfig | Mapping[str, Any] | None = None,
        reader_config: ReaderConfig | Mapping[str, Any] | None = None,
        progress: bool | ProgressMode | None = None,
    ) -> None:
        """Create a local or Flight-connected query engine.

        Args:
            cache_dir: Root for Chowder's durable result cache. The default follows
                ``CHOWDER_CACHE_DIR`` and then the platform cache directory.
            location: Flight endpoint for remote execution. Giving one selects remote compute
                and takes precedence over ``CHOWDER_API_URL``.
            remote: ``True`` opts into remote compute. ``None`` follows ``CHOWDER_REMOTE``
                (off when unset). Remote compute requires ``CHOWDER_API_URL`` when ``location``
                is omitted. ``False`` forces local execution and conflicts with ``location``.
            num_gpus: GPUs to ask for each GPU stage of a query on a remote location (an
                integer from 1 to 64): ``read_documents`` → ``infer`` → ``embed`` asks for this
                many for each of the three. ``None`` uses the server's default, which may be the
                most it allows the caller. The server may grant fewer, with one warning per
                query, or refuse the query. ``SET chowder.num_gpus = N`` overrides it for the
                session's later queries; ``RESET chowder.num_gpus`` returns to this value. A
                local engine rejects it.
            token: Account credential for a remote Flight endpoint: an account key, optionally
                followed by ``.`` and a front-door credential that a proxy in front of the server
                requires (``<account key>.<front-door credential>``, split at the first ``.``).
                ``None`` uses ``CHOWDER_API_TOKEN``. It is ignored for local engines.
            embed_config: Output shaping for the managed embedding model.
            local_runtime: Typed local model-runtime request, or its mapping representation.
                Remote engines retain this configuration but do not activate local models.
            reader_config: Bounded source-concurrency request, or its mapping representation.
                This controls independent sources, not decoder threads, model requests or output
                batch size. Defaults to four; existing backend/process limits may impose
                a stricter bound. Source concurrency is configured only here. When omitted on a
                remote engine, ``read_documents`` uses the server's advertised document window,
                so the server's admitted slots stay full; an explicit request still caps it.
            progress: Progress display mode. ``True`` selects automatic reporting, ``False``
                disables it, and a :class:`chowder.ProgressMode` selects a renderer. ``None``
                honors ``CHOWDER_PROGRESS`` and defaults to automatic reporting when unset.

        Engine construction does not download or load a model; model work remains lazy until a
        query requires it. Use the engine as a context manager or call :meth:`close` explicitly.
        """
        self._initialize(
            cache_dir=cache_dir,
            location=location,
            remote=remote,
            num_gpus=num_gpus,
            token=token,
            embed_config=embed_config,
            local_runtime=local_runtime,
            reader_config=reader_config,
            progress=progress,
        )

    def _initialize(
        self,
        *,
        cache_dir: str | None = None,
        location: str | None = None,
        remote: bool | None = None,
        num_gpus: int | None = None,
        token: str | None = None,
        embed_config: EmbedConfig | None = None,
        local_runtime: LocalRuntimeConfig | Mapping[str, Any] | None = None,
        reader_config: ReaderConfig | Mapping[str, Any] | None = None,
        progress: bool | ProgressMode | None = None,
    ) -> None:
        # Rejected before anything is built: a cache, a runtime or a session.
        location, token = _resolve_compute_location(location, remote, token)
        _validate_num_gpus(num_gpus, remote=location is not None)
        from chowder._cache._paths import resolve_result_cache_root
        from chowder._config import env_gib_bytes_with_intent
        from chowder._native import ChowderSession, ResultCache
        from chowder.runtime.allocator import limit_malloc_arenas

        # Set glibc’s arena cap before native runtime threads allocate; existing arenas
        # are unaffected. See chowder.runtime.allocator.
        limit_malloc_arenas()
        from chowder._progress import ProgressConfig, ProgressRouter, resolve_progress_mode
        from chowder.model_runtime import normalize_local_runtime

        self._reader_config = normalize_reader_config(reader_config)
        self._closed = False
        self._cache_dir = str(resolve_result_cache_root(cache_dir))
        cache_budget, cache_budget_explicit = env_gib_bytes_with_intent("CHOWDER_CACHE_GB", 8.0)
        self._result_cache = ResultCache(
            self._cache_dir, cache_budget, budget_explicit=cache_budget_explicit
        )
        self._local_runtime = normalize_local_runtime(local_runtime)
        self._runtime_state: Any = None
        self._onnx_runtime_state: Any = None
        self._whisper_runtime_state: Any = None
        # Keep only an engine-independent router in long-lived providers to avoid pin cycles.
        # Route by native execution id so concurrent drains cannot replace one another’s reporter.
        progress_mode = resolve_progress_mode(progress)
        self._progress = ProgressRouter(
            ProgressConfig(
                mode=progress_mode,
            )
        )
        progress_target = self._progress if progress_mode != "off" else None
        # The embedding output-shaping config is resolved before the local/remote split. Text and
        # image embeddings share the managed Qwen3-VL space.
        self._embed_config = embed_config if embed_config is not None else EmbedConfig()
        self._reg_lock = threading.Lock()
        self._store_lock = threading.Lock()
        # Cache resolved hf:// tabular registrations per session; see _register_hf_tabular.
        self._hf_registered: set[str] = set()
        # Map object-store authority to credential fingerprint. Re-register on rotation;
        # unchanged credentials skip the rebuild.
        self._native_stores_registered: dict[str, str] = {}
        from chowder.engine._s3 import S3Access

        self._s3_access = S3Access()
        # Temp-registration leases: name -> (live-result count, captured-object identity).
        # Results sharing one in-scope name share ONE registration (refcounted);
        # see _lease_input. Ordinary inputs are held strongly so identity comparison remains sound;
        # Relations use a weak identity because the native view already owns their logical plan,
        # and retaining the Python result could prevent its own lease finalizer from running.
        self._reg_leases: dict[str, tuple[int, Any]] = {}
        # Outstanding results are weakly tracked solely for deterministic Engine.close(): closing
        # the engine already invalidates every result, so shutdown also drops their pending streams
        # and bound logical plans before the final native reclamation pass. A WeakSet adds no
        # Engine -> Relation ownership cycle; ordinary result GC remains unchanged.
        self._results: weakref.WeakSet[_ResultBase] = weakref.WeakSet()
        # Local/remote mode was resolved once above (_resolve_compute_location); Rust gets it.
        self._location = location
        # The LOCAL producer backend (a LocalBackend) — read_documents' parse. None in remote mode,
        # where a RemoteBackend reads sources on the client and offloads their compute.
        self._backend: Any = None
        # The native local-model resident manager (reactive OOM eviction + idle-unload). Set in
        # local mode; None in remote (the server owns its scheduling). close() tears it down.
        self._host: Any = None
        # Local pin results share (url, lease, model, model_hash, api_key, concurrency);
        # classifier/vision results append their contract or geometry element
        # for Rust’s PinResult transport. Remote pins stay None because the server owns residency.
        pin_infer_boolean: Any = None
        pin_embed: Any = None
        pin_infer: Any = None
        # Resolve embedding width at plan time: local release metadata or the remote
        # server’s advertised dimension. Missing remote dimensions fail planning. Capture no self.
        embed_dim: Any = None
        workload_concurrency: dict[WorkloadId, int | None] = {
            workload: None for workload in WorkloadId
        }

        # Callbacks retained by ChowderSession must capture leaf dependencies, never self.
        # An Engine → Rust session → closure → Engine cycle is invisible to Python GC
        # and would retain the Engine and its model servers until process exit.
        if location is None:
            # The native manager owns local model residency, leases, processes and eviction.
            from chowder._native import LocalModelManager
            from chowder.engine._backends import LocalBackend
            from chowder.llm.model_spec import ModelProvenanceResolver
            from chowder.llm.models import (
                BOOLEAN_LLAMA_CPP,
                INFER_LLAMA_CPP,
                QWEN3_VL_EMBED_LLAMA_CPP,
                boolean_model,
                embed_model,
                infer_model,
            )
            from chowder.llm.models.boolean import classifier_contract
            from chowder.llm.models.embed import embedding_dimension
            from chowder.llm.runtime_config import LocalRuntimeState
            from chowder.onnx.planning import OnnxRuntimeState
            from chowder.whisper.planning import WhisperRuntimeState

            runtime_state = LocalRuntimeState(self._local_runtime)
            self._runtime_state = runtime_state
            self._onnx_runtime_state = OnnxRuntimeState(
                self._local_runtime.onnx_runtime,
                load_progress=progress_target,
            )
            self._whisper_runtime_state = WhisperRuntimeState(
                self._local_runtime.transcription,
                load_progress=progress_target,
                reader_config=self._reader_config,
            )

            def _boolean_model() -> Any:
                return runtime_state.apply(
                    boolean_model(), WorkloadId.INFER_BOOLEAN, BOOLEAN_LLAMA_CPP
                )

            def _embed_model(*, vision: bool = False) -> Any:
                return runtime_state.apply(
                    embed_model(vision=vision), WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP
                )

            def _infer_model(*, vision: bool = False) -> Any:
                return runtime_state.apply(
                    infer_model(vision=vision), WorkloadId.INFER_GENERAL, INFER_LLAMA_CPP
                )

            for workload, profile in (
                (WorkloadId.EMBED, QWEN3_VL_EMBED_LLAMA_CPP),
                (WorkloadId.INFER_BOOLEAN, BOOLEAN_LLAMA_CPP),
                (WorkloadId.INFER_GENERAL, INFER_LLAMA_CPP),
            ):
                workload_concurrency[workload] = runtime_state.plan(workload, profile).concurrency

            self._host = LocalModelManager()
            host = self._host
            # Capture the progress leaf to avoid the Engine cycle. Look up its reporter at load
            # time because the manager outlives individual drains.
            host_progress = progress_target

            # Each pin returns residency and provenance for its route's managed model. Bind
            # host/resolver leaf arguments, never self.
            pin_infer_boolean = _boolean_pin_factory(
                host,
                ModelProvenanceResolver(_boolean_model, companion=classifier_contract),
                host_progress,
            )

            # model_id is derived from the resolved GGUF's full model_hash, which keys the
            # persistent results cache. Leaf args only, never ``self`` — no Engine cycle.
            pin_embed = _embed_pin_factory(
                host,
                _embed_model,
                ModelProvenanceResolver(_embed_model, companion=embedding_dimension),
                host_progress,
            )

            # Planning uses the release manifest. Warm residents retain the verified width
            # captured at load (also preserving the snapshot for local test models).
            def _local_embed_dim() -> int:
                from chowder.llm.models.embed import resolve_embed_dim

                resident = pin_embed.resident_companion()
                if isinstance(resident, int):
                    return resident
                return resolve_embed_dim()

            embed_dim = _local_embed_dim

            # infer is the local pin for the managed completion model, plus a `vision` capability
            # (the mmproj in-place upgrade) — see _infer_pin_factory. The Rust runtime passes
            # vision=True for image infer and image embedding; Boolean/text pins are called with
            # no arguments. Leaf args only, never ``self``.
            pin_infer = _infer_pin_factory(
                host,
                _infer_model,
                ModelProvenanceResolver(_infer_model),
                host_progress,
            )

            backend: Any = LocalBackend(
                cache_dir=self._cache_dir,
                progress=progress_target,
                onnx_runtime=self._onnx_runtime_state,
                whisper_runtime=self._whisper_runtime_state,
                reader_config=self._reader_config,
            )
        else:
            # Remote parsing and AI calls use the same authenticated Flight endpoint. Rust owns
            # the parse and compute clients; the server owns model residency and embedding width.
            # RemoteBackend reads every source on the client; native file sources stay in Rust.
            from chowder.engine._backends import RemoteBackend
            from chowder.whisper.planning import RemoteWhisperRuntimeState

            # Media shares this endpoint through the session-owned transport: the client owns
            # source reads and durable results; the server performs incremental decoding and
            # transcription from demand-driven byte ranges. Documents upload bounded sources to the
            # parse face; images are read exactly as locally, and only AI calls over them are sent;
            # text remains a native file source. See hybrid-flight-execution.
            self._whisper_runtime_state = RemoteWhisperRuntimeState(location, token)
            backend = RemoteBackend(
                location,
                cache_dir=self._cache_dir,
                token=token,
                progress=progress_target,
                whisper_runtime=self._whisper_runtime_state,
                # Only an explicit request: an unconfigured remote document or media read uses
                # the server's advertised window rather than the local default.
                reader_config=self._reader_config if reader_config is not None else None,
            )

        self._backend = backend

        # Each AI spec carries its pins, concurrency and dimension resolver together.
        # Remote specs describe only the SQL surface; the server owns residency.
        from chowder.engine._ai_functions import embed_function, infer_function
        from chowder.engine._backends import SourceRegistry
        from chowder.pipeline import RowBudget

        # Each route uses its resolved launch-plan concurrency, including profile and explicit
        # overrides.
        embed_fn = (
            embed_function()
            .wired_route(
                "embed",
                concurrency=workload_concurrency[WorkloadId.EMBED],
                pin=pin_embed,
            )
            .wired(dim_resolver=embed_dim)
        )
        infer_fn = (
            infer_function()
            .wired_route(
                "infer:bool",
                concurrency=workload_concurrency[WorkloadId.INFER_BOOLEAN],
                pin=pin_infer_boolean,
            )
            .wired_route(
                "infer",
                concurrency=workload_concurrency[WorkloadId.INFER_GENERAL],
                pin=pin_infer,
            )
        )
        ai_functions = [embed_fn, infer_fn]

        # SourceRegistry holds backend, never Engine. budget_factory creates the growable
        # RowBudget used when WHERE blocks LIMIT pushdown; it also captures only leaf values.
        budget_factory = partial(RowBudget, 0, growable=True)
        self._session: Any = ChowderSession(
            source_registry=SourceRegistry(backend, self._s3_access),
            ai_functions=ai_functions,
            budget_factory=budget_factory,
            result_cache=self._result_cache,
            progress_enabled=progress_mode != "off",
            embed_normalize=self._embed_config.normalize,
            # The resolved remote endpoint (a chowder.serve() Flight endpoint) drives AI inference
            # over Flight DoExchange; None is fully local. Rust reads no environment for it.
            compute_endpoint=location,
            # The account credential for an authenticated server, sent by the Rust Flight client
            # (same contract on every face), already resolved from token= or CHOWDER_API_TOKEN.
            compute_token=token,
            source_concurrency=self._reader_config.source_concurrency,
            num_gpus=num_gpus,
        )
        if location is not None:
            backend.bind_media_transport(self._session.media_flight_transport())

    def sql(self, query: str) -> SqlResult:
        """Plan ``query`` and return a lazy :class:`~chowder.Relation` for read-only SQL or a
        single-use :class:`~chowder.StatementResult` for side-effecting SQL. A relation's creation
        and display do not execute the SQL plan; iteration and materializers are explicit execution
        boundaries. Capturing external inputs can invoke their conversion/export APIs during
        planning, and those APIs may materialize data. Results convert via ``.to_arrow_table()`` /
        ``.to_polars()`` / ``.to_pandas()``, and streams via iteration or the
        Arrow C-stream protocol (``pl.from_arrow(result)``). Chowder's source parsing and inference
        run as batches are pulled, and a ``LIMIT`` can stop them early. External exporters control
        their own conversion granularity and may eagerly convert a complete frame.
        DataFusion may apply DDL/session statements while
        planning; those results are single-use and never replay their SQL.

        **In-scope tables (DuckDB-style).** A table name in ``query`` that isn't a
        chowder function resolves to a same-named ``pa.Table`` / ``pl.DataFrame`` /
        ``pd.DataFrame`` / ``RecordBatchReader`` / same-engine ``Relation`` / any
        Arrow-C-stream frame / pyarrow file ``Dataset`` (Parquet/CSV/JSON/Arrow — native
        projection + predicate + partition pushdown) in the **caller's local or global scope** —
        register-free::

            orders = pl.DataFrame(...)
            engine.sql("SELECT * FROM read_documents('*.pdf') d "
                       "JOIN orders o ON d.source = o.path")

        The captured frame stays bound in the RESULT's logical plan for its lifetime (it is
        re-runnable; the temp registration is dropped on its close/GC). Arrow-native buffers can
        hand off zero-copy; external frames may require conversion.
        Composing a same-engine ``Relation`` uses that stable native plan directly.

        AI-aware optimization: ``AiFilterExec`` (``src/operators/ai_conveyor.rs``) keeps
        inference bounded by the remaining LIMIT and uses observed selectivity to pace
        upstream parsing.

        Raises :class:`chowder.SQLPlanningError` when SQL parsing, binding, or physical planning
        fails. A reusable Relation may raise that type from a materializer while rebuilding its
        physical plan; failures after a plan begins streaming raise
        :class:`chowder.SQLExecutionError`. Both derive from :class:`chowder.SQLError` and
        :class:`RuntimeError` during direct iteration and Chowder materialization. Arrow's C-stream
        ABI carries only error text, so a third-party C-stream consumer such as ``pa.table(result)``
        raises its own Arrow exception instead; use ``result.to_arrow_table()`` when the Chowder
        exception taxonomy matters.
        """
        return self._sql(query, sys._getframe(1))

    def _sql(self, query: str, scope: Any) -> SqlResult:
        """The body of :meth:`sql`, taking the caller's stack ``scope`` EXPLICITLY. ``sql`` passes
        its own caller (``sys._getframe(1)``); the module-level ``chowder.sql()`` wrapper passes the
        USER's frame (its own ``sys._getframe(1)``) so in-scope table auto-capture reads the user's
        locals, not the wrapper's. See :mod:`chowder.engine._default`."""
        self._check_open()
        return self._run(query, scope=scope)

    def _register_hf_tabular(self, query: str, *, execution: _QueryExecution | None = None) -> None:
        """Resolve + register any ``hf://datasets/<repo>`` **tabular** reference in ``query`` so the
        bare-path ``FROM 'hf://datasets/<repo>'`` resolves to a native parquet ``ListingTable`` (the
        HF parquet API → shard URLs → ``register_listing``). See ``hf-tabular-datasets.md``.
        Idempotent per URI (session-cached). A ``hf://…/*.pdf`` reference is NOT tabular and is left
        to the ``read_documents`` path. We can't tell a table ref from a quoted string *literal*
        without the planner (the deferred Rust router can), so an ``hf://datasets/...`` literal
        resolves too — a valid one registers an unused table, an invalid one raises the resolver
        error (avoid putting a non-dataset ``hf://datasets/`` literal in a query)."""
        if "hf://datasets/" not in query:
            return
        import re

        import pyarrow as pa

        from chowder.engine._hf_datasets import is_hf_dataset_uri, is_pinned, resolve_hf_dataset

        empty = pa.schema([])
        for uri in set(re.findall(r"""['"](hf://datasets/[^'"]+)['"]""", query)):
            if uri in self._hf_registered or not is_hf_dataset_uri(uri):
                continue
            urls, token = resolve_hf_dataset(uri)
            # HF datasets share the host-keyed object store and process-global Hub token.
            # Re-register to pick up hf auth changes. Per-dataset credentials would require
            # a different registry key; the current host key cannot distinguish them.
            config = {"bearer_token": token} if token else {}
            self._session.register_object_store("https://huggingface.co", config)
            # Empty file schema → DataFusion infers it from the parquet footer through object_store
            # (one range read), so the schema + data come from the SAME arrow-native reader.
            self._session.register_listing(
                uri,
                urls,
                "parquet",
                "",
                empty,
                empty,
                execution=execution,
            )
            # Session-cache only a fully-PINNED registration (resolve/<sha> URLs): a degraded
            # resolve (redirector URLs — an HF flake at plan time) is re-attempted on the next
            # query instead of frozen for the session; re-registration replaces the listing, so
            # the retry is idempotent.
            if is_pinned(urls):
                self._hf_registered.add(uri)

    def _register_native_source_stores(
        self, query: str, *, execution: _QueryExecution | None = None
    ) -> None:
        """Register the object store for each remote NATIVE-source reference (``read_text`` /
        ``read_json`` / ``read_csv`` / ``read_parquet`` / ``read_mcap``), so its Rust-native file
        table streams the file using range reads and format-specific pushdown rather than the
        whole-file blob layer. Without a registered store the native reader raises
        "No suitable object store found".

        Covers the object-store schemes (``s3``/``gs``/``az``/``http(s)``) AND ``hf://`` (datasets +
        buckets — the ``https://huggingface.co`` store with a bearer token; the file URLs are
        resolved through the Python SourceRegistry/Hub SDK callback during Rust planning).
        Idempotent per (authority, resolved
        credential fingerprint) — creds re-resolve per referencing query (the blob path's per-build
        freshness), so a rotated STS token / mid-session ``hf auth login`` re-registers while an
        unchanged chain skips the rebuild. Like
        :meth:`_register_hf_tabular`, we can't tell a table ref from a string literal without the
        planner, so we register for every ``read_<native>('<remote>')`` arg AND every bare remote
        native-extension literal (``.txt``/``.log``/``.json``/``.jsonl``/``.csv``/``.parquet``/
        ``.mcap``); a store that's never scanned is harmless. The read-fn names + extensions are
        DERIVED from ``NATIVE_KINDS`` + the source-kind maps, so a new native TVF is covered
        automatically.
        Creds resolve like every other remote path (``_resolve_remote_config`` — botocore's chain
        for s3, so a ``~/.aws`` profile reaches this reader too; ``huggingface_hub.get_token`` for
        hf)."""
        from chowder.arrow._source_kinds import NATIVE_KINDS, READ_FN_BY_KIND

        # Derive native readers and extensions from the source-kind maps.
        native_fns = sorted(READ_FN_BY_KIND[k] for k in NATIVE_KINDS)
        if not any(fn in query for fn in native_fns) and "://" not in query:
            return

        from chowder.engine._backends import (
            _HF_SCHEME,
            _REMOTE_DOC_SCHEMES,
            _normalize_azure_uri,
            _resolve_remote_config,
        )

        object_store_schemes = tuple(s for s in _REMOTE_DOC_SCHEMES if s != _HF_SCHEME)
        # `read_<native>(...)` args (any path — incl. a bare dir with no extension) + bare remote
        # native-extension literals
        # (`.txt`/`.log`/`.json`/`.jsonl`/`.csv`/`.parquet`/`.mcap`; the
        # `FROM 's3://…/*.parquet'`
        # extension-routed form). The native readers share this registration; format-specific
        # readers differ downstream, including custom text and MCAP sources.
        uris = _native_source_uris(query, NATIVE_KINDS)

        if any(uri.startswith(_HF_SCHEME) for uri in uris):
            # hf:// (datasets + buckets): ONE `https://huggingface.co` store (bearer token) for
            # every hf ref; Rust planning calls the Python SourceRegistry/Hub SDK resolver for file
            # URLs. Resolve the
            # process-global token once per query, regardless of how many HF sources it references.
            from huggingface_hub import get_token

            token = get_token()
            config = {"bearer_token": token} if token else {}
            fp = _config_fingerprint(config)
            if self._native_stores_registered.get(_HF_SCHEME) != fp:
                self._session.register_object_store("https://huggingface.co", config)
                self._native_stores_registered[_HF_SCHEME] = fp

        stores_by_authority: dict[str, str] = {}
        for uri in sorted(uris):
            if uri.startswith(_HF_SCHEME):
                continue
            if not uri.startswith(object_store_schemes):
                continue
            store_uri, _ = _normalize_azure_uri(uri)
            parts = store_uri.split("/", 3)  # ["s3:", "", "bucket", "rest…"]
            authority = "/".join(parts[:3]) if len(parts) >= 3 else store_uri
            stores_by_authority.setdefault(authority, store_uri)

        for authority, store_uri in sorted(stores_by_authority.items()):
            if store_uri.startswith("s3://"):
                readers = [
                    READ_FN_BY_KIND[kind]
                    for kind in sorted(NATIVE_KINDS)
                    if any(
                        "/".join(uri.split("/", 3)[:3]) == authority
                        for uri in _native_source_uris(query, frozenset({kind}))
                    )
                ]
                with self._s3_access.scope(" / ".join(readers) or "S3 source"):
                    config = _resolve_remote_config(store_uri)
                # Reader labels belong to calls; bucket clients are shared across readers/queries.
                config = {key: value for key, value in config.items() if key != "chowder_s3_reader"}
            else:
                config = _resolve_remote_config(store_uri)
            fp = _config_fingerprint(config, scheme=store_uri.split("://", 1)[0])
            # Bind before another query can replace the registered client.
            with self._store_lock:
                if self._native_stores_registered.get(authority) != fp:
                    self._session.register_object_store(store_uri, config)
                    self._native_stores_registered[authority] = fp
                if execution is not None:
                    self._session.bind_object_store(store_uri, execution)

    def _run(self, query: str, scope: Any = None) -> SqlResult:
        """Plan ``query`` into a relation or statement result, optionally auto-registering
        in-scope tables from ``scope`` (a stack frame) first. Their catalog registrations are
        leased until the RESULT closes for capture deduplication and shared one-shot state; the
        already-bound logical plan, not later catalog lookup, makes the result re-runnable (see
        ``relation.py``). Internal callers (``read_documents``) pass ``scope=None`` to skip capture.

        The remote-capability registrations live HERE — the choke point every
        entry path shares — not in ``_sql``: when they hung off ``_sql`` alone,
        the ``read_text``/``read_json``/``read_csv``/``read_parquet``/``read_mcap`` convenience
        methods
        (which call ``_run`` directly) skipped them, so
        ``engine.read_csv('s3://…')`` failed with DataFusion's "No suitable
        object store found" while the byte-identical SQL worked.
        Both hooks are cheap no-ops without a matching URI in the query and
        idempotent per session, so every caller paying them is free."""
        execution = self._session.begin_query()
        reset = bind_cancel_token(execution)
        try:
            self._register_hf_tabular(query, execution=execution)
            raise_if_cancelled()
            self._register_native_source_stores(query, execution=execution)
            raise_if_cancelled()
            if scope is not None:
                leases, has_one_shot = self._autocapture_scope(query, scope, execution=execution)
            else:
                leases, has_one_shot = [], False
            try:
                raise_if_cancelled()
            except BaseException:
                # Autocapture has already leased these registrations, but no Relation exists
                # yet to own its normal close callback. Cancellation at this boundary must release
                # them just like an autocapture error does.
                self._release_inputs(leases)
                raise
            return self._result_with_leases(
                query,
                leases,
                reusable=not has_one_shot,
                execution=execution,
            )
        finally:
            reset_cancel_token(reset)

    def _result_with_leases(
        self,
        query: str,
        leases: list[str],
        *,
        reusable: bool,
        execution: _QueryExecution,
    ) -> SqlResult:
        """Construct the planner-classified output that owns any captured-input leases."""

        return self._result(
            query,
            on_close=partial(self._release_inputs, leases) if leases else None,
            reusable=reusable,
            execution=execution,
        )

    def _result(
        self,
        query: str,
        *,
        on_close: Any = None,
        reusable: bool = True,
        execution: _QueryExecution,
    ) -> SqlResult:
        """Plan once, then construct the exact public output type from native classification."""
        if on_close is not None:
            callback = on_close
            callback_lock = threading.Lock()
            callback_called = False

            def on_close() -> None:
                nonlocal callback_called
                with callback_lock:
                    if callback_called:
                        return
                    callback_called = True
                callback()

        try:
            eager_progress_started = False
            with contextlib.ExitStack() as progress_stack:

                def start_eager_progress() -> None:
                    nonlocal eager_progress_started
                    progress_stack.enter_context(
                        self._execution_progress(
                            counted=False,
                            native_source=False,
                            source_progress=None,
                            execution=execution,
                            eager=True,
                        )
                    )
                    eager_progress_started = True

                pending, used_counted, used_native_source, source_progress, plan = (
                    self._execute_stream(
                        query,
                        execution=execution,
                        on_eager_execution=(
                            start_eager_progress
                            if self._location and self._progress_active()
                            else None
                        ),
                    )
                )
            if plan is None:
                result: SqlResult = StatementResult(
                    self,
                    query,
                    pending=pending,
                    used_counted=used_counted,
                    used_native_source=used_native_source,
                    source_progress=source_progress,
                    execution=execution,
                    on_close=on_close,
                    progress_on_consume=not eager_progress_started,
                )
            else:
                result = Relation(
                    self,
                    query,
                    pending=pending,
                    used_counted=used_counted,
                    used_native_source=used_native_source,
                    source_progress=source_progress,
                    execution=execution,
                    on_close=on_close,
                    plan=plan,
                    display_schema=list(plan.display_schema),
                    reusable=reusable,
                )
            self._results.add(result)
            return result
        except BaseException:
            if on_close is not None:
                on_close()
            raise

    # Initial query submission owns the ONLY SQL path. DataFusion may apply statement side effects
    # while planning, so a StatementResult consumes its pending stream once and never comes
    # back here by reparsing SQL. Read-only reruns use `_execute_plan` below.
    def _execute_stream(
        self,
        query: str,
        *,
        execution: _QueryExecution | None = None,
        on_eager_execution: Callable[[], None] | None = None,
    ) -> tuple[
        QueryStream,
        bool,
        bool,
        Any,
        Any,
    ]:
        """Plan + execute ``query``, streaming.

        Returns the reader, its UDF/native-source progress gates, query-scoped native-source
        handle, and optional reusable plan paired with this exact execution.
        """
        self._check_open()
        reader, used_counted, used_native_source, source_progress, plan = self._session.sql(
            query, execution, on_eager_execution
        )
        return (
            reader,
            used_counted,
            used_native_source,
            source_progress,
            plan,
        )

    def _execute_plan(
        self,
        plan: Any,
        *,
        execution: _QueryExecution | None = None,
    ) -> tuple[
        QueryStream,
        bool,
        bool,
        Any,
    ]:
        """Build one fresh execution from an immutable, already-bound relational plan."""
        self._check_open()
        reader, used_counted, used_native_source, source_progress = self._session.execute_plan(
            plan, execution
        )
        return reader, used_counted, used_native_source, source_progress

    def interrupt(self) -> None:
        """Stop every query currently planning or draining on this engine.

        This method is thread-safe and idempotent, making it suitable for notebook frontends,
        signal handlers, and application cancel buttons. Cancellation is scoped to active
        executions: lazy :class:`Relation` objects that have not started draining remain usable,
        and subsequent queries run normally. A programmatic interruption raises
        :class:`chowder.QueryCancelledError`; a notebook/kernel interrupt remains
        :class:`KeyboardInterrupt`.
        """
        self._session.interrupt()

    def _execution_progress(
        self,
        *,
        counted: bool,
        native_source: bool,
        source_progress: Any,
        execution: _QueryExecution,
        eager: bool = False,
    ) -> Any:
        """Build the lifecycle owner for one exact query execution.

        Sources, loaders, and counted UDFs resolve the reporter through the execution-keyed router;
        no mutable engine-wide "current reporter" state is involved.
        """
        from chowder._progress import ExecutionProgress

        return ExecutionProgress(
            self._progress,
            execution.udf_progress_snapshot,
            execution_id=execution.progress_id,
            counted=counted,
            native_source=native_source,
            source_progress=source_progress,
            remote_ai_dispatched=(
                execution.remote_ai_dispatched if self._location and (counted or eager) else None
            ),
        )

    def _progress_active(self) -> bool:
        """Whether an Arrow C-stream consume needs the Python telemetry wrapper."""
        return self._progress.config.mode != "off"

    @contextlib.contextmanager
    def _reclaim_generators(self) -> Any:
        """Reclaim source generators a consume abandons, on drain-exit (a known-safe point). A
        ``LIMIT`` short-circuit / early break leaves a SUSPENDED generator whose deferred close must
        run promptly to tear the parse pipeline down — the short-circuit depends on it, or the
        producer's prefetch over-runs. SEPARATE concern from progress: GC-safety reclaim is NOT
        coupled to the progress feature — it runs whether or not progress is on, and survives it
        being removed. (The ``sql()`` head reclaims too, a backstop for the C-stream export path,
        which has no Python-side drain to hook.)"""
        try:
            yield
        finally:
            self._session.reclaim_generators()

    def _physical_plan(self, plan: Any) -> str:
        """The optimized physical plan text for an already-bound read-only relation."""
        self._check_open()
        execution = self._session.begin_query()
        return str(self._session.physical_plan_string_for(plan, execution))

    def _autocapture_scope(
        self, query: str, scope: Any, *, execution: _QueryExecution
    ) -> tuple[list[str], bool]:
        """Register any table ``query`` references that matches a table-like object in
        ``scope``'s locals/globals (locals win). Returns ``(captured table names,
        whether any was a one-shot reader)``. The flag propagates whether the resulting relation
        can uphold the public re-runnable contract.

        Design: we PRE-RESOLVE here (in Python, before the query reaches Rust) rather
        than hooking a lazy DataFusion ``SchemaProvider`` (the "truer" replacement-scan
        shape). A SchemaProvider's ``table(name)`` runs inside Rust async planning and
        would call back into Python to read this frame — the re-entrant Python::attach-
        during-planning / GIL hazard the engine avoids elsewhere. ``table_references``
        uses DataFusion's own parser, so we don't hand-parse SQL. See the rationale in
        ``python/chowder/engine/_engine.py`` (§ In-scope tables)."""
        try:
            names = self._session.table_references(query)
        except Exception:
            return [], False  # parse error — let _session.sql surface the real message
        import pyarrow as pa

        local, glob = scope.f_locals, scope.f_globals
        leases: list[str] = []
        has_one_shot = False
        try:
            for name in dict.fromkeys(names):
                if name in _reserved_names():
                    continue
                if name in local:
                    obj = local[name]
                elif name in glob:
                    obj = glob[name]
                else:
                    continue
                if isinstance(obj, Relation):
                    # A Chowder result is a logical relation, not an external Arrow stream. Sending
                    # it through `_register_capsule` would poll the inner query from an outer
                    # DataFusion runtime worker and recursively call Tokio `block_on`. Compose its
                    # DataFrame plan as a native view instead: one optimizer-visible tree, one
                    # TaskContext, and the outer execution's cancellation authority.
                    self._lease_relation(name, obj)
                    leases.append(name)
                    # A view over a one-shot input is itself one-shot.
                    has_one_shot = has_one_shot or not obj._reusable
                    continue
                elif isinstance(obj, StatementResult):
                    raise TypeError(
                        f"in-scope StatementResult {name!r} is not a read-only Relation and "
                        "cannot be queried as a table"
                    )
                elif _is_pyarrow_dataset(obj):
                    reg: Callable[[], None] = partial(
                        self._register_dataset, name, obj, execution=execution
                    )
                elif isinstance(obj, pa.RecordBatchReader):
                    reg = partial(self._register_reader, name, obj)
                    has_one_shot = True
                elif isinstance(obj, pa.Table):
                    reg = partial(self._register_named, name, obj)
                elif hasattr(obj, "__arrow_c_stream__") and _exports_zero_copy(obj):
                    # An Arrow-native frame (polars, arro3, …) whose export ALIASES its buffers → a
                    # zero-copy MemTable (same path as pa.Table): held + index-cached, no RAM-budget
                    # spill that would defeat the kNN cache. `pa.table(obj)` copies NO data.
                    reg = partial(self._register_named, name, pa.table(obj))
                elif hasattr(obj, "__arrow_c_stream__"):
                    # A copying/recomputing capsule is re-exported per scan. LIMIT bounds batch
                    # consumption, but the exporter can eagerly materialize the whole source.
                    reg = partial(self._register_capsule, name, obj)
                else:
                    table = _to_arrow_table(obj)
                    if table is None:
                        continue
                    reg = partial(self._register_named, name, table)
                self._lease_input(name, obj, reg)
                leases.append(name)
        except BaseException:
            # Registering the Nth object can raise (a bad object-store scheme/creds, an
            # exotic dtype in from_pandas, os.path.commonpath on mixed paths). Don't
            # strand the leases already taken — they'd pin stale snapshots in the
            # session catalog. Release this call's leases, then re-raise.
            self._release_inputs(leases)
            raise
        return leases, has_one_shot

    def _register_named(self, name: str, table: pa.Table) -> None:
        """Register an already-materialized ``pa.Table`` as a native, multi-partition ``MemTable``
        so an in-memory GROUP BY / JOIN / SORT over it parallelizes across cores — the scan is N
        partition streams in Rust (no Python generator, no GIL). The Table is imported zero-copy
        (the MemTable references its buffers). Re-scannable; a ``LIMIT`` still short-circuits."""
        self._session.register_memtable(name, table)

    def _register_reader(self, name: str, reader: Any, *, what: str | None = None) -> None:
        """Register a ``pa.RecordBatchReader`` LAZILY (not drained up front),
        so a ``LIMIT`` short-circuits it and the caller's reader is consumed only as far
        as the query needs — the same streaming contract as ``read_documents`` /
        ``infer`` inputs (commitment #1). A reader is one-shot: any second scan —
        within one plan (a self-join, ``UNION``) or a re-run of the result — raises a
        clear error instead of silently yielding an empty stream; the caller can
        invoke ``pa.RecordBatchReader.read_all()`` first to make it re-scannable.
        ``what`` names the input in that error (defaults to the in-scope-table phrasing)."""
        from chowder._native import PyGenProvider

        what = what or f"in-scope table {name!r}"
        cell = [reader]

        def factory(hints: Any) -> Any:
            columns = hints.columns
            src = cell[0]
            if src is None:
                raise RuntimeError(
                    f"{what} is a one-shot pa.RecordBatchReader and has already been "
                    f"consumed (a second scan in one query, or a re-run of its "
                    f"Relation); materialize it first with "
                    f"pa.RecordBatchReader.read_all() to make it re-scannable."
                )
            cell[0] = None
            for b in src:
                yield b if columns is None else b.select(columns)

        self._session.register_table(name, PyGenProvider(reader.schema, factory))

    def _register_capsule(self, name: str, obj: Any) -> None:
        """Register a re-exportable Arrow C-stream source.

        Chowder requests a fresh stream for each scan and consumes batches as needed. An exporter
        may eagerly convert the complete source before returning a stream, including during schema
        discovery. Pandas 3.0.3 does so through ``pa.Table.from_pandas``; this interface does not
        guarantee row-lazy conversion or bounded exporter memory. Pass a genuinely one-shot source
        as a ``pa.RecordBatchReader``. Same-engine Chowder Relations use native logical views;
        cross-engine Relations require explicit materialization.
        """
        import pyarrow as pa

        from chowder._native import PyGenProvider

        # Obtaining the schema invokes the exporter, which may materialize data before returning
        # the stream. get_schema itself does not pull batches.
        schema = pa.RecordBatchReader.from_stream(obj).schema

        def factory(hints: Any) -> Any:
            columns = hints.columns
            # A FRESH export per scan → re-runnable. The scan drops this generator at the LIMIT
            # quota (GeneratorExit), so we never pull more batches than the query needs. ``budget``
            # is for the document parse only — an in-scope frame has no upstream parse to pace.
            for b in pa.RecordBatchReader.from_stream(obj):
                yield b if columns is None else b.select(columns)

        self._session.register_table(name, PyGenProvider(schema, factory))

    def _register_dataset(
        self, name: str, dataset: Any, *, execution: _QueryExecution | None = None
    ) -> None:
        """Register a PyArrow ``Dataset`` or ``Scanner`` under ``name``. Eligible file-backed
        datasets use their explicit file list with the native reader, including Hive-partitioned
        datasets and curated subsets. The native reader supports projection, predicate pushdown,
        streaming, and partition pruning.
        A ``FileSystemDataset`` streams through PyArrow when ineligible for the native reader.
        Unions, filtered datasets, and caller-built scanners stream through PyArrow with their
        original scan options.
        Other inputs are materialized as Arrow tables."""
        import pyarrow.dataset as ds

        if isinstance(dataset, ds.Scanner):
            self._session.register_table(name, _pyarrow_scanner_provider(name, dataset))
            return
        # A Dataset's own filter is part of the input. Scan the original object
        # before considering file-only registration.
        if _dataset_has_scan_options(dataset):
            self._session.register_table(name, _pyarrow_dataset_provider(dataset))
            return
        spec = _native_file_spec(dataset)
        if spec is None:
            if isinstance(dataset, (ds.FileSystemDataset, ds.UnionDataset)):
                self._session.register_table(name, _pyarrow_dataset_provider(dataset))
            else:
                self._register_named(name, dataset.to_table())
            return
        paths, scheme, fmt, file_schema, partition_values = spec
        if scheme is not None:
            # Encode the raw object keys as URLs and register the object store once
            # per distinct bucket authority (the Rust side keys the store by `scheme://bucket`).
            # Credentials are resolved the same way as the document path (botocore's chain for s3,
            # see _resolve_remote_config) and passed EXPLICITLY — so a ~/.aws profile reaches the
            # tabular reader too, not just env creds.
            from urllib.parse import quote

            from chowder.engine._backends import _resolve_remote_config

            urls = [
                f"{scheme}://{authority}/{quote(key, safe='/')}"
                for authority, key in (path.split("/", 1) for path in paths)
            ]
            seen: set[str] = set()
            for url, key in zip(urls, paths, strict=True):
                authority = key.split("/", 1)[0]
                if authority not in seen:
                    seen.add(authority)
                    with self._s3_access.scope(f"dataset {name}"):
                        config = _resolve_remote_config(url)
                    config = {
                        key: value for key, value in config.items() if key != "chowder_s3_reader"
                    }
                    # Other backends can refresh credentials from files the fingerprint omits.
                    with self._store_lock:
                        if scheme == "s3":
                            store_authority = f"{scheme}://{authority}"
                            fingerprint = _config_fingerprint(config, scheme=scheme)
                            if self._native_stores_registered.get(store_authority) != fingerprint:
                                self._session.register_object_store(url, config)
                                self._native_stores_registered[store_authority] = fingerprint
                        else:
                            self._session.register_object_store(url, config)
                            self._native_stores_registered.pop(f"{scheme}://{authority}", None)
            paths = urls
        else:
            from pathlib import Path

            paths = [Path(path).absolute().as_uri() for path in paths]

        import pyarrow as pa

        self._session.register_listing(
            name,
            paths,
            fmt,
            "",
            file_schema,
            pa.schema([]),
            execution=execution,
            partition_values=partition_values,
        )

    def _read_result(self, query: str) -> Relation:
        """Run an internally generated SELECT and retain its precise relational return type."""
        result = self._run(query)
        if not isinstance(result, Relation):
            raise RuntimeError("an internal read query was unexpectedly classified as a statement")
        return result

    def read_documents(self, pattern: str | os.PathLike[str]) -> Relation:
        """A :class:`~chowder.Relation` of a glob's page-grain rows — the
        Python peer of SQL ``SELECT * FROM read_documents('glob')``. Streams,
        so partial consumption stops the parse early. ``pattern`` may be a
        ``str`` or any path-like (``pathlib.Path``)."""
        self._check_open()
        return self._read_result(
            f"SELECT * FROM read_documents({quote_sql_string(os.fspath(pattern))})"
        )

    def read_images(self, pattern: str | os.PathLike[str]) -> Relation:
        """A :class:`~chowder.Relation` of a glob's encoded-image rows — the Python peer of SQL
        ``SELECT * FROM read_images('glob')``. Reading is decode-free (encoded bytes + probed
        format/dimensions per ``IMAGE_SCHEMA``); streams, so partial consumption stops it early.
        ``pattern`` may be a ``str`` or any path-like, local or remote
        (``s3://``/``gs://``/``hf://``
        …)."""
        self._check_open()
        return self._read_result(
            f"SELECT * FROM read_images({quote_sql_string(os.fspath(pattern))})"
        )

    def read_videos(self, pattern: str | os.PathLike[str], window_s: float = 5.0) -> Relation:
        """A :class:`~chowder.Relation` of a glob's sampled video windows — the Python peer of
        SQL ``SELECT * FROM read_videos('glob', window_s)``. Each ``window_s``-second window
        (default 5) carries a representative JPEG and that window's ``transcript``;
        ``window_number`` + ``frame_timestamp_s`` locate the sample. Streams (LIMIT stops decoding
        early). Decoded natively with bundled FFmpeg libraries.
        Local or remote (``s3``/``gs``/``hf://`` …)."""
        self._check_open()
        glob = quote_sql_string(os.fspath(pattern))
        return self._read_result(f"SELECT * FROM read_videos({glob}, {float(window_s)})")

    def read_text(self, pattern: str | os.PathLike[str]) -> Relation:
        """A :class:`~chowder.Relation` of a glob's text LINES — the Python peer of SQL
        ``SELECT * FROM read_text('glob')``. One row per line of every ``.txt``/``.log`` file
        (``TEXT_SCHEMA``: ``source``/``line_number``/``content``). This is a
        DataFusion-native file
        source: scans without ``line_number`` split large files into newline-aligned byte ranges;
        scans needing the exact per-file ordinal keep each file whole. ``LIMIT`` is pushed into the
        scan and dropping the result cancels outstanding reads. ``pattern`` may be a ``str`` or any
        path-like, a glob or a bare folder, local or remote
        (``s3://``/``gs://``/``hf://`` …)."""
        self._check_open()
        return self._read_result(f"SELECT * FROM read_text({quote_sql_string(os.fspath(pattern))})")

    def read_json(self, pattern: str | os.PathLike[str]) -> Relation:
        """A :class:`~chowder.Relation` of newline-delimited JSON (NDJSON) — the Python peer of
        SQL
        ``SELECT * FROM read_json('glob')``. This is DataFusion's **native** JSON reader: each JSON
        object is a row and **each key becomes a typed column** (types inferred; nested objects →
        struct columns, arrays → list columns), with projection / predicate / ``LIMIT`` pushdown.
        ``.json`` and ``.jsonl`` are both read as NDJSON (one JSON value per line). A glob matching
        no files is an empty result; a malformed JSON record raises. ``pattern`` may be a ``str`` or
        any path-like, a glob or a single file."""
        self._check_open()
        return self._read_result(f"SELECT * FROM read_json({quote_sql_string(os.fspath(pattern))})")

    def read_csv(self, pattern: str | os.PathLike[str]) -> Relation:
        """A :class:`~chowder.Relation` of CSV — the Python peer of SQL
        ``SELECT * FROM read_csv('glob')``. This is DataFusion's **native** CSV reader (the tabular
        sibling of :meth:`read_json`): the first row is the **header** (column names), each column
        **typed by inference**, with projection / predicate / ``LIMIT`` pushdown. A glob matching no
        files is an empty result. ``pattern`` may be a ``str`` or any path-like, a glob or a single
        file, local or remote (``s3://``/``gs://``/``hf://`` …)."""
        self._check_open()
        return self._read_result(f"SELECT * FROM read_csv({quote_sql_string(os.fspath(pattern))})")

    def read_parquet(self, pattern: str | os.PathLike[str]) -> Relation:
        """A :class:`~chowder.Relation` of Parquet — the Python peer of SQL
        ``SELECT * FROM read_parquet('glob')``. DataFusion's **native** Parquet reader (a
        ``ParquetFormat`` ``ListingTable``, the most-native of the tabular sources): the file's own
        typed schema, with projection / predicate / ``LIMIT`` pushdown AND **row-group pruning** by
        the file's statistics (a `WHERE` skips whole row groups — the one tabular reader with true
        predicate pushdown). A glob matching no files is empty. ``pattern`` may be a ``str``
        or any path-like, a glob or a file, local or remote (``s3://``/``gs://``/``hf://`` …)."""
        self._check_open()
        return self._read_result(
            f"SELECT * FROM read_parquet({quote_sql_string(os.fspath(pattern))})"
        )

    def read_mcap(self, pattern: str | os.PathLike[str]) -> Relation:
        """Read MCAP messages lazily through the Rust-native indexed reader.

        This is the Python convenience form of ``SELECT * FROM read_mcap('glob')``. One MCAP
        message is one row; channel/schema metadata and raw serialized ``data`` remain lossless.
        Optional standard file-level Metadata records are exposed as canonical JSON in
        ``file_metadata`` only when projected; complete MetadataIndexes use exact range reads and
        indexless files use a framing-only prepass that skips message chunks without decoding.
        Registered JSON and self-describing Protobuf rows also expose relaxed ``decoded`` JSON plus
        an out-of-line binary ``payload``/``payload_type``; unsupported or malformed rows retain
        raw data and set ``decode_error``. All columns stream without materializing the file.
        """
        self._check_open()
        return self._read_result(f"SELECT * FROM read_mcap({quote_sql_string(os.fspath(pattern))})")

    def read_audio(self, pattern: str | os.PathLike[str], window_s: float = 5.0) -> Relation:
        """A :class:`~chowder.Relation` of a glob's AUDIO as window-grain rows — the Python peer
        of
        SQL ``SELECT * FROM read_audio('glob', window_s)``. Each row is a ``window_s``-second window
        of a file's timeline (default 5), carrying the ``transcript`` (whisper's timed segments)
        that start in it; ``UNNEST(transcript)`` gives the segment grain. ``count(*)`` is cheap (the
        duration header — no transcription); a silent clip still emits its windows. Audio decoding
        uses bundled native FFmpeg libraries. Local ``transcript`` lazily uses Chowder's managed
        English-only Whisper
        ``tiny.en`` model; set ``LocalRuntimeConfig.transcription.model`` to a local model file to
        override it.
        Local or remote (``s3``/``gs``/``hf://`` …)."""
        self._check_open()
        glob = quote_sql_string(os.fspath(pattern))
        return self._read_result(f"SELECT * FROM read_audio({glob}, {float(window_s)})")

    def _validate_relation_input(self, name: str, obj: Relation) -> Any:
        # Ownership is the fundamental relation boundary. Diagnose it before lifecycle state so a
        # closed result from another Engine does not misleadingly advise a same-engine rerun.
        if obj._engine is not self:
            raise TypeError(
                f"in-scope Relation {name!r} belongs to a different Engine; "
                "materialize it first with .to_arrow_table()"
            )
        if obj._closed:
            raise RuntimeError(
                f"in-scope Relation {name!r} is closed; re-run its SQL before querying it"
            )
        plan = obj._plan
        if plan is None:
            raise TypeError(
                f"in-scope Relation {name!r} is not a read-only relation and cannot be "
                "queried as a table"
            )
        # Snapshot once. Concurrent result mutation is outside the single-submitter contract, but
        # retaining this native plan reference prevents a close at the call boundary from turning
        # a clear lifecycle error into PyO3's raw `NoneType` conversion error.
        return plan

    def _lease_relation(self, name: str, obj: Relation) -> None:
        """Lease ``obj`` as a native logical view under ``name``.

        A read-only Relation owns the already-bound DataFusion logical plan created at its
        ``sql()`` call. Register that immutable plan directly: composition adds no Python stream,
        SQL reparse, dependency walk, or runtime boundary. Rebinding the scope name may replace the
        catalog entry for future queries, while already-planned results keep their provider arcs.
        """
        with self._reg_lock:
            count, identity = self._reg_leases.get(name, (0, None))
            held_obj = _leased_object(identity)
            plan = self._validate_relation_input(name, obj)
            if held_obj is not obj:
                self._session.register_view(name, plan, count > 0)
            self._reg_leases[name] = (count + 1, _WeakRelationIdentity(obj))

    def _lease_input(self, name: str, obj: Any, register: Callable[[], None]) -> None:
        """Take one lease on temp registration ``name`` (capturing ``obj``).

        The first lease runs ``register``; further leases over the SAME object
        share the one registration — two live results querying the same
        in-scope frame must both work, and the registration drops only when
        the LAST result releases it. A name REBOUND in user scope (a different
        object now) re-registers the catalog name for queries planned afterward.
        Existing Relations retain the providers embedded in their already-bound
        logical plans, so their reruns remain stable.

        ``register`` runs UNDER ``_reg_lock`` — deliberate (slow, never
        unsafe): releasing the lock around a slow registration (a dataset's
        object-store probe / materialization) would let a concurrent query
        plan against a leased-but-unregistered name."""
        with self._reg_lock:
            count, identity = self._reg_leases.get(name, (0, None))
            held_obj = _leased_object(identity)
            if held_obj is not obj:
                if count:
                    self._deregister_now(name)
                register()
            self._reg_leases[name] = (count + 1, obj)

    def _release_input(self, name: str) -> None:
        """Release one lease on ``name``; the last release deregisters it."""
        with self._reg_lock:
            held = self._reg_leases.get(name)
            if held is None:
                return
            count, obj = held
            if count <= 1:
                del self._reg_leases[name]
                self._deregister_now(name)
            else:
                self._reg_leases[name] = (count - 1, obj)

    def _release_inputs(self, names: Iterable[str]) -> None:
        """Release a group of temporary-registration leases through the canonical path."""
        for name in names:
            self._release_input(name)

    def _deregister_now(self, name: str) -> None:
        with contextlib.suppress(Exception):
            self._session.deregister_table(name)

    def _onnx_runtime_status(self) -> dict[str, Any] | None:
        """Focused internal status that does not inventory the durable cache."""
        return self._onnx_runtime_state.status() if self._onnx_runtime_state is not None else None

    def _transcription_status(self) -> dict[str, Any] | None:
        """Focused internal status that does not inventory the durable cache."""
        return (
            self._whisper_runtime_state.status()
            if self._whisper_runtime_state is not None
            else None
        )

    def status(self) -> dict[str, Any]:
        """A snapshot: whether this handle is open, the engine kind, and the
        local-vs-remote mode (with the remote ``location`` when set)."""
        from chowder.pdf.acceleration import acceleration_status

        status = {
            "running": not self._closed,
            "engine": "datafusion",
            "target_partitions": self._session.target_partitions(),
            "reader_config": {"requested": self._reader_config.requested()},
            "mode": "remote" if self._location else "local",
            "location": self._location,
            "acceleration": (
                # Observe this Engine's exact state. The adapter peeks rather than resolving, so a
                # pre-use status call remains a template and a post-use call cannot drift to an
                # ephemeral plan with different runtime settings.
                acceleration_status(self._onnx_runtime_state)
                if self._runtime_state is not None
                else None
            ),
        }
        if self._runtime_state is not None:
            resident_statuses: dict[WorkloadId, list[dict[str, Any]]] = {}
            for name, resident in self._host.runtime_status().items():
                workload = self._runtime_state.workload_for_fingerprint(resident.get("fingerprint"))
                if workload is not None:
                    pass
                elif name == "embed":
                    workload = WorkloadId.EMBED
                elif name == "infer:bool":
                    workload = WorkloadId.INFER_BOOLEAN
                elif name == "infer":
                    workload = WorkloadId.INFER_GENERAL
                else:
                    continue
                resident_statuses.setdefault(workload, []).append({"resident": name, **resident})
            status["local_runtime"] = self._runtime_state.status(resident_statuses)
            status["local_runtime"]["onnx_runtime"] = self._onnx_runtime_state.status()
            status["local_runtime"]["transcription"] = self._whisper_runtime_state.status()
        else:
            status["local_runtime"] = {
                "active": False,
                "requested": self._local_runtime.requested(),
            }
            remote_capabilities = self._session.remote_capabilities()
            capabilities: dict[str, Any] = (
                json.loads(remote_capabilities)
                if remote_capabilities is not None
                else {"state": "not_configured"}
            )

            functions = {
                function
                for name in capabilities.get("models", {})
                for function in (name.partition(":")[0],)
                if function in {"embed", "infer"}
            }
            if functions:
                capabilities["functions"] = sorted(functions)
            status["remote_capabilities"] = capabilities
            status["transcription"] = self._whisper_runtime_state.status()
        status["cache"] = _cache_maintenance.status(self._result_cache)
        return status

    def clear_cache(self, *, artifacts: bool = False) -> CacheClearSnapshot:
        """Clear durable results, preserving Chowder-owned runtime artifacts by default.

        Result membership is removed transactionally from this Engine's one catalog. Model weights,
        release-managed artifacts, Core ML compiles, and the managed llama-server binary are
        separate artifacts and are not charged to ``CHOWDER_CACHE_GB``. Result byte counts describe
        logical payload membership removed; physical files are reclaimed best-effort and LMDB
        reuses its high-water pages.

        Clears the current result-cache layout and, with ``artifacts=True``, the artifact roots
        listed by status. Result membership changes transactionally; any physical-unlink or
        artifact-cleanup failures are returned in the corresponding ``errors``/``unlink_failures``
        field. The operation is safe on an open or closed engine::

            engine.clear_cache()

        By default, the operation clears **only** the durable results and leaves every artifact
        root intact, so re-running a query recomputes rather than re-downloading. The two are
        separate stores that this method merely clears in sequence: results live in one
        content-addressed catalog, while artifacts are plain filesystem trees holding gigabytes of
        model weights and the managed ``llama-server`` binary. Pass ``artifacts=True`` for a full
        sweep::

            engine.clear_cache(artifacts=True)   # results and Chowder-owned artifacts

        The returned ``artifacts`` mapping is empty when they are preserved — an untouched root
        reports nothing rather than reporting zero bytes freed, so a caller cannot confuse
        "skipped" with "already empty".

        Does NOT touch the HuggingFace hub cache
        (``~/.cache/huggingface`` — third-party; use ``hf cache`` commands).
        ``chowder.clear_cache()`` is this same call on the default engine."""
        return _cache_maintenance.clear(self._result_cache, artifacts=artifacts)

    def close(self) -> None:
        """Stop the engine: tear down whichever backend it holds — the native local model manager
        (every resident ``llama-server`` + its idle reaper) or the remote Flight client. Idempotent.
        The death-pipe supervisor is the hard-process-death orphan-prevention backstop."""
        if self._closed:
            return
        self._closed = True
        # Seal the native session and wake active planning/drain bridges before reclaiming their
        # resources. Sealing also prevents a dormant reader already exported over Arrow C-stream
        # from starting after teardown; ordinary `interrupt()` deliberately leaves those untouched.
        self._session.close()
        # Normal read-only sessions still make their bounded hit-recency batch durable. The native
        # call detaches from the GIL and commits at most one LMDB transaction; abrupt process death
        # may lose only the current approximate batch.
        self._result_cache.flush_recency()
        # Drop plans/providers before the final deferred-generator reclamation pass.
        for result in list(self._results):
            # One anomalous result finalizer must not strand the remaining catalog providers,
            # deferred native work, or resident llama-server processes. Relation.close() is
            # normally non-raising; this is the same fail-safe shutdown policy as the later native
            # reclamation and host-close steps.
            with contextlib.suppress(Exception):
                result.close()
        self._results.clear()
        # Release any temp registrations not already released by the result finalizers. Providers
        # and streams can move their last Python references into DeferredPy's graveyard as they
        # drop, so every ownership edge must disappear BEFORE the final reclamation pass.
        for name in list(self._reg_leases):
            self._reg_leases.pop(name, None)
            self._deregister_now(name)
        # Flush suspended source generators, abandoned AI executions, and the Python references
        # deferred by result-plan/catalog teardown. This ordering is load-bearing: reclaiming before
        # dropping the plans/providers would leave their references stranded after the engine's
        # final safe reclamation point. Best-effort — shutdown itself remains idempotent.
        with contextlib.suppress(Exception):
            self._session.reclaim_generators()
        # The llama-servers are owned by the native manager (local) — closing it stops every
        # resident server + its idle reaper. Remote mode holds no Python client (the Rust Flight
        # channels drop with the ChowderSession). Query runtimes release their native model leases
        # at EOF or through the abandonment retirement barrier before this close drain.
        if self._host is not None:
            with contextlib.suppress(Exception):
                self._host.close()

    def __enter__(self) -> Engine:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        mode = f"remote {self._location}" if self._location else "local"
        state = "closed" if self._closed else "running"
        return f"<chowder.Engine {mode} · {state}>"

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("this chowder Engine has been closed; create a new one")
