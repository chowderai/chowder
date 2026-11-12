"""The managed llama-server binary: a runtime artifact, acquired like a model.

Chowder ships no llama-server in its wheel; runtime/release_catalog.py declares the artifacts.
The binary is a
`GGML_BACKEND_DL` build hosted at the configured release artifact source, fetched on FIRST AI USE
— never at import or Engine construction, which are contractually lazy — verified file-by-file
against the packaged release catalog's SHA-256 (the validity authority; these are executables, so
the hash check is the entire integrity story), and installed into the chowder cache. Payloads live
at inspectable, content-addressed, build- and platform-specific artifact paths that multiple
Chowder releases can reuse.

Resolution uses the packaged catalog, including its verified offline cache, or an explicit
CHOWDER_LLAMA_SERVER_BIN override. Other cached builds, PATH and developer directories are
never searched. An unavailable runtime prevents managed launch, rather than silently changing
the runtime associated with cached model output. Concurrent calls share one resolution attempt and
its memoized result; cancellation
resets the attempt, and explicit prefetch/clear can retry or reset resolution.
"""

from __future__ import annotations

import json
import logging
import os
import platform
import sys
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from chowder._cache._files import atomic_write, clear_tree
from chowder._cache._locks import interprocess_lock
from chowder._cache._paths import llama_binary_cache_root
from chowder._cancel import QueryCancelledError, capture_cancel_check, raise_if_cancelled
from chowder._config import env_opt_out
from chowder._progress import (
    ProgressRouter,
    ProgressSink,
    _exception_outcome,
    announce_download,
    make_reporter,
    resolve_progress_mode,
)
from chowder.runtime.artifact_identity import (
    FileIdentitySnapshot,
    _hash_file,
    is_sha256_hex,
    snapshot_local_file,
)
from chowder.runtime.artifact_progress import current_artifact_progress, current_artifact_route
from chowder.runtime.artifact_reference import ReleaseArtifactReference
from chowder.runtime.artifact_source import (
    ArtifactSource,
    artifact_file_path,
    relative_artifact_path,
)
from chowder.runtime.model_artifact import verify_artifact_file
from chowder.runtime.release_catalog import (
    ARTIFACT_BUCKET_ID as _ARTIFACT_BUCKET_ID,
)
from chowder.runtime.release_catalog import (
    ARTIFACT_SOURCE_ENV_VAR as _ARTIFACT_SOURCE_ENV_VAR,
)
from chowder.runtime.release_catalog import (
    DEFAULT_ARTIFACT_SOURCE as _DEFAULT_ARTIFACT_SOURCE,
)
from chowder.runtime.release_catalog import (
    ReleaseFile,
    configured_artifact_source,
    current_host_selectors,
    release_catalog,
    resolve_release_file,
)

#: Release tooling and runtime acquisition share one bucket identity; source repointing remains
#: independent through :data:`ARTIFACT_SOURCE_ENV_VAR`.
BUCKET_ID = _ARTIFACT_BUCKET_ID
ARTIFACT_SOURCE_ENV_VAR = _ARTIFACT_SOURCE_ENV_VAR
DEFAULT_ARTIFACT_SOURCE = _DEFAULT_ARTIFACT_SOURCE

#: Opt-out for hermetic tests and users who never want network resolution here.
DISABLE_ENV_VAR = "CHOWDER_MANAGED_LLAMA_BIN"

#: The CUDA backend is its own lazy release target, never a member of the base llama-server
#: install group: only a host with a visible device pays for it. One file appearing on
#: ``GGML_BACKEND_PATH`` supplies the GPU backend to the managed process.
CUDA_BACKEND_TARGET = "runtime.llama-cuda-backend"
CUDA_BACKEND_INSTALL_NAME = "libggml-cuda.so"

#: Explicit override for a self-built backend, mirroring ``CHOWDER_LLAMA_SERVER_BIN``. Like
#: ``GGML_BACKEND_PATH`` itself this names a FILE, not a directory.
CUDA_BACKEND_ENV_VAR = "CHOWDER_LLAMA_CUDA_BACKEND"

_log = logging.getLogger(__name__)

#: Process-wide single-flight result: unresolved / Some(path) / None-after-failure. Acquisition
#: Concurrent Engines share an attempt and cannot race a partially installed directory.
#: Cancellation and explicit prefetch/clear can reset or retry resolution.
_resolved: Path | None = None
_attempted = False
_lock = threading.Lock()
#: The CUDA backend resolves independently of the server binary: a host may have a verified
#: binary and no backend (CPU-only box), and its failure must not latch the binary's result.
_cuda_resolved: Path | None = None
_cuda_attempted = False
_cuda_lock = threading.Lock()
_DOWNLOAD_PROGRESS_UNSET = object()
_download_progress: ContextVar[object] = ContextVar(
    "chowder_managed_binary_download_progress", default=_DOWNLOAD_PROGRESS_UNSET
)


class _RejectedCachedInstallError(RuntimeError):
    """A refresh failed after the packaged catalog rejected one cached install."""

    def __init__(self, binary: Path, cause: Exception) -> None:
        self.binary = binary
        self.cause = cause
        super().__init__(f"{type(cause).__name__}: {cause}")


# Written only after every catalog-selected file has been content-verified and atomically placed.
# Its presence, not the executable alone, is the durable commit marker for offline reuse.
_INSTALL_RECEIPT = ".chowder-install.json"
_INSTALL_RECEIPT_VERSION = 1


@dataclass(frozen=True, slots=True)
class _ArtifactFile:
    sha256: str
    size: int


@dataclass(frozen=True, slots=True)
class _ReceiptFile:
    artifact: _ArtifactFile
    snapshot: tuple[int, int, int, int, int]
    identity_trusted: bool


@dataclass(frozen=True, slots=True)
class _SelectedRelease:
    key: str
    build: int
    target: Path
    files: dict[str, _ArtifactFile]
    catalog_files: dict[str, ReleaseFile]
    reference: ReleaseArtifactReference


def _platform_key() -> str | None:
    try:
        return release_catalog().select("runtime.llama-server", current_host_selectors()).id
    except (KeyError, RuntimeError):
        return None


def _cache_root() -> Path:
    return llama_binary_cache_root()


def _configured_source() -> ArtifactSource:
    return configured_artifact_source()


@contextmanager
def managed_binary_progress(
    progress: ProgressRouter | ProgressSink | None,
) -> Iterator[None]:
    """Attach a query's reporter to managed-runtime acquisition in this execution context."""
    token = _download_progress.set(progress)
    try:
        yield
    finally:
        _download_progress.reset(token)


@contextmanager
def _runtime_download_progress() -> Iterator[ProgressRouter | ProgressSink | None]:
    """Use query progress when bound, otherwise own one phase-only maintenance lifecycle."""
    current = _download_progress.get()
    if current is not _DOWNLOAD_PROGRESS_UNSET:
        yield cast(ProgressRouter | ProgressSink | None, current)
        return

    reporter = make_reporter(
        mode=resolve_progress_mode(None),
        scope="maintenance",
    )
    try:
        yield reporter
    except BaseException as exc:
        status, reason = _exception_outcome(type(exc))
        reporter.close(
            status=status,
            termination_reason=reason,
            error=type(exc).__name__,
        )
        raise
    else:
        reporter.close()


def _parse_artifact_files(raw: object) -> dict[str, _ArtifactFile]:
    """Validate a runtime file map before using any selected path or cached receipt."""
    if not isinstance(raw, dict) or not raw:
        raise ValueError("managed llama-server declaration has no files mapping")
    files: dict[str, _ArtifactFile] = {}
    for name, metadata in raw.items():
        if not isinstance(name, str) or name == _INSTALL_RECEIPT:
            raise ValueError(f"managed llama-server declaration has invalid file name {name!r}")
        relative_artifact_path(name)
        if not isinstance(metadata, dict):
            raise ValueError(f"managed llama-server declaration has invalid metadata for {name!r}")
        digest = metadata.get("sha256")
        size = metadata.get("size")
        if not isinstance(digest, str) or not is_sha256_hex(digest):
            raise ValueError(f"managed llama-server declaration has invalid sha256 for {name!r}")
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ValueError(f"managed llama-server declaration has invalid size for {name!r}")
        files[name] = _ArtifactFile(sha256=digest, size=size)
    if "llama-server" not in files:
        raise ValueError("managed llama-server declaration does not include llama-server")
    return files


def _snapshot_tuple(snapshot: FileIdentitySnapshot) -> tuple[int, int, int, int, int]:
    return (
        snapshot.size_bytes,
        snapshot.mtime_ns,
        snapshot.ctime_ns,
        snapshot.inode,
        snapshot.device,
    )


def _installed_snapshot(path: Path) -> FileIdentitySnapshot:
    if path.is_symlink():
        raise OSError(f"managed runtime cache file is a symbolic link: {path}")
    return snapshot_local_file(path, label="managed runtime cache file")


def _receipt_payload(
    *,
    build: int,
    key: str,
    files: dict[str, _ArtifactFile],
    snapshots: dict[str, FileIdentitySnapshot],
    trusted_identities: dict[str, bool],
) -> str:
    return json.dumps(
        {
            "format_version": _INSTALL_RECEIPT_VERSION,
            "llama_build": build,
            "platform": key,
            "files": {
                name: {
                    "sha256": artifact.sha256,
                    "size": artifact.size,
                    "snapshot": {
                        "size": snapshots[name].size_bytes,
                        "mtime_ns": snapshots[name].mtime_ns,
                        "ctime_ns": snapshots[name].ctime_ns,
                        "inode": snapshots[name].inode,
                        "device": snapshots[name].device,
                        "trusted": trusted_identities[name],
                    },
                }
                for name, artifact in sorted(files.items())
            },
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _write_install_receipt(
    target: Path,
    *,
    build: int,
    key: str,
    files: dict[str, _ArtifactFile],
    snapshots: dict[str, FileIdentitySnapshot] | None = None,
    trusted_identities: dict[str, bool] | None = None,
) -> None:
    captured = snapshots or {
        name: _installed_snapshot(artifact_file_path(target, name)) for name in files
    }
    # A just-installed file is racy by definition: a same-size rewrite on a coarse-timestamp
    # filesystem can reproduce its young identity. Promote an identity to a lookup hint only
    # after hashing that installed file once its snapshot is old enough to be unambiguous.
    trusted = trusted_identities or {name: False for name in files}
    payload = _receipt_payload(
        build=build,
        key=key,
        files=files,
        snapshots=captured,
        trusted_identities=trusted,
    )
    atomic_write(
        target / _INSTALL_RECEIPT,
        lambda staging: staging.write_text(payload, encoding="utf-8"),
    )


def _read_install_receipt(target: Path, *, build: int, key: str) -> dict[str, _ReceiptFile] | None:
    try:
        raw = json.loads((target / _INSTALL_RECEIPT).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        format_version = raw.get("format_version")
        receipt_build = raw.get("llama_build")
        receipt_platform = raw.get("platform")
        if not (
            isinstance(format_version, int)
            and not isinstance(format_version, bool)
            and format_version == _INSTALL_RECEIPT_VERSION
            and isinstance(receipt_build, int)
            and not isinstance(receipt_build, bool)
            and receipt_build == build
            and isinstance(receipt_platform, str)
            and receipt_platform == key
        ):
            return None
        raw_files = raw.get("files")
        artifacts = _parse_artifact_files(raw_files)
        assert isinstance(raw_files, dict)
        receipt: dict[str, _ReceiptFile] = {}
        for name, artifact in artifacts.items():
            metadata = raw_files[name]
            assert isinstance(metadata, dict)
            raw_snapshot = metadata.get("snapshot")
            if not isinstance(raw_snapshot, dict):
                return None
            size = raw_snapshot.get("size")
            mtime_ns = raw_snapshot.get("mtime_ns")
            ctime_ns = raw_snapshot.get("ctime_ns")
            inode = raw_snapshot.get("inode")
            device = raw_snapshot.get("device")
            fields = (size, mtime_ns, ctime_ns, inode, device)
            if any(not isinstance(value, int) or isinstance(value, bool) for value in fields):
                return None
            identity_trusted = raw_snapshot.get("trusted")
            if not isinstance(identity_trusted, bool):
                return None
            assert all(isinstance(value, int) for value in fields)
            receipt[name] = _ReceiptFile(
                artifact=artifact,
                snapshot=cast(tuple[int, int, int, int, int], fields),
                identity_trusted=identity_trusted,
            )
        return receipt
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        return None


def _stray_files(target: Path, files: dict[str, _ArtifactFile]) -> list[Path]:
    """Files in the install directory the catalog doesn't list. ``llama-server`` loads every ggml
    backend library beside it (``GGML_BACKEND_DL``), so a library an earlier catalog installed and
    this one dropped would still be loaded: the AMX CPU variant (#393) gave wrong answers that way.
    An install is a cache hit only when it holds exactly the catalog's files and its receipt."""
    keep = set(files) | {_INSTALL_RECEIPT}
    try:
        entries = list(target.iterdir())
    except OSError:
        return []
    return [entry for entry in entries if entry.name not in keep and not entry.is_dir()]


def _remove_stray_files(target: Path, files: dict[str, _ArtifactFile]) -> None:
    """Remove what :func:`_stray_files` finds. Only under the install lock: a concurrent
    installer of the same runtime stages its files in this directory (``atomic_write``)."""
    for stray in _stray_files(target, files):
        stray.unlink(missing_ok=True)


def _verified_cached_binary(
    target: Path,
    files: dict[str, _ArtifactFile],
    *,
    build: int,
    key: str,
) -> Path | None:
    """Return a cache hit only after validating its durable verification receipt.

    The receipt's file identities are lookup hints, never the validity authority. An unchanged,
    old-enough identity avoids reading the payload again. A changed or racy identity is rehashed;
    a successful rehash refreshes the receipt. The packaged catalog is the content authority
    for offline lookup too; a receipt never selects a different runtime build.
    """
    if _stray_files(target, files):
        # Not a hit until the locked path removes them (_fetch).
        return None
    receipt = _read_install_receipt(target, build=build, key=key)
    expected = files
    receipt_matches = (
        receipt is not None
        and {name: entry.artifact for name, entry in receipt.items()} == expected
    )
    snapshots: dict[str, FileIdentitySnapshot] = {}
    trusted_identities: dict[str, bool] = {}
    rehashed = False
    for name, artifact in expected.items():
        cached = artifact_file_path(target, name)
        try:
            snapshot = _installed_snapshot(cached)
            if snapshot.size_bytes != artifact.size:
                return None
            prior = receipt[name] if receipt_matches and receipt is not None else None
            unchanged = (
                prior is not None
                and prior.identity_trusted
                and prior.snapshot == _snapshot_tuple(snapshot)
                and snapshot.memoizable()
            )
            if not unchanged:
                rehashed = True
                if _hash_file(str(cached)) != artifact.sha256:
                    return None
            snapshots[name] = snapshot
            trusted_identities[name] = unchanged or snapshot.memoizable()
        except OSError:
            return None
    binary = artifact_file_path(target, "llama-server")
    if not binary.is_file() or binary.is_symlink():
        return None
    if not receipt_matches or rehashed:
        try:
            _write_install_receipt(
                target,
                build=build,
                key=key,
                files=expected,
                snapshots=snapshots,
                trusted_identities=trusted_identities,
            )
        except OSError:
            # The content was verified for this execution. A read-only cache may still be used
            # online; it simply remains ineligible for a future offline shortcut.
            _log.debug("could not refresh managed runtime verification receipt", exc_info=True)
    return binary


def _clear_cache() -> tuple[int, list[str]]:
    """Delete the managed runtime cache and report physical-cleanup failures."""
    global _resolved, _attempted
    with _lock:
        root = _cache_root()
        freed, errors = clear_tree(root)
        _resolved = None
        _attempted = False
        return freed, errors


def _select_release(key: str) -> _SelectedRelease:
    """Bind one platform to the packaged runtime declaration and its local install root."""

    catalog = release_catalog()
    try:
        variant = catalog.variant("runtime.llama-server", key)
    except KeyError as error:
        available = ", ".join(item.id for item in catalog.target("runtime.llama-server").variants)
        raise RuntimeError(
            f"managed llama-server artifact {key!r} is not published; "
            f"available platforms: {available or 'none'}"
        ) from error
    raw_build = variant.metadata.get("llama_build")
    if not isinstance(raw_build, int) or isinstance(raw_build, bool) or raw_build < 0:
        raise ValueError("managed llama-server catalog has invalid llama_build")
    build = raw_build
    catalog_files: dict[str, ReleaseFile] = {item.install_name: item for item in variant.files}
    if "llama-server" not in catalog_files:
        raise ValueError("managed llama-server catalog does not include llama-server")
    files = {
        name: _ArtifactFile(sha256=item.sha256, size=item.size)
        for name, item in catalog_files.items()
    }
    return _SelectedRelease(
        key=key,
        build=build,
        target=_cache_root() / str(build) / key,
        files=files,
        catalog_files=catalog_files,
        reference=ReleaseArtifactReference(catalog.chowder_version, "runtime.llama-server", key),
    )


def _install_selected_release(
    selected: _SelectedRelease,
    *,
    cancel_check: Callable[[], bool],
) -> Path:
    """Acquire and install an already selected cold runtime release."""

    key = selected.key
    build = selected.build
    target = selected.target
    files = selected.files
    catalog_files = selected.catalog_files
    candidate_binary = target / "llama-server"
    rejected_binary: Path | None = candidate_binary if candidate_binary.is_file() else None

    scratch_parent = target.parent
    try:
        import tempfile

        source = _configured_source()
        scratch_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=".chowder-llama-bin-", dir=scratch_parent
        ) as scratch_dir:
            scratch = Path(scratch_dir)
            # The catalog chooses object names, local scratch paths, and final cache paths.
            # Validate names before opening payloads so neither root can be escaped or aliased.
            scratch_files = {name: artifact_file_path(scratch, name) for name in files}
            total_bytes = sum(artifact.size for artifact in files.values())
            _log.info(
                "fetching managed llama-server build %d (%s, %d files, %.0f MB) from %s",
                build,
                key,
                len(files),
                total_bytes / 1e6,
                source.location,
            )
            with (
                _runtime_download_progress() as progress,
                announce_download(
                    progress,
                    selected.reference,
                    route=current_artifact_route(),
                    total=total_bytes,
                    source=source.location,
                ) as advance,
            ):
                source.download_many(
                    [(catalog_files[name].path, scratch_files[name]) for name in files],
                    advance=advance,
                    cancel_check=cancel_check,
                )
            for name, release_file in catalog_files.items():
                raise_if_cancelled(cancel_check)
                verify_artifact_file(
                    scratch_files[name],
                    release_file.verification,
                    family="managed llama-server",
                )
            target.mkdir(parents=True, exist_ok=True)
            # Install libraries before the executable; the receipt commits the whole group.
            # Unique staging files and atomic replace prevent truncated or interleaved writes.
            # Set executable permissions on staging so mode and bytes arrive together.
            for name in sorted(files, key=lambda n: n == "llama-server"):
                raise_if_cancelled(cancel_check)

                def _place(staging: Path, source_path: Path = scratch_files[name]) -> None:
                    os.replace(source_path, staging)
                    if catalog_files[source_path.name].executable:
                        staging.chmod(0o755)

                atomic_write(artifact_file_path(target, name), _place)
            _remove_stray_files(target, files)
            # The receipt is the install commit marker and must arrive after every payload,
            # including the executable. Offline fallback never trusts a bare binary.
            _write_install_receipt(target, build=build, key=key, files=files)
    except QueryCancelledError:
        raise
    except Exception as exc:
        if rejected_binary is not None:
            raise _RejectedCachedInstallError(rejected_binary, exc) from exc
        raise
    finally:
        # A verification failure happens before ``target`` is created. Remove the empty build/cache
        # parents in that case so a failed cold fetch leaves no durable cache entry. Concurrent or
        # partially installed work makes either directory non-empty, and ``rmdir`` then safely does
        # nothing.
        with suppress(OSError):
            scratch_parent.rmdir()
        with suppress(OSError):
            _cache_root().rmdir()
    return target / "llama-server"


def _fetch(key: str) -> Path:
    """Download, verify, and install the platform artifact; return the binary path.

    Raises on acquisition problems; ordinary unavailable-runtime failures become quiet
    ``None`` at the caller. Query cancellation propagates and resets the attempt. Files land in a
    scratch directory and are verified against the packaged catalog BEFORE installation. Every
    install write is atomic (a unique staging file + ``os.replace``), and a verification receipt is
    placed after every payload, so neither a killed process nor a concurrent installer can leave a
    resolvable-but-partial install.
    """
    selected = _select_release(key)
    cancel_check = capture_cancel_check()

    def checkpoint() -> None:
        raise_if_cancelled(cancel_check)

    checkpoint()

    target = selected.target
    files = selected.files
    build = selected.build
    cached_binary = _verified_cached_binary(target, files, build=build, key=key)
    if cached_binary is not None:
        return cached_binary
    lock_path = _cache_root().parent / ".artifact-locks" / "llama-bin" / str(build) / f"{key}.lock"
    with interprocess_lock(lock_path, checkpoint=checkpoint):
        # Files a previous catalog installed and this one dropped go before anything is trusted.
        _remove_stray_files(target, files)
        # A peer may have completed the same cold install while this process waited.
        cached_binary = _verified_cached_binary(target, files, build=build, key=key)
        if cached_binary is not None:
            return cached_binary
        return _install_selected_release(selected, cancel_check=cancel_check)


def managed_llama_binary() -> Path | None:
    """The managed binary's path, acquiring it on first call; ``None`` when unavailable.

    ``None`` leaves a plan without a local executable; managed launch rejects it with an
    actionable error. External endpoints do not need a local executable. Single-flight per
    process: a failed acquisition can be retried explicitly with prefetch.
    """
    global _resolved, _attempted
    if not env_opt_out(DISABLE_ENV_VAR):
        return None
    try:
        key = _platform_key()
    except Exception as exc:
        _log.info(
            "managed llama-server catalog unavailable (%s: %s); restore the packaged catalog "
            "or configure CHOWDER_LLAMA_SERVER_BIN explicitly.",
            type(exc).__name__,
            exc,
        )
        return None
    if key is None:
        return None
    with _lock:
        if _attempted:
            return _resolved
        _attempted = True
        try:
            _resolved = _fetch(key)
        except QueryCancelledError:
            # Cancellation belongs to this execution, not the process-wide acquisition
            # result. A later query must be allowed to retry.
            _attempted = False
            raise
        except Exception as exc:
            cause = exc.cause if isinstance(exc, _RejectedCachedInstallError) else exc
            _resolved = None
            if isinstance(exc, _RejectedCachedInstallError):
                _log.info(
                    "managed llama-server cache at %s failed verification and its "
                    "refresh failed (%s: %s); repair the pinned install or configure "
                    "CHOWDER_LLAMA_SERVER_BIN explicitly.",
                    exc.binary,
                    type(cause).__name__,
                    cause,
                )
            else:
                _log.info(
                    "managed llama-server unavailable (%s: %s); acquire the catalog-pinned "
                    "runtime or configure CHOWDER_LLAMA_SERVER_BIN explicitly.",
                    type(cause).__name__,
                    cause,
                )
        return _resolved


def resolve_llama_server_binary() -> Path | None:
    """Select only an explicit override or the catalog-pinned managed runtime.

    The named seam both consumers share: the plan fingerprint (``runtime_config.apply``) records
    this path, and the same path travels to the Rust spawn on the model spec — agreement by
    construction, with no environment mutation between the layers. ``None`` is allowed for
    external endpoints; native managed launch rejects it without searching for another binary.
    """
    override = os.environ.get("CHOWDER_LLAMA_SERVER_BIN")
    if override:
        return Path(override)
    return managed_llama_binary()


def _cuda_backend_wanted() -> bool:
    """Whether this host should carry a CUDA backend at all — machine AND policy must agree.

    The device probe is the load-bearing half. On Linux x86-64 every host *lists* a CUDA provider
    because that is a wheel fact, so only a visible device distinguishes a GPU box from a CPU one.
    Asking it first also keeps a CPU-only host entirely free of artifact-source access: no probe,
    no download, no failure to log.
    """

    if not env_opt_out("CHOWDER_LLAMA_GPU"):
        return False
    from chowder.accel import _cuda_device_count

    try:
        return _cuda_device_count() > 0
    except Exception:  # pragma: no cover - a probe failure is simply "no usable device"
        return False


def managed_cuda_backend() -> Path | None:
    """The CUDA backend file for this host, acquiring it on first call; ``None`` when unavailable.

    Its own lazy release target rather than a member of the base llama-server install group, so a
    CPU-only host never downloads it (`python/chowder/runtime/release_catalog.py`). ``None`` is an
    answer, not an error: the server still spawns and CPU serves, exactly as before this existed.
    Concurrent calls share resolution and ordinary failures are memoized. Query cancellation
    propagates and resets the attempt; explicit prefetch/clear can reset or retry it.
    """

    global _cuda_resolved, _cuda_attempted
    override = os.environ.get(CUDA_BACKEND_ENV_VAR)
    if override:
        # An explicit self-built backend outranks the managed artifact, mirroring
        # CHOWDER_LLAMA_SERVER_BIN. Like GGML_BACKEND_PATH this names a FILE, not a directory.
        return Path(override)
    if not env_opt_out(DISABLE_ENV_VAR) or not _cuda_backend_wanted():
        return None
    with _cuda_lock:
        if _cuda_attempted:
            return _cuda_resolved
        _cuda_attempted = True
        try:
            key = _platform_key()
            if key is None:
                return None
            _cuda_resolved = resolve_release_file(
                CUDA_BACKEND_TARGET,
                variant_id=key,
                # The variant also ships llama.cpp's license, so the backend must be selected by
                # role. Without this the target is "not a single file" and resolution fails.
                role="backend",
                progress=current_artifact_progress(report_verification=False),
            )
        except QueryCancelledError:
            # Cancellation belongs to this execution, not the process-wide result.
            _cuda_attempted = False
            raise
        except Exception as exc:
            # A release without a CUDA target raises here too, which is the correct degradation:
            # older catalogs simply have no backend to offer and CPU keeps serving.
            _cuda_resolved = None
            _log.info(
                "managed CUDA backend unavailable (%s: %s); llama-server will run on "
                "CPU. Set %s to point at a self-built libggml-cuda.so.",
                type(exc).__name__,
                exc,
                CUDA_BACKEND_ENV_VAR,
            )
        else:
            # Keep observer code outside the operational try: a broken host logging filter must
            # not be mistaken for a failed backend resolution and silently force a CPU fallback.
            _log.info("llama-server will use the managed CUDA backend %s", _cuda_resolved)
        return _cuda_resolved


def prefetch_llama_binary() -> Path:
    """Acquire the managed binary NOW, raising on failure — the deployment-time prefetch verb.

    For Docker build steps and CI images that want the download at a chosen moment instead of the
    first query. Unlike :func:`managed_llama_binary`, failure here is an error: a prefetch that
    cannot fetch should fail the build step that requested it — including the
    ``CHOWDER_MANAGED_LLAMA_BIN`` opt-out, because downloading an artifact the resolver would
    then refuse to use is not a success. Acquisition runs under the same single-flight lock as
    :func:`managed_llama_binary`, so a prefetch racing a first AI query cannot start a second
    concurrent download; a success seeds the shared state (the first AI query afterwards
    resolves without repeating acquisition), and a previously failed in-process attempt is
    retried because the caller asked explicitly.
    """
    global _resolved, _attempted
    if not env_opt_out(DISABLE_ENV_VAR):
        raise RuntimeError(
            f"{DISABLE_ENV_VAR} disables the managed llama-server binary; unset it to prefetch"
        )
    key = _platform_key()
    if key is None:
        machine = platform.machine()
        raise RuntimeError(
            f"no managed llama-server artifact for this platform ({sys.platform}/{machine})"
        )
    with _lock:
        if _resolved is not None:
            return _resolved
        binary = _fetch(key)
        _resolved = binary
        _attempted = True
        return binary
