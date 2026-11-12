"""Packaged release catalog and verified artifact-source resolution.

The catalog is the trust authority shipped with Chowder.  The configured source only supplies
bytes at the catalog's semantic paths; remote metadata can never change an installed release's
selection or content identity.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform as host_platform
import re
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files as resource_files
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from chowder._cache._files import atomic_write, clear_tree
from chowder._cache._locks import interprocess_lock
from chowder._cache._paths import release_artifact_cache_root as _release_artifact_cache_root
from chowder._cancel import (
    CANCEL_POLL_S,
    QueryCancelledError,
    capture_cancel_check,
    raise_if_cancelled,
)
from chowder._config import env_nonblank
from chowder._keyed_lock import KeyedLocks
from chowder.runtime.artifact_identity import is_sha256_hex
from chowder.runtime.artifact_reference import ReleaseArtifactReference, ResolvedArtifact
from chowder.runtime.artifact_source import (
    ArtifactSource,
    artifact_file_path,
    artifact_source,
    relative_artifact_path,
)
from chowder.runtime.model_artifact import (
    ArtifactResolutionError,
    ArtifactResolutionProgress,
    ArtifactVerification,
    verify_artifact_file,
)

ARTIFACT_SOURCE_ENV_VAR = "CHOWDER_ARTIFACT_SOURCE"
ARTIFACT_BUCKET_ID = "chowderai/chowder-oss-artifacts"
DEFAULT_ARTIFACT_SOURCE = f"hf://buckets/{ARTIFACT_BUCKET_ID}"
CATALOG_RESOURCE = "release-manifest.json"

_FORMAT_VERSION = 5
_LEGAL_ROLES = frozenset({"license", "notice", "provenance"})
_INSTALL_RECEIPT = ".chowder-install.json"
_TARGET_ID = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*\Z")
_VARIANT_ID = re.compile(r"[A-Za-z0-9_]+(?:[.-][A-Za-z0-9_]+)*\Z")
_ARTIFACT_ROOT = "artifacts"
_ARTIFACT_KINDS = {"models", "runtimes", "tokenizers"}
_CONTENT_ID_SEGMENT = "sha256"
_locks: KeyedLocks[tuple[str, str, str]] = KeyedLocks()


class _CacheGate:
    """Allow concurrent resolution while making cache-wide maintenance exclusive."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._active = 0
        self._maintenance = False

    @contextlib.contextmanager
    def resolution(self) -> Iterator[None]:
        cancel_check = capture_cancel_check()
        with self._condition:
            while self._maintenance:
                raise_if_cancelled(cancel_check)
                self._condition.wait(timeout=CANCEL_POLL_S)
            raise_if_cancelled(cancel_check)
            self._active += 1
        try:
            yield
        finally:
            with self._condition:
                self._active -= 1
                if self._active == 0:
                    self._condition.notify_all()

    @contextlib.contextmanager
    def maintenance(self) -> Iterator[None]:
        with self._condition:
            self._condition.wait_for(lambda: not self._maintenance)
            self._maintenance = True
            self._condition.wait_for(lambda: self._active == 0)
        try:
            yield
        finally:
            with self._condition:
                self._maintenance = False
                self._condition.notify_all()


_cache_gate = _CacheGate()


def current_host_selectors() -> Mapping[str, str]:
    """Return normalized host facts used by catalog variant selection and packaging."""

    os_name = {"darwin": "macos", "win32": "windows"}.get(sys.platform, sys.platform)
    machine = host_platform.machine().lower()
    arch = {"aarch64": "arm64", "amd64": "x86_64"}.get(machine, machine)
    return MappingProxyType({"os": os_name, "arch": arch})


@dataclass(frozen=True, slots=True)
class BucketFileSource:
    """Fetch the semantic artifact path below the release bucket or configured mirror."""


@dataclass(frozen=True, slots=True)
class HfModelFileSource:
    """Fetch one model-repository file at an immutable Hub commit."""

    repo_id: str
    revision: str
    filename: str


@dataclass(frozen=True, slots=True)
class PackagedFileSource:
    """Small legal material shipped with this package, independent of remote availability."""

    resource: str


type ReleaseFileSource = BucketFileSource | HfModelFileSource | PackagedFileSource


@dataclass(frozen=True, slots=True)
class ReleaseFile:
    """One semantically named file with catalog-owned content identity."""

    path: str
    install_name: str
    role: str
    sha256: str
    size: int
    executable: bool
    source: ReleaseFileSource = BucketFileSource()

    def download_coordinates(self, source_root: str, *, mirror: bool = False) -> tuple[str, str]:
        """Return the transport root and path without changing the trusted content identity."""
        if isinstance(self.source, PackagedFileSource):
            return "package://chowder.runtime", self.source.resource
        if not mirror and isinstance(self.source, HfModelFileSource):
            return f"hf://{self.source.repo_id}@{self.source.revision}", self.source.filename
        return source_root, self.path

    @property
    def verification(self) -> ArtifactVerification:
        return ArtifactVerification(self.path, self.sha256, self.size)


@dataclass(frozen=True, slots=True)
class ReleaseVariant:
    """One install group selected by its stable host facts or explicit variant ID."""

    id: str
    selectors: Mapping[str, str]
    metadata: Mapping[str, Any]
    files: tuple[ReleaseFile, ...]

    def selected_file(self, role: str | None = None) -> ReleaseFile:
        """Select a payload without mistaking accompanying legal files for model data."""
        matches = [
            item
            for item in self.files
            if (item.role not in _LEGAL_ROLES if role is None else item.role == role)
        ]
        if len(matches) != 1:
            qualifier = "payload file" if role is None else f"{role!r} file"
            raise RuntimeError(f"release variant {self.id!r} has no single {qualifier}")
        return matches[0]


@dataclass(frozen=True, slots=True)
class ReleaseTarget:
    """A logical artifact requested by runtime code rather than by source coordinates."""

    id: str
    kind: str
    compatibility_group: str | None
    variants: tuple[ReleaseVariant, ...]


@dataclass(frozen=True, slots=True)
class ReleaseCatalog:
    """The immutable artifact lockfile belonging to one Chowder package version."""

    format_version: int
    chowder_version: str
    targets: Mapping[str, ReleaseTarget]

    def target(self, target_id: str) -> ReleaseTarget:
        try:
            return self.targets[target_id]
        except KeyError as error:
            raise KeyError(f"release catalog has no target {target_id!r}") from error

    def variant(self, target_id: str, variant_id: str = "default") -> ReleaseVariant:
        target = self.target(target_id)
        for variant in target.variants:
            if variant.id == variant_id:
                return variant
        available = ", ".join(variant.id for variant in target.variants) or "none"
        raise KeyError(
            f"release target {target_id!r} has no variant {variant_id!r}; "
            f"available variants: {available}"
        )

    def select(self, target_id: str, selectors: Mapping[str, str]) -> ReleaseVariant:
        target = self.target(target_id)
        matches = [
            variant
            for variant in target.variants
            if all(selectors.get(name) == value for name, value in variant.selectors.items())
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"release target {target_id!r} matched {len(matches)} variants for "
                f"selectors {dict(selectors)!r}"
            )
        return matches[0]


@dataclass(frozen=True, slots=True)
class ResolvedReleaseTarget:
    """A completely verified local install view for one selected target variant."""

    target: ReleaseTarget
    variant: ReleaseVariant
    root: Path
    files: Mapping[str, Path]
    catalog_version: str

    def _selected_file(self, role: str | None) -> ReleaseFile:
        return self.variant.selected_file(role)

    def file(self, role: str | None = None) -> Path:
        return self.files[self._selected_file(role).install_name]

    def reference(self, install_name: str | None = None) -> ReleaseArtifactReference:
        return ReleaseArtifactReference(
            self.catalog_version, self.target.id, self.variant.id, install_name
        )

    def resource(self, role: str | None = None) -> ResolvedArtifact:
        item = self._selected_file(role)
        return ResolvedArtifact(self.files[item.install_name], self.reference(item.install_name))


def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"release catalog {label} must be an object")
    if any(not isinstance(key, str) for key in value):
        raise ValueError(f"release catalog {label} has a non-string key")
    return value


def _nonblank(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"release catalog {label} must be a non-blank canonical string")
    return value


def _parse_file_source(value: object) -> ReleaseFileSource:
    raw = _mapping(value, "file source")
    if raw.get("type") == "bucket" and set(raw) == {"type"}:
        return BucketFileSource()
    if raw.get("type") == "package" and set(raw) == {"type", "resource"}:
        resource = relative_artifact_path(_nonblank(raw["resource"], "package resource")).as_posix()
        if not resource.startswith("model-notices/") or not resource.endswith(".txt"):
            raise ValueError("package resource must be a model-notices text file")
        return PackagedFileSource(resource)
    if raw.get("type") != "hf_model" or set(raw) != {"type", "repo_id", "revision", "filename"}:
        raise ValueError("release catalog has an invalid file source")
    from huggingface_hub.utils import validate_repo_id  # type: ignore[attr-defined]

    repo_id = _nonblank(raw["repo_id"], "model repo ID")
    validate_repo_id(repo_id)
    if repo_id.count("/") != 1 or repo_id.split("/")[0] in {
        "datasets",
        "spaces",
        "buckets",
        "models",
    }:
        raise ValueError("release catalog model repo ID must name a model namespace/repository")
    revision = _nonblank(raw["revision"], "model revision")
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("release catalog model revision must be a full commit SHA")
    filename = relative_artifact_path(_nonblank(raw["filename"], "model filename")).as_posix()
    if any(char in filename for char in "@?#%:") or any(ord(char) < 32 for char in filename):
        raise ValueError("release catalog model filename has unsafe URI characters")
    return HfModelFileSource(repo_id, revision, filename)


def _parse_file(
    value: object,
    *,
    seen_paths: dict[str, tuple[str, int]],
    seen_sources: dict[tuple[str, ...], tuple[str, int]],
    seen_origins: dict[str, ReleaseFileSource],
    model_group: bool = False,
) -> ReleaseFile:
    raw = _mapping(value, "file")
    path = relative_artifact_path(_nonblank(raw.get("path"), "file path")).as_posix()
    parts = PurePosixPath(path).parts
    if len(parts) < 5 or parts[0] != _ARTIFACT_ROOT or parts[1] not in _ARTIFACT_KINDS:
        raise ValueError(f"release catalog path {path!r} is outside the artifact namespace")
    content_marker = len(parts) - 3
    if parts[content_marker] != _CONTENT_ID_SEGMENT:
        raise ValueError(f"release catalog path {path!r} has no terminal SHA-256 identity")
    path_digest = parts[content_marker + 1]

    install_name = relative_artifact_path(
        _nonblank(raw.get("install_name"), "install name")
    ).as_posix()
    if install_name == _INSTALL_RECEIPT:
        raise ValueError(f"release catalog reserves install name {install_name!r}")
    if parts[-1] != PurePosixPath(install_name).name:
        raise ValueError(
            f"release catalog path {path!r} does not preserve install filename {install_name!r}"
        )
    role = _nonblank(raw.get("role"), "file role")
    digest = raw.get("sha256")
    if not (isinstance(digest, str) and is_sha256_hex(digest) and len(set(digest)) > 1):
        raise ValueError(f"release catalog file {path!r} has an invalid SHA-256")
    if not is_sha256_hex(path_digest):
        raise ValueError(f"release catalog path {path!r} has an invalid SHA-256 anchor")
    if path_digest != digest and not (model_group and parts[1] == "models"):
        raise ValueError(f"release catalog path {path!r} does not contain its declared SHA-256")
    size = raw.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError(f"release catalog file {path!r} has an invalid size")
    executable = raw.get("executable")
    if not isinstance(executable, bool):
        raise ValueError(f"release catalog file {path!r} has an invalid executable flag")
    if model_group and role in _LEGAL_ROLES and (executable or size > 128 * 1024):
        raise ValueError("model legal files must be small non-executable material")
    identity = (digest, size)
    previous = seen_paths.get(path)
    if previous is not None and previous != identity:
        raise ValueError(f"release catalog path {path!r} has conflicting content identities")
    seen_paths[path] = identity
    source = _parse_file_source(raw.get("source"))
    if isinstance(source, PackagedFileSource) and (
        role not in _LEGAL_ROLES or executable or size > 128 * 1024
    ):
        raise ValueError("packaged release files must be small non-executable legal material")
    if path in seen_origins and seen_origins[path] != source:
        raise ValueError("release catalog path has conflicting sources")
    seen_origins[path] = source
    source_key = (
        (source.repo_id, source.revision, source.filename)
        if isinstance(source, HfModelFileSource)
        else ("package", source.resource)
        if isinstance(source, PackagedFileSource)
        else (path,)
    )
    previous = seen_sources.get(source_key)
    if previous is not None and previous != identity:
        raise ValueError("release catalog source has conflicting content identities")
    seen_sources[source_key] = identity
    return ReleaseFile(path, install_name, role, digest, size, executable, source)


def _model_group_digest(payloads: Sequence[ReleaseFile]) -> str:
    """A single payload keeps its hash; a bundle binds every required payload and name."""
    if len(payloads) == 1:
        return payloads[0].sha256
    identity = [
        {"install_name": item.install_name, "sha256": item.sha256, "size": item.size}
        for item in sorted(payloads, key=lambda item: item.install_name)
    ]
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _validate_model_group(files: tuple[ReleaseFile, ...]) -> None:
    """Bind a model directory to its payload group and check each member independently."""
    payloads = [item for item in files if item.role not in _LEGAL_ROLES]
    primary = [item for item in payloads if item.role in {"model", "graph", "projector"}]
    if not primary and len(payloads) == 1:
        primary = payloads
    if len(primary) != 1:
        raise ValueError("model group must have one primary payload")
    anchor = primary[0]
    root = PurePosixPath(anchor.path).parent
    if root.name != _model_group_digest(payloads):
        raise ValueError("model group directory must contain its payload group SHA-256")
    for item in files:
        path = PurePosixPath(item.path)
        if path.parts[1] != "models" or path.parent != root:
            raise ValueError("model group files must be beside their primary payload")


def parse_release_catalog(payload: bytes | str) -> ReleaseCatalog:
    """Parse and fail closed on unsafe or ambiguous catalog metadata."""

    try:
        raw_value = json.loads(payload)
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("release catalog is not valid UTF-8 JSON") from error
    raw = _mapping(raw_value, "root")
    format_version = raw.get("format_version")
    if type(format_version) is not int or format_version not in {2, 3, 4, _FORMAT_VERSION}:
        raise ValueError(f"unsupported release catalog format {format_version!r}")
    version = _nonblank(raw.get("chowder_version"), "chowder version")
    if "/" in version or "\\" in version or version in {".", ".."}:
        raise ValueError(f"release catalog has invalid Chowder version {version!r}")
    raw_targets = _mapping(raw.get("targets"), "targets")
    if not raw_targets:
        raise ValueError("release catalog has no targets")

    targets: dict[str, ReleaseTarget] = {}
    seen_paths: dict[str, tuple[str, int]] = {}
    seen_sources: dict[tuple[str, ...], tuple[str, int]] = {}
    seen_origins: dict[str, ReleaseFileSource] = {}
    for target_id, target_value in raw_targets.items():
        if _TARGET_ID.fullmatch(target_id) is None:
            raise ValueError(f"release catalog has invalid target ID {target_id!r}")
        target_raw = _mapping(target_value, f"target {target_id!r}")
        kind = _nonblank(target_raw.get("kind"), f"target {target_id!r} kind")
        compatibility = target_raw.get("compatibility_group")
        if compatibility is not None:
            compatibility = _nonblank(compatibility, f"target {target_id!r} compatibility group")
        raw_variants = target_raw.get("variants")
        if not isinstance(raw_variants, list) or not raw_variants:
            raise ValueError(f"release catalog target {target_id!r} has no variants")
        variants: list[ReleaseVariant] = []
        variant_ids: set[str] = set()
        for variant_value in raw_variants:
            variant_raw = _mapping(variant_value, f"target {target_id!r} variant")
            variant_id = _nonblank(variant_raw.get("id"), "variant ID")
            if _VARIANT_ID.fullmatch(variant_id) is None or variant_id in variant_ids:
                raise ValueError(
                    f"release catalog target {target_id!r} has invalid or duplicate variant "
                    f"{variant_id!r}"
                )
            variant_ids.add(variant_id)
            selectors_raw = _mapping(variant_raw.get("selectors"), "variant selectors")
            selectors = {
                _nonblank(name, "selector name"): _nonblank(value, "selector value")
                for name, value in selectors_raw.items()
            }
            metadata = MappingProxyType(_mapping(variant_raw.get("metadata"), "variant metadata"))
            raw_files = variant_raw.get("files")
            if not isinstance(raw_files, list) or not raw_files:
                raise ValueError(
                    f"release catalog target {target_id!r} variant {variant_id!r} has no files"
                )
            if format_version == 2:
                # v2 had only bucket paths. Never let an old-format catalog hide a new source.
                if any("source" in _mapping(item, "file") for item in raw_files):
                    raise ValueError("release catalog v2 cannot declare file sources")
                raw_files = [
                    dict(_mapping(item, "file"), source={"type": "bucket"}) for item in raw_files
                ]
            parsed_files = tuple(
                _parse_file(
                    item,
                    seen_paths=seen_paths,
                    seen_sources=seen_sources,
                    seen_origins=seen_origins,
                    model_group=format_version >= 5 and kind in {"model", "config"},
                )
                for item in raw_files
            )
            if format_version >= 5 and kind in {"model", "config"}:
                _validate_model_group(parsed_files)
            if format_version < 4 and any(
                isinstance(item.source, PackagedFileSource) for item in parsed_files
            ):
                raise ValueError("packaged file sources require release catalog v4")
            install_names = [item.install_name for item in parsed_files]
            if len(install_names) != len(set(install_names)):
                raise ValueError(
                    f"release catalog target {target_id!r} variant {variant_id!r} repeats an "
                    "install name"
                )
            variants.append(
                ReleaseVariant(
                    variant_id,
                    MappingProxyType(selectors),
                    metadata,
                    parsed_files,
                )
            )
        targets[target_id] = ReleaseTarget(target_id, kind, compatibility, tuple(variants))
    return ReleaseCatalog(format_version, version, MappingProxyType(targets))


@lru_cache(maxsize=1)
def release_catalog_bytes() -> bytes:
    """Return the exact catalog bytes packaged in this Chowder distribution."""

    return resource_files("chowder.runtime").joinpath(CATALOG_RESOURCE).read_bytes()


@lru_cache(maxsize=1)
def release_catalog() -> ReleaseCatalog:
    """Load the byte-identical catalog resource packaged in every distribution."""

    payload = release_catalog_bytes()
    catalog = parse_release_catalog(payload)
    from chowder import __version__

    if catalog.chowder_version != __version__:
        raise RuntimeError(
            f"packaged release catalog is for Chowder {catalog.chowder_version}, "
            f"but this package reports {__version__}"
        )
    return catalog


def validate_release_compatibility(*target_ids: str) -> str:
    """Return the one nonblank compatibility group shared by a consumer's target set."""

    if len(target_ids) < 2:
        raise ValueError("release compatibility validation requires at least two targets")
    try:
        catalog = release_catalog()
        groups = {catalog.target(target_id).compatibility_group for target_id in target_ids}
    except Exception as error:
        raise ArtifactResolutionError(
            f"cannot validate release compatibility for {target_ids!r}: "
            f"{type(error).__name__}: {error}"
        ) from error
    if len(groups) != 1 or None in groups:
        raise ArtifactResolutionError(
            f"release targets {target_ids!r} do not share one compatibility group"
        )
    group = next(iter(groups))
    assert group is not None
    return group


def configured_artifact_source(*, hf_token: str | bool | None = None) -> ArtifactSource:
    """Resolve the default bucket root or the explicit mirror for every release target."""

    configured = env_nonblank(ARTIFACT_SOURCE_ENV_VAR)
    return artifact_source(configured or DEFAULT_ARTIFACT_SOURCE, hf_token=hf_token)


def download_release_files(
    files: Sequence[tuple[ReleaseFile, Path]],
    *,
    source: ArtifactSource | None = None,
    mirror: bool = False,
    hf_token: str | bool | None = None,
    advance: Callable[[int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> None:
    """Route remote payloads through shared transports and copy bundled legal material.

    Semantic paths remain in all entries so a complete mirror can serve the release without
    reaching upstream repositories. Packaged notices always come from this package, including
    when using a mirror. Publication uses the same routing with no mirror override.
    """
    groups: dict[str, list[tuple[str, Path]]] = {}
    for item, destination in files:
        raise_if_cancelled(cancel_check)
        if isinstance(item.source, PackagedFileSource):
            content = resource_files("chowder.runtime").joinpath(item.source.resource).read_bytes()
            if len(content) != item.size or hashlib.sha256(content).hexdigest() != item.sha256:
                raise ArtifactResolutionError(f"packaged notice hash/size mismatch: {item.path}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
            if advance is not None:
                advance(len(content))
            continue
        if source is None:
            raise ValueError("remote release files require an artifact source")
        location, path = item.download_coordinates(source.location, mirror=mirror)
        groups.setdefault(location, []).append((path, destination))
    for location, downloads in groups.items():
        assert source is not None
        raise_if_cancelled(cancel_check)
        adapter = (
            source if location == source.location else artifact_source(location, hf_token=hf_token)
        )
        adapter.download_many(downloads, advance=advance, cancel_check=cancel_check)


def release_artifact_cache_root() -> Path:
    """The Chowder-owned cache tree for packaged release targets and their staging data."""

    return _release_artifact_cache_root()


def _install_root(catalog: ReleaseCatalog, target: ReleaseTarget, variant: ReleaseVariant) -> Path:
    return (
        release_artifact_cache_root()
        / catalog.chowder_version
        / Path(*target.id.split("."))
        / variant.id
    )


def _target_lock_path(
    catalog: ReleaseCatalog, target: ReleaseTarget, variant: ReleaseVariant
) -> Path:
    return (
        release_artifact_cache_root().parent
        / ".artifact-locks"
        / catalog.chowder_version
        / Path(*target.id.split("."))
        / f"{variant.id}.lock"
    )


def _receipt_payload(
    catalog: ReleaseCatalog, target: ReleaseTarget, variant: ReleaseVariant
) -> str:
    return json.dumps(
        {
            "format_version": 1,
            "catalog_version": catalog.chowder_version,
            "target": target.id,
            "variant": variant.id,
            "files": {
                item.install_name: {
                    "path": item.path,
                    "sha256": item.sha256,
                    "size": item.size,
                    "executable": item.executable,
                }
                for item in variant.files
            },
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _verified_install(
    root: Path,
    catalog: ReleaseCatalog,
    target: ReleaseTarget,
    variant: ReleaseVariant,
    progress: ArtifactResolutionProgress | None,
) -> Mapping[str, Path] | None:
    expected_receipt = _receipt_payload(catalog, target, variant)
    try:
        if (root / _INSTALL_RECEIPT).read_text(encoding="utf-8") != expected_receipt:
            return None
    except (OSError, UnicodeError):
        return None
    resolved: dict[str, Path] = {}
    try:
        for item in variant.files:
            path = artifact_file_path(root, item.install_name)
            scope = (
                progress.verifying(
                    ReleaseArtifactReference(
                        catalog.chowder_version, target.id, variant.id, item.install_name
                    ),
                    path,
                )
                if progress is not None
                else contextlib.nullcontext(None)
            )
            with scope as advance:
                verify_artifact_file(
                    path,
                    item.verification,
                    family=f"release target {target.id}",
                    advance=advance,
                )
            if item.executable and not path.stat().st_mode & 0o111:
                return None
            resolved[item.install_name] = path
    except (ArtifactResolutionError, OSError):
        return None
    return MappingProxyType(resolved)


def _receipt_install_paths(
    root: Path,
    catalog: ReleaseCatalog,
    target: ReleaseTarget,
    variant: ReleaseVariant,
) -> Mapping[str, Path] | None:
    """Cheap receipt/size lookup for network-free planning placeholders, never execution."""

    try:
        if (root / _INSTALL_RECEIPT).read_text(encoding="utf-8") != _receipt_payload(
            catalog, target, variant
        ):
            return None
        paths = {
            item.install_name: artifact_file_path(root, item.install_name) for item in variant.files
        }
        if any(
            not paths[item.install_name].is_file()
            or paths[item.install_name].stat().st_size != item.size
            for item in variant.files
        ):
            return None
    except (OSError, UnicodeError):
        return None
    return MappingProxyType(paths)


def _resolve_release_target(
    target_id: str,
    *,
    variant_id: str = "default",
    local_files_only: bool = False,
    progress: ArtifactResolutionProgress | None = None,
    hf_token: str | bool | None = None,
) -> ResolvedReleaseTarget:
    """Return a complete verified install, downloading its semantic release files on a miss."""

    try:
        catalog = release_catalog()
        target = catalog.target(target_id)
        variant = catalog.variant(target_id, variant_id)
    except ArtifactResolutionError:
        raise
    except Exception as error:
        raise ArtifactResolutionError(
            f"cannot select release target {target_id!r} variant {variant_id!r}: "
            f"{type(error).__name__}: {error}"
        ) from error
    root = _install_root(catalog, target, variant)
    lock_key = (catalog.chowder_version, target.id, variant.id)
    cancel_check = capture_cancel_check()

    def checkpoint() -> None:
        raise_if_cancelled(cancel_check)

    checkpoint()
    with _locks.hold(lock_key, checkpoint=checkpoint):
        cached = _verified_install(root, catalog, target, variant, progress)
        if cached is not None:
            return ResolvedReleaseTarget(target, variant, root, cached, catalog.chowder_version)
        checkpoint()
        with interprocess_lock(_target_lock_path(catalog, target, variant), checkpoint=checkpoint):
            # Another process may have completed the same cold install while this process waited.
            cached = _verified_install(root, catalog, target, variant, progress)
            if cached is not None:
                return ResolvedReleaseTarget(target, variant, root, cached, catalog.chowder_version)

            source_label = "the configured artifact source"
            mirror = env_nonblank(ARTIFACT_SOURCE_ENV_VAR) is not None
            try:
                # Receipt changes (for example new legal sidecars) do not invalidate weights.
                # Reuse is authorized by content verification, never a size-only cache probe.
                reused: dict[str, Path] = {}
                pending: list[ReleaseFile] = []
                for item in variant.files:
                    checkpoint()
                    path = artifact_file_path(root, item.install_name)
                    try:
                        if not path.is_file():
                            pending.append(item)
                            continue
                        verify_artifact_file(path, item.verification, family=target.id)
                        if item.executable and not os.access(path, os.X_OK):
                            raise ArtifactResolutionError("cached executable is not executable")
                    except (ArtifactResolutionError, OSError):
                        pending.append(item)
                    else:
                        reused[item.install_name] = path
                remote_pending = [
                    item for item in pending if not isinstance(item.source, PackagedFileSource)
                ]
                if local_files_only and remote_pending:
                    raise ArtifactResolutionError(
                        f"release target {target.id!r} variant {variant.id!r} is not in the "
                        "verified local cache"
                    )
                source = configured_artifact_source(hf_token=hf_token) if remote_pending else None
                source_label = (
                    ", ".join(
                        dict.fromkeys(
                            item.download_coordinates(
                                source.location if source else "", mirror=mirror
                            )[0]
                            for item in pending
                        )
                    )
                    or "the verified local cache"
                )
                checkpoint()
                root.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(
                    prefix=f".{variant.id}-", dir=root.parent
                ) as scratch_dir:
                    scratch = Path(scratch_dir)
                    scratch_files = {
                        item.install_name: artifact_file_path(scratch, item.install_name)
                        for item in variant.files
                    }
                    total = sum(item.size for item in pending)
                    scope = (
                        progress.downloading(
                            ReleaseArtifactReference(
                                catalog.chowder_version,
                                target.id,
                                variant.id,
                                variant.files[0].install_name if len(variant.files) == 1 else None,
                            ),
                            total,
                            source=source_label,
                        )
                        if progress is not None and pending
                        else contextlib.nullcontext(None)
                    )
                    with scope as advance:
                        download_release_files(
                            [(item, scratch_files[item.install_name]) for item in pending],
                            source=source,
                            mirror=mirror,
                            hf_token=hf_token,
                            advance=advance,
                            cancel_check=cancel_check,
                        )
                    for item in pending:
                        checkpoint()
                        verify_artifact_file(
                            scratch_files[item.install_name],
                            item.verification,
                            family=f"release target {target.id}",
                        )

                    root.mkdir(parents=True, exist_ok=True)
                    (root / _INSTALL_RECEIPT).unlink(missing_ok=True)
                    installed: dict[str, Path] = dict(reused)
                    for item in pending:
                        checkpoint()

                        destination = artifact_file_path(root, item.install_name)

                        def place(staging: Path, *, release_file: ReleaseFile = item) -> None:
                            # Scratch lives below ``root.parent``, so this same-filesystem move
                            # avoids copying multi-gigabyte models into a second staging file after
                            # they have already been verified. ``atomic_write`` performs the final
                            # replace.
                            os.replace(scratch_files[release_file.install_name], staging)
                            if release_file.executable:
                                staging.chmod(0o755)

                        atomic_write(destination, place)
                        installed[item.install_name] = destination
                    atomic_write(
                        root / _INSTALL_RECEIPT,
                        lambda staging: staging.write_text(
                            _receipt_payload(catalog, target, variant), encoding="utf-8"
                        ),
                    )
            except (ArtifactResolutionError, QueryCancelledError):
                raise
            except Exception as error:
                raise ArtifactResolutionError(
                    f"failed to resolve release target {target.id!r} variant {variant.id!r} from "
                    f"{source_label!r}: "
                    f"{type(error).__name__}: {error}"
                ) from error

            # The exact inodes verified in scratch were moved into place and the receipt committed
            # last. Rehashing them immediately would add another full read without increasing
            # trust.
            return ResolvedReleaseTarget(
                target,
                variant,
                root,
                MappingProxyType(installed),
                catalog.chowder_version,
            )


def resolve_release_target(
    target_id: str,
    *,
    variant_id: str = "default",
    local_files_only: bool = False,
    progress: ArtifactResolutionProgress | None = None,
    hf_token: str | bool | None = None,
) -> ResolvedReleaseTarget:
    """Return a complete verified install, downloading its semantic release files on a miss."""

    with _cache_gate.resolution():
        return _resolve_release_target(
            target_id,
            variant_id=variant_id,
            local_files_only=local_files_only,
            progress=progress,
            hf_token=hf_token,
        )


def resolve_release_file(
    target_id: str,
    *,
    variant_id: str = "default",
    role: str | None = None,
    local_files_only: bool = False,
    progress: ArtifactResolutionProgress | None = None,
    hf_token: str | bool | None = None,
) -> Path:
    """Verified path boundary for native consumers, including the tokenizer bridge."""
    return resolve_release_resource(
        target_id,
        variant_id=variant_id,
        role=role,
        local_files_only=local_files_only,
        progress=progress,
        hf_token=hf_token,
    ).path


def resolve_release_resource(
    target_id: str,
    *,
    variant_id: str = "default",
    role: str | None = None,
    local_files_only: bool = False,
    progress: ArtifactResolutionProgress | None = None,
    hf_token: str | bool | None = None,
) -> ResolvedArtifact:
    """Resolve one single-file target, optionally selecting its unique file by role.

    ``variant_id`` matches :func:`resolve_release_target`: models carry one unqualified variant,
    while platform-selected native runtimes name theirs, and a single-file target of either shape
    should be reachable through this convenience.
    """

    resolved = resolve_release_target(
        target_id,
        variant_id=variant_id,
        local_files_only=local_files_only,
        progress=progress,
        hf_token=hf_token,
    )
    try:
        return resolved.resource(role)
    except RuntimeError as error:
        raise ArtifactResolutionError(
            f"cannot select file role {role!r} from release target {target_id!r} "
            f"variant {variant_id!r}: {type(error).__name__}: {error}"
        ) from error


def peek_cached_release_resource(target_id: str, *, role: str | None = None) -> ResolvedArtifact:
    """Retain catalog coordinates for a receipt-only configuration placeholder.

    This is only for import-time configuration placeholders, without hashing or source access.
    Execution must use verified resolution, not this receipt-only lookup.
    """

    with _cache_gate.resolution():
        try:
            catalog = release_catalog()
            target = catalog.target(target_id)
            variant = catalog.variant(target_id)
        except ArtifactResolutionError:
            raise
        except Exception as error:
            raise ArtifactResolutionError(
                f"cannot inspect cached release target {target_id!r}: "
                f"{type(error).__name__}: {error}"
            ) from error
        root = _install_root(catalog, target, variant)
        paths = _receipt_install_paths(root, catalog, target, variant)
        if paths is None:
            raise ArtifactResolutionError(
                f"release target {target.id!r} is not in the receipt-committed local cache"
            )
        try:
            return ResolvedReleaseTarget(
                target, variant, root, paths, catalog.chowder_version
            ).resource(role)
        except RuntimeError as error:
            raise ArtifactResolutionError(str(error)) from error


def clear_release_artifact_cache() -> tuple[int, list[str]]:
    """Clear the release cache after all in-process resolutions leave their critical section."""

    with _cache_gate.maintenance():
        return clear_tree(release_artifact_cache_root())


__all__ = [
    "ARTIFACT_BUCKET_ID",
    "ARTIFACT_SOURCE_ENV_VAR",
    "CATALOG_RESOURCE",
    "DEFAULT_ARTIFACT_SOURCE",
    "BucketFileSource",
    "HfModelFileSource",
    "PackagedFileSource",
    "ReleaseCatalog",
    "ReleaseFile",
    "ReleaseFileSource",
    "ReleaseTarget",
    "ReleaseVariant",
    "ResolvedReleaseTarget",
    "clear_release_artifact_cache",
    "configured_artifact_source",
    "current_host_selectors",
    "download_release_files",
    "parse_release_catalog",
    "peek_cached_release_resource",
    "release_artifact_cache_root",
    "release_catalog",
    "release_catalog_bytes",
    "resolve_release_file",
    "resolve_release_resource",
    "resolve_release_target",
    "validate_release_compatibility",
]
