"""Declared artifact coordinates for presentation, never content or cache identity.

References travel alongside paths. They do not discover artifacts, dereference symlinks, or
consult providers; the resolver that selects a resource owns its reference.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import ClassVar, Literal
from urllib.parse import urlsplit, urlunsplit

from chowder._progress import MetricValue, safe_text
from chowder.runtime.plan import canonical_fingerprint

type ArtifactAction = Literal["Download", "Load", "Verify"]

_PROGRESS_KEY_NAMESPACE = "chowder.artifact.progress"
_PROGRESS_KEY_VERSION = 1


class ArtifactReference(ABC):
    origin: ClassVar[str]

    @property
    @abstractmethod
    def scope(self) -> Literal["file", "group"]: ...

    @abstractmethod
    def canonical_name(self) -> str: ...

    @abstractmethod
    def _coordinates(self) -> tuple[object, ...]: ...

    def progress_key(self) -> str:
        return canonical_fingerprint(
            _PROGRESS_KEY_NAMESPACE,
            _PROGRESS_KEY_VERSION,
            (self.origin, self.scope, self._coordinates()),
        )

    def metrics(self) -> dict[str, MetricValue]:
        return {
            "artifact_name": safe_text(self.canonical_name()),
            "artifact_origin": self.origin,
            "artifact_scope": self.scope,
            "artifact_key": self.progress_key(),
        }


@dataclass(frozen=True, slots=True)
class ReleaseArtifactReference(ArtifactReference):
    origin: ClassVar[str] = "release"
    version: str
    target_id: str
    variant_id: str = "default"
    install_name: str | None = None

    @property
    def scope(self) -> Literal["file", "group"]:
        return "group" if self.install_name is None else "file"

    def canonical_name(self) -> str:
        variant = f"[{self.variant_id}]" if self.variant_id != "default" else ""
        member = f"/{self.install_name}" if self.install_name is not None else ""
        return f"{self.target_id}{variant}{member}"

    def _coordinates(self) -> tuple[object, ...]:
        return self.version, self.target_id, self.variant_id, self.install_name


@dataclass(frozen=True, slots=True)
class LocalArtifactReference(ArtifactReference):
    origin: ClassVar[str] = "local"
    path: Path

    @property
    def scope(self) -> Literal["file", "group"]:
        return "file"

    def canonical_name(self) -> str:
        return self.path.name or "artifact"

    def _coordinates(self) -> tuple[object, ...]:
        return (str(self.path),)

    @classmethod
    def from_path(cls, path: str | Path) -> LocalArtifactReference:
        # Freeze relative paths before the working directory can change, without resolving links.
        return cls(Path(path).expanduser().absolute())


def sanitized_artifact_source(source: str) -> str:
    """Strip URL credentials and signatures before retaining private source coordinates."""
    parsed = urlsplit(source)
    if not parsed.scheme:
        return safe_text(source)
    host = parsed.netloc.rpartition("@")[2]
    return safe_text(urlunsplit((parsed.scheme, host, parsed.path, "", "")))


def artifact_source_label(source: str) -> str:
    """Describe transport context without publishing a local mirror's directory."""
    from fsspec.utils import get_protocol

    if get_protocol(source) == "file":
        return "local mirror"
    return sanitized_artifact_source(source)


@dataclass(frozen=True, slots=True)
class ExternalArtifactReference(ArtifactReference):
    origin: ClassVar[str] = "external"
    filename: str
    source_key: str

    @property
    def scope(self) -> Literal["file", "group"]:
        return "file"

    def canonical_name(self) -> str:
        return self.filename

    def _coordinates(self) -> tuple[object, ...]:
        return self.source_key, self.filename

    @classmethod
    def from_source(cls, source: str, filename: str | None = None) -> ExternalArtifactReference:
        clean = sanitized_artifact_source(source)
        name = PurePosixPath(filename or urlsplit(clean).path).name or "artifact"
        return cls(name, hashlib.sha256(clean.encode()).hexdigest())


@dataclass(frozen=True, slots=True)
class ArtifactGroup(ArtifactReference):
    origin: ClassVar[str] = "composite"
    members: tuple[ArtifactReference, ...]

    def __post_init__(self) -> None:
        if not self.members:
            raise ValueError("an artifact group must contain a resource")

    @property
    def scope(self) -> Literal["file", "group"]:
        return "group"

    def canonical_name(self) -> str:
        return " + ".join(member.canonical_name() for member in self.members)

    def _coordinates(self) -> tuple[object, ...]:
        return tuple(member.progress_key() for member in self.members)


def artifact_group(members: tuple[ArtifactReference, ...]) -> ArtifactReference:
    return members[0] if len(members) == 1 else ArtifactGroup(members)


def artifact_label(action: ArtifactAction, reference: ArtifactReference | str) -> str:
    name = reference.canonical_name() if isinstance(reference, ArtifactReference) else reference
    return safe_text(f"{action} {name}")


@dataclass(frozen=True, slots=True)
class ResolvedArtifact:
    path: Path
    reference: ArtifactReference

    @classmethod
    def local(cls, path: str | Path) -> ResolvedArtifact:
        return cls(Path(path).expanduser(), LocalArtifactReference.from_path(path))
