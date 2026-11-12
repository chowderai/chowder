"""Provider-independent artifact path validation and mapping."""

from __future__ import annotations

import ipaddress
import urllib.parse
from pathlib import Path, PurePosixPath


def contains_fsspec_chain(location: str) -> bool:
    """Return whether ``location`` contains an fsspec ``::`` chain delimiter.

    IPv6 literals may contain the same two characters inside ``[...]``. They are URL authority,
    not fsspec syntax, so only delimiters outside bracketed hosts count as chaining.
    """
    scheme_end = location.find("://")
    authority_start = scheme_end + 3 if scheme_end >= 0 else 0
    authority_end = len(location)
    for separator in "/?#":
        position = location.find(separator, authority_start)
        if position >= 0:
            authority_end = min(authority_end, position)
    bracket_start = location.find("[", authority_start, authority_end)
    bracket_end = location.find("]", bracket_start + 1, authority_end) if bracket_start >= 0 else -1

    index = location.find("::")
    while index >= 0:
        if not (bracket_start < index < bracket_end):
            return True
        index = location.find("::", index + 2)
    return False


def expand_ipv6_literal(location: str, parsed: urllib.parse.SplitResult) -> str:
    """Expand a compressed IPv6 host so fsspec does not interpret ``::`` as chaining."""
    hostname = parsed.hostname
    if hostname is None or "::" not in hostname:
        return location
    address, zone_separator, zone = hostname.partition("%")
    expanded = ipaddress.IPv6Address(address).exploded
    if zone_separator:
        expanded = f"{expanded}%{zone}"
    netloc = f"[{expanded}]"
    if parsed.port is not None:
        netloc = f"{netloc}:{parsed.port}"
    return urllib.parse.urlunsplit(parsed._replace(netloc=netloc))


def relative_artifact_path(path: str) -> PurePosixPath:
    """Return one validated, provider-independent relative artifact path."""
    candidate = PurePosixPath(path)
    if (
        not path
        or not candidate.parts
        or "\\" in path
        or candidate.is_absolute()
        or ".." in candidate.parts
        or candidate.as_posix() != path
    ):
        raise ValueError(f"artifact object path must be canonical and relative, got {path!r}")
    return candidate


def artifact_file_path(root: Path, path: str) -> Path:
    """Map one validated artifact name below a local root."""
    return root.joinpath(*relative_artifact_path(path).parts)


def remote_artifact_path(root: str, path: str) -> str:
    """Map one validated artifact name below a provider's POSIX prefix."""
    relative = relative_artifact_path(path).as_posix()
    return f"{root.rstrip('/')}/{relative}" if root else relative
