"""Resolve a HuggingFace *dataset* URI (``hf://datasets/<repo>[/<split>]``) to its parquet shards —
the tabular peer of ``_hf_blobs`` (the document source). We call HF's **parquet API**, which
normalizes split detection across every repo layout (directory-per-split, filename-prefix, README
``configs:``, loading scripts …). The API's per-shard URLs are then **pinned** to their canonical
``resolve/<commit sha>/…`` targets (:func:`_pin_shard_urls`) so the data plane never re-walks HF's
redirector alias on every range GET.

When the Hub declines to serve the parquet API for a repo (a private dataset outside PRO and
Enterprise accounts, or one with the viewer disabled), the repo's own parquet files are mapped to
splits by HF's published data-files rules instead (:func:`_repo_parquet_index`). See
``python/chowder/engine/_hf_datasets.py``.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Callable
    from email.message import Message

_HF = "https://huggingface.co"
_HF_HOST = urllib.parse.urlsplit(_HF).netloc
_DATASETS_PREFIX = "hf://datasets/"
# Ten attempts address sustained flakiness: the July 2026 measurement was 65%
# failures/request (~1.3% exhaust all ten if failures are independent). Backoff
# starts at 0.25 s, doubles to a 2 s cap, and totals 13.75 s of sleep across nine
# retries to outlast bursts; each request also has its own 10 s timeout.
_META_ATTEMPTS = 10
_META_WAIT_CAP_S = 2.0
_META_TIMEOUT_S = 10
_REDIRECT_CODES = (301, 302, 303, 307, 308)


class HfDatasetError(ValueError):
    """A ``hf://`` dataset URI that can't be resolved to a single tabular table — a missing/private
    repo, an ambiguous config/split, or no parquet. Surfaced as a clear SQL error."""


class _ParquetApiUnsupported(Exception):
    """The Hub declined the parquet API for this repo (``400`` ``Not supported: …``): a private
    dataset outside PRO and Enterprise accounts, or one whose viewer is disabled. Deterministic,
    unlike HF's transient 400s, so it bypasses :func:`_retry_meta` and selects the repo-file
    resolver."""


def is_hf_dataset_uri(name: str) -> bool:
    """Whether ``name`` is a ``hf://datasets/<repo>…`` *tabular* reference (a whole dataset/split),
    NOT a file for a dedicated source reader. A **bare repo or split** (no extension) is tabular
    (→ the HF datasets-server parquet API → a native parquet ``ListingTable``); a **trailing file**
    whose extension a reader owns is NOT — ``.parquet`` → read_parquet, ``.csv`` → read_csv,
    ``.json``/``.jsonl`` → read_json, ``.pdf`` → read_documents, ``.txt``/``.log`` → read_text,
    image/video/audio → their sources — so it routes to that reader instead of the dataset API.
    (Keyed off the same ``_source_kinds`` extension map those readers use, so a new reader kind is
    excluded here the day it registers — no list to rot.)

    Note ``.parquet`` is reader-owned (read_parquet reads the file): a whole PARQUET DATASET
    is still reachable via the bare ``hf://datasets/<repo>[/<split>]`` form (no ext → tabular);
    an explicit ``…/*.parquet`` glob reads those shards directly, the more literal read.
    """
    if not name.startswith(_DATASETS_PREFIX):
        return False
    from chowder.arrow._source_kinds import EXTS_BY_KIND

    reader_owned = frozenset().union(*EXTS_BY_KIND.values())
    tail = name.rsplit("/", 1)[-1].lower()
    ext = tail.rsplit(".", 1)[-1] if "." in tail else ""
    return ext not in reader_owned


def _hf_token() -> str | None:
    from huggingface_hub import get_token

    return get_token()


def _request(url: str, token: str | None, method: str = "GET") -> urllib.request.Request:
    req = urllib.request.Request(url, method=method)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    return req


def _retry_meta[T](fn: Callable[[], T]) -> T:
    """Run one idempotent plan-time HF **metadata** request with a short bounded retry. On HF's
    ``/api/**`` routes a 400 can be TRANSIENT (spurious frontend flake — see the "Shard-URL
    pinning" section of ``hf-tabular-datasets.md``), so only the deterministic auth/existence
    codes (401/403/404) fail fast; everything else retries. The data plane is untouched —
    object_store keeps 400-is-fatal."""
    for attempt in range(_META_ATTEMPTS - 1):
        try:
            return fn()
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise
        except urllib.error.URLError:
            pass
        time.sleep(min(0.25 * 2**attempt, _META_WAIT_CAP_S))
    return fn()


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Surface a redirect as its ``HTTPError`` (carrying ``Location``) instead of following it —
    shard pinning wants the redirect TARGET, not the target's body."""

    def redirect_request(self, *args: object, **kwargs: object) -> None:
        return None


_NO_REDIRECT = urllib.request.build_opener(_NoRedirect)


def _probe(url: str, token: str | None) -> tuple[int, Message] | None:
    """ONE retried non-following HEAD → ``(status, headers)``, or ``None`` when the request still
    fails after :func:`_retry_meta`'s budget (the caller degrades)."""

    def once() -> tuple[int, Message]:
        req = _request(url, token, method="HEAD")
        try:
            with _NO_REDIRECT.open(req, timeout=_META_TIMEOUT_S) as r:
                return r.status, r.headers
        except urllib.error.HTTPError as e:
            if e.code in _REDIRECT_CODES:
                code, headers = e.code, e.headers
                e.close()
                return code, headers
            raise

    try:
        return _retry_meta(once)
    except urllib.error.URLError:
        return None


def _redirect_target(url: str, token: str | None) -> str | None:
    """The absolute redirect target of ``url``, or ``None`` (not a redirect, or unresolvable)."""
    probe = _probe(url, token)
    if probe is None or probe[0] not in _REDIRECT_CODES:
        return None
    loc = probe[1].get("Location")
    return urllib.parse.urljoin(url, loc) if loc else None


def _repo_commit(resolve_url: str, token: str | None) -> str | None:
    """The convert branch's commit sha (``X-Repo-Commit``) from ONE probe of a stable ``resolve/``
    URL — ``None`` if unavailable (the caller degrades to the unpinned URLs)."""
    probe = _probe(resolve_url, token)
    return probe[1].get("X-Repo-Commit") if probe else None


def _sub_revision(target: str, sha: str) -> str | None:
    """``…/resolve/<revision>/…`` with the revision segment swapped for ``sha`` — ``None`` when
    ``target`` isn't a same-host resolve URL (unexpected shape → the caller degrades). The swap
    is what makes pinning possible at all: the branch form (``refs%2Fconvert%2Fparquet``) cannot
    ride through object_store, whose URL→Path round-trip percent-DECODES ``%2F`` into a real
    separator (breaking the URL); a hex sha has nothing to decode."""
    parts = urllib.parse.urlsplit(target)
    if parts.netloc != _HF_HOST:
        return None  # cross-host target (e.g. a signed CDN URL) — expiring, never registered
    segs = parts.path.split("/")
    try:
        rev = segs.index("resolve") + 1
    except ValueError:
        return None
    if rev >= len(segs):
        return None
    segs[rev] = sha
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, "/".join(segs), "", ""))


def _pin_shard_urls(urls: list[str], token: str | None) -> list[str]:
    """Rewrite the parquet API's per-shard **redirector** URLs
    (``/api/datasets/<repo>/parquet/<config>/<split>/<n>.parquet``) to their stable, immutable
    ``resolve/<commit sha>/<physical path>`` targets — one non-following HEAD per shard
    (parallel, retried) + one sha probe, at plan time, so the data plane's many range GETs never
    re-walk the redirector hop (HF's least reliable route class — see the "Shard-URL pinning"
    section of ``hf-tabular-datasets.md``). The sha also freezes the shard set: a mid-session
    re-conversion can't yank files out from under a registered table.

    ATOMIC: pinning is all-or-nothing. Any shard that fails to resolve (or resolves to a
    surprise — cross-host target, no ``resolve/<rev>`` shape, missing sha) degrades the WHOLE
    table back to the redirector URLs — never a mix, which could tear one table across two
    dataset revisions. A degraded resolve is not session-cached (``_register_hf_tabular`` checks
    :func:`is_pinned`), so the next query on the URI re-attempts the pinning."""
    with ThreadPoolExecutor(max_workers=min(32, len(urls))) as pool:
        targets = list(pool.map(lambda u: _redirect_target(u, token), urls))
    resolved = [t for t in targets if t is not None]
    if len(resolved) != len(urls):
        return urls  # ≥1 unresolved shard → degrade the whole table (atomic)
    sha = _repo_commit(resolved[0], token)
    if sha is None:
        return urls
    pinned: list[str] = []
    for target in resolved:
        sub = _sub_revision(target, sha)
        if sub is None:
            return urls  # a surprise target shape → same atomic degrade
        pinned.append(sub)
    return pinned


def is_pinned(urls: list[str]) -> bool:
    """Whether a resolve produced fully PINNED shard URLs (no ``/api/`` redirector).
    ``_register_hf_tabular`` session-caches only a pinned registration, so a degraded one (an HF
    flake at plan time) is re-attempted on the next query instead of frozen for the session."""
    return not any(u.startswith(f"{_HF}/api/") for u in urls)


def parse_hf_dataset_uri(uri: str) -> tuple[str, list[str]]:
    """``hf://datasets/<org>/<repo>[/<subset>][/<split>]`` → ``(repo, trailing)``. ``repo`` is the
    first two path segments (``org/name``); ``trailing`` is the 0–2 remaining segments selecting the
    **subset** (a.k.a. config — HF's `datasets` term; the viewer calls it a subset) and/or split. A
    SINGLE trailing segment is subset-or-split — which one can't be told from the path alone (needs
    the dataset's subset list), so that's resolved in :func:`_resolve_subset_split`."""
    rest = uri[len(_DATASETS_PREFIX) :].strip("/")
    parts = [p for p in rest.split("/") if p]
    if len(parts) < 2:
        raise HfDatasetError(f"hf:// dataset URI {uri!r} needs at least <org>/<repo>")
    trailing = parts[2:]
    if len(trailing) > 2:
        raise HfDatasetError(
            f"hf:// dataset URI {uri!r}: too many segments after <org>/<repo> "
            f"(expected <repo>[/<subset>]/<split>)"
        )
    return f"{parts[0]}/{parts[1]}", trailing


def _parquet_index(repo: str, token: str | None) -> dict[str, dict[str, list[str]]]:
    """HF parquet API → ``{config: {split: [shard_url, …]}}`` — HF's normalized view, independent of
    the source repo's layout."""

    def once() -> dict[str, dict[str, list[str]]]:
        req = _request(f"{_HF}/api/datasets/{repo}/parquet", token)
        try:
            with urllib.request.urlopen(req, timeout=_META_TIMEOUT_S) as r:
                return cast("dict[str, dict[str, list[str]]]", json.load(r))
        except urllib.error.HTTPError as e:
            message = _hub_error(e) if e.code == 400 else ""
            if message.startswith("Not supported"):
                raise _ParquetApiUnsupported(message) from e
            raise

    try:
        return _retry_meta(once)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403, 404):
            raise HfDatasetError(
                f"hf:// dataset {repo!r}: no readable parquet (not found, not viewable, or private "
                f"without auth). Set HF_TOKEN or run `hf auth login` for private datasets."
            ) from e
        raise HfDatasetError(f"hf:// dataset {repo!r}: parquet API failed ({e})") from e


def _hub_error(e: urllib.error.HTTPError) -> str:
    """The Hub's ``{"error": "…"}`` message from an error response (reads its body), or ``""``."""
    try:
        message = json.loads(e.read()).get("error", "")
    except (ValueError, AttributeError, OSError):
        return ""
    return message if isinstance(message, str) else ""


# HF's published data-files rules (hub docs "Manual Configuration" and "File names and splits";
# `datasets.data_files`), applied when the parquet API is unavailable. A README `configs:` block
# names each subset's files by split; without one, sharded `data/<split>-NNNNN-of-NNNNN` names, then
# split keywords in directory and file names, then "everything is train" decide.
_SPLIT_KEYWORDS = {
    "train": ("train", "training"),
    "validation": ("validation", "valid", "dev", "val"),
    "test": ("test", "testing", "eval", "evaluation"),
}
_SEP = "-._ 0-9"
_KEYWORD_IN_DIR = ("**/{k}/**", "**/{k}[{s}]*/**", "**/*[{s}]{k}/**", "**/*[{s}]{k}[{s}]*/**")
_KEYWORD_IN_FILE = ("**/{k}[{s}]*", "**/*[{s}]{k}[{s}]*")
_SHARDED = re.compile(r"data/(?P<split>[^/]+)-[0-9]{5}-of-[0-9]{5}[^/]*\.[^/]*")
_SPLIT_NAME = re.compile(r"\w+(\.\w+)*")


def _glob_regex(pattern: str) -> re.Pattern[str]:
    """A repo-relative glob as a full-match regex, with HF's (``glob``) semantics: ``*`` and ``?``
    stay within one path segment, ``**`` is any number of whole segments, ``[...]`` is a class."""
    out: list[str] = []
    segments = pattern.split("/")
    for n, segment in enumerate(segments):
        last = n == len(segments) - 1
        if segment == "**":
            out.append("(?:[^/]+/)*[^/]+" if last else "(?:[^/]+/)*")
            continue
        i = 0
        while i < len(segment):
            c = segment[i]
            if c == "*":
                out.append("[^/]*")
            elif c == "?":
                out.append("[^/]")
            elif c == "[" and "]" in segment[i + 2 :]:
                end = segment.index("]", i + 2)
                body = segment[i + 1 : end]
                out.append("[" + ("^" + body[1:] if body.startswith("!") else body) + "]")
                i = end
            else:
                out.append(re.escape(c))
            i += 1
        if not last:
            out.append("/")
    return re.compile("".join(out))


def _unrequested(path: str, pattern: str) -> bool:
    """HF's default exclusions: a hidden part (``.x``, file or directory) or a special directory
    (``__x``) is skipped unless the pattern names as many of them as the path has."""

    def hidden(parts: list[str]) -> int:
        return sum(p.startswith(".") and set(p) != {"."} for p in parts)

    def special(parts: list[str]) -> int:
        return sum(p.startswith("__") for p in parts[:-1])

    path_parts, pattern_parts = path.split("/"), pattern.split("/")
    return hidden(path_parts) != hidden(pattern_parts) or special(path_parts) != special(
        pattern_parts
    )


def _matching(files: list[str], patterns: list[str], base: str = "") -> list[str]:
    """The ``files`` any of ``patterns`` (relative to ``base``) selects, by HF's resolver rules."""
    full = [base + p.lstrip("/") for p in patterns]
    regexes = [_glob_regex(p) for p in full]
    return [
        f
        for f in files
        if any(
            r.fullmatch(f) and not _unrequested(f, p) for r, p in zip(regexes, full, strict=True)
        )
    ]


def _default_splits(files: list[str], base: str = "") -> dict[str, list[str]]:
    """HF's default split assignment over ``files`` (repo-relative), optionally under ``base``."""
    sharded: dict[str, list[str]] = {}
    for f in files:
        m = _SHARDED.fullmatch(f[len(base) :]) if f.startswith(base) else None
        if m and not _unrequested(f, f"{base}data/*"):
            sharded.setdefault(m["split"], []).append(f)
    if sharded:
        bad = [s for s in sharded if not _SPLIT_NAME.fullmatch(s)]
        if bad:
            raise HfDatasetError(f"split names must be word characters, got {bad}")
        known = [s for s in _SPLIT_KEYWORDS if s in sharded]
        return {s: sharded[s] for s in known + sorted(set(sharded) - set(known))}
    for templates in (_KEYWORD_IN_DIR, _KEYWORD_IN_FILE):
        splits = {}
        for split, keywords in _SPLIT_KEYWORDS.items():
            patterns = [t.format(k=k, s=_SEP) for k in keywords for t in templates]
            if matched := _matching(files, patterns, base):
                splits[split] = matched
        if splits:
            return splits
    return {"train": _matching(files, ["**"], base)}


def _card_splits(data_files: object) -> dict[str, list[str]]:
    """A README config's ``data_files`` as ``{split: [pattern, …]}`` (bare ones are ``train``)."""
    if isinstance(data_files, str):
        return {"train": [data_files]}
    if isinstance(data_files, dict):
        return {str(k): v if isinstance(v, list) else [v] for k, v in data_files.items()}
    if isinstance(data_files, list) and all(isinstance(d, dict) for d in data_files):
        return {
            str(d["split"]): d["path"] if isinstance(d["path"], list) else [d["path"]]
            for d in data_files
        }
    if isinstance(data_files, list):
        return {"train": [str(p) for p in data_files]}
    raise HfDatasetError(f"unreadable data_files in the dataset card: {data_files!r}")


def _repo_parquet_index(repo: str, token: str | None) -> dict[str, dict[str, list[str]]]:
    """The repo's own parquet files as ``{config: {split: [url, …]}}``, by HF's published
    data-files rules — the same shape as :func:`_parquet_index`. One metadata request (the repo's
    file list, README card and commit sha); the URLs are already ``resolve/<commit sha>/…``, so
    they need no pinning."""

    def once() -> dict[str, object]:
        req = _request(f"{_HF}/api/datasets/{repo}", token)
        with urllib.request.urlopen(req, timeout=_META_TIMEOUT_S) as r:
            return cast("dict[str, object]", json.load(r))

    info = _retry_meta(once)
    sha = cast("str", info["sha"])
    files = [
        f
        for s in cast("list[dict[str, str]]", info.get("siblings") or [])
        if (f := s["rfilename"]).endswith(".parquet")
    ]
    card = cast("dict[str, object]", info.get("cardData") or {})
    configs = cast("list[dict[str, object]]", card.get("configs") or [])
    index: dict[str, dict[str, list[str]]] = {}
    for config in configs or [{"config_name": "default"}]:
        base = str(config.get("data_dir", "")).strip("/")
        base = f"{base}/" if base else ""
        if "data_files" in config:
            splits = {
                split: _matching(files, patterns, base)
                for split, patterns in _card_splits(config["data_files"]).items()
            }
        else:
            splits = _default_splits(files, base)
        index[str(config["config_name"])] = {
            split: [f"{_HF}/datasets/{repo}/resolve/{sha}/{urllib.parse.quote(f)}" for f in names]
            for split, names in splits.items()
            if names
        }
    if not any(index.values()):
        raise HfDatasetError(
            f"hf:// dataset {repo!r}: the Hub serves no parquet conversion for this repo and its "
            f"files hold no parquet that its configuration selects; read its files directly, "
            f"e.g. read_csv('hf://datasets/{repo}/<path>')"
        )
    return index


def _pick_config(index: dict[str, dict[str, list[str]]], config: str | None, repo: str) -> str:
    """Pick the subset (a.k.a. config). Explicit wins (or errors); a sole subset is implicit; a
    multi-subset repo falls back to one literally named ``default`` (the author's explicit canonical
    choice), else raises listing the subsets."""
    configs = list(index)
    if config is not None:
        if config not in index:
            raise HfDatasetError(f"hf:// dataset {repo!r}: subset {config!r} not in {configs}")
        return config
    if not configs:
        raise HfDatasetError(f"hf:// dataset {repo!r} has no subsets with readable parquet")
    if len(configs) == 1:
        return configs[0]
    if "default" in index:
        return "default"
    raise HfDatasetError(
        f"hf:// dataset {repo!r} has multiple subsets {configs}; specify one, e.g. "
        f"hf://datasets/{repo}/{configs[0]}/<split>"
    )


def _resolve_subset_split(
    index: dict[str, dict[str, list[str]]], trailing: list[str], repo: str
) -> tuple[str, str]:
    """Map the 0–2 trailing URI segments to a concrete ``(subset, split)`` against the parquet
    index. Two segments are an explicit ``<subset>/<split>``; none defaults both. ONE segment is
    a **subset** if the dataset has one by that name (then its split is resolved — sole, or raise),
    else a **split** of the sole/``default`` subset — so ``glue/mrpc`` selects the ``mrpc`` subset
    while ``boolq/train`` selects the ``train`` split. (A name that is both a subset and a split
    resolves as the subset — the higher-level dimension.)"""
    if len(trailing) == 2:
        subset, split = trailing
        subset = _pick_config(index, subset, repo)
        return subset, _pick_split(index[subset], split, repo)
    if not trailing:
        subset = _pick_config(index, None, repo)
        return subset, _pick_split(index[subset], None, repo)
    (seg,) = trailing
    if seg in index:
        return seg, _pick_split(index[seg], None, repo)
    subset = _pick_config(index, None, repo)
    return subset, _pick_split(index[subset], seg, repo)


def _pick_split(splits: dict[str, list[str]], split: str | None, repo: str) -> str:
    names = list(splits)
    if split is not None:
        if split not in splits:
            raise HfDatasetError(f"hf:// dataset {repo!r}: split {split!r} not in {names}")
        return split
    if not names:
        raise HfDatasetError(f"hf:// dataset {repo!r}: selected subset has no splits")
    if len(names) == 1:
        return names[0]
    # Require an explicit split when several exist: train is not an author-designated
    # default, and selecting it silently would hide part of the dataset.
    raise HfDatasetError(
        f"hf:// dataset {repo!r} has multiple splits {names}; specify one explicitly, e.g. "
        f"hf://datasets/{repo}/{names[0]} (no split is defaulted — `train` would silently hide the "
        f"other splits)."
    )


def resolve_hf_dataset(uri: str) -> tuple[list[str], str | None]:
    """Resolve a ``hf://`` dataset URI to ``(parquet shard https URLs, token)`` — a pure METADATA
    call (the HF parquet API, non-following shard HEAD requests and a commit probe;
    :func:`_pin_shard_urls`). The schema
    **and** data are read by DataFusion through object_store over these URLs (arrow-native,
    footer-inferred schema), so the resolver never fetches Parquet payload bytes itself — keeping
    the tabular path
    on the same object_store reader as s3/gs/az.
    The token is the ``HF_TOKEN`` / ``hf auth login`` value (``None`` if anonymous); it rides as a
    bearer header on those reads — required for private, harmless on public. Subset/split policy:
    :func:`_resolve_subset_split` (→ :func:`_pick_config` / :func:`_pick_split`)."""
    repo, trailing = parse_hf_dataset_uri(uri)
    token = _hf_token()
    try:
        index, converted = _parquet_index(repo, token), True
    except _ParquetApiUnsupported:
        index, converted = _repo_parquet_index(repo, token), False
    subset, split = _resolve_subset_split(index, trailing, repo)
    urls = index[subset][split]
    if not urls:
        raise HfDatasetError(
            f"hf:// dataset {repo!r} subset {subset!r} split {split!r} has no parquet shards"
        )
    return (_pin_shard_urls(urls, token) if converted else urls), token
