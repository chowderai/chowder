"""Canonical GitHub Release asset adapter."""

from __future__ import annotations

import logging
import urllib.parse
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from chowder.runtime._transfer_progress import TransferProgress
from chowder.runtime.artifact_source._parallel import download_many_parallel
from chowder.runtime.artifact_source._paths import remote_artifact_path
from chowder.runtime.artifact_source._protocol import ArtifactNotFoundError, CancelCheck

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class GitHubReleaseArtifactSource:
    """A GitHub Release whose asset labels preserve Chowder's logical object paths."""

    location: str
    owner: str
    repository: str
    tag: str
    root: str
    token: str | None = field(repr=False, compare=False)
    _client_factory: Callable[[], AbstractContextManager[Any]] = field(repr=False, compare=False)

    @property
    def _api_root(self) -> str:
        owner = urllib.parse.quote(self.owner, safe="")
        repository = urllib.parse.quote(self.repository, safe="")
        return f"https://api.github.com/repos/{owner}/{repository}"

    def _remote_path(self, path: str) -> str:
        return remote_artifact_path(self.root, path)

    def _api_headers(self, *, binary: bool = False) -> dict[str, str]:
        headers = {
            "Accept": "application/octet-stream" if binary else "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    def _release_assets(self, client: Any) -> dict[str, dict[str, Any]]:
        tag = urllib.parse.quote(self.tag, safe="")
        response = client.get(
            f"{self._api_root}/releases/tags/{tag}",
            headers=self._api_headers(),
        )
        response.raise_for_status()
        release_id = response.json()["id"]
        assets: dict[str, dict[str, Any]] = {}
        page = 1
        while True:
            response = client.get(
                f"{self._api_root}/releases/{release_id}/assets",
                headers=self._api_headers(),
                params={"per_page": 100, "page": page},
            )
            response.raise_for_status()
            batch = response.json()
            if not isinstance(batch, list):
                raise RuntimeError("GitHub release assets response was not a list")
            for raw in batch:
                if not isinstance(raw, dict):
                    raise RuntimeError("GitHub release asset metadata was not an object")
                name = raw.get("name")
                label = raw.get("label")
                logical_path = label if isinstance(label, str) and label else name
                if not isinstance(logical_path, str) or not logical_path:
                    raise RuntimeError("GitHub release asset has no usable name or label")
                if logical_path in assets:
                    raise RuntimeError(
                        f"GitHub release has duplicate artifact path {logical_path!r}"
                    )
                assets[logical_path] = raw
            if len(batch) < 100:
                return assets
            page += 1

    def _download_asset(
        self,
        client: Any,
        asset: dict[str, Any],
        destination: Path,
        *,
        advance: Callable[[int], None] | None,
        cancel_check: CancelCheck | None,
    ) -> None:
        url = asset.get("url")
        if not isinstance(url, str) or not url.startswith(f"{self._api_root}/releases/assets/"):
            raise RuntimeError("GitHub release asset has an invalid API URL")
        destination.parent.mkdir(parents=True, exist_ok=True)
        counter = TransferProgress(advance=advance, cancel_check=cancel_check)
        try:
            # httpx strips Authorization when the origin changes, keeping the GitHub token off the
            # signed asset host without a hand-rolled redirect loop.
            with client.stream(
                "GET",
                url,
                headers=self._api_headers(binary=True),
                follow_redirects=True,
            ) as response:
                response.raise_for_status()
                with destination.open("wb") as output:
                    for chunk in response.iter_bytes():
                        if chunk:
                            output.write(chunk)
                            counter.update(len(chunk))
        finally:
            counter.close()

    def download(
        self,
        path: str,
        destination: Path,
        *,
        advance: Callable[[int], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> None:
        self.download_many([(path, destination)], advance=advance, cancel_check=cancel_check)

    def download_many(
        self,
        files: Sequence[tuple[str, Path]],
        *,
        advance: Callable[[int], None] | None = None,
        cancel_check: CancelCheck | None = None,
    ) -> None:
        if not files:
            return
        _log.debug(
            "artifact transport=github-release source=%s files=%d",
            self.location,
            len(files),
        )
        prepared = [(self._remote_path(path), destination) for path, destination in files]
        with self._client_factory() as client:
            try:
                assets = self._release_assets(client)
            except httpx.HTTPStatusError as exc:
                self._raise_if_not_found(
                    exc, f"GitHub release {self.owner}/{self.repository}@{self.tag}"
                )
                raise

            missing = [logical_path for logical_path, _ in prepared if logical_path not in assets]
            if missing:
                raise ArtifactNotFoundError(
                    f"GitHub release {self.owner}/{self.repository}@{self.tag} has no asset(s) "
                    f"labeled or named {', '.join(repr(path) for path in missing)}"
                )

            def download_asset(
                logical_path: str,
                destination: Path,
                child_cancel_check: CancelCheck | None,
            ) -> None:
                try:
                    self._download_asset(
                        client,
                        assets[logical_path],
                        destination,
                        advance=advance,
                        cancel_check=child_cancel_check,
                    )
                except httpx.HTTPStatusError as exc:
                    self._raise_if_not_found(exc, logical_path)
                    raise

            download_many_parallel(prepared, download_asset, cancel_check)

    @staticmethod
    def _raise_if_not_found(exc: httpx.HTTPStatusError, label: str) -> None:
        if exc.response.status_code == 404:
            raise ArtifactNotFoundError(label) from exc
