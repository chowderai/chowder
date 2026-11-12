"""Query-scoped presentation for model artifact acquisition."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from chowder._progress import (
    NullReporter,
    ProgressRouter,
    ProgressSink,
    _exception_outcome,
    announce_download,
    announce_verification,
    resolve_reporter,
)
from chowder.runtime.artifact_reference import ArtifactReference

_log = logging.getLogger(__name__)

type ProgressTarget = ProgressRouter | ProgressSink | None
_ANNOUNCEMENT: ContextVar[tuple[ProgressTarget, str] | None] = ContextVar(
    "chowder_artifact_download", default=None
)


class _VerificationObserver:
    """Open a verification lazily using the reader's snapshot, without touching the path."""

    def __init__(
        self, stack: contextlib.ExitStack, progress: ArtifactProgress, reference: ArtifactReference
    ) -> None:
        self.stack = stack
        self.progress = progress
        self.reference = reference
        self.advance: Callable[[int], None] | None = None
        self.closed = False

    def begin(self, total: int | None) -> None:
        if not self.closed and self.advance is None:
            self.advance = self.stack.enter_context(
                announce_verification(
                    self.progress.reporter, self.reference, total=total, route=self.progress.route
                )
            )

    def __call__(self, size: int) -> None:
        if self.closed:
            return
        self.begin(None)  # Byte-only callers can still report an honest unknown total.
        if size and self.advance is not None:
            self.advance(size)


@dataclass(frozen=True, slots=True)
class ArtifactProgress:
    """Bind a reporter and route; resolvers supply the actual resource for each operation."""

    reporter: ProgressSink
    route: str | None
    report_verification: bool = True

    @contextlib.contextmanager
    def downloading(
        self,
        reference: ArtifactReference,
        total: int | None,
        *,
        source: str | None = None,
        unit: Literal["byte", "artifact"] = "byte",
    ) -> Iterator[Callable[[int], None] | None]:
        with announce_download(
            self.reporter,
            reference,
            total=total,
            source=source,
            route=self.route,
            unit=unit,
        ) as advance:
            yield advance

    @contextlib.contextmanager
    def verifying(
        self, reference: ArtifactReference, path: Path
    ) -> Iterator[Callable[[int], None] | None]:
        if not self.report_verification or isinstance(self.reporter, NullReporter):
            yield None
            return
        # The reader supplies its snapshot size only on a real hash. Successful memo hits stay
        # silent; failures before a read still need a lifecycle, with an unknown byte total.
        with contextlib.ExitStack() as stack:
            observed = _VerificationObserver(stack, self, reference)
            try:
                yield observed
            except BaseException:
                observed.begin(None)
                raise
            finally:
                observed.closed = True


@contextlib.contextmanager
def announcing_artifact_downloads(progress: ProgressTarget, *, route: str) -> Iterator[None]:
    """Attach an execution-bound reporter and route to artifact resolution in this scope."""

    token = _ANNOUNCEMENT.set((progress, route))
    try:
        yield
    finally:
        _ANNOUNCEMENT.reset(token)


@contextlib.contextmanager
def _planning_reporter(progress: ProgressTarget) -> Iterator[ProgressSink]:
    """Own a phase-only reporter for the exceptional plan-time embed artifact lookup."""

    if not isinstance(progress, ProgressRouter):
        yield resolve_reporter(progress)
        return
    active = progress.reporter_for()
    if active is not None:
        yield active
        return
    if progress.config.mode == "off":
        yield NullReporter()
        return
    try:
        reporter = progress.config.reporter(scope="maintenance")
    except Exception as error:
        _log.warning(
            "planning artifact reporter failed to construct (%r); continuing without telemetry",
            error,
        )
        yield NullReporter()
        return
    try:
        yield reporter
    except BaseException as error:
        status, reason = _exception_outcome(type(error))
        try:
            reporter.close(
                status=status,
                termination_reason=reason,
                error=type(error).__name__,
            )
        except Exception as close_error:
            _log.warning("planning artifact reporter failed to close (%r)", close_error)
        raise
    else:
        try:
            reporter.close()
        except Exception as close_error:
            _log.warning("planning artifact reporter failed to close (%r)", close_error)


@contextlib.contextmanager
def announcing_planning_artifact_downloads(
    progress: ProgressTarget, *, route: str
) -> Iterator[None]:
    """Narrate the model lookup required to establish a fixed output type during planning."""

    with (
        _planning_reporter(progress) as reporter,
        announcing_artifact_downloads(reporter, route=route),
    ):
        yield


def current_artifact_progress(
    *,
    report_verification: bool = True,
) -> ArtifactProgress | None:
    """Build presentation only inside an explicit artifact-announcement scope.

    A disabled or execution-missing reporter still produces an inert adapter so Chowder can
    suppress provider-owned UI without changing acquisition. Router resolution remains checked:
    an unexpected scheduler boundary emits the normal route-gap diagnostic.
    """

    announcement = _ANNOUNCEMENT.get()
    if announcement is None:
        return None
    progress, route = announcement
    return ArtifactProgress(
        resolve_reporter(progress),
        route,
        report_verification,
    )


def current_artifact_route() -> str | None:
    announcement = _ANNOUNCEMENT.get()
    return announcement[1] if announcement is not None else None
