"""The AI function registry (``chowder.engine._ai_functions``) — the static SQL surface and the
boundary where the Engine's runtime wiring is checked.

The split under test: the registry declares route NAMES, the Engine binds each route's in-flight
window (it is the backend's own concurrency, which only the model host knows). Nothing in between
may invent a number — a plausible-looking default is unreachable while every route happens to be
wired and silently backstops the first one that isn't.
"""

from __future__ import annotations

from pathlib import Path

import chowder  # noqa: F401 — imported for its side effect of loading chowder._native
import pytest
from chowder._native import ChowderSession, ResultCache
from chowder.engine._ai_functions import embed_function, infer_function


def test_registry_declares_routes_unwired() -> None:
    # The static registry owns names + SQL types, never host numbers. If a default creeps back onto
    # AiRoute.concurrency this fails here rather than silently shipping a guessed number.
    for fn in (embed_function(), infer_function()):
        assert fn.routes, f"{fn.name} declares no routes"
        for route in fn.routes:
            assert route.concurrency is None, (
                f"{fn.name}/{route.name} carries a window in the STATIC registry; the window "
                "is the backend's own concurrency and only the Engine can bind it"
            )
            assert route.pin is None, f"{fn.name}/{route.name} carries a pin statically"


@pytest.mark.parametrize("fn_factory", [embed_function, infer_function])
def test_unwired_route_is_rejected_at_the_session_boundary(
    fn_factory: object, tmp_path: Path
) -> None:
    # Handing the session a route the Engine forgot to wire must fail LOUDLY, naming the function
    # and the route — not fall back to a default window matching no server config. This is the
    # Python peer of ai_rules.rs::window_for's refusal to invent a second default.
    fn = fn_factory()  # type: ignore[operator]
    with pytest.raises(ValueError, match=r"has no concurrency") as excinfo:
        ChowderSession(
            source_registry=None,
            ai_functions=[fn],
            budget_factory=None,
            result_cache=ResultCache(tmp_path, None),
        )
    message = str(excinfo.value)
    assert fn.name in message, "the error must name the function"
    assert fn.routes[0].name in message, "the error must name the offending route"


def test_wired_route_fails_on_registry_drift() -> None:
    # Wiring a name the registry doesn't declare is the mirror-image bug (the Engine wires a route
    # that was renamed away), and must not silently no-op.
    with pytest.raises(ValueError, match=r"no route 'nope'"):
        embed_function().wired_route("nope", concurrency=4)
