"""Metadata registry for AI scalar functions recognized by the native planner.

Specs carry SQL types, route pins and slot counts as one object. Native operators and
scalar UDFs execute through ``src/ai/``; there is no Python evaluation callback.
New functions extend this registry, the native compute dispatch and the wire contract.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any


@dataclass(frozen=True)
class AiRoute:
    """One model/backend route available to an AI SQL function.

    ``name`` is a stable planner-facing route id. The router selects it from normalized call
    signals; the remaining fields are runtime wiring. Keeping routes as data makes adding a future
    model choice a registry change plus a routing rule, not another UDF or constructor parameter.
    """

    name: str
    #: Backend concurrency: llama-server parallel slots, or 1 for a serialized session.
    #: None is rejected for local routes; remote capacity is negotiated at execution.
    #: The registry cannot supply a default for the selected model host’s capacity.
    concurrency: int | None = None
    pin: Any = None

    def wired(self, **runtime: Any) -> AiRoute:
        return replace(self, **runtime)


@dataclass(frozen=True)
class AiFunction:
    """AI registration and runtime routing metadata read by Rust through field names.

    Type names use parse_dtype; embed's registration placeholder resolves to the selected
    model's fixed vector width at planning. Routes carry model pins and concurrency;
    dim_resolver supplies embedding width. arg_types describes the arity; accepts_image_arg0
    extends arg 0's types in ai_signature.
    """

    name: str
    #: The base arg list — arg 0 plus the required rest.
    arg_types: tuple[str, ...]
    return_type: str
    #: Arg 0 may also be an ENCODED-IMAGE column (the ``read_images`` ``image``). Adds a
    #: Binary/LargeBinary/BinaryView variant for arg 0.
    accepts_image_arg0: bool = False
    routes: tuple[AiRoute, ...] = ()
    dim_resolver: Any = None

    def wired(self, **runtime: Any) -> AiFunction:
        """This function with its runtime wiring attached — the Engine's one call site for binding
        pins/window/resolver, so the static SQL surface below stays free of host details."""
        return replace(self, **runtime)

    def wired_route(self, name: str, **runtime: Any) -> AiFunction:
        """Return this function with one named route wired, failing on registry drift."""
        found = False
        routes = []
        for route in self.routes:
            if route.name == name:
                found = True
                route = route.wired(**runtime)
            routes.append(route)
        if not found:
            raise ValueError(f"AI function {self.name!r} has no route {name!r}")
        return replace(self, routes=tuple(routes))


def embed_function() -> AiFunction:
    """``embed(value) -> envelope{output: fixed_size_list<float32, N>, …}`` —
    chowder's
    embedding AI function. Returns the uniform AI-function envelope struct per row (see
    :mod:`chowder.ai_envelope`) whose ``output`` is a **fixed-size** float32 vector — the type Lance
    /
    vector indexes / SIMD ops want.

    ``N`` (the model's embedding width) is **config-driven, never hardcoded**: it is resolved at
    PLAN time from the GGUF the chosen model loads (its ``embedding_length``), so the declared width
    always equals the runtime vector width. The ``"envelope:list"`` token here is only the
    registration placeholder — the real ``fixed_size_list<float32, N>`` type is produced by the Rust
    UDF's ``return_field_from_args`` (``session/ai_udf.rs``), which calls the engine's dimension
    resolver. If the width can't be resolved (no GGUF metadata, a remote server that advertised no
    dimension), planning ``embed`` errors clearly — it never falls back to a variable-width
    ``List``.

    Text and image values share the managed Qwen3-VL embedding space.

    Like ``infer`` it is marked AI so the planner can schedule it through the shared
    operators. A SELECT-side projection permits safe LIMIT pushdown; expressions
    using its output in WHERE participate in filter evaluation."""
    return AiFunction(
        name="embed",
        arg_types=("utf8",),
        return_type="envelope:list",
        accepts_image_arg0=True,
        # Route identity preserves the resolved launch plan's concurrency, including overrides.
        routes=(AiRoute("embed"),),
    )


def infer_function() -> AiFunction:
    """``infer(document, question, output_schema) -> envelope{…}``.

    The third argument is a canonical Chowder SQL output type such as ``BOOLEAN``, ``VARCHAR``,
    ``ARRAY<T>``, or ``STRUCT<field T, ...>``. The planner routes Boolean text output to the
    specialized classifier while other constrained output uses the general decoding model. One SQL
    function therefore owns inference semantics while the named routes below remain independently
    configurable execution strategies.

    Structured contracts may contain ``ENUM``, scalar, ``ARRAY<T>``, fixed ``T[N]``, and nested
    ``STRUCT<...>`` types. Their output is enforced by llama.cpp **constrained decoding**: the
    contract compiles to JSON Schema and then to a GBNF grammar. The Boolean route instead returns
    a nullable Arrow Boolean plus confidence.

    The output type is **resolved at PLAN time** from the constant schema arg (the same
    mechanism ``embed`` uses for its ``fixed_size_list<float32, N>`` width): the ``envelope:struct``
    token here is only the registration placeholder — the real contract-specific Arrow type is
    produced by the Rust UDF's ``return_field_from_args`` (``session/ai_udf.rs``).

    In SELECT it rides ``AiProjectExec``; when an output field is used in WHERE it rides the filter
    conveyor, preserving cheap-first ordering and LIMIT early exit. The per-call route/model is
    resolved and pinned once, never per row."""
    return AiFunction(
        name="infer",
        arg_types=("utf8", "utf8", "utf8"),
        return_type="envelope:struct",
        accepts_image_arg0=True,
        routes=(AiRoute("infer:bool"), AiRoute("infer")),
    )
