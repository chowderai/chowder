"""Greedy tree shrinking: repeatedly take the first strictly smaller variant that still
reproduces the finding, until none does (or the attempt budget runs out)."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import fields, is_dataclass, replace

from tests.sql_fuzz.sqlast import (
    Agg,
    ArrayLit,
    Bin,
    Case,
    Cast,
    Col,
    Derived,
    Exists,
    Field,
    Func,
    Index,
    InList,
    InSub,
    Join,
    Like,
    Lit,
    MapLit,
    Order,
    Scalar,
    Select,
    SetOp,
    Table,
    TryCast,
    Un,
    Win,
    With,
    size,
    walk,
)

_EXPR_TYPES = (
    Col,
    Field,
    Lit,
    Bin,
    Un,
    Func,
    Cast,
    TryCast,
    ArrayLit,
    MapLit,
    Index,
    Case,
    InList,
    Like,
    Agg,
    Win,
    Scalar,
    Exists,
    InSub,
)


def _local(node: object) -> Iterator[object]:
    """Variants of ``node`` itself (not its children)."""
    if isinstance(node, Select):
        if node.where is not None:
            yield replace(node, where=None)
        if node.having is not None:
            yield replace(node, having=None)
        if node.qualify is not None:
            yield replace(node, qualify=None)
        if node.limit is not None:
            yield replace(node, limit=None)
        if node.order_by:
            yield replace(node, order_by=(), limit=None)
        if node.group_by:
            yield replace(node, group_by=())
        if node.distinct:
            yield replace(node, distinct=False)
        if isinstance(node.where, Bin) and node.where.op in ("AND", "OR"):
            yield replace(node, where=node.where.left)
            yield replace(node, where=node.where.right)
        for i, item in enumerate(node.items):
            if item.alias is not None:
                yield replace(
                    node, items=(*node.items[:i], replace(item, alias=None), *node.items[i + 1 :])
                )
    if isinstance(node, SetOp):
        yield node.left
        yield node.right
        if node.order_by or node.limit is not None:
            yield replace(node, order_by=(), limit=None)
    if isinstance(node, With):
        yield replace(node, ctes=())
    if isinstance(node, Join):
        yield node.left
        yield node.right
    if (
        isinstance(node, Derived)
        and isinstance(node.query, Select)
        and node.query.from_ is not None
    ):
        yield node.query.from_
    if isinstance(node, _EXPR_TYPES):
        for f in fields(node):
            child = getattr(node, f.name)
            if isinstance(child, _EXPR_TYPES):
                yield child
            if isinstance(child, tuple):
                for c in child:
                    if isinstance(c, _EXPR_TYPES):
                        yield c
        if isinstance(node, Agg):
            if node.filter is not None:
                yield replace(node, filter=None)
            if node.order is not None:
                yield replace(node, order=None)
        if not isinstance(node, (Col, Lit)):
            yield Lit(1)
            yield Lit(True)
    if isinstance(node, Table) and node.alias is not None:
        yield replace(node, alias=None)
    if isinstance(node, Order) and not isinstance(node.key, int):
        yield replace(node, key=1)


def reductions(node: object) -> Iterator[object]:
    yield from _local(node)
    if not is_dataclass(node):
        return
    for f in fields(node):
        value = getattr(node, f.name)
        if isinstance(value, tuple):
            min_len = 1 if f.name == "items" else 0
            for i in range(len(value)):
                if len(value) > min_len:
                    yield replace(node, **{f.name: value[:i] + value[i + 1 :]})
            for i, element in enumerate(value):
                if isinstance(element, tuple):  # a CTE (name, query) pair
                    for r in reductions(element[1]):
                        yield replace(
                            node, **{f.name: (*value[:i], (element[0], r), *value[i + 1 :])}
                        )
                    continue
                for r in reductions(element):
                    yield replace(node, **{f.name: (*value[:i], r, *value[i + 1 :])})
        elif is_dataclass(value):
            for r in reductions(value):
                yield replace(node, **{f.name: r})


def _limits_are_total(node: object) -> bool:
    """The fuzzer conservatively requires ORDER BY to cover every output column under LIMIT; a
    reduction
    that drops an order key under a LIMIT would turn a real finding into a tie-breaking one."""
    for n in walk(node):
        if isinstance(n, (Select, SetOp)) and n.limit is not None:
            width = len(n.left.items) if isinstance(n, SetOp) else len(n.items)
            keys = {o.key for o in n.order_by if isinstance(o.key, int)}
            if not all(i + 1 in keys for i in range(width)):
                return False
    return True


def shrink(node: object, still_fails: Callable[[object], bool], budget: int = 600) -> object:
    attempts = 0
    progress = True
    while progress and attempts < budget:
        progress = False
        current = size(node)
        for candidate in reductions(node):
            if size(candidate) >= current or not _limits_are_total(candidate):
                continue
            attempts += 1
            if still_fails(candidate):
                node = candidate
                progress = True
                break
            if attempts >= budget:
                break
    return node
