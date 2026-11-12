"""Small SQL-construction helpers shared by Chowder's Python control plane."""

from __future__ import annotations


def quote_sql_string(value: str) -> str:
    """Return ``value`` as a standard SQL string literal."""
    return "'" + value.replace("'", "''") + "'"


__all__ = ["quote_sql_string"]
