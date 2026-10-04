"""
Planner value objects: ColumnBinding, QueryClause and QueryStage, with their prompt renderers.

Used by ``decomposition`` (QueryClause), ``query_plan`` and ``planner``.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ColumnBinding:
    """
    Authoritative schema/derivation binding used by the complex-query planner.

    A small local LLM can understand the user's intent but still attach a
    correct column name to the wrong table alias.  These bindings remove that
    ambiguity before A5 SQL generation.
    """

    logical_name: str
    source: str
    rule: str = "direct"

    def to_prompt(self) -> str:
        if self.rule == "direct":
            return f"{self.logical_name} -> {self.source}"
        return f"{self.logical_name} -> {self.source} [{self.rule}]"


@dataclass(frozen=True)
class QueryClause:
    """
    One semantic instruction extracted from the user's question before
    table/join planning.

    A clause is not a separate SQL query. All clauses must be merged into one
    final answer. The decomposition exists so a small local model does not
    lose a condition from sentence 1 while trying to satisfy outputs listed
    in sentence 2.
    """

    index: int
    text: str
    roles: tuple[str, ...] = ()
    requested_outputs: tuple[str, ...] = ()
    required_tables: tuple[str, ...] = ()
    sql_operations: tuple[str, ...] = ()

    def to_prompt(self) -> str:
        parts = [
            f"Clause {self.index}: {self.text}",
        ]

        if self.roles:
            parts.append("roles=" + ", ".join(self.roles))

        if self.requested_outputs:
            parts.append("outputs=" + ", ".join(self.requested_outputs))

        if self.required_tables:
            parts.append("tables=" + ", ".join(self.required_tables))

        if self.sql_operations:
            parts.append("SQL=" + "; ".join(self.sql_operations))

        return " | ".join(parts)


@dataclass(frozen=True)
class QueryStage:
    """One ordered reasoning stage for a multi-step SQL query."""

    name: str
    objective: str
    tables: tuple[str, ...] = ()
    operations: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    filters: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
