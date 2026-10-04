"""
Schema-driven column-ownership checks and hints (table aliases, FK join
paths, wrong-owner repair). Used by A6 revision prompts, SQL execution
and the executor's deterministic owner repair.
"""

from __future__ import annotations

import re

from app.database.schema_reader import read_database_schema


_SQL_ALIAS_STOP_WORDS = {
    "on",
    "where",
    "group",
    "order",
    "having",
    "limit",
    "join",
    "left",
    "right",
    "inner",
    "outer",
    "cross",
    "union",
    "except",
    "intersect",
    "window",
    "returning",
}


def _extract_base_table_aliases(sql: str) -> dict[str, str]:
    """Return alias -> base-table mappings for simple FROM/JOIN references."""

    aliases: dict[str, str] = {}
    pattern = re.compile(
        r"\b(?:from|join)\s+([a-z_][a-z0-9_]*)"
        r"(?:\s+(?:as\s+)?([a-z_][a-z0-9_]*))?",
        flags=re.IGNORECASE,
    )

    for match in pattern.finditer(sql):
        table_name = match.group(1).lower()
        alias = (match.group(2) or table_name).lower()
        if alias in _SQL_ALIAS_STOP_WORDS:
            alias = table_name
        aliases[alias] = table_name
        aliases.setdefault(table_name, table_name)

    return aliases


def _column_owner_for_referenced_tables(
    sql: str,
    column_name: str,
) -> tuple[str, str] | None:
    """
    Return (table, preferred_qualifier) when exactly one referenced base table
    owns the requested column according to the live SQLite schema.
    """

    aliases = _extract_base_table_aliases(sql)
    referenced_tables = set(aliases.values())
    if not referenced_tables:
        return None

    try:
        schema = read_database_schema()
    except Exception:
        return None

    owners: list[str] = []
    for table_name in sorted(referenced_tables):
        table_info = schema.get("tables", {}).get(table_name)
        if not table_info:
            continue
        columns = {
            str(column.get("column_name", "")).lower()
            for column in table_info.get("columns", [])
        }
        if column_name.lower() in columns:
            owners.append(table_name)

    if len(owners) != 1:
        return None

    owner = owners[0]
    preferred = owner
    for alias, table_name in aliases.items():
        if table_name == owner and alias != owner:
            preferred = alias
            break

    return owner, preferred


def _schema_column_owners(
    column_name: str,
) -> list[str]:
    """Return every live SQLite table that owns column_name."""

    try:
        schema = read_database_schema()
    except Exception:
        return []

    wanted = column_name.lower()
    owners: list[str] = []

    for table_name, table_info in schema.get(
        "tables",
        {},
    ).items():
        columns = {
            str(column.get("column_name", "")).lower()
            for column in table_info.get("columns", [])
        }
        if wanted in columns:
            owners.append(table_name.lower())

    return sorted(set(owners))


def _schema_fk_edges() -> list[tuple[str, str, str, str]]:
    """
    Return FK edges as:
    child_table, child_column, parent_table, parent_column.
    """

    try:
        schema = read_database_schema()
    except Exception:
        return []

    edges: list[tuple[str, str, str, str]] = []

    for child_table, table_info in schema.get(
        "tables",
        {},
    ).items():
        for foreign_key in table_info.get(
            "foreign_keys",
            [],
        ):
            child_column = str(foreign_key.get("from_column", "")).lower()
            parent_table = str(foreign_key.get("referenced_table", "")).lower()
            parent_column = str(foreign_key.get("referenced_column", "")).lower()

            if child_column and parent_table and parent_column:
                edges.append(
                    (
                        child_table.lower(),
                        child_column,
                        parent_table,
                        parent_column,
                    )
                )

    return edges


def _shortest_schema_join_path(
    start_tables: set[str],
    target_table: str,
) -> list[tuple[str, str, str, str]] | None:
    """
    Find the shortest FK-connected path from any referenced table to target.
    """

    starts = {table.lower() for table in start_tables if table}
    target = target_table.lower()

    if target in starts:
        return []

    edges = _schema_fk_edges()
    adjacency: dict[
        str,
        list[
            tuple[
                str,
                tuple[str, str, str, str],
            ]
        ],
    ] = {}

    for edge in edges:
        child_table, _, parent_table, _ = edge
        adjacency.setdefault(
            child_table,
            [],
        ).append(
            (
                parent_table,
                edge,
            )
        )
        adjacency.setdefault(
            parent_table,
            [],
        ).append(
            (
                child_table,
                edge,
            )
        )

    queue: list[
        tuple[
            str,
            list[tuple[str, str, str, str]],
        ]
    ] = [
        (
            start,
            [],
        )
        for start in sorted(starts)
        if start in adjacency
    ]
    visited = set(starts)

    while queue:
        current, path = queue.pop(0)

        for neighbor, edge in adjacency.get(
            current,
            [],
        ):
            if neighbor in visited:
                continue

            next_path = [
                *path,
                edge,
            ]

            if neighbor == target:
                return next_path

            visited.add(neighbor)
            queue.append(
                (
                    neighbor,
                    next_path,
                )
            )

    return None


def _format_fk_join_path(
    path: list[tuple[str, str, str, str]] | None,
) -> str:
    """Format an FK path as exact equality facts."""

    if path is None:
        return "No schema-declared join path was found."

    if not path:
        return "The owner table is already present."

    return " -> ".join(
        (f"{child_table}.{child_column} = {parent_table}.{parent_column}")
        for (
            child_table,
            child_column,
            parent_table,
            parent_column,
        ) in path
    )


def _schema_wide_column_owner_hint(
    sql: str | None,
    column_name: str,
) -> str:
    """
    Give A6 an owner/join hint even when the correct owner table is absent.
    """

    if not sql or not column_name:
        return "None."

    owners = _schema_column_owners(column_name)

    if not owners:
        return f"No live schema table owns column {column_name}."

    aliases = _extract_base_table_aliases(sql)
    referenced_tables = {table.lower() for table in aliases.values()}

    if len(owners) == 1:
        owner = owners[0]
        path = _shortest_schema_join_path(
            referenced_tables,
            owner,
        )
        return (
            f"{column_name} belongs uniquely to {owner}. "
            f"If {owner} is missing, add it through this schema-declared "
            f"FK path: {_format_fk_join_path(path)}. "
            f"Then reference {owner}.{column_name} or a declared alias "
            f"for {owner}."
        )

    return (
        f"{column_name} is not owned by the failing qualifier. "
        f"Live schema owners are: {', '.join(owners)}. "
        "Use the STRUCTURED QUERY PLAN and schema relationships to choose "
        "the correct owner. Do not keep the invalid qualifier."
    )


def _qualified_column_ownership_errors(
    sql: str,
) -> list[str]:
    """
    Reject obvious base-table alias.column ownership errors before SQLite.

    CTE / derived-table aliases are ignored because they are not present in
    read_database_schema().
    """

    try:
        schema = read_database_schema()
    except Exception:
        return []

    tables = schema.get(
        "tables",
        {},
    )
    aliases = _extract_base_table_aliases(sql)

    errors: list[str] = []
    seen: set[tuple[str, str]] = set()

    for match in re.finditer(
        r"\b([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)\b",
        sql,
        flags=re.IGNORECASE,
    ):
        qualifier = match.group(1).lower()
        column_name = match.group(2).lower()
        key = (
            qualifier,
            column_name,
        )

        if key in seen:
            continue
        seen.add(key)

        base_table = aliases.get(qualifier)
        if not base_table:
            continue

        table_info = tables.get(base_table)
        if not table_info:
            # Likely a CTE or derived table alias.
            continue

        columns = {
            str(column.get("column_name", "")).lower()
            for column in table_info.get(
                "columns",
                [],
            )
        }

        if column_name in columns:
            continue

        errors.append(
            (
                f"Schema ownership error: {qualifier}.{column_name} is "
                f"invalid because alias {qualifier} refers to "
                f"{base_table}. "
                + _schema_wide_column_owner_hint(
                    sql,
                    column_name,
                )
            )
        )

    return errors


def _repair_wrong_column_owner_from_feedback(
    sql: str | None,
    feedback: str | None,
) -> str | None:
    """
    Repair a SQLite `no such column: qualifier.column` error when the column
    has exactly one valid owner among the tables already referenced by SQL.

    This is intentionally narrow: ambiguous columns are never rewritten.
    """

    if not sql or not feedback:
        return sql

    match = re.search(
        r"no\s+such\s+column\s*:\s*"
        r"([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)",
        feedback,
        flags=re.IGNORECASE,
    )
    if match is None:
        return sql

    wrong_qualifier = match.group(1)
    column_name = match.group(2)
    owner = _column_owner_for_referenced_tables(sql, column_name)
    if owner is None:
        return sql

    _, correct_qualifier = owner
    if wrong_qualifier.lower() == correct_qualifier.lower():
        return sql

    repaired = re.sub(
        rf"\b{re.escape(wrong_qualifier)}\.{re.escape(column_name)}\b",
        f"{correct_qualifier}.{column_name}",
        sql,
        flags=re.IGNORECASE,
    )
    return repaired


def _column_owner_repair_hint(
    sql: str | None,
    feedback: str | None,
) -> str:
    """Return a concise schema-derived A6 hint for a wrong column owner."""

    if not sql or not feedback:
        return "None."

    match = re.search(
        r"no\s+such\s+column\s*:\s*"
        r"([a-z_][a-z0-9_]*)\.([a-z_][a-z0-9_]*)",
        feedback,
        flags=re.IGNORECASE,
    )
    if match is None:
        return "None."

    column_name = match.group(2)
    owner = _column_owner_for_referenced_tables(
        sql,
        column_name,
    )
    if owner is not None:
        table_name, qualifier = owner
        return (
            f"{column_name} belongs to {table_name}. "
            f"Use {qualifier}.{column_name} in this SQL shape."
        )

    return _schema_wide_column_owner_hint(
        sql,
        column_name,
    )
