"""Schema lookups used by the validator (table columns, owners, edges).

Thin readers over app.database.schema_reader. Used by result_columns.py, the
wildcard/schema-lookup/projection/scope rules and quality.py.
"""

from __future__ import annotations

from app.database.schema_reader import (
    get_table_columns,
    read_database_schema,
)


def _schema_table_column_map() -> dict[str, set[str]]:
    """Return base-table -> lower-case column names from the live schema."""

    try:
        schema = read_database_schema()
    except Exception:
        return {}

    if not isinstance(schema, dict):
        return {}

    raw_tables = schema.get("tables", {})
    if not isinstance(raw_tables, dict):
        return {}

    result: dict[str, set[str]] = {}
    for raw_table_name, table_info in raw_tables.items():
        table_name = str(raw_table_name).strip().lower()
        if not table_name or not isinstance(table_info, dict):
            continue

        columns = table_info.get("columns", [])
        if not isinstance(columns, list):
            continue

        result[table_name] = {
            str(column.get("column_name", "")).strip().lower()
            for column in columns
            if isinstance(column, dict) and str(column.get("column_name", "")).strip()
        }

    return result


def _schema_table_columns_ordered() -> dict[str, list[str]]:
    """Return live base-table columns in SQLite schema order."""

    try:
        schema = read_database_schema()
    except Exception:
        return {}

    if not isinstance(schema, dict):
        return {}

    raw_tables = schema.get("tables", {})
    if not isinstance(raw_tables, dict):
        return {}

    result: dict[str, list[str]] = {}

    for raw_table_name, table_info in raw_tables.items():
        table_name = str(raw_table_name).strip()
        if not table_name or table_name.lower().startswith("sqlite_"):
            continue
        if not isinstance(table_info, dict):
            continue

        raw_columns = table_info.get("columns", [])
        if not isinstance(raw_columns, list):
            continue

        columns: list[str] = []
        for column_info in raw_columns:
            if not isinstance(column_info, dict):
                continue
            column_name = str(column_info.get("column_name", "")).strip()
            if column_name:
                columns.append(column_name)

        if columns:
            result[table_name] = columns

    return result


def _schema_column_names_for_table(
    table_name: str,
) -> set[str]:
    """Return the current SQLite column names for one trusted schema table."""

    try:
        columns = get_table_columns(table_name)
    except Exception:
        return set()

    return {
        str(column.get("column_name", "")).strip().lower()
        for column in columns
        if str(column.get("column_name", "")).strip()
    }


def _schema_relationship_edges() -> list[tuple[str, str]]:
    """Return directed FK table edges as (child_table, parent_table)."""

    try:
        schema = read_database_schema()
    except Exception:
        return []

    edges: list[tuple[str, str]] = []
    for child_table, table_info in schema.get("tables", {}).items():
        for foreign_key in table_info.get("foreign_keys", []):
            parent_table = str(foreign_key.get("referenced_table", "")).strip().lower()
            if parent_table:
                edges.append((child_table.lower(), parent_table))
    return edges


def _schema_column_owner_map() -> dict[str, set[str]]:
    """Return column -> live owner tables."""

    try:
        schema = read_database_schema()
    except Exception:
        return {}

    owners: dict[str, set[str]] = {}
    for table_name, table_info in schema.get("tables", {}).items():
        for column in table_info.get("columns", []):
            name = str(column.get("column_name", "")).strip().lower()
            if name:
                owners.setdefault(name, set()).add(table_name.lower())
    return owners


def _schema_identifier_columns() -> dict[str, set[str]]:
    """Return likely row-identity columns for live tables."""

    try:
        schema = read_database_schema()
    except Exception:
        return {}

    result: dict[str, set[str]] = {}
    for table_name, table_info in schema.get("tables", {}).items():
        identifiers: set[str] = set()
        for column in table_info.get("columns", []):
            name = str(column.get("column_name", "")).strip().lower()
            if not name:
                continue
            if bool(column.get("primary_key")):
                identifiers.add(name)
            if (
                name.endswith("_id")
                or name.endswith("_name")
                or name.endswith("_number")
            ):
                identifiers.add(name)
        result[table_name.lower()] = identifiers
    return result


def _ordered_schema_columns_for_table(table_name: str) -> list[str]:
    """Return live schema columns in SQLite order for one base table."""

    ordered = _schema_table_columns_ordered()
    wanted = table_name.lower()
    for name, columns in ordered.items():
        if name.lower() == wanted:
            return [str(column) for column in columns]
    return sorted(_schema_column_names_for_table(table_name))
