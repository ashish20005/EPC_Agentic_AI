from __future__ import annotations
from app.alpha_sql.performance import timed

from collections import deque
from typing import Any

from app.database.connection import get_connection


def quote_identifier(identifier: str) -> str:
    """
    Quote a trusted SQLite identifier.
    """

    escaped = str(identifier).replace('"', '""')
    return f'"{escaped}"'


def get_table_names() -> list[str]:
    """
    Return all user-created table names in the SQLite database.
    """

    connection = get_connection()

    try:
        query = """
        SELECT name
        FROM sqlite_master
        WHERE type = 'table'
          AND name NOT LIKE 'sqlite_%'
        ORDER BY name;
        """

        rows = connection.execute(query).fetchall()

        return [row["name"] for row in rows]

    finally:
        connection.close()


def get_table_columns(table_name: str) -> list[dict[str, Any]]:
    """
    Return column details for a given table.
    """

    connection = get_connection()

    try:
        quoted_table = quote_identifier(table_name)

        rows = connection.execute(
            f"PRAGMA table_info({quoted_table})"
        ).fetchall()

        columns: list[dict[str, Any]] = []

        for row in rows:
            columns.append(
                {
                    "column_id": row["cid"],
                    "column_name": row["name"],
                    "data_type": row["type"],
                    "not_null": bool(row["notnull"]),
                    "default_value": row["dflt_value"],
                    "primary_key": bool(row["pk"]),
                }
            )

        return columns

    finally:
        connection.close()


def get_foreign_keys(table_name: str) -> list[dict[str, Any]]:
    """
    Return foreign-key relationships for a given table.

    Each returned relationship points FROM the child table/column
    TO the referenced parent table/column.
    """

    connection = get_connection()

    try:
        quoted_table = quote_identifier(table_name)

        rows = connection.execute(
            f"PRAGMA foreign_key_list({quoted_table})"
        ).fetchall()

        foreign_keys: list[dict[str, Any]] = []

        for row in rows:
            foreign_keys.append(
                {
                    "from_column": row["from"],
                    "referenced_table": row["table"],
                    "referenced_column": row["to"],
                    "on_update": row["on_update"],
                    "on_delete": row["on_delete"],
                }
            )

        return foreign_keys

    finally:
        connection.close()


def read_database_schema() -> dict[str, Any]:
    """
    Read the complete database schema.
    """

    schema: dict[str, Any] = {
        "tables": {}
    }

    for table_name in get_table_names():
        schema["tables"][table_name] = {
            "columns": get_table_columns(table_name),
            "foreign_keys": get_foreign_keys(table_name),
        }

    from app.database.project_profile import RELATIONSHIPS, is_wrench_schema
    if is_wrench_schema(schema):
        for child, column, parent, key in RELATIONSHIPS:
            child_columns = {c['column_name'] for c in schema['tables'][child]['columns']}
            parent_columns = {c['column_name'] for c in schema['tables'][parent]['columns']}
            if column in child_columns and key in parent_columns:
                keys = schema['tables'][child]['foreign_keys']
                if not any(f['from_column'] == column and f['referenced_table'] == parent and f['referenced_column'] == key for f in keys):
                    keys.append({'from_column': column, 'referenced_table': parent,
                                 'referenced_column': key, 'on_update': 'NO ACTION',
                                 'on_delete': 'NO ACTION', 'source': 'Wrench logical relationship'})
    return schema


def get_foreign_key_relationships(
    schema: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """
    Return every FK relationship in a normalized form.

    Example:
        {
            "child_table": "purchase_order_items",
            "child_column": "po_id",
            "parent_table": "purchase_orders",
            "parent_column": "po_id",
        }
    """

    if schema is None:
        schema = read_database_schema()

    relationships: list[dict[str, str]] = []

    for child_table, table_info in schema["tables"].items():
        for foreign_key in table_info["foreign_keys"]:
            relationships.append(
                {
                    "child_table": child_table,
                    "child_column": foreign_key["from_column"],
                    "parent_table": foreign_key["referenced_table"],
                    "parent_column": foreign_key["referenced_column"],
                }
            )

    return relationships


def get_allowed_join_pairs(
    schema: dict[str, Any] | None = None,
) -> set[
    tuple[
        tuple[str, str],
        tuple[str, str],
    ]
]:
    """
    Return all valid FK join pairs in both directions.

    The result is useful for deterministic semantic validation.
    """

    pairs: set[
        tuple[
            tuple[str, str],
            tuple[str, str],
        ]
    ] = set()

    for relationship in get_foreign_key_relationships(schema):
        child = (
            relationship["child_table"].lower(),
            relationship["child_column"].lower(),
        )

        parent = (
            relationship["parent_table"].lower(),
            relationship["parent_column"].lower(),
        )

        pairs.add((child, parent))
        pairs.add((parent, child))

    return pairs


def build_relationship_graph(
    schema: dict[str, Any] | None = None,
) -> dict[str, set[str]]:
    """
    Build an undirected table graph from foreign keys.
    """

    if schema is None:
        schema = read_database_schema()

    graph: dict[str, set[str]] = {
        table_name: set()
        for table_name in schema["tables"]
    }

    for relationship in get_foreign_key_relationships(schema):
        child_table = relationship["child_table"]
        parent_table = relationship["parent_table"]

        graph.setdefault(
            child_table,
            set(),
        ).add(parent_table)

        graph.setdefault(
            parent_table,
            set(),
        ).add(child_table)

    return graph


def find_shortest_table_path(
    start_table: str,
    target_table: str,
    schema: dict[str, Any] | None = None,
) -> list[str] | None:
    """
    Return the shortest FK-connected table path.

    Example:
        materials -> purchase_order_items -> material_deliveries
    """

    if start_table == target_table:
        return [start_table]

    graph = build_relationship_graph(schema)

    if (
        start_table not in graph
        or target_table not in graph
    ):
        return None

    queue: deque[list[str]] = deque(
        [[start_table]]
    )

    visited = {start_table}

    while queue:
        path = queue.popleft()
        current = path[-1]

        for neighbor in sorted(
            graph.get(current, set())
        ):
            if neighbor in visited:
                continue

            next_path = [
                *path,
                neighbor,
            ]

            if neighbor == target_table:
                return next_path

            visited.add(neighbor)
            queue.append(next_path)

    return None


def format_relationships_for_llm(
    schema: dict[str, Any] | None = None,
) -> str:
    """
    Format exact FK joins for the LLM.

    The wording intentionally uses SQL equality form so the model
    can copy the correct relationship instead of guessing joins
    from similarly named ID columns.
    """

    if schema is None:
        schema = read_database_schema()

    relationships = get_foreign_key_relationships(
        schema
    )

    if not relationships:
        return "RELATIONSHIPS:\n- None"

    lines = [
        "RELATIONSHIPS:",
        (
            "Use ONLY these foreign-key relationships for JOINs. "
            "For a multi-hop question, include every bridge table "
            "on the path."
        ),
    ]

    for relationship in relationships:
        lines.append(
            (
                "- "
                f"{relationship['child_table']}."
                f"{relationship['child_column']} = "
                f"{relationship['parent_table']}."
                f"{relationship['parent_column']}"
            )
        )

    return "\n".join(lines)


@timed("schema")
def format_schema_for_llm() -> str:
    from app.database.version import database_version
    return _format_schema_for_llm(database_version())


@__import__('functools').lru_cache(maxsize=4)
def _format_schema_for_llm(version) -> str:
    """
    Convert the database schema into readable text for an LLM.

    In addition to table-local foreign keys, a final global
    relationship guide is included. This gives A2/A5 one explicit
    source of truth for multi-table join paths.
    """

    schema = read_database_schema()

    lines: list[str] = []

    for table_name, table_info in schema["tables"].items():
        lines.append(f"TABLE: {table_name}")
        lines.append("COLUMNS:")

        for column in table_info["columns"]:
            column_details = (
                f"- {column['column_name']} "
                f"{column['data_type']}"
            )

            if column["primary_key"]:
                column_details += " PRIMARY KEY"

            if column["not_null"]:
                column_details += " NOT NULL"

            lines.append(column_details)

        foreign_keys = table_info["foreign_keys"]

        if foreign_keys:
            lines.append("FOREIGN KEYS:")

            for foreign_key in foreign_keys:
                lines.append(
                    (
                        f"- {table_name}."
                        f"{foreign_key['from_column']} "
                        f"REFERENCES "
                        f"{foreign_key['referenced_table']}."
                        f"{foreign_key['referenced_column']}"
                    )
                )

        lines.append("")

    lines.append(
        format_relationships_for_llm(
            schema
        )
    )

    from app.database.project_profile import GUIDANCE, is_wrench_schema
    if is_wrench_schema(schema):
        lines.append(GUIDANCE)
    return "\n".join(lines).strip()