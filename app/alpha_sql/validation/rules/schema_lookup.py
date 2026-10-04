"""Schema-wide column lookup builder and rule.

Builds the UNION lookup SQL for "which table has column X" questions and checks
a candidate against it. Used by validator.py and action_executor (via the facade).
"""

from __future__ import annotations

import re

from app.alpha_sql.question_intent import build_question_intent
from app.alpha_sql.validation.schema import _schema_table_columns_ordered


def _quote_identifier(identifier: str) -> str:
    """Safely quote a schema-owned SQLite identifier."""

    return '"' + str(identifier).replace('"', '""') + '"'


def _quote_sql_text(value: str) -> str:
    """Return one SQL text literal."""

    return "'" + str(value).replace("'", "''") + "'"


def get_schema_wide_lookup_owner_tables(
    question: str,
) -> list[str]:
    """Return every live table that owns the requested lookup column."""

    intent = build_question_intent(question)

    if not intent.require_schema_wide_column_lookup:
        return []

    column_name = (intent.schema_wide_lookup_column or "").strip().lower()

    if not column_name:
        return []

    ordered_schema = _schema_table_columns_ordered()

    return [
        table_name
        for table_name, columns in ordered_schema.items()
        if column_name in {column.lower() for column in columns}
    ]


def build_schema_wide_column_lookup_statements(
    question: str,
    identified_values: str | None = None,
) -> list[tuple[str, str]]:
    """Build deterministic SELECT * statements for every live owner table.

    Each table is queried independently. This preserves the user's strict
    wildcard requirement and avoids Cartesian multiplication between unrelated
    one-to-many tables.
    """

    del identified_values

    intent = build_question_intent(question)

    if not intent.require_schema_wide_column_lookup:
        return []

    column_name = (intent.schema_wide_lookup_column or "").strip()

    operator = (intent.schema_wide_lookup_operator or "=").strip()

    value = intent.schema_wide_lookup_value

    if not column_name or value is None or operator != "=":
        return []

    owner_tables = get_schema_wide_lookup_owner_tables(question)

    if not owner_tables:
        return []

    if intent.schema_wide_lookup_value_is_text:
        filter_value_sql = _quote_sql_text(value)
    else:
        if re.fullmatch(r"-?\d+(?:\.\d+)?", value.strip()) is None:
            return []
        filter_value_sql = value.strip()

    statements: list[tuple[str, str]] = []

    for table_name in owner_tables:
        statement = (
            "SELECT * FROM "
            + _quote_identifier(table_name)
            + " WHERE "
            + _quote_identifier(column_name)
            + " = "
            + filter_value_sql
        )

        statements.append(
            (
                table_name,
                statement,
            )
        )

    return statements


def build_schema_wide_column_lookup_sql(
    question: str,
    identified_values: str | None = None,
) -> str | None:
    """Return the display/validation SQL batch for a schema-wide lookup.

    The batch contains only deterministic read-only SELECT * statements built
    from the live schema. It is executed statement-by-statement by the
    Alpha-SQL action executor; it is never passed to SQLite as an arbitrary
    multi-statement script.
    """

    statements = build_schema_wide_column_lookup_statements(
        question=question,
        identified_values=identified_values,
    )

    if not statements:
        return None

    return ";\n\n".join(statement for _table_name, statement in statements) + ";"


def validate_schema_wide_column_lookup(
    sql: str,
    question: str,
) -> list[str]:
    """Hard-validate the schema-wide lookup against the live schema."""

    intent = build_question_intent(question)

    if not intent.require_schema_wide_column_lookup:
        return []

    expected_sql = build_schema_wide_column_lookup_sql(
        question=question,
        identified_values=None,
    )

    if expected_sql is None:
        return [
            "The schema-wide lookup could not be built because the requested "
            "column/value was not grounded or no live table owns the column."
        ]

    normalized_actual = re.sub(
        r"\s+",
        " ",
        sql.strip().rstrip(";").strip(),
    ).lower()

    normalized_expected = re.sub(
        r"\s+",
        " ",
        expected_sql.strip().rstrip(";").strip(),
    ).lower()

    if normalized_actual != normalized_expected:
        owner_tables = get_schema_wide_lookup_owner_tables(question)

        return [
            "The user requested all matching rows from EVERY live table that "
            f"contains {intent.schema_wide_lookup_column}. Expected owner tables: "
            + ", ".join(owner_tables)
            + ". Do not answer from only one table and do not join the owner "
            "tables together. Use the deterministic schema-wide SELECT * batch."
        ]

    return []
