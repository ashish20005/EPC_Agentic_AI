from app.alpha_sql.performance import timed
from typing import Any

from app.database.connection import get_connection
from app.database.sql_validator import validate_sql


DEFAULT_ROW_LIMIT = 100


def normalize_query_result(
    rows: list[Any],
) -> list[dict[str, Any]]:
    """
    Convert SQLite Row objects into normal dictionaries.
    """

    return [dict(row) for row in rows]


@timed("sql_execution")
def execute_safe_query(
    sql: str,
    parameters: tuple[Any, ...] = (),
    row_limit: int | None = DEFAULT_ROW_LIMIT,
) -> dict[str, Any]:
    """
    Validate and execute a read-only SQL query.

    Returns a dictionary containing execution status,
    columns, rows, row count and any error message.
    """

    validation_result = validate_sql(sql)

    if not validation_result.is_valid:
        return {
            "success": False,
            "message": validation_result.message,
            "sql": sql,
            "columns": [],
            "rows": [],
            "row_count": 0,
        }

    if row_limit is not None and row_limit <= 0:
        return {
            "success": False,
            "message": "Row limit must be greater than zero.",
            "sql": sql,
            "columns": [],
            "rows": [],
            "row_count": 0,
        }

    connection = get_connection()

    try:
        connection.execute(
            "PRAGMA query_only = ON"
        )

        cursor = connection.execute(
            sql,
            parameters,
        )

        rows = cursor.fetchall() if row_limit is None else cursor.fetchmany(row_limit + 1)
        has_more = row_limit is not None and len(rows) > row_limit
        if has_more:
            rows = rows[:row_limit]

        normalized_rows = normalize_query_result(rows)

        columns = []

        if cursor.description:
            columns = [
                column[0]
                for column in cursor.description
            ]

        return {
            "success": True,
            "message": "Query executed successfully.",
            "sql": sql,
            "columns": columns,
            "rows": normalized_rows,
            "row_count": len(normalized_rows),
            "has_more": has_more,
            "is_complete": not has_more,
            "total_row_count": None if has_more else len(normalized_rows),
        }

    except Exception as error:
        return {
            "success": False,
            "message": str(error),
            "sql": sql,
            "columns": [],
            "rows": [],
            "row_count": 0,
        }

    finally:
        connection.close()