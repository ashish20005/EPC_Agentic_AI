import re
from dataclasses import dataclass

from app.common.sql_text import remove_sql_comments

#checks whether the sql query is safe and the executor runs only when it passes validation

@dataclass
class SQLValidationResult:
    """
    Represents the result of validating a SQL query.
    """

    is_valid: bool
    message: str


FORBIDDEN_KEYWORDS = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "REPLACE",
    "TRUNCATE",
    "ATTACH",
    "DETACH",
    "VACUUM",
    "PRAGMA",
    "REINDEX",
    "ANALYZE",
}


def contains_multiple_statements(sql: str) -> bool:
    """
    Check whether the SQL contains more than one statement.
    """

    statements = [
        statement.strip()
        for statement in sql.split(";")
        if statement.strip()
    ]

    return len(statements) > 1


def validate_sql(sql: str) -> SQLValidationResult:
    """
    Validate that a SQL query is safe and read-only.
    """

    if not sql or not sql.strip():
        return SQLValidationResult(
            is_valid=False,
            message="SQL query is empty.",
        )

    cleaned_sql = remove_sql_comments(sql)

    if not cleaned_sql:
        return SQLValidationResult(
            is_valid=False,
            message="SQL query contains only comments.",
        )

    if contains_multiple_statements(cleaned_sql):
        return SQLValidationResult(
            is_valid=False,
            message="Only one SQL statement is allowed.",
        )

    normalized_sql = cleaned_sql.strip().upper()

    if not (
        normalized_sql.startswith("SELECT")
        or normalized_sql.startswith("WITH")
    ):
        return SQLValidationResult(
            is_valid=False,
            message=(
                "Only read-only SELECT queries or "
                "WITH queries are allowed."
            ),
        )

    sql_tokens = set(
        re.findall(
            r"\b[A-Z_]+\b",
            normalized_sql,
        )
    )

    detected_forbidden_keywords = (
        sql_tokens.intersection(FORBIDDEN_KEYWORDS)
    )

    if detected_forbidden_keywords:
        keywords = ", ".join(
            sorted(detected_forbidden_keywords)
        )

        return SQLValidationResult(
            is_valid=False,
            message=(
                "Forbidden SQL keyword detected: "
                f"{keywords}"
            ),
        )

    return SQLValidationResult(
        is_valid=True,
        message="SQL query is valid and read-only.",
    )