"""
Ported from scripts/test_sql_validator.py (plan step 0.7).

Checks that validate_sql accepts read-only SELECT/WITH and rejects writes and
multiple statements.

The script only printed results. The expected values below are what it
printed on the 2026-10-03 baseline.
"""

from __future__ import annotations

import pytest

from app.database.sql_validator import validate_sql

pytestmark = pytest.mark.unit

VALID = "SQL query is valid and read-only."
READ_ONLY = "Only read-only SELECT queries or WITH queries are allowed."
ONE_STATEMENT = "Only one SQL statement is allowed."

CASES = [
    ("SELECT * FROM projects;", True, VALID),
    (
        """
    SELECT project_name, approved_budget
    FROM projects
    WHERE project_status = 'Active';
    """,
        True,
        VALID,
    ),
    ("DELETE FROM projects;", False, READ_ONLY),
    ("DROP TABLE projects;", False, READ_ONLY),
    (
        """
    UPDATE vendors
    SET performance_rating = 5;
    """,
        False,
        READ_ONLY,
    ),
    (
        """
    SELECT * FROM projects;
    DELETE FROM vendors;
    """,
        False,
        ONE_STATEMENT,
    ),
    (
        """
    WITH active_projects AS (
        SELECT *
        FROM projects
        WHERE project_status = 'Active'
    )
    SELECT *
    FROM active_projects;
    """,
        True,
        VALID,
    ),
]


@pytest.mark.parametrize(
    "sql, is_valid, message", CASES, ids=[f"test{i}" for i in range(1, 8)]
)
def test_validator(sql, is_valid, message):
    result = validate_sql(sql)
    assert result.is_valid is is_valid
    assert result.message == message
