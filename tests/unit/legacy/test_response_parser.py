"""
Ported from scripts/test_response_parser.py (plan step 0.7).

Checks SQL extraction from plain, fenced and prose-wrapped LLM replies.

The script only printed results. The expected values below are what it
printed on the 2026-10-03 baseline.
"""

from __future__ import annotations

import pytest

from app.llm.response_parser import extract_sql_from_response

pytestmark = pytest.mark.unit

CASES = [
    (
        "SELECT * FROM projects;",
        "SELECT * FROM projects;",
    ),
    (
        """
    ```sql
    SELECT project_name
    FROM projects;
    ```
    """,
        "SELECT project_name\n    FROM projects;",
    ),
    (
        """
    Here is the query:

    SELECT vendor_name
    FROM vendors
    ORDER BY performance_rating DESC;
    """,
        "SELECT vendor_name\n    FROM vendors\n    ORDER BY performance_rating DESC;",
    ),
]


@pytest.mark.parametrize("response, expected", CASES, ids=["plain", "fenced", "prose"])
def test_parser(response, expected):
    assert extract_sql_from_response(response) == expected
