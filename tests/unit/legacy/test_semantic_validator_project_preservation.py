"""
Ported from scripts/test_semantic_validator_project_preservation.py (plan step 0.7).

Checks that "each project" questions require a LEFT JOIN that keeps projects
with zero expenses.

Note: the script had no main(), so running it as a module executed nothing.
"""

from __future__ import annotations

import pytest

from app.alpha_sql.semantic_validator import validate_sql_semantics

pytestmark = pytest.mark.unit

QUESTION = (
    "Show each project with its approved budget, "
    "total expenses, and remaining budget."
)


def validate(sql: str):
    return validate_sql_semantics(
        sql=sql,
        question=QUESTION,
        identified_values="FILTERS:\n- None",
        identified_functions=(
            "FUNCTIONS:\n"
            "- SUM(project_expenses.amount)\n"
            "- GROUP BY project\n"
        ),
    )


def test_direct_left_join_preserves_every_project():
    sql = """
SELECT
    p.project_name,
    p.approved_budget,
    COALESCE(SUM(pe.amount), 0) AS total_expenses,
    p.approved_budget - COALESCE(SUM(pe.amount), 0) AS remaining_budget
FROM projects AS p
LEFT JOIN project_expenses AS pe
  ON p.project_id = pe.project_id
GROUP BY p.project_id, p.project_name, p.approved_budget
""".strip()

    result = validate(sql)
    assert result.is_valid, result.errors


def test_preaggregated_left_join_preserves_every_project():
    sql = """
SELECT
    p.project_name,
    p.approved_budget,
    COALESCE(e.total_expenses, 0) AS total_expenses,
    p.approved_budget - COALESCE(e.total_expenses, 0) AS remaining_budget
FROM projects AS p
LEFT JOIN (
    SELECT
        project_id,
        SUM(amount) AS total_expenses
    FROM project_expenses
    GROUP BY project_id
) AS e
  ON p.project_id = e.project_id
""".strip()

    result = validate(sql)
    assert result.is_valid, result.errors


def test_cte_left_join_preserves_every_project():
    sql = """
WITH expense_totals AS (
    SELECT
        project_id,
        SUM(amount) AS total_expenses
    FROM project_expenses
    GROUP BY project_id
)
SELECT
    p.project_name,
    p.approved_budget,
    COALESCE(e.total_expenses, 0) AS total_expenses,
    p.approved_budget - COALESCE(e.total_expenses, 0) AS remaining_budget
FROM projects AS p
LEFT JOIN expense_totals AS e
  ON p.project_id = e.project_id
""".strip()

    result = validate(sql)
    assert result.is_valid, result.errors


def test_inner_join_does_not_preserve_projects_with_zero_expenses():
    sql = """
SELECT
    p.project_name,
    p.approved_budget,
    SUM(pe.amount) AS total_expenses,
    p.approved_budget - SUM(pe.amount) AS remaining_budget
FROM projects AS p
JOIN project_expenses AS pe
  ON p.project_id = pe.project_id
GROUP BY p.project_id, p.project_name, p.approved_budget
""".strip()

    result = validate(sql)
    assert not result.is_valid
    assert any(
        "preserve" in error.lower() or "left join" in error.lower()
        for error in result.errors
    )
