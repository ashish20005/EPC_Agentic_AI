"""
Ported from scripts/test_unrequested_output_quality.py (plan step 0.7).

Checks that unrequested output columns lower the semantic quality score while
requested derived outputs do not.

Note: the script had no main(), so running it as a module executed nothing.
"""

from __future__ import annotations

import pytest

from app.alpha_sql.validation.validator import validate_sql_semantics

pytestmark = pytest.mark.unit

BUDGET_QUESTION = (
    "Show each project with its approved budget, total expenses, and remaining budget."
)


def validate(question: str, sql: str):
    return validate_sql_semantics(
        sql=sql,
        question=question,
        identified_values="FILTERS:\n- None",
        identified_functions="FUNCTIONS:\n- None",
    )


def test_clean_vendor_output_has_no_penalty():
    result = validate(
        "What are the names of all vendors?", "SELECT vendor_name FROM vendors"
    )
    assert result.is_valid, result.errors
    assert result.quality_score == 1.0


def test_extra_raw_vendor_column_gets_penalty():
    result = validate(
        "What are the names of all vendors?",
        "SELECT vendor_name, performance_rating FROM vendors",
    )
    assert result.is_valid, result.errors
    assert result.quality_score < 1.0
    assert any("performance_rating" in warning for warning in result.warnings)


def test_unrequested_aggregate_helper_output_gets_penalty():
    result = validate(
        "Which material had the highest total ordered quantity?",
        """
SELECT
    m.material_name,
    SUM(poi.ordered_quantity) AS total_ordered_quantity
FROM materials AS m
JOIN purchase_order_items AS poi
  ON m.material_id = poi.material_id
GROUP BY m.material_name
ORDER BY SUM(poi.ordered_quantity) DESC
LIMIT 1
""".strip(),
    )

    assert result.is_valid, result.errors
    assert result.quality_score < 1.0
    assert any("total_ordered_quantity" in warning for warning in result.warnings)


def test_unrequested_percentage_output_gets_penalty():
    result = validate(
        BUDGET_QUESTION,
        """
SELECT
    p.project_name,
    p.approved_budget,
    COALESCE(SUM(pe.amount), 0) AS total_expenses,
    p.approved_budget - COALESCE(SUM(pe.amount), 0) AS remaining_budget,
    ROUND(
        COALESCE(SUM(pe.amount), 0) * 100.0
        / NULLIF(p.approved_budget, 0),
        2
    ) AS percentage_spent
FROM projects AS p
LEFT JOIN project_expenses AS pe
  ON p.project_id = pe.project_id
GROUP BY p.project_id, p.project_name, p.approved_budget
""".strip(),
    )

    assert result.is_valid, result.errors
    assert result.quality_score < 1.0
    assert any("percentage_spent" in warning for warning in result.warnings)


def test_requested_derived_outputs_are_not_called_unrequested():
    result = validate(
        BUDGET_QUESTION,
        """
SELECT
    p.project_name,
    p.approved_budget,
    COALESCE(SUM(pe.amount), 0) AS total_expenses,
    p.approved_budget - COALESCE(SUM(pe.amount), 0) AS remaining_budget
FROM projects AS p
LEFT JOIN project_expenses AS pe
  ON p.project_id = pe.project_id
GROUP BY p.project_id, p.project_name, p.approved_budget
""".strip(),
    )

    assert result.is_valid, result.errors
    assert not any(
        "unrequested derived output" in warning.lower() for warning in result.warnings
    )
