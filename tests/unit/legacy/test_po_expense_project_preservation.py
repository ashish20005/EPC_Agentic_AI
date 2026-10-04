"""
Ported from scripts/test_po_expense_project_preservation.py (plan step 0.7).

Checks the PO-vs-expense pre-aggregation rule: LEFT JOIN from projects with
COALESCE zero-fill is required.
"""

from __future__ import annotations

import pytest

from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.validation.rules.contract_budget import (
    _validate_po_expense_preaggregation,
)

pytestmark = pytest.mark.unit

QUESTION = (
    "Which project has the largest difference between total purchase "
    "order amount and total recorded expenses?"
)

CORRECT_LEFT_JOIN = """
WITH po_totals AS (
    SELECT project_id, SUM(total_amount) AS total_po_amount
    FROM purchase_orders
    GROUP BY project_id
),
expense_totals AS (
    SELECT project_id, SUM(amount) AS total_expenses
    FROM project_expenses
    GROUP BY project_id
)
SELECT
    p.project_name,
    ABS(
        COALESCE(po.total_po_amount, 0)
        - COALESCE(ex.total_expenses, 0)
    ) AS difference
FROM projects p
LEFT JOIN po_totals po
    ON p.project_id = po.project_id
LEFT JOIN expense_totals ex
    ON p.project_id = ex.project_id
ORDER BY difference DESC
LIMIT 1;
"""

WRONG_INNER_JOIN = """
SELECT
    p.project_name,
    ABS(po.total_purchase_order_amount - pe.total_expenses) AS difference
FROM (
    SELECT project_id, SUM(total_amount) AS total_purchase_order_amount
    FROM purchase_orders
    GROUP BY project_id
) AS po
JOIN (
    SELECT project_id, SUM(amount) AS total_expenses
    FROM project_expenses
    GROUP BY project_id
) AS pe
    ON po.project_id = pe.project_id
JOIN projects p
    ON po.project_id = p.project_id
ORDER BY difference DESC
LIMIT 1;
"""

WRONG_LEFT_JOIN_WITHOUT_ZERO_FILL = """
WITH po_totals AS (
    SELECT project_id, SUM(total_amount) AS total_po_amount
    FROM purchase_orders
    GROUP BY project_id
),
expense_totals AS (
    SELECT project_id, SUM(amount) AS total_expenses
    FROM project_expenses
    GROUP BY project_id
)
SELECT
    p.project_name,
    ABS(po.total_po_amount - ex.total_expenses) AS difference
FROM projects p
LEFT JOIN po_totals po
    ON p.project_id = po.project_id
LEFT JOIN expense_totals ex
    ON p.project_id = ex.project_id
ORDER BY difference DESC
LIMIT 1;
"""


def validate_case(sql: str) -> list[str]:
    intent = build_question_intent(QUESTION)
    assert intent.require_separate_po_expense_preaggregation
    return _validate_po_expense_preaggregation(sql=sql, intent=intent)


def test_correct_left_join_has_no_errors():
    correct_errors = validate_case(CORRECT_LEFT_JOIN)
    assert not correct_errors, correct_errors


def test_inner_join_is_rejected():
    inner_errors = validate_case(WRONG_INNER_JOIN)
    assert any("preserve every project" in error for error in inner_errors), (
        inner_errors
    )
    assert any("coalesce" in error.lower() for error in inner_errors), inner_errors


def test_left_join_without_zero_fill_is_rejected():
    zero_fill_errors = validate_case(WRONG_LEFT_JOIN_WITHOUT_ZERO_FILL)
    assert any("coalesce" in error.lower() for error in zero_fill_errors), (
        zero_fill_errors
    )
