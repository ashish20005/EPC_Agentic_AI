"""
Ported from scripts/test_project_budget_plan_contract.py (plan step 0.7).

Checks the remaining-budget query plan and canonical SQL: no percentage or
ordering unless the question asks for it.

Note: the script had no main(), so running it as a module executed nothing.
"""

from __future__ import annotations

import pytest

from app.alpha_sql.query_planner import build_query_plan_prompt
from research.canonical_sql import build_canonical_sql_candidates

pytestmark = pytest.mark.unit

UNSORTED = (
    "Show each project with its approved budget, total expenses, "
    "and remaining budget."
)

SORTED_PERCENTAGE = (
    "For each project, show the approved budget, total recorded expenses, "
    "remaining budget, and percentage of the approved budget already spent. "
    "Order the projects from highest percentage spent to lowest."
)


def test_unsorted_remaining_budget_plan_has_no_percentage_or_ordering():
    prompt = build_query_plan_prompt(UNSORTED)

    assert "remaining_budget = approved_budget - total_expenses" in prompt
    assert "percentage_spent =" not in prompt

    # The planner may contain an explanatory warning mentioning the words
    # ORDER BY / LIMIT. What must be absent is an actual required operation.
    assert "- ORDER BY " not in prompt
    assert "- LIMIT " not in prompt
    assert "operations: ORDER BY" not in prompt


def test_unsorted_remaining_budget_canonical_sql_has_no_percentage_or_ordering():
    candidates = build_canonical_sql_candidates(UNSORTED)

    assert len(candidates) == 3
    for sql in candidates:
        assert "remaining_budget" in sql
        assert "percentage_spent" not in sql
        assert "ORDER BY" not in sql
        assert "LIMIT " not in sql


def test_explicit_percentage_order_is_preserved():
    prompt = build_query_plan_prompt(SORTED_PERCENTAGE)
    candidates = build_canonical_sql_candidates(SORTED_PERCENTAGE)

    assert "percentage_spent =" in prompt
    assert "ORDER BY percentage_spent DESC" in prompt

    for sql in candidates:
        assert "percentage_spent" in sql
        assert "ORDER BY percentage_spent DESC" in sql
