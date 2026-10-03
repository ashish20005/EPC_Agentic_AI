"""
Ported from scripts/test_a5_unrequested_order_guard.py (plan step 0.7).

Checks the A5 (SQL generation) prompt forbids ordering the user did not ask for.
"""

import pytest

from app.alpha_sql.actions import ActionType
from app.alpha_sql.prompts import get_action_prompt

pytestmark = pytest.mark.unit


def test_a5_prompt_forbids_unrequested_ordering():
    prompt = get_action_prompt(ActionType.SQL_GENERATION)

    # Check the semantic guard, not wording from an older patch revision.
    assert "Add ORDER BY or LIMIT only when" in prompt
    assert "Merely selecting a sortable column such as approved_budget" in prompt
    assert "does NOT imply ORDER BY that column" in prompt
    assert "If no ordering is requested, do not invent an ORDER BY clause" in prompt


def test_a5_prompt_contains_unsorted_counterexample():
    prompt = get_action_prompt(ActionType.SQL_GENERATION)

    expected = """User question:
Show each project with its approved budget.

Correct SQL:

SELECT project_name, approved_budget
FROM projects;

Incorrect SQL:

SELECT project_name, approved_budget
FROM projects
ORDER BY approved_budget DESC;"""

    assert expected in prompt


def test_a5_prompt_keeps_explicit_ordering_example():
    prompt = get_action_prompt(ActionType.SQL_GENERATION)

    expected = """User question:
Show each project with its approved budget ordered from highest to lowest.

Correct SQL:

SELECT project_name, approved_budget
FROM projects
ORDER BY approved_budget DESC;"""

    assert expected in prompt


def test_a5_prompt_preserves_existing_calendar_year_grounding_rule():
    prompt = get_action_prompt(ActionType.SQL_GENERATION)

    assert "purchase_orders.order_date" in prompt
    assert "expected_delivery_date" in prompt
    assert "STRFTIME('%Y', order_date)" in prompt
