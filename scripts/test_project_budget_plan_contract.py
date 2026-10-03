from app.alpha_sql.query_planner import (
    build_query_plan_prompt,
)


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


def test_explicit_percentage_order_is_preserved():
    prompt = build_query_plan_prompt(SORTED_PERCENTAGE)

    assert "percentage_spent =" in prompt
    assert "ORDER BY percentage_spent DESC" in prompt
