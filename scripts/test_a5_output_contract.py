from app.alpha_sql.action_executor import build_a5_final_output_contract


def mandatory_line(question: str) -> str:
    return build_a5_final_output_contract(question).splitlines()[0]


def test_remaining_budget_contract_does_not_add_percentage():
    line = mandatory_line(
        "Show each project with its approved budget, total expenses, and remaining budget."
    )

    assert "approved_budget" in line
    assert "project_name" in line
    assert "remaining_budget" in line
    assert "total_expenses" in line
    assert "percentage_spent" not in line


def test_percentage_ranking_keeps_percentage_when_requested():
    line = mandatory_line(
        "Which project has spent the highest percentage of its approved budget?"
    )

    assert "project_name" in line
    assert "percentage_spent" in line


def test_vendor_name_listing_contract_is_minimal():
    line = mandatory_line("What are the names of all vendors?")

    assert "vendor_name" in line
    assert "project_name" not in line
    assert "percentage_spent" not in line


def test_contract_tells_a5_not_to_expose_internal_metrics():
    contract = build_a5_final_output_contract(
        "Show each project with its approved budget, total expenses, and remaining budget."
    )

    assert "only other columns/derived values" in contract
    assert "Do not expose a helper metric" in contract
    assert "unless they are explicitly requested" in contract

from app.alpha_sql.question_intent import build_question_intent


def test_remaining_budget_intent_does_not_prime_percentage_output():
    prompt = build_question_intent(
        "Show each project with its approved budget, total expenses, and remaining budget."
    ).to_prompt()

    assert "percentage_spent" not in prompt
    assert "Do not add any percentage output" in prompt


def test_aggregate_metric_contract_names_owning_table():
    prompt = build_question_intent(
        "Which material had the highest total ordered quantity?"
    ).to_prompt()

    assert "SUM(purchase_order_items.ordered_quantity)" in prompt
    assert "belongs to purchase_order_items" in prompt
