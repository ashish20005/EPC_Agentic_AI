from __future__ import annotations

from app.alpha_sql import action_executor as action_executor_module
from app.alpha_sql.question_intent import build_question_intent
from app.alpha_sql.semantic_validator import validate_sql_semantics
from app.alpha_sql.state import ReasoningState


QUESTION = (
    "Show all purchase orders placed in 2026 "
    "with the project name and vendor name."
)


def assert_valid(sql: str) -> None:
    result = validate_sql_semantics(
        sql=sql,
        question=QUESTION,
        identified_values="FILTERS:\n- None",
    )
    if not result.is_valid:
        raise AssertionError(
            "Expected VALID SQL but validator rejected it:\n"
            + sql
            + "\nErrors: "
            + repr(result.errors)
        )


def assert_invalid(sql: str) -> None:
    result = validate_sql_semantics(
        sql=sql,
        question=QUESTION,
        identified_values="FILTERS:\n- None",
    )
    if result.is_valid:
        raise AssertionError(
            "Expected INVALID SQL but validator accepted it:\n"
            + sql
        )
    if result.quality_score != 0.0:
        raise AssertionError(
            f"Invalid SQL must have quality 0.0, got {result.quality_score}"
        )


def main() -> None:
    intent = build_question_intent(QUESTION)

    # 1. Deterministic temporal contract.
    assert intent.required_temporal_column == "purchase_orders.order_date"
    assert intent.required_temporal_year == 2026
    assert intent.forbid_other_temporal_columns is True

    base_select = (
        "SELECT po.po_number, p.project_name, v.vendor_name "
        "FROM purchase_orders po "
        "JOIN projects p ON po.project_id = p.project_id "
        "JOIN vendors v ON po.vendor_id = v.vendor_id "
    )

    # 2. Correct LIKE year filter.
    assert_valid(
        base_select
        + "WHERE po.order_date LIKE '2026-%'"
    )

    # 3. Correct STRFTIME year filter.
    assert_valid(
        base_select
        + "WHERE STRFTIME('%Y', po.order_date) = '2026'"
    )

    # 4. Correct year-boundary range.
    assert_valid(
        base_select
        + "WHERE po.order_date >= '2026-01-01' "
        + "AND po.order_date < '2027-01-01'"
    )

    # 5. Real bad Candidate 2: full date compared with STRFTIME('%Y').
    assert_invalid(
        base_select
        + "WHERE STRFTIME('%Y', po.order_date) = '2026' "
        + "AND STRFTIME('%Y', po.order_date) = '2025-01-10'"
    )

    # 6. Real bad Candidate 3: arbitrary retrieved exact dates and wrong date column.
    assert_invalid(
        base_select
        + "WHERE po.order_date = '2025-02-10' "
        + "AND po.expected_delivery_date = '2025-06-01'"
    )

    # 7. Missing temporal filter is invalid.
    assert_invalid(base_select.rstrip())

    # 8. A3 sanitization must discard arbitrary retrieved full dates when the
    # user requested a whole year.
    # Match the real value-retrieval context format parsed by
    # extract_retrieved_value_map(): "- table.column = 'value'".
    retrieved = (
        "- purchase_orders.order_date = '2025-02-10'\n"
        "- purchase_orders.order_date = '2025-01-10'\n"
        "- purchase_orders.expected_delivery_date = '2025-06-01'"
    )
    cleaned = action_executor_module.sanitize_a3_output(
        "FILTERS:\n"
        "- purchase_orders.order_date = '2025-02-10'\n"
        "- purchase_orders.expected_delivery_date = '2025-06-01'",
        question=QUESTION,
        retrieved_context=retrieved,
    )
    if cleaned != "FILTERS:\n- None":
        raise AssertionError(
            "A3 must remove arbitrary exact-date filters for a whole-year "
            f"request. Got: {cleaned!r}"
        )

    # 9. SQL-level grounding must reject an arbitrary exact date even if value
    # retrieval found that date.
    original_get_context = action_executor_module.get_value_retrieval_context
    try:
        action_executor_module.get_value_retrieval_context = lambda state: retrieved
        state = ReasoningState(
            question=QUESTION,
            database_schema="",
        )
        errors = action_executor_module.validate_sql_value_grounding(
            state=state,
            sql=base_select + "WHERE po.order_date = '2025-02-10'",
        )
        if not errors:
            raise AssertionError(
                "SQL-level value grounding should reject the arbitrary exact date."
            )
    finally:
        action_executor_module.get_value_retrieval_context = original_get_context

    # 10. Exact-date questions remain allowed by A3 when the exact date really
    # appears in the user question.
    exact_question = "Show purchase orders placed on 2025-02-10."
    exact_cleaned = action_executor_module.sanitize_a3_output(
        "FILTERS:\n- purchase_orders.order_date = '2025-02-10'",
        question=exact_question,
        retrieved_context=retrieved,
    )
    if "2025-02-10" not in exact_cleaned:
        raise AssertionError(
            "An exact date explicitly requested by the user should remain grounded."
        )

    print("Temporal/date grounding tests: 10/10 passed")


if __name__ == "__main__":
    main()