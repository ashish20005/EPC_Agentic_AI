from __future__ import annotations

from app.alpha_sql import action_executor as action_executor_module
from app.alpha_sql.question_intent import build_question_intent
from app.alpha_sql.semantic_validator import validate_sql_semantics
from app.alpha_sql.state import ReasoningState


QUESTION = "Show me all project expenses."


def assert_invalid(sql: str) -> None:
    result = validate_sql_semantics(
        sql=sql,
        question=QUESTION,
        identified_values="FILTERS:\n- None",
    )
    if result.is_valid:
        raise AssertionError(f"Expected INVALID SQL but validator accepted:\n{sql}")
    if result.quality_score != 0.0:
        raise AssertionError(
            f"Invalid SQL must have quality 0.0, got {result.quality_score}"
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


def main() -> None:
    # 1. Intent must treat "project expenses" as the expense table/topic,
    # not as an independent projects entity request.
    intent = build_question_intent(QUESTION)
    assert intent.required_tables == {"project_expenses"}
    assert intent.allowed_tables == {"project_expenses"}
    assert "project_name" not in intent.required_output_columns
    assert intent.require_project_expense_rows is True
    assert intent.forbid_unrequested_filters is True

    # 2. Correct row-level answers are accepted.
    assert_valid("SELECT * FROM project_expenses")
    assert_valid(
        "SELECT expense_id, project_id, expense_category, amount "
        "FROM project_expenses"
    )

    # 3. The real bad Candidate 1 shape must be rejected:
    # unrelated joins + project_name only instead of expense rows.
    assert_invalid(
        "SELECT p.project_name "
        "FROM projects p "
        "JOIN construction_activities ca ON p.project_id = ca.project_id "
        "JOIN project_expenses pe ON p.project_id = pe.project_id"
    )

    # 4. The real bad Candidate 2 shape must be rejected:
    # invented expense_category='Project Expenses' filter.
    assert_invalid(
        "SELECT p.project_name "
        "FROM projects p "
        "JOIN project_expenses pe ON p.project_id = pe.project_id "
        "WHERE pe.expense_category = 'Project Expenses'"
    )

    # 5. Returning only amount is not enough for a request for the expense rows.
    assert_invalid("SELECT amount FROM project_expenses")

    # 6. SQL-level value grounding must reject an ungrounded string literal
    # even when no values were retrieved / A3 was skipped.
    original_get_context = action_executor_module.get_value_retrieval_context
    try:
        action_executor_module.get_value_retrieval_context = lambda state: ""
        state = ReasoningState(
            question=QUESTION,
            database_schema="",
        )
        errors = action_executor_module.validate_sql_value_grounding(
            state=state,
            sql=(
                "SELECT * FROM project_expenses "
                "WHERE expense_category = 'Project Expenses'"
            ),
        )
        if not errors:
            raise AssertionError(
                "Ungrounded 'Project Expenses' literal should be rejected."
            )

        # 7. A deterministic intent filter remains allowed even if retrieval is empty.
        active_state = ReasoningState(
            question="Show all active projects.",
            database_schema="",
        )
        active_errors = action_executor_module.validate_sql_value_grounding(
            state=active_state,
            sql=(
                "SELECT project_name FROM projects "
                "WHERE project_status = 'Active'"
            ),
        )
        if active_errors:
            raise AssertionError(
                "Deterministic Active filter should remain allowed: "
                + repr(active_errors)
            )

        # 8. SQLite metadata type='table' remains allowed by the deterministic
        # metadata intent contract.
        metadata_state = ReasoningState(
            question="Show me all database table names.",
            database_schema="",
        )
        metadata_errors = action_executor_module.validate_sql_value_grounding(
            state=metadata_state,
            sql=(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
            ),
        )
        if metadata_errors:
            raise AssertionError(
                "Metadata type='table' filter should remain allowed: "
                + repr(metadata_errors)
            )
    finally:
        action_executor_module.get_value_retrieval_context = original_get_context

    print("Issue #2 value-grounding tests: 8/8 passed")


if __name__ == "__main__":
    main()