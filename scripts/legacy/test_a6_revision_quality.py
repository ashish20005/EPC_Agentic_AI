from __future__ import annotations

from app.alpha_sql import action_executor as executor
from app.alpha_sql.actions import ActionType
from app.alpha_sql.state import ReasoningState


QUESTION = "For each project, show the project name and total recorded expenses."


def make_state(
    *,
    sql: str,
    valid: bool,
    warnings: list[str] | None = None,
) -> ReasoningState:
    state = ReasoningState(
        question=QUESTION,
        database_schema="TEST SCHEMA",
    )
    state.generated_sql = sql
    state.execution_error = None if valid else "A5 semantic failure"
    state.execution_result = {
        "success": True,
        "semantic_success": valid,
        "value_grounding_success": True,
        "semantic_warnings": list(warnings or []),
        "sql": sql,
        "columns": [],
        "rows": [],
        "row_count": 0,
    }
    return state


def main() -> None:
    original_generate = executor._generate_or_reuse_action_response
    original_execute = executor.execute_sql_and_update_state
    original_retry = executor.try_sql_revision_once

    try:
        # --------------------------------------------------------------
        # 1. A clean valid SQL must skip A6's LLM call entirely.
        # --------------------------------------------------------------
        clean_sql = (
            "SELECT p.project_name, COALESCE(SUM(pe.amount), 0) AS total_expenses "
            "FROM projects p LEFT JOIN project_expenses pe "
            "ON p.project_id = pe.project_id "
            "GROUP BY p.project_id, p.project_name"
        )
        clean_state = make_state(sql=clean_sql, valid=True)

        calls = {"generate": 0, "retry": 0}

        def fail_if_generated(**kwargs):
            calls["generate"] += 1
            raise AssertionError("Clean valid SQL should not call A6 LLM.")

        def fail_if_retried(*args, **kwargs):
            calls["retry"] += 1
            raise AssertionError("Clean valid SQL should not retry A6.")

        executor._generate_or_reuse_action_response = fail_if_generated
        executor.try_sql_revision_once = fail_if_retried

        result = executor.execute_action(
            clean_state,
            ActionType.SQL_REVISION,
        )
        assert result.current_sql() == clean_sql
        assert result.execution_error is None
        assert calls == {"generate": 0, "retry": 0}

        # --------------------------------------------------------------
        # 2. Invalid A5 -> valid first A6 repair: no retry.
        # --------------------------------------------------------------
        bad_sql = "SELECT project_name FROM projects"
        repaired_sql = clean_sql
        invalid_state = make_state(sql=bad_sql, valid=False)

        calls = {"generate": 0, "retry": 0}

        def first_good_repair(**kwargs):
            calls["generate"] += 1
            return repaired_sql

        def fake_execute_first_good(*, state, sql):
            state.execution_result = {
                "success": True,
                "semantic_success": True,
                "value_grounding_success": True,
                "semantic_warnings": [],
                "sql": sql,
                "columns": [],
                "rows": [],
                "row_count": 0,
            }
            state.execution_error = None

        def retry_should_not_run(*args, **kwargs):
            calls["retry"] += 1
            raise AssertionError("Valid first repair must not retry.")

        executor._generate_or_reuse_action_response = first_good_repair
        executor.execute_sql_and_update_state = fake_execute_first_good
        executor.try_sql_revision_once = retry_should_not_run

        result = executor.execute_action(
            invalid_state,
            ActionType.SQL_REVISION,
        )
        assert result.current_sql() == repaired_sql
        assert result.execution_error is None
        assert calls == {"generate": 1, "retry": 0}

        # --------------------------------------------------------------
        # 3. Invalid A5 -> invalid first A6 -> valid retry.
        # --------------------------------------------------------------
        invalid_state = make_state(sql=bad_sql, valid=False)
        first_bad_repair = "SELECT p.project_name FROM projects p"
        retry_good_repair = clean_sql

        calls = {"generate": 0, "retry": 0}

        def first_bad(**kwargs):
            calls["generate"] += 1
            return first_bad_repair

        def conditional_execute(*, state, sql):
            if sql == first_bad_repair:
                state.execution_result = {
                    "success": True,
                    "semantic_success": False,
                    "value_grounding_success": True,
                    "semantic_warnings": [],
                    "sql": sql,
                    "columns": [],
                    "rows": [],
                    "row_count": 0,
                }
                state.execution_error = "missing total_expenses"
            else:
                state.execution_result = {
                    "success": True,
                    "semantic_success": True,
                    "value_grounding_success": True,
                    "semantic_warnings": [],
                    "sql": sql,
                    "columns": [],
                    "rows": [],
                    "row_count": 0,
                }
                state.execution_error = None

        def good_retry(*args, **kwargs):
            calls["retry"] += 1
            return retry_good_repair, None, retry_good_repair

        executor._generate_or_reuse_action_response = first_bad
        executor.execute_sql_and_update_state = conditional_execute
        executor.try_sql_revision_once = good_retry

        result = executor.execute_action(
            invalid_state,
            ActionType.SQL_REVISION,
        )
        assert result.current_sql() == retry_good_repair
        assert result.execution_error is None
        assert calls == {"generate": 1, "retry": 1}

        # --------------------------------------------------------------
        # 4. Valid SQL with a warning should still allow A6 to improve it.
        # --------------------------------------------------------------
        warned_sql = clean_sql + " ORDER BY p.project_name ASC"
        warning_state = make_state(
            sql=warned_sql,
            valid=True,
            warnings=["Unrequested ORDER BY lowers SQL quality."],
        )

        calls = {"generate": 0, "retry": 0}

        executor._generate_or_reuse_action_response = first_good_repair
        executor.execute_sql_and_update_state = fake_execute_first_good
        executor.try_sql_revision_once = retry_should_not_run

        result = executor.execute_action(
            warning_state,
            ActionType.SQL_REVISION,
        )
        assert result.current_sql() == clean_sql
        assert result.execution_error is None
        assert calls["generate"] == 1

        print("A6 revision-quality tests: 4/4 passed")

    finally:
        executor._generate_or_reuse_action_response = original_generate
        executor.execute_sql_and_update_state = original_execute
        executor.try_sql_revision_once = original_retry


if __name__ == "__main__":
    main()