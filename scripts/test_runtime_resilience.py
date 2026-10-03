from __future__ import annotations

import time

from app.alpha_sql import controller
from app.alpha_sql.question_intent import build_question_intent
from app.alpha_sql.semantic_validator import extract_table_aliases


def main() -> None:
    # ----------------------------------------------------------
    # 1. Unaliased JOIN parser must keep BOTH tables.
    # ----------------------------------------------------------
    sql = (
        "SELECT projects.project_name "
        "FROM projects "
        "JOIN project_expenses "
        "ON projects.project_id = project_expenses.project_id"
    )
    aliases = extract_table_aliases(sql)
    assert aliases["projects"] == "projects"
    assert aliases["project_expenses"] == "project_expenses"

    # Explicit aliases still work.
    aliased = (
        "SELECT p.project_name "
        "FROM projects p "
        "JOIN project_expenses pe "
        "ON p.project_id = pe.project_id"
    )
    aliases = extract_table_aliases(aliased)
    assert aliases["p"] == "projects"
    assert aliases["pe"] == "project_expenses"

    # ----------------------------------------------------------
    # 2. Ranked percentage output should require answer semantics,
    #    not every intermediate operand.
    # ----------------------------------------------------------
    pct_intent = build_question_intent(
        "Which project has spent the highest percentage "
        "of its approved budget?"
    )
    assert "project_name" in pct_intent.required_output_columns
    assert "percentage_spent" in pct_intent.required_output_columns
    assert "total_expenses" not in pct_intent.required_output_columns
    assert "approved_budget" not in pct_intent.required_output_columns

    # ----------------------------------------------------------
    # 3. Difference query still requires correct calculations,
    #    but only answer columns are mandatory in SELECT.
    # ----------------------------------------------------------
    diff_intent = build_question_intent(
        "Which project has the largest difference between total "
        "purchase order amount and total recorded expenses?"
    )
    assert diff_intent.require_separate_po_expense_preaggregation
    assert diff_intent.require_absolute_difference
    assert diff_intent.required_output_columns == {
        "project_name",
        "difference",
    }

    # ----------------------------------------------------------
    # 4. Time-budget graceful stop: >=6 rollouts, <=105s left and
    #    at least one high-quality result.
    # ----------------------------------------------------------
    original = controller._high_quality_confidence_node
    try:
        controller._high_quality_confidence_node = lambda node: 1.0

        stop, reason = controller.should_stop_for_time_budget(
            [object()],
            completed_rollouts=6,
            deadline_monotonic=(
                time.perf_counter() + 60.0
            ),
        )
        assert stop, reason
        assert "high_quality_candidates=1" in reason

        stop, _ = controller.should_stop_for_time_budget(
            [object()],
            completed_rollouts=5,
            deadline_monotonic=(
                time.perf_counter() + 60.0
            ),
        )
        assert not stop

    finally:
        controller._high_quality_confidence_node = original

    # ----------------------------------------------------------
    # 5. Healthy time budget must not force an early stop, and no
    #    high-quality candidate means no time-budget stop.
    # ----------------------------------------------------------
    original = controller._high_quality_confidence_node
    try:
        controller._high_quality_confidence_node = lambda node: 1.0
        stop, _ = controller.should_stop_for_time_budget(
            [object()],
            completed_rollouts=6,
            deadline_monotonic=(
                time.perf_counter() + 200.0
            ),
        )
        assert not stop

        controller._high_quality_confidence_node = lambda node: None
        stop, _ = controller.should_stop_for_time_budget(
            [object()],
            completed_rollouts=6,
            deadline_monotonic=(
                time.perf_counter() + 60.0
            ),
        )
        assert not stop
    finally:
        controller._high_quality_confidence_node = original

    print("Runtime resilience tests: 5/5 passed")


if __name__ == "__main__":
    main()
