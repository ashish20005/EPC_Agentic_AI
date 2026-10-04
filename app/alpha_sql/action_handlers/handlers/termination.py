"""A7 Termination handler."""

from __future__ import annotations

from app.alpha_sql.actions import ActionType
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.action_handlers.handlers.base import record_step


def run_termination(
    state: ReasoningState,
    new_state: ReasoningState,
    action: ActionType,
    temperature: float,
) -> ReasoningState:
    """
    A7: mark the trajectory terminal.

    A7 termination must not crash the entire MCTS search because one rollout
    produced invalid SQL, so a missing SQL becomes a failed placeholder result.
    """

    latest_sql = new_state.current_sql()

    if not latest_sql:
        latest_sql = "-- No SQL candidate was generated."

        if not new_state.execution_error:
            new_state.execution_error = (
                "The rollout reached termination "
                "without producing a valid SQL query."
            )

        if not new_state.execution_result:
            new_state.execution_result = {
                "success": False,
                "message": (new_state.execution_error),
                "sql": latest_sql,
                "columns": [],
                "rows": [],
                "row_count": 0,
                "semantic_success": False,
                "semantic_errors": [
                    new_state.execution_error,
                ],
            }

    new_state.is_terminal = True

    return record_step(new_state, action, latest_sql)
