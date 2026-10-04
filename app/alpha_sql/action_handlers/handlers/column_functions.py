"""A4 Column Function Identification handler."""

from __future__ import annotations

from app.alpha_sql.actions import ActionType
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.action_handlers.sanitizers import sanitize_a4_output
from app.alpha_sql.action_handlers.handlers.base import (
    record_step,
    request_standard_action_output,
)


def run_column_function_identification(
    state: ReasoningState,
    new_state: ReasoningState,
    action: ActionType,
    temperature: float,
) -> ReasoningState:
    """A4: keep only the SQL functions/aggregates the question actually implies."""

    output = request_standard_action_output(state, action, temperature)

    output = sanitize_a4_output(
        output,
        question=new_state.question,
    )

    new_state.identified_functions = output
    return record_step(new_state, action, output)
