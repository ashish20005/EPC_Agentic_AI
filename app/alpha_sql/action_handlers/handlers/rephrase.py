"""A1 Question Rephrasing handler."""

from __future__ import annotations

from app.alpha_sql.actions import ActionType
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.action_handlers.sanitizers import remove_sorting_from_conditions
from app.alpha_sql.action_handlers.handlers.base import (
    record_step,
    request_standard_action_output,
)


def run_question_rephrasing(
    state: ReasoningState,
    new_state: ReasoningState,
    action: ActionType,
    temperature: float,
) -> ReasoningState:
    """A1: ask the LLM to rephrase, dropping sorting clauses the user never asked for."""

    output = request_standard_action_output(state, action, temperature)
    output = remove_sorting_from_conditions(output)

    new_state.rephrased_question = output
    return record_step(new_state, action, output)
