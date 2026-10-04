"""A3 Column Value Identification handler."""

from __future__ import annotations

from app.alpha_sql.actions import ActionType
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.action_handlers.grounding import get_value_retrieval_context
from app.alpha_sql.action_handlers.sanitizers import sanitize_a3_output
from app.alpha_sql.action_handlers.handlers.base import (
    record_step,
    request_standard_action_output,
)


def run_column_value_identification(
    state: ReasoningState,
    new_state: ReasoningState,
    action: ActionType,
    temperature: float,
) -> ReasoningState:
    """A3: keep only value bindings that the retrieved database values support."""

    output = request_standard_action_output(state, action, temperature)

    retrieved_context = get_value_retrieval_context(new_state)

    output = sanitize_a3_output(
        output,
        question=new_state.question,
        retrieved_context=retrieved_context,
    )

    new_state.identified_values = output
    return record_step(new_state, action, output)
