"""A2 Schema Selection handler."""

from __future__ import annotations

from app.alpha_sql.actions import ActionType
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.action_handlers.handlers.base import (
    record_step,
    request_standard_action_output,
)


def run_schema_selection(
    state: ReasoningState,
    new_state: ReasoningState,
    action: ActionType,
    temperature: float,
) -> ReasoningState:
    """A2: store the LLM's selected schema as-is (no sanitizer applies)."""

    output = request_standard_action_output(state, action, temperature)

    new_state.selected_schema = output
    return record_step(new_state, action, output)
