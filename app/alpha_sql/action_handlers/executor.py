"""
Top-level action executor: execute_action runs one MCTS action (A1-A7) on a
reasoning state. Called by the controller, expansion, simulation, rollout
and reward modules (through the action_executor facade for now).

Each action's logic lives in its own handler module under
``action_handlers/handlers/``; ``ACTION_HANDLERS`` maps an ActionType to it.
"""

from __future__ import annotations

import logging
from copy import deepcopy

from app.alpha_sql.actions import ActionType
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.action_trace import (
    trace_action_error,
    trace_action_result,
    trace_action_start,
)
from app.alpha_sql.action_handlers.handlers.base import (
    get_action_generation_settings,
)
from app.alpha_sql.action_handlers.handlers.registry import ACTION_HANDLERS


__all__ = [
    "execute_action",
    "get_action_generation_settings",
]


logger = logging.getLogger(__name__)


def _execute_action_impl(
    state: ReasoningState,
    action: ActionType,
    temperature: float = 0.0,
) -> ReasoningState:
    """
    Execute one Alpha-SQL action and return the
    resulting reasoning state.
    """

    if action in state.used_actions:
        raise ValueError(f"Action {action.value} has already been used.")

    new_state = deepcopy(state)

    handler = ACTION_HANDLERS[action]
    return handler(state, new_state, action, temperature)


def execute_action(
    state: ReasoningState,
    action: ActionType,
    temperature: float = 0.0,
) -> ReasoningState:
    """Execute one Alpha-SQL action with diagnostic A1-A7 console tracing.

    The actual action implementation remains in ``_execute_action_impl``.
    This wrapper is deliberately observational: it logs before/after state and
    re-raises the same exceptions without changing search behavior.
    """

    trace_action_start(
        state,
        action,
        temperature,
    )
    try:
        result = _execute_action_impl(
            state,
            action,
            temperature,
        )
    except Exception as error:
        trace_action_error(
            state,
            action,
            temperature,
            error,
        )
        raise

    trace_action_result(
        state,
        result,
        action,
        temperature,
    )
    return result
