"""
Shared building blocks for the action handlers: the handler signature, the
generation budget (temperature + output-token ceiling), the LLM request, and
recording the finished reasoning step.
"""

from __future__ import annotations

from typing import Callable

from app.alpha_sql.actions import (
    ACTION_NAMES,
    ActionType,
)
from app.alpha_sql.planning.planner import build_query_plan
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.action_handlers.prompt_builders import (
    SYSTEM_PROMPT,
    build_standard_action_prompt,
)
from app.alpha_sql.action_handlers.support_plan import (
    _generate_or_reuse_action_response,
)


# handler(state, new_state, action, temperature) -> resulting state.
# ``state`` is the caller's (untouched) state; ``new_state`` is its deep copy,
# which the handler mutates and usually returns.
ActionHandler = Callable[
    [ReasoningState, ReasoningState, ActionType, float],
    ReasoningState,
]


def get_action_generation_settings(
    action: ActionType,
    requested_temperature: float,
) -> tuple[float, int]:
    """
    Return action-specific temperature and output-token
    limits.

    Intermediate reasoning actions are deterministic and concise.
    A5 follows the controller's fixed two-phase schedule and is hard-capped at
    0.55 so SQL-generation diversity cannot exceed the requested safety bound.
    """

    # These are output-token ceilings, not wall-clock timeouts. They keep
    # concise action outputs from wandering into explanations while leaving
    # enough room for multi-stage SQLite SQL.
    if action == ActionType.QUESTION_REPHRASING:
        return 0.0, 64

    if action == ActionType.SCHEMA_SELECTION:
        return 0.0, 96

    if action == ActionType.COLUMN_VALUE_IDENTIFICATION:
        return 0.0, 64

    if action == ActionType.COLUMN_FUNCTION_IDENTIFICATION:
        return 0.0, 80

    if action == ActionType.SQL_GENERATION:
        # Controller policy: R1-R6=0.25, R7-R12=0.55, recovery=0.55.
        # Clamp here as a second safety boundary so no caller can accidentally
        # reintroduce the old 0.85/1.00 SQL-generation temperatures.
        return min(max(requested_temperature, 0.0), 0.55), 200

    if action == ActionType.SQL_REVISION:
        return 0.0, 220

    return 0.0, 64


def resolve_generation_budget(
    state: ReasoningState,
    action: ActionType,
    temperature: float,
) -> tuple[float, int]:
    """Pick temperature/max_tokens, widening the SQL token ceiling for complex plans."""

    (
        generation_temperature,
        max_tokens,
    ) = get_action_generation_settings(
        action=action,
        requested_temperature=temperature,
    )

    if action in {
        ActionType.SQL_GENERATION,
        ActionType.SQL_REVISION,
    }:
        try:
            runtime_plan = build_query_plan(state.question)
        except Exception:
            runtime_plan = None

        if runtime_plan is not None and runtime_plan.is_complex:
            # Output ceiling only. The backend deadline is unchanged.
            # Runtime evidence showed A5 reaching 200/200 tokens and then
            # failing with "incomplete input".
            max_tokens = max(
                max_tokens,
                320,
            )

    return generation_temperature, max_tokens


def request_action_output(
    state: ReasoningState,
    action: ActionType,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
) -> str:
    """Ask the LLM (or the shared cache) for this action's raw output, stripped."""

    response = _generate_or_reuse_action_response(
        state=state,
        action=action,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.strip()


def request_standard_action_output(
    state: ReasoningState,
    action: ActionType,
    temperature: float,
) -> str:
    """Budget, standard prompt and LLM call for every action except A6."""

    generation_temperature, max_tokens = resolve_generation_budget(
        state,
        action,
        temperature,
    )

    system_prompt = SYSTEM_PROMPT

    user_prompt = build_standard_action_prompt(
        state=state,
        action=action,
    )

    return request_action_output(
        state,
        action,
        system_prompt,
        user_prompt,
        generation_temperature,
        max_tokens,
    )


def record_step(
    target_state: ReasoningState,
    action: ActionType,
    output: str,
) -> ReasoningState:
    """Append the action's reasoning step so the trajectory marks it as used."""

    target_state.add_reasoning_step(
        action=action,
        action_name=(ACTION_NAMES[action]),
        output=output,
    )
    return target_state
