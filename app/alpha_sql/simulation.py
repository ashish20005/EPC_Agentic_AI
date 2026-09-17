from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any, Optional

from app.alpha_sql.action_executor import execute_action
from app.alpha_sql.actions import ActionType
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState
from app.llm.client import LLMDeadlineExceeded


DEFAULT_SIMULATION_TEMPERATURE = 0.8
DEFAULT_MAX_SIMULATION_STEPS = 10


ActionExecutor = Callable[
    [ReasoningState, ActionType, float],
    ReasoningState,
]


def execution_result_is_successful(
    execution_result: Any,
) -> bool:
    """
    Return True when the execution result represents
    a successful and semantically valid SQL query.

    Supports both the real dictionary result and the
    list/tuple format used by existing tests.
    """

    if execution_result is None:
        return False

    if isinstance(
        execution_result,
        dict,
    ):
        if (
            execution_result.get("success")
            is not True
        ):
            return False

        semantic_success = (
            execution_result.get(
                "semantic_success",
                True,
            )
        )

        if semantic_success is not True:
            return False

        semantic_errors = (
            execution_result.get(
                "semantic_errors",
                [],
            )
        )

        if semantic_errors:
            return False

        return True

    if isinstance(
        execution_result,
        (list, tuple),
    ):
        return True

    return False


def state_has_valid_sql(
    state: ReasoningState,
) -> bool:
    """
    Return True when the reasoning state contains
    usable SQL with no execution or semantic error.
    """

    sql = state.current_sql()

    if not sql or not sql.strip():
        return False

    if state.execution_error is not None:
        return False

    return execution_result_is_successful(
        state.execution_result
    )


def choose_simulation_action(
    node: MCTSNode,
    random_generator: Optional[random.Random] = None,
) -> ActionType:
    """
    Choose the next simulation action.

    Rules:

    - Successful A5 -> A7
    - Failed A5 -> A6
    - A6 -> A7
    - Other actions -> random valid action

    This prevents unnecessary SQL revision calls after
    A5 has already produced valid SQL.
    """

    valid_actions = (
        node.get_valid_actions()
    )

    if not valid_actions:
        raise ValueError(
            "Simulation cannot continue because "
            "the node has no valid actions."
        )

    previous_action = node.action

    if (
        previous_action
        == ActionType.SQL_GENERATION
    ):
        if state_has_valid_sql(
            node.state
        ):
            if (
                ActionType.TERMINATION
                in valid_actions
            ):
                return (
                    ActionType.TERMINATION
                )

        if (
            ActionType.SQL_REVISION
            in valid_actions
        ):
            return (
                ActionType.SQL_REVISION
            )

    if (
        previous_action
        == ActionType.SQL_REVISION
        and ActionType.TERMINATION
        in valid_actions
    ):
        return ActionType.TERMINATION

    generator = (
        random_generator
        or random
    )

    return generator.choice(
        valid_actions
    )


def simulate_from_node(
    start_node: MCTSNode,
    action_executor: ActionExecutor = execute_action,
    temperature: float = DEFAULT_SIMULATION_TEMPERATURE,
    max_steps: int = DEFAULT_MAX_SIMULATION_STEPS,
    random_generator: Optional[random.Random] = None,
) -> MCTSNode:
    """
    Continue a trajectory until it reaches A7.

    Each action result is attached to the MCTS tree.
    """

    if max_steps <= 0:
        raise ValueError(
            "max_steps must be greater than zero."
        )

    current_node = start_node

    if current_node.is_terminal:
        return current_node

    for _ in range(
        max_steps
    ):
        if current_node.is_terminal:
            return current_node

        valid_actions = (
            current_node.get_valid_actions()
        )

        if not valid_actions:
            raise RuntimeError(
                "Simulation reached a non-terminal node "
                "with no valid actions."
            )

        action = choose_simulation_action(
            node=current_node,
            random_generator=random_generator,
        )

        try:
            child_state = action_executor(
                current_node.state,
                action,
                temperature,
            )

        except LLMDeadlineExceeded:
            # Preserve the special Alpha-SQL backend deadline
            # exception instead of converting it into a generic
            # "Simulation action A5/A6 failed" RuntimeError.
            #
            # This allows alpha_sql_service.py to catch the
            # timeout, release the search lock and return a
            # clean timeout response to the frontend.
            raise

        except Exception as error:
            raise RuntimeError(
                f"Simulation action "
                f"{action.value} failed: {error}"
            ) from error

        child_node = current_node.add_child(
            state=child_state,
            action=action,
        )

        current_node = child_node

        if current_node.is_terminal:
            return current_node

    raise RuntimeError(
        "Simulation exceeded the maximum number "
        f"of steps ({max_steps}) before reaching A7."
    )