from __future__ import annotations

import logging
from collections.abc import Callable
from copy import deepcopy
from typing import Any

from app.alpha_sql.action_executor import execute_action
from app.alpha_sql.actions import ActionType
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState, ReasoningStep
from app.llm.client import LLMDeadlineExceeded


logger = logging.getLogger(__name__)


DEFAULT_EXPANSION_SAMPLES = 3
DEFAULT_EXPANSION_TEMPERATURE = 0.8


ActionExecutor = Callable[
    [ReasoningState, ActionType, float],
    ReasoningState,
]


def get_samples_for_action(
    action: ActionType,
    configured_samples: int,
) -> int:
    """
    Return the required number of expansion samples
    for an Alpha-SQL action.

    A1-A4 are intermediate reasoning actions and require
    only one unique result per node.

    A5 keeps all configured samples because this action
    produces the alternative SQL candidates used by HITL.

    A6 requires one repair attempt for a failed SQL query.

    A7 is deterministic and therefore requires one child.
    """

    if configured_samples <= 0:
        raise ValueError(
            "configured_samples must be greater than zero."
        )

    if action == ActionType.SQL_GENERATION:
        return configured_samples

    return 1


def normalize_state_output(
    value: str | None,
) -> str:
    """
    Normalize text for duplicate detection.
    """

    if not value:
        return ""

    return " ".join(
        value.strip().lower().split()
    )


def create_state_fingerprint(
    state: ReasoningState,
) -> tuple[Any, ...]:
    """
    Create a comparable representation of a state.

    Equivalent action outputs are treated as duplicates.
    """

    latest_output = ""

    if state.reasoning_history:
        latest_output = normalize_state_output(
            state.reasoning_history[-1].output
        )

    current_sql = normalize_state_output(
        state.current_sql()
    )

    return (
        latest_output,
        current_sql,
        state.is_terminal,
        normalize_state_output(
            state.execution_error
        ),
    )


def child_fingerprint_exists(
    node: MCTSNode,
    action: ActionType,
    state: ReasoningState,
) -> bool:
    """
    Check whether an equivalent child already exists
    for the same action.
    """

    new_fingerprint = create_state_fingerprint(
        state
    )

    for child in node.children:
        if child.action != action:
            continue

        existing_fingerprint = (
            create_state_fingerprint(
                child.state
            )
        )

        if (
            existing_fingerprint
            == new_fingerprint
        ):
            return True

    return False


def get_expansion_attempts(
    node: MCTSNode,
) -> dict[ActionType, int]:
    """
    Return the per-action attempt counter attached
    to an MCTS node.

    Duplicate and failed LLM responses still count as
    attempts. This prevents repeated regeneration of
    identical outputs during later rollouts.
    """

    attempts = getattr(
        node,
        "_expansion_attempts",
        None,
    )

    if attempts is None:
        attempts = {}

        setattr(
            node,
            "_expansion_attempts",
            attempts,
        )

    return attempts


def get_action_attempt_count(
    node: MCTSNode,
    action: ActionType,
) -> int:
    """
    Return the number of expansion attempts already
    performed for an action from one node.
    """

    attempts = get_expansion_attempts(
        node
    )

    return attempts.get(
        action,
        0,
    )


def record_action_attempt(
    node: MCTSNode,
    action: ActionType,
) -> None:
    """
    Record one action-executor attempt.
    """

    attempts = get_expansion_attempts(
        node
    )

    attempts[action] = (
        attempts.get(action, 0) + 1
    )


def action_needs_more_attempts(
    node: MCTSNode,
    action: ActionType,
    required_samples: int,
) -> bool:
    """
    Return True when the action has not yet completed
    its required number of attempts.
    """

    return (
        get_action_attempt_count(
            node=node,
            action=action,
        )
        < required_samples
    )



def get_existing_a5_sql(
    node: MCTSNode,
    created_children: list[MCTSNode],
) -> list[str]:
    """
    Return already-generated A5 SQL candidates for this node.

    This includes A5 children that existed before the current
    expansion call plus A5 children created earlier in the same
    three-sample expansion.
    """

    sql_queries: list[str] = []

    for child in [
        *node.children,
        *created_children,
    ]:
        if child.action != ActionType.SQL_GENERATION:
            continue

        sql = (
            child.state.current_sql()
            or ""
        ).strip()

        if (
            sql
            and sql not in sql_queries
        ):
            sql_queries.append(sql)

    return sql_queries


def build_a5_diversity_state(
    node: MCTSNode,
    created_children: list[MCTSNode],
    sample_number: int,
) -> ReasoningState:
    """
    Build the state used for one A5 sample.

    Sample 1 uses the normal state.

    Samples 2 and 3 receive explicit information about SQL already
    generated from the SAME node. This makes the three configured
    A5 samples behave as actual candidate alternatives instead of
    repeatedly sampling the highest-probability SQL.
    """

    existing_sql = get_existing_a5_sql(
        node=node,
        created_children=created_children,
    )

    if not existing_sql:
        return node.state

    diversity_state = deepcopy(
        node.state
    )

    strategies = (
        (
            "Use a different relevant SELECT projection while "
            "preserving every required filter, join, aggregate, "
            "date condition, ORDER BY and LIMIT."
        ),
        (
            "Use a meaningfully different valid SQLite formulation. "
            "Prefer another relevant projection or query structure, "
            "but do not change the answer semantics."
        ),
    )

    strategy = strategies[
        max(sample_number - 2, 0)
        % len(strategies)
    ]

    existing_text = "\n\n".join(
        existing_sql[-3:]
    )

    guidance = (
        "A5 CANDIDATE DIVERSITY REQUIREMENT:\n"
        f"This is SQL candidate sample {sample_number}. "
        "Do NOT repeat or cosmetically copy an SQL candidate "
        "already generated from this reasoning state.\n\n"
        f"Required strategy:\n{strategy}\n\n"
        "Existing SQL candidates to avoid:\n"
        f"{existing_text}\n\n"
        "Correctness is more important than diversity. "
        "The new SQL must still answer exactly the original "
        "user question and must pass all A3/A4/schema rules."
    )

    # Add prompt-only context without marking A1 as used. Directly
    # appending ReasoningStep avoids changing the MCTS action state.
    diversity_state.reasoning_history.append(
        ReasoningStep(
            action=ActionType.QUESTION_REPHRASING,
            action_name=(
                "A5 candidate diversity requirement"
            ),
            output=guidance,
        )
    )

    return diversity_state

def expand_action(
    node: MCTSNode,
    action: ActionType,
    samples: int = DEFAULT_EXPANSION_SAMPLES,
    temperature: float = DEFAULT_EXPANSION_TEMPERATURE,
    action_executor: ActionExecutor = execute_action,
    expansion_errors: list[str] | None = None,
) -> list[MCTSNode]:
    """
    Expand one action using the required number of
    total sample attempts.

    Duplicate and failed samples count as completed
    attempts even when no child node is created.
    """

    if node.is_terminal:
        return []

    valid_actions = node.get_valid_actions()

    if action not in valid_actions:
        raise ValueError(
            f"Action {action.value} is not valid "
            "from the selected node."
        )

    if samples <= 0:
        raise ValueError(
            "Expansion samples must be greater than zero."
        )

    attempted_samples = get_action_attempt_count(
        node=node,
        action=action,
    )

    remaining_attempts = max(
        0,
        samples - attempted_samples,
    )

    created_children: list[MCTSNode] = []

    for _ in range(
        remaining_attempts
    ):
        sample_number = (
            get_action_attempt_count(
                node=node,
                action=action,
            )
            + 1
        )

        # Count the attempt before calling the executor.
        # Failures and duplicates must not cause endless
        # regeneration during later MCTS rollouts.
        record_action_attempt(
            node=node,
            action=action,
        )

        executor_state = node.state

        if action == ActionType.SQL_GENERATION:
            executor_state = build_a5_diversity_state(
                node=node,
                created_children=created_children,
                sample_number=sample_number,
            )

        try:
            child_state = action_executor(
                executor_state,
                action,
                temperature,
            )

        except LLMDeadlineExceeded:
            # Preserve the backend search deadline so it can be handled
            # by the Alpha-SQL service and the search lock can be released.
            raise

        except Exception as error:
            error_message = (
                f"{action.value} sample "
                f"{sample_number} failed: "
                f"{type(error).__name__}: {error}"
            )

            logger.info(error_message)

            if expansion_errors is not None:
                expansion_errors.append(
                    error_message
                )

            continue

        if child_fingerprint_exists(
            node=node,
            action=action,
            state=child_state,
        ):
            logger.info(
                f"{action.value} sample "
                f"{sample_number} was skipped "
                "because it duplicated an existing child."
            )

            continue

        child_node = node.add_child(
            state=child_state,
            action=action,
        )

        created_children.append(
            child_node
        )

    return created_children


def expand_node(
    node: MCTSNode,
    samples_per_action: int = DEFAULT_EXPANSION_SAMPLES,
    temperature: float = DEFAULT_EXPANSION_TEMPERATURE,
    action_executor: ActionExecutor = execute_action,
) -> list[MCTSNode]:
    """
    Expand valid actions using action-specific sampling.

    Sampling policy:

    A1: one sample
    A2: one sample
    A3: one sample
    A4: one sample
    A5: configured samples, normally three
    A6: one sample
    A7: one deterministic child

    The three A5 outputs preserve the three-candidate
    human-in-the-loop workflow.
    """

    if node.is_terminal:
        return []

    if samples_per_action <= 0:
        raise ValueError(
            "samples_per_action must be greater than zero."
        )

    valid_actions = node.get_valid_actions()

    actions_to_expand: list[
        tuple[ActionType, int]
    ] = []

    for action in valid_actions:
        required_samples = (
            get_samples_for_action(
                action=action,
                configured_samples=(
                    samples_per_action
                ),
            )
        )

        if action_needs_more_attempts(
            node=node,
            action=action,
            required_samples=required_samples,
        ):
            actions_to_expand.append(
                (
                    action,
                    required_samples,
                )
            )

    all_created_children: list[MCTSNode] = []
    expansion_errors: list[str] = []

    for (
        action,
        required_samples,
    ) in actions_to_expand:
        children = expand_action(
            node=node,
            action=action,
            samples=required_samples,
            temperature=temperature,
            action_executor=action_executor,
            expansion_errors=expansion_errors,
        )

        all_created_children.extend(
            children
        )

    if all_created_children:
        return all_created_children

    # A node may already contain usable children even
    # when every required attempt is complete.
    if node.children:
        return []

    if expansion_errors:
        joined_errors = "\n".join(
            expansion_errors
        )

        raise RuntimeError(
            "MCTS expansion could not create "
            "any child nodes. Original errors:\n"
            f"{joined_errors}"
        )

    raise RuntimeError(
        "MCTS expansion created no child nodes. "
        "The generated states may all have been "
        "empty or duplicates."
    )