"""
Paper-style reward (Alpha-SQL self-consistency sampling). Not used by the
backend: enabling it adds about five LLM calls per candidate (plan §8).

Moved from ``app.alpha_sql.reward`` in plan step 1.7. Only research scripts and tests
import it; ``app/`` never does.
"""

from __future__ import annotations

from app.alpha_sql.action_executor import execute_action
from app.alpha_sql.actions import ActionType
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from typing import Any
from app.alpha_sql.reward import (
    ActionExecutor,
    DEFAULT_MAX_REWARD_SAMPLE_ATTEMPTS,
    DEFAULT_REWARD_MAX_WORKERS,
    DEFAULT_REWARD_SAMPLES,
    DEFAULT_REWARD_TEMPERATURE,
    execution_result_is_valid,
    get_result_fingerprint,
    get_reward_sampling_source,
    normalize_execution_result,
    question_requires_order_sensitive_result,
)


def sample_sql_producing_action_once(
    source_state: ReasoningState,
    sql_action: ActionType,
    action_executor: ActionExecutor,
    temperature: float,
) -> dict[str, Any]:
    """
    Re-run the same A5/A6 action once from the same preceding
    reasoning state.

    execute_action() deep-copies the supplied state, so the
    original search-tree state is not mutated.
    """

    try:
        sampled_state = action_executor(
            source_state,
            sql_action,
            temperature,
        )

    except Exception as error:
        return {
            "valid": False,
            "sql": None,
            "execution_result": None,
            "error": (
                f"{type(error).__name__}: "
                f"{error}"
            ),
        }

    sql = (
        sampled_state.current_sql()
        or ""
    ).strip()

    execution_result = (
        sampled_state.execution_result
    )

    valid = bool(
        sql
        and sampled_state.execution_error
        is None
        and execution_result_is_valid(
            execution_result
        )
    )

    return {
        "valid": valid,
        "sql": sql or None,
        "execution_result": (
            execution_result
        ),
        "error": (
            sampled_state.execution_error
        ),
    }


def run_reward_sample_batch(
    source_state: ReasoningState,
    sql_action: ActionType,
    action_executor: ActionExecutor,
    batch_size: int,
    temperature: float,
    max_workers: int,
) -> list[dict[str, Any]]:
    """
    Generate one parallel batch of reward SQL samples.
    """

    if batch_size <= 0:
        return []

    worker_count = max(
        1,
        min(
            max_workers,
            batch_size,
        ),
    )

    results: list[
        dict[str, Any] | None
    ] = [
        None
        for _ in range(batch_size)
    ]

    with ThreadPoolExecutor(
        max_workers=worker_count
    ) as executor:
        future_to_index = {
            executor.submit(
                sample_sql_producing_action_once,
                source_state,
                sql_action,
                action_executor,
                temperature,
            ): index
            for index in range(
                batch_size
            )
        }

        for future in as_completed(
            future_to_index
        ):
            index = future_to_index[
                future
            ]

            try:
                results[index] = (
                    future.result()
                )

            except Exception as error:
                results[index] = {
                    "valid": False,
                    "sql": None,
                    "execution_result": None,
                    "error": (
                        f"{type(error).__name__}: "
                        f"{error}"
                    ),
                }

    return [
        result
        for result in results
        if result is not None
    ]


def generate_valid_reward_samples(
    terminal_node: MCTSNode,
    action_executor: ActionExecutor = (
        execute_action
    ),
    sample_count: int = (
        DEFAULT_REWARD_SAMPLES
    ),
    temperature: float = (
        DEFAULT_REWARD_TEMPERATURE
    ),
    max_attempts: int = (
        DEFAULT_MAX_REWARD_SAMPLE_ATTEMPTS
    ),
    max_workers: int = (
        DEFAULT_REWARD_MAX_WORKERS
    ),
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """
    Generate up to N_reward VALID SQL samples by re-running
    the same A5/A6 action from the same reasoning context.

    Invalid samples are filtered, as described by Alpha-SQL.

    Returns:

        valid_samples,
        all_attempt_details
    """

    if sample_count <= 0:
        raise ValueError(
            "sample_count must be greater than zero."
        )

    if max_attempts < sample_count:
        raise ValueError(
            "max_attempts must be at least sample_count."
        )

    sampling_source = (
        get_reward_sampling_source(
            terminal_node
        )
    )

    if sampling_source is None:
        return [], []

    (
        source_state,
        sql_action,
    ) = sampling_source

    valid_samples: list[
        dict[str, Any]
    ] = []

    all_attempts: list[
        dict[str, Any]
    ] = []

    attempts_used = 0

    while (
        len(valid_samples)
        < sample_count
        and attempts_used
        < max_attempts
    ):
        remaining_needed = (
            sample_count
            - len(valid_samples)
        )

        remaining_attempts = (
            max_attempts
            - attempts_used
        )

        batch_size = min(
            remaining_needed,
            remaining_attempts,
        )

        batch = run_reward_sample_batch(
            source_state=source_state,
            sql_action=sql_action,
            action_executor=action_executor,
            batch_size=batch_size,
            temperature=temperature,
            max_workers=max_workers,
        )

        attempts_used += batch_size

        for sample in batch:
            sample_record = {
                "action": (
                    sql_action.value
                ),
                "sql": sample.get(
                    "sql"
                ),
                "valid": bool(
                    sample.get(
                        "valid"
                    )
                ),
                "error": sample.get(
                    "error"
                ),
            }

            all_attempts.append(
                sample_record
            )

            if not sample.get(
                "valid"
            ):
                continue

            valid_samples.append(
                sample
            )

            if (
                len(valid_samples)
                >= sample_count
            ):
                break

    return (
        valid_samples[
            :sample_count
        ],
        all_attempts,
    )


def calculate_paper_reward(
    node: MCTSNode,
    action_executor: ActionExecutor = (
        execute_action
    ),
    sample_count: int = (
        DEFAULT_REWARD_SAMPLES
    ),
    temperature: float = (
        DEFAULT_REWARD_TEMPERATURE
    ),
) -> tuple[
    float,
    list[dict[str, Any]],
]:
    """
    Compute Alpha-SQL self-supervised reward:

        R(y,q,D)
        =
        1/N * sum_i
        I[
            Execute(y,D)
            =
            Execute(y_i,D)
        ]

    y_i samples are generated by re-running the SAME A5/A6
    action from the SAME preceding reasoning state.

    Invalid sampled SQL queries are filtered and retried up to
    a limited attempt budget.

    If fewer than N valid samples are obtained, missing samples
    conservatively contribute zero by retaining N as the
    denominator.
    """

    target_fingerprint = (
        get_result_fingerprint(
            node
        )
    )

    if target_fingerprint is None:
        return 0.0, []

    (
        valid_samples,
        attempts,
    ) = generate_valid_reward_samples(
        terminal_node=node,
        action_executor=action_executor,
        sample_count=sample_count,
        temperature=temperature,
    )

    matches = 0

    valid_index = 0

    for attempt in attempts:
        if not attempt.get(
            "valid"
        ):
            attempt[
                "matches_terminal_result"
            ] = False
            continue

        if valid_index >= len(
            valid_samples
        ):
            attempt[
                "matches_terminal_result"
            ] = False
            continue

        sample = valid_samples[
            valid_index
        ]

        valid_index += 1

        sample_fingerprint = (
            normalize_execution_result(
                sample.get(
                    "execution_result"
                ),
                preserve_row_order=(
                    question_requires_order_sensitive_result(
                        node.state.question
                    )
                ),
            )
        )

        is_match = bool(
            sample_fingerprint
            is not None
            and sample_fingerprint
            == target_fingerprint
        )

        attempt[
            "matches_terminal_result"
        ] = is_match

        if is_match:
            matches += 1

    reward = matches / sample_count

    return (
        round(
            reward,
            6,
        ),
        attempts,
    )


def combine_paper_and_semantic_reward(
    paper_reward: float,
    semantic_score: float,
) -> float:
    """
    Preserve Alpha-SQL execution-consistency scoring while
    preventing semantically contradicted candidates from
    receiving a perfect reward.

    A candidate must be both self-consistent and semantically
    compatible with the user's question.
    """

    return round(
        paper_reward
        * semantic_score,
        6,
    )
