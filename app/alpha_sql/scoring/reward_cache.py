"""Per-search reward cache: node cache keys and cached reward / sample-detail accessors.

State lives on ``current_search_context()``. Called by ``scoring.terminal_reward``; services
and tests call ``clear_reward_cache``.
"""

from __future__ import annotations

import json
from typing import Any

from app.alpha_sql.node import MCTSNode
from app.alpha_sql.context import current_search_context
from app.alpha_sql.scoring.execution_results import (
    normalize_execution_result,
    normalize_value,
)
from app.alpha_sql.scoring.reward_sampling import get_reward_sampling_source
from app.alpha_sql.scoring.sql_fingerprint import normalize_sql_text


# Reward cache.
#
# The cache key is based on effective SQL/reasoning context rather
# than only node_id. This means repeated equivalent terminal nodes
# reached by MCTS can reuse one N_reward=5 calculation.


# ============================================================
# Cache helpers
# ============================================================


def get_node_cache_key(
    node: MCTSNode,
) -> str:
    """
    Return a stable reward-cache key.

    Performance goal:
    repeated MCTS terminal nodes that represent the same final
    SQL produced from the same effective reasoning context should
    reuse the already-computed N_reward=5 result instead of
    launching five more local-LLM calls.

    The key intentionally includes:
    - original question;
    - final SQL;
    - SQL-producing action (A5/A6);
    - the parent reasoning state's schema/filter/function context;
    - terminal execution-result fingerprint.

    Therefore genuinely different reasoning contexts can still
    receive independently sampled rewards.
    """

    state = node.state

    final_sql = (state.current_sql() or "").strip()

    execution_fingerprint = normalize_execution_result(state.execution_result) or ""

    sampling_source = get_reward_sampling_source(node)

    if sampling_source is None:
        node_id = getattr(
            node,
            "node_id",
            None,
        )

        if node_id is not None:
            return "node:" + str(node_id)

        return "object:" + str(id(node))

    source_state, sql_action = sampling_source

    # Reward sampling ultimately measures whether alternative SQL
    # executions agree with the terminal answer. If multiple distinct
    # SQL strings answer the same question with the same execution
    # result, reuse one expensive N_reward=5 calculation instead of
    # paying for another identical local-LLM batch.
    cache_payload = {
        "question": source_state.question.strip(),
        "final_sql": normalize_sql_text(final_sql),
        "sql_action": sql_action.value,
        "selected_schema": normalize_value(source_state.selected_schema),
        "identified_values": normalize_value(source_state.identified_values),
        "identified_functions": normalize_value(source_state.identified_functions),
        "execution_fingerprint": execution_fingerprint,
    }

    return json.dumps(
        cache_payload,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )


def get_cached_reward(
    node: MCTSNode,
) -> float | None:
    """
    Return a previously computed paper reward.
    """

    return current_search_context().reward_cache.get(get_node_cache_key(node))


def get_cached_reward_details(
    node: MCTSNode,
) -> list[dict[str, Any]]:
    """
    Return reward-sampling diagnostics.
    """

    return list(
        current_search_context().reward_sample_details.get(
            get_node_cache_key(node),
            [],
        )
    )


def cache_reward(
    node: MCTSNode,
    reward: float,
    details: list[dict[str, Any]],
) -> None:
    """
    Cache reward and reward-sample details.
    """

    cache_key = get_node_cache_key(node)

    current_search_context().reward_cache[cache_key] = reward

    current_search_context().reward_sample_details[cache_key] = list(details)


def clear_reward_cache() -> None:
    """
    Clear cached MCTS rewards.

    Mostly useful for isolated tests.
    """

    current_search_context().reward_cache.clear()
    current_search_context().reward_sample_details.clear()
