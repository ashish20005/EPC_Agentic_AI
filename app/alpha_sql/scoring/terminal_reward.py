"""Production terminal and provisional rewards (semantic quality, execution consensus and
exact-SQL support) and terminal-node scoring. Called by ``rollout.py`` and ``app.alpha_sql.search``.
"""

from __future__ import annotations

from app.alpha_sql.action_handlers.executor import execute_action
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.validation.validator import validate_sql_semantics
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.scoring.execution_results import (
    execution_result_is_valid,
    get_result_fingerprint,
    normalize_execution_result,
)
from app.alpha_sql.scoring.reward_cache import cache_reward, get_cached_reward
from app.alpha_sql.scoring.reward_sampling import ActionExecutor
from app.alpha_sql.scoring.sql_fingerprint import get_sql_candidate_fingerprint


# Production reward weights. Semantic correctness remains the gate and
# dominant signal. Execution-result agreement is the main consensus signal.
# A small exact-SQL support term is used only as a tie-breaker among
# semantically valid candidates that reach the same answer through different
# SQL forms. This prevents every equivalent candidate from receiving the same
# final score while keeping duplicate frequency too weak to dominate quality.
RUNTIME_SEMANTIC_BASE_WEIGHT = 0.75
RUNTIME_CONSISTENCY_WEIGHT = 0.20
RUNTIME_SQL_SUPPORT_WEIGHT = 0.05


def calculate_semantic_quality_score(
    state: ReasoningState,
) -> tuple[float, list[str]]:
    """
    Return the single semantic quality score used by the runtime.

    Correctness is decided by semantic_validator.py.  This scoring module no longer
    maintains a second, drifting set of semantic rules.
    """

    sql = (state.current_sql() or "").strip()
    if not sql:
        return 0.0, ["No SQL candidate was generated."]

    if not execution_result_is_valid(state.execution_result):
        return 0.0, ["Execution, grounding, or semantic validation failed."]

    if isinstance(state.execution_result, dict):
        cached_score = state.execution_result.get("semantic_quality_score")
        cached_warnings = state.execution_result.get("semantic_warnings", [])
        if cached_score is not None:
            return (
                round(min(max(float(cached_score), 0.0), 1.0), 6),
                list(cached_warnings),
            )

    result = validate_sql_semantics(
        sql=sql,
        question=state.question,
        identified_values=state.identified_values,
        identified_functions=state.identified_functions,
    )

    if not result.is_valid:
        return 0.0, list(result.errors)

    return result.quality_score, list(result.warnings)


# ============================================================
# Legacy fake-test reward compatibility
# ============================================================


def calculate_legacy_test_reward(
    node: MCTSNode,
    terminal_nodes: list[MCTSNode],
) -> float:
    """
    Preserve compatibility with older unit tests whose fake
    execution results are list/tuple values rather than the
    real query-executor dictionary.

    Production/runtime dictionary results DO NOT use this
    fallback.
    """

    target_fingerprint = normalize_execution_result(node.state.execution_result)

    if target_fingerprint is None:
        return 0.0

    successful_fingerprints = [
        fingerprint
        for terminal_node in terminal_nodes
        if (
            fingerprint := normalize_execution_result(
                terminal_node.state.execution_result
            )
        )
        is not None
    ]

    if not successful_fingerprints:
        return 0.0

    matching_count = sum(
        1
        for fingerprint in successful_fingerprints
        if fingerprint == target_fingerprint
    )

    return round(
        matching_count / len(successful_fingerprints),
        6,
    )


def combine_runtime_reward(
    semantic_score: float,
    consistency: float,
    sql_support: float = 1.0,
) -> float:
    """
    Combine semantic quality, execution-result agreement and exact-SQL support.

    Hard semantic failures are handled before this function. The exact-SQL
    support term is deliberately small (5%): it breaks ties between different
    valid SQL forms when one form is reproduced more often across independent
    rollouts, but it cannot rescue a semantically weak candidate.
    """

    bounded_semantic = min(max(float(semantic_score), 0.0), 1.0)
    bounded_consistency = min(max(float(consistency), 0.0), 1.0)
    bounded_sql_support = min(max(float(sql_support), 0.0), 1.0)

    reward = bounded_semantic * (
        RUNTIME_SEMANTIC_BASE_WEIGHT
        + RUNTIME_CONSISTENCY_WEIGHT * bounded_consistency
        + RUNTIME_SQL_SUPPORT_WEIGHT * bounded_sql_support
    )

    return round(
        min(max(reward, 0.0), 1.0),
        6,
    )


# ============================================================
# Public reward API used by rollout.py and controller.py
# ============================================================


def calculate_provisional_rollout_reward(
    node: MCTSNode,
    terminal_nodes: list[MCTSNode] | None = None,
) -> float:
    """
    Calculate a fast deterministic reward for MCTS backpropagation.

    This intentionally avoids N_reward LLM sampling during every
    rollout. The expensive paper-style five-sample reward is reserved
    for the final distinct HITL candidates after all 12 rollouts.

    The provisional score uses:
    - execution/semantic validity;
    - deterministic semantic-quality checks;
    - agreement with execution results already seen in the search.
    """

    if not node.is_terminal:
        raise ValueError("Reward can only be calculated for a terminal MCTS node.")

    state = node.state

    if (
        not state.current_sql()
        or state.execution_error is not None
        or not execution_result_is_valid(state.execution_result)
    ):
        return 0.0

    semantic_score, _ = calculate_semantic_quality_score(state)

    if semantic_score <= 0.0:
        return 0.0

    target_fingerprint = get_result_fingerprint(node)

    if target_fingerprint is None:
        return round(0.7 * semantic_score, 6)

    comparable_nodes = [
        item
        for item in (terminal_nodes or [node])
        if (
            get_result_fingerprint(item) is not None
            and calculate_semantic_quality_score(item.state)[0] > 0.0
        )
    ]

    if not comparable_nodes:
        consistency = 1.0
    else:
        matching = sum(
            1
            for item in comparable_nodes
            if get_result_fingerprint(item) == target_fingerprint
        )
        consistency = matching / len(comparable_nodes)

    return combine_runtime_reward(
        semantic_score=semantic_score,
        consistency=consistency,
    )


def calculate_terminal_reward(
    node: MCTSNode,
    terminal_nodes: list[MCTSNode] | None = None,
    action_executor: ActionExecutor = execute_action,
    *,
    force_recalculate: bool = False,
) -> float:
    """
    Calculate the production terminal reward without extra LLM sampling.

    The previous runtime re-ran A5/A6 five additional times for every final
    candidate.  That made one local 3B model handle a large burst of extra
    requests and caused multi-minute searches.  The 12 MCTS rollouts already
    provide independent candidate evidence, so production ranking now combines:

      1. hard semantic/grounding validity;
      2. semantic quality from semantic_validator.py;
      3. result agreement among already-completed terminal rollouts;
      4. small exact-SQL support tie-breaker across completed rollouts.

    The paper-style calculate_paper_reward() function remains available for
    offline experiments/tests, but it is not called by the normal runtime.
    """

    del action_executor

    if not node.is_terminal:
        raise ValueError("Reward can only be calculated for a terminal MCTS node.")

    # The final reward depends on the current peer terminal-node set because
    # consistency is calculated across those peers. Reusing a cached reward
    # from an earlier/smaller peer set can therefore be stale. Cache reuse is
    # safe only for the single-node form where no external peer context exists.
    if not force_recalculate and terminal_nodes is None:
        cached_reward = get_cached_reward(node)
        if cached_reward is not None:
            return cached_reward

    state = node.state
    if (
        not state.current_sql()
        or state.execution_error is not None
        or not execution_result_is_valid(state.execution_result)
    ):
        cache_reward(node=node, reward=0.0, details=[])
        return 0.0

    # Preserve old fake-test behaviour for non-dictionary execution payloads.
    if not isinstance(state.execution_result, dict):
        reward = calculate_legacy_test_reward(
            node=node,
            terminal_nodes=terminal_nodes or [node],
        )
        cache_reward(node=node, reward=reward, details=[])
        return reward

    semantic_score, semantic_messages = calculate_semantic_quality_score(state)
    if semantic_score <= 0.0:
        cache_reward(node=node, reward=0.0, details=[])
        return 0.0

    target_fingerprint = get_result_fingerprint(node)
    comparable = [
        item
        for item in (terminal_nodes or [node])
        if (
            item.state.execution_error is None
            and execution_result_is_valid(item.state.execution_result)
            and get_result_fingerprint(item) is not None
            # Executable-but-semantically-wrong candidates must not vote in
            # execution consensus. Otherwise a cluster of wrong SQL can inflate
            # another candidate's consistency score.
            and calculate_semantic_quality_score(item.state)[0] > 0.0
        )
    ]

    matching = 0
    if target_fingerprint is None or not comparable:
        consistency = 1.0
    else:
        matching = sum(
            1
            for item in comparable
            if get_result_fingerprint(item) == target_fingerprint
        )
        consistency = matching / len(comparable)

    target_sql_fingerprint = get_sql_candidate_fingerprint(node)
    matching_sql = 0

    if target_sql_fingerprint is None or not comparable:
        sql_support = 1.0
    else:
        matching_sql = sum(
            1
            for item in comparable
            if get_sql_candidate_fingerprint(item) == target_sql_fingerprint
        )
        sql_support = matching_sql / len(comparable)

    reward = combine_runtime_reward(
        semantic_score=semantic_score,
        consistency=consistency,
        sql_support=sql_support,
    )

    details = [
        {
            "action": "deterministic_runtime_reward",
            "sql": state.current_sql(),
            "semantic_score": semantic_score,
            "consistency": consistency,
            "sql_support": sql_support,
            "matching_semantic_terminals": matching,
            "matching_sql_terminals": matching_sql,
            "comparable_semantic_terminals": len(comparable),
            "semantic_base_weight": RUNTIME_SEMANTIC_BASE_WEIGHT,
            "consistency_weight": RUNTIME_CONSISTENCY_WEIGHT,
            "sql_support_weight": RUNTIME_SQL_SUPPORT_WEIGHT,
            "final_reward": reward,
            "messages": semantic_messages,
        }
    ]
    cache_reward(node=node, reward=reward, details=details)
    return reward


def score_terminal_nodes(
    terminal_nodes: list[MCTSNode],
    action_executor: ActionExecutor = (execute_action),
) -> list[tuple[MCTSNode, float]]:
    """
    Score terminal nodes and sort strongest first.

    Final scores are recomputed against the complete terminal-node set so
    consistency cannot be inherited from an earlier partial search state.
    """

    scored_nodes = [
        (
            node,
            calculate_terminal_reward(
                node=node,
                terminal_nodes=(terminal_nodes),
                action_executor=(action_executor),
            ),
        )
        for node in terminal_nodes
    ]

    return sorted(
        scored_nodes,
        key=lambda item: item[1],
        reverse=True,
    )
