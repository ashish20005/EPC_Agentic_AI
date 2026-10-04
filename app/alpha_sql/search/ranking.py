"""Ranking of terminal MCTS nodes into distinct HITL candidates, including the
full-budget fail-open ranking. Called by ``search.engine.run_mcts_search``.
"""

from __future__ import annotations


from app.alpha_sql.node import (
    MCTSNode,
)
from app.alpha_sql.scoring.terminal_reward import (
    calculate_terminal_reward,
)
from app.alpha_sql.search.policy import (
    REQUIRED_HITL_CANDIDATES,
)
from app.alpha_sql.search.candidates import (
    RankedCandidate,
    choose_representative_node,
    is_select_query,
    is_valid_terminal_node,
    normalize_sql,
)


def rank_valid_distinct_candidates(
    terminal_nodes: list[MCTSNode],
) -> list[RankedCandidate]:
    """
    Rank every distinct valid SQL candidate by its final paper-style reward
    and return the three highest-scoring candidates for HITL.

    Repeated equivalent SQL executions are grouped together. The strongest
    representative of each distinct SQL group is evaluated with
    calculate_terminal_reward(). Every valid occurrence is evaluated with the final reward function. For
    each distinct normalized SQL, the occurrence with the highest final reward
    becomes that SQL group's representative. Only then do we sort all distinct
    SQL groups by final reward and take the top three. This guarantees that the
    HITL cards are the true top-3 by final reward, not a provisional shortlist.
    """

    if not terminal_nodes:
        return []

    valid_terminal_nodes = [
        node for node in terminal_nodes if is_valid_terminal_node(node)
    ]

    if not valid_terminal_nodes:
        return []

    grouped_nodes: dict[str, list[MCTSNode]] = {}

    for node in valid_terminal_nodes:
        sql = node.state.current_sql() or ""
        normalized_sql = normalize_sql(sql)

        if normalized_sql:
            grouped_nodes.setdefault(
                normalized_sql,
                [],
            ).append(node)

    candidate_data: list[tuple[MCTSNode, float, int]] = []

    for matching_nodes in grouped_nodes.values():
        # Final reward, not provisional MCTS reward, decides which execution
        # represents this distinct normalized SQL. This is important when two
        # occurrences of the same SQL have different final reward evidence.
        representative, final_reward = choose_representative_node(
            matching_nodes=matching_nodes,
            terminal_nodes=terminal_nodes,
        )

        candidate_data.append(
            (
                representative,
                final_reward,
                len(matching_nodes),
            )
        )

    candidate_data.sort(
        key=lambda item: (item[1], item[2]),
        reverse=True,
    )

    top_three = candidate_data[:REQUIRED_HITL_CANDIDATES]

    return [
        RankedCandidate(
            rank=rank,
            sql=node.state.current_sql() or "",
            reward=reward,
            terminal_node=node,
            occurrence_count=occurrence_count,
        )
        for rank, (node, reward, occurrence_count) in enumerate(top_three, start=1)
    ]


def fill_with_independent_valid_rollouts(
    terminal_nodes: list[MCTSNode],
    candidates: list[RankedCandidate],
) -> list[RankedCandidate]:
    """
    Return up to three genuinely distinct validated candidates.

    No synthetic projection variants, dummy CTEs, subquery wrappers, or
    structure-only clones are created.  If MCTS converges on one correct SQL,
    the HITL layer receives one candidate; correctness is preferred over a
    cosmetically forced count of three.
    """

    del terminal_nodes

    distinct: list[RankedCandidate] = []
    seen_sql: set[str] = set()

    for candidate in candidates:
        normalized = normalize_sql(candidate.sql)
        if not normalized or normalized in seen_sql:
            continue
        if not is_valid_terminal_node(candidate.terminal_node):
            continue
        seen_sql.add(normalized)
        distinct.append(candidate)
        if len(distinct) >= REQUIRED_HITL_CANDIDATES:
            break

    for rank, candidate in enumerate(distinct, start=1):
        candidate.rank = rank

    return distinct


def _hitl_review_tiebreak(node: MCTSNode) -> tuple[int, float, int]:
    """Return non-reward evidence used only to break equal final scores.

    The displayed candidate score remains the existing final reward. This helper
    never promotes an invalid candidate above a higher-reward candidate; it only
    orders ties (which are commonly reward=0 when semantic validation rejects
    every attempt).
    """

    execution = node.state.execution_result
    executed_ok = 0
    quality = 0.0
    row_count = 0

    if isinstance(execution, dict):
        executed_ok = 1 if execution.get("success") is True else 0
        try:
            quality = float(execution.get("semantic_quality_score") or 0.0)
        except (TypeError, ValueError):
            quality = 0.0
        try:
            row_count = int(execution.get("row_count") or 0)
        except (TypeError, ValueError):
            row_count = 0

    return executed_ok, quality, row_count


def rank_full_budget_hitl_candidates(
    terminal_nodes: list[MCTSNode],
) -> list[RankedCandidate]:
    """Fail-open HUMAN review ranking after the complete 12+3 budget.

    This function intentionally does *not* call ``is_valid_terminal_node`` as a
    gate. Once all 12 normal rollouts plus all 3 recovery attempts have finished,
    the user explicitly wants the highest-scoring generated SQL attempts surfaced
    to HITL even when semantic/value-grounding validation rejected them.

    Safety/correctness boundaries that remain:
    - candidate must contain a real SELECT SQL string;
    - no SQL is invented merely to fill a slot;
    - existing final reward is preserved as the displayed score;
    - validation failures remain attached to the execution payload for the human
      reviewer;
    - invalid candidates never count as confidence evidence or auto-approval.

    Diversity is preferred first. If fewer than three distinct SQL strings were
    actually generated, the remaining slots are filled by the next highest-scored
    real attempts, even if their SQL text duplicates another card. This honors the
    requested "always return top 3 after 15 attempts" behavior without creating
    synthetic SQL variants.
    """

    reviewable: list[tuple[MCTSNode, float, tuple[int, float, int], int]] = []

    normalized_counts: dict[str, int] = {}
    for node in terminal_nodes:
        sql = node.state.current_sql() or ""
        normalized = normalize_sql(sql)
        if not normalized or not is_select_query(sql):
            continue
        normalized_counts[normalized] = normalized_counts.get(normalized, 0) + 1

    for attempt_index, node in enumerate(terminal_nodes):
        sql = node.state.current_sql() or ""
        normalized = normalize_sql(sql)
        if not normalized or not is_select_query(sql):
            continue

        try:
            reward = float(
                calculate_terminal_reward(
                    node=node,
                    terminal_nodes=terminal_nodes,
                )
            )
        except Exception:
            reward = 0.0

        execution = node.state.execution_result
        if isinstance(execution, dict):
            execution["hitl_fallback_eligible"] = True
            execution["hitl_fallback_full_budget"] = True
            execution["hitl_fallback_validation_bypassed"] = not is_valid_terminal_node(
                node
            )
            execution["hitl_fallback_reason"] = (
                "Full 15-attempt budget exhausted; surfaced for human review "
                "even if semantic/value-grounding validation rejected it."
            )

        reviewable.append((node, reward, _hitl_review_tiebreak(node), attempt_index))

    reviewable.sort(
        key=lambda item: (item[1], item[2], -item[3]),
        reverse=True,
    )

    chosen: list[tuple[MCTSNode, float]] = []
    chosen_ids: set[int] = set()
    seen_sql: set[str] = set()

    # Prefer genuinely different SQL formulations first.
    for node, reward, _tie, _attempt_index in reviewable:
        normalized = normalize_sql(node.state.current_sql() or "")
        if normalized in seen_sql:
            continue
        chosen.append((node, reward))
        chosen_ids.add(id(node))
        seen_sql.add(normalized)
        if len(chosen) >= REQUIRED_HITL_CANDIDATES:
            break

    # Guarantee three real attempt cards when at least three SQL attempts exist.
    if len(chosen) < REQUIRED_HITL_CANDIDATES:
        for node, reward, _tie, _attempt_index in reviewable:
            if id(node) in chosen_ids:
                continue
            chosen.append((node, reward))
            chosen_ids.add(id(node))
            if len(chosen) >= REQUIRED_HITL_CANDIDATES:
                break

    ranked: list[RankedCandidate] = []
    for rank, (node, reward) in enumerate(chosen, start=1):
        sql = node.state.current_sql() or ""
        normalized = normalize_sql(sql)
        ranked.append(
            RankedCandidate(
                rank=rank,
                sql=sql,
                reward=reward,
                terminal_node=node,
                occurrence_count=normalized_counts.get(normalized, 1),
            )
        )

    return ranked


def rank_distinct_candidates(
    terminal_nodes: list[MCTSNode],
) -> list[RankedCandidate]:
    """
    Rank the real valid distinct MCTS candidates.

    No synthetic CTE/subquery variants are created here.
    """

    return rank_valid_distinct_candidates(terminal_nodes)
