from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.alpha_sql.reward import (
    clear_reward_cache,
    combine_runtime_reward,
    get_result_fingerprint,
    calculate_terminal_reward,
)


@dataclass
class FakeState:
    question: str
    sql: str
    execution_result: dict[str, Any]
    execution_error: str | None = None
    identified_values: str | None = None
    identified_functions: str | None = None
    selected_schema: str | None = None

    def current_sql(self) -> str:
        return self.sql


@dataclass
class FakeNode:
    node_id: str
    state: FakeState
    is_terminal: bool = True
    action: Any = None
    parent: Any = None


def result(rows: list[list[Any]], *, semantic_score: float = 1.0, semantic_success: bool = True) -> dict[str, Any]:
    return {
        "success": True,
        "semantic_success": semantic_success,
        "semantic_errors": [] if semantic_success else ["forced semantic failure"],
        "value_grounding_success": True,
        "value_grounding_errors": [],
        "semantic_quality_score": semantic_score,
        "semantic_warnings": [],
        "columns": ["value"],
        "rows": rows,
    }


def assert_close(actual: float, expected: float, tolerance: float = 1e-6) -> None:
    if abs(actual - expected) > tolerance:
        raise AssertionError(f"expected {expected}, got {actual}")


def main() -> None:
    # 1. Reward weights behave as intended.
    assert_close(combine_runtime_reward(1.0, 1.0), 1.0)
    assert_close(combine_runtime_reward(0.88, 1.0), 0.88)
    assert_close(combine_runtime_reward(1.0, 0.5), 0.90)

    # 2. Unordered questions treat the same rows in different order as equal.
    q_unordered = "What are the names of all vendors?"
    a = FakeNode("a", FakeState(q_unordered, "SELECT vendor_name FROM vendors", result([["A"], ["B"]])))
    b = FakeNode("b", FakeState(q_unordered, "SELECT vendor_name FROM vendors", result([["B"], ["A"]])))
    if get_result_fingerprint(a) != get_result_fingerprint(b):
        raise AssertionError("unordered equivalent results should share a fingerprint")

    # 3. Ordered questions preserve row order.
    q_ordered = "Show project names and approved budgets ordered from highest to lowest budget."
    c = FakeNode("c", FakeState(q_ordered, "SELECT project_name, approved_budget FROM projects ORDER BY approved_budget DESC", result([["P1", 200], ["P2", 100]])))
    d = FakeNode("d", FakeState(q_ordered, "SELECT project_name, approved_budget FROM projects ORDER BY approved_budget DESC", result([["P2", 100], ["P1", 200]])))
    if get_result_fingerprint(c) == get_result_fingerprint(d):
        raise AssertionError("ordered results must remain order-sensitive")

    # 4. Final reward must be recomputed when the peer set changes; a stale
    # cached 1.0 from a one-node context must not be reused.
    clear_reward_cache()
    target = FakeNode("target", FakeState(q_unordered, "SELECT vendor_name FROM vendors", result([["A"]])))
    peer = FakeNode("peer", FakeState(q_unordered, "SELECT vendor_name FROM vendors WHERE vendor_name = 'B'", result([["B"]])))

    first = calculate_terminal_reward(target, terminal_nodes=[target])
    second = calculate_terminal_reward(target, terminal_nodes=[target, peer])
    assert_close(first, 1.0)
    # With two semantically-valid but disagreeing unique SQL forms:
    # 0.75 semantic base + 0.20*0.5 result consistency + 0.05*0.5 SQL support
    # = 0.875.
    assert_close(second, 0.875)

    # 5. Semantically invalid executable peers must not vote in consensus.
    clear_reward_cache()
    invalid_peer = FakeNode(
        "invalid-peer",
        FakeState(
            q_unordered,
            "SELECT project_name FROM projects",
            result([["Wrong"]], semantic_success=False),
        ),
    )
    score = calculate_terminal_reward(target, terminal_nodes=[target, invalid_peer])
    assert_close(score, 1.0)

    # 6. Exact SQL support is only a small tie-breaker. With identical semantic
    # quality and identical execution results, the SQL form reproduced by more
    # terminal rollouts must rank higher.
    clear_reward_cache()
    shared_rows = [["Project Delta", 130250000, 74.43]]
    q_rank = "Which project has the highest total expenses, and how much of its approved budget has already been spent as a percentage?"

    sql_a = "SELECT project_name, total_expenses, percentage_spent FROM answer_a"
    sql_b = "SELECT project_name, total_expenses, percentage_spent FROM answer_b"
    sql_c = "SELECT project_name, total_expenses, percentage_spent FROM answer_c"

    nodes = [
        FakeNode("a1", FakeState(q_rank, sql_a, result(shared_rows))),
        FakeNode("a2", FakeState(q_rank, sql_a, result(shared_rows))),
        FakeNode("a3", FakeState(q_rank, sql_a, result(shared_rows))),
        FakeNode("b1", FakeState(q_rank, sql_b, result(shared_rows))),
        FakeNode("b2", FakeState(q_rank, sql_b, result(shared_rows))),
        FakeNode("c1", FakeState(q_rank, sql_c, result(shared_rows))),
    ]

    score_a = calculate_terminal_reward(nodes[0], terminal_nodes=nodes)
    score_b = calculate_terminal_reward(nodes[3], terminal_nodes=nodes)
    score_c = calculate_terminal_reward(nodes[5], terminal_nodes=nodes)

    if not (score_a > score_b > score_c):
        raise AssertionError(
            f"expected SQL-support ranking a>b>c, got {score_a}, {score_b}, {score_c}"
        )

    # 7. Semantic quality still dominates the small support tie-breaker. A
    # frequently repeated lower-quality SQL form must not outrank a cleaner
    # equally-correct candidate merely because it occurred more often.
    clear_reward_cache()
    low_quality_nodes = [
        FakeNode(
            f"low-{i}",
            FakeState(
                q_rank,
                sql_b,
                result(shared_rows, semantic_score=0.90),
            ),
        )
        for i in range(5)
    ]
    clean = FakeNode(
        "clean",
        FakeState(q_rank, sql_c, result(shared_rows, semantic_score=1.0)),
    )
    peer_set = low_quality_nodes + [clean]
    low_score = calculate_terminal_reward(low_quality_nodes[0], terminal_nodes=peer_set)
    clean_score = calculate_terminal_reward(clean, terminal_nodes=peer_set)

    if not clean_score > low_score:
        raise AssertionError(
            f"semantic quality must dominate SQL support: clean={clean_score}, low={low_score}"
        )

    print("Reward runtime scoring tests: 7/7 passed")


if __name__ == "__main__":
    main()