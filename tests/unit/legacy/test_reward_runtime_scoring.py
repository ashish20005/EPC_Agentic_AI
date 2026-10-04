"""
Ported from scripts/test_reward_runtime_scoring.py (plan step 0.7).

Checks runtime reward weights, result fingerprints and terminal-reward
consensus / SQL-support tie-breaking.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from app.alpha_sql.scoring.execution_results import get_result_fingerprint
from app.alpha_sql.scoring.reward_cache import clear_reward_cache
from app.alpha_sql.scoring.terminal_reward import (
    calculate_terminal_reward,
    combine_runtime_reward,
)

pytestmark = pytest.mark.unit

Q_UNORDERED = "What are the names of all vendors?"
Q_ORDERED = (
    "Show project names and approved budgets ordered from highest to lowest budget."
)
Q_RANK = (
    "Which project has the highest total expenses, and how much of its approved "
    "budget has already been spent as a percentage?"
)
SHARED_ROWS = [["Project Delta", 130250000, 74.43]]
SQL_A = "SELECT project_name, total_expenses, percentage_spent FROM answer_a"
SQL_B = "SELECT project_name, total_expenses, percentage_spent FROM answer_b"
SQL_C = "SELECT project_name, total_expenses, percentage_spent FROM answer_c"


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


def result(
    rows, *, semantic_score: float = 1.0, semantic_success: bool = True
) -> dict[str, Any]:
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


@pytest.fixture(autouse=True)
def _clean_reward_cache():
    clear_reward_cache()
    yield
    clear_reward_cache()


def test_reward_weights():
    assert combine_runtime_reward(1.0, 1.0) == pytest.approx(1.0, abs=1e-6)
    assert combine_runtime_reward(0.88, 1.0) == pytest.approx(0.88, abs=1e-6)
    assert combine_runtime_reward(1.0, 0.5) == pytest.approx(0.90, abs=1e-6)


def test_unordered_question_ignores_row_order():
    a = FakeNode(
        "a",
        FakeState(
            Q_UNORDERED, "SELECT vendor_name FROM vendors", result([["A"], ["B"]])
        ),
    )
    b = FakeNode(
        "b",
        FakeState(
            Q_UNORDERED, "SELECT vendor_name FROM vendors", result([["B"], ["A"]])
        ),
    )
    assert get_result_fingerprint(a) == get_result_fingerprint(b)


def test_ordered_question_keeps_row_order():
    sql = "SELECT project_name, approved_budget FROM projects ORDER BY approved_budget DESC"
    c = FakeNode("c", FakeState(Q_ORDERED, sql, result([["P1", 200], ["P2", 100]])))
    d = FakeNode("d", FakeState(Q_ORDERED, sql, result([["P2", 100], ["P1", 200]])))
    assert get_result_fingerprint(c) != get_result_fingerprint(d)


def _target() -> FakeNode:
    return FakeNode(
        "target",
        FakeState(Q_UNORDERED, "SELECT vendor_name FROM vendors", result([["A"]])),
    )


def test_reward_is_recomputed_when_peer_set_changes():
    # A stale cached 1.0 from a one-node context must not be reused.
    target = _target()
    peer = FakeNode(
        "peer",
        FakeState(
            Q_UNORDERED,
            "SELECT vendor_name FROM vendors WHERE vendor_name = 'B'",
            result([["B"]]),
        ),
    )

    first = calculate_terminal_reward(target, terminal_nodes=[target])
    second = calculate_terminal_reward(target, terminal_nodes=[target, peer])
    assert first == pytest.approx(1.0, abs=1e-6)
    # 0.75 semantic base + 0.20*0.5 result consistency + 0.05*0.5 SQL support = 0.875.
    assert second == pytest.approx(0.875, abs=1e-6)


def test_semantically_invalid_peers_do_not_vote():
    target = _target()
    invalid_peer = FakeNode(
        "invalid-peer",
        FakeState(
            Q_UNORDERED,
            "SELECT project_name FROM projects",
            result([["Wrong"]], semantic_success=False),
        ),
    )
    score = calculate_terminal_reward(target, terminal_nodes=[target, invalid_peer])
    assert score == pytest.approx(1.0, abs=1e-6)


def test_sql_support_breaks_ties():
    nodes = [
        FakeNode("a1", FakeState(Q_RANK, SQL_A, result(SHARED_ROWS))),
        FakeNode("a2", FakeState(Q_RANK, SQL_A, result(SHARED_ROWS))),
        FakeNode("a3", FakeState(Q_RANK, SQL_A, result(SHARED_ROWS))),
        FakeNode("b1", FakeState(Q_RANK, SQL_B, result(SHARED_ROWS))),
        FakeNode("b2", FakeState(Q_RANK, SQL_B, result(SHARED_ROWS))),
        FakeNode("c1", FakeState(Q_RANK, SQL_C, result(SHARED_ROWS))),
    ]

    score_a = calculate_terminal_reward(nodes[0], terminal_nodes=nodes)
    score_b = calculate_terminal_reward(nodes[3], terminal_nodes=nodes)
    score_c = calculate_terminal_reward(nodes[5], terminal_nodes=nodes)

    assert score_a > score_b > score_c, (score_a, score_b, score_c)


def test_semantic_quality_dominates_sql_support():
    low_quality_nodes = [
        FakeNode(
            f"low-{i}",
            FakeState(Q_RANK, SQL_B, result(SHARED_ROWS, semantic_score=0.90)),
        )
        for i in range(5)
    ]
    clean = FakeNode(
        "clean", FakeState(Q_RANK, SQL_C, result(SHARED_ROWS, semantic_score=1.0))
    )
    peer_set = low_quality_nodes + [clean]

    low_score = calculate_terminal_reward(low_quality_nodes[0], terminal_nodes=peer_set)
    clean_score = calculate_terminal_reward(clean, terminal_nodes=peer_set)

    assert clean_score > low_score, (clean_score, low_score)
