"""
Ported from scripts/test_recovery_confidence_diagnostics.py (plan step 0.7).

Checks should_stop_recovery_search_early: low quality is explained in the
reason; high-quality agreement can stop the recovery search.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from app.alpha_sql.search.recovery import should_stop_recovery_search_early

pytestmark = pytest.mark.unit


@dataclass
class FakeState:
    sql: str
    quality: float
    question: str = "test recovery confidence"
    execution_error: str | None = None

    def __post_init__(self) -> None:
        self.execution_result = {
            "success": True,
            "semantic_success": True,
            "semantic_errors": [],
            "semantic_warnings": [],
            "semantic_quality_score": self.quality,
            "value_grounding_success": True,
            "value_grounding_errors": [],
            "columns": ["value"],
            "rows": [[1]],
        }

    def current_sql(self) -> str:
        return self.sql


@dataclass
class FakeNode:
    state: FakeState


def node(sql: str, quality: float) -> FakeNode:
    return FakeNode(FakeState(sql=sql, quality=quality))


def test_low_quality_is_explained():
    low_quality = [
        node("SELECT 1;", 0.76),
        node("SELECT value FROM demo;", 0.72),
    ]
    stop, reason = should_stop_recovery_search_early(
        low_quality, recovery_nodes=low_quality
    )
    assert not stop, reason
    assert "no-high-quality-recovery-evidence" in reason
    assert "max_quality=0.760" in reason
    assert "threshold=0.95" in reason


def test_high_quality_agreement_can_stop():
    high_quality_diverse = [
        node("SELECT 1 AS value;", 0.99),
        node("SELECT CAST(1 AS INTEGER) AS value;", 0.99),
        node("SELECT 1 AS value;", 0.99),
    ]
    stop, reason = should_stop_recovery_search_early(
        high_quality_diverse,
        recovery_nodes=high_quality_diverse,
    )
    assert stop, reason


def test_four_matching_same_sql_occurrences_can_stop():
    same_sql_four = [node("SELECT 1 AS value;", 0.99) for _ in range(4)]
    stop, reason = should_stop_recovery_search_early(
        same_sql_four, recovery_nodes=same_sql_four
    )
    assert stop, reason
