"""
Ported from scripts/test_query_complexity_safety_guard.py (plan step 0.7).

Checks the guard that overrides a SIMPLE classification to COMPLEX for
multi-aggregate questions.

Note: the script had no main(), so running it as a module executed nothing.
"""

from __future__ import annotations

import pytest

from app.alpha_sql.query_complexity import (
    QueryComplexity,
    QueryComplexityResult,
    _apply_complexity_safety_guard,
)
from research.rollout_budget import choose_rollout_count

pytestmark = pytest.mark.unit


def simple(reason: str) -> QueryComplexityResult:
    return QueryComplexityResult(
        complexity=QueryComplexity.SIMPLE,
        confidence=0.95,
        reason=reason,
        raw_response="",
    )


def test_simple_material_aggregate_ranking_stays_simple():
    result = _apply_complexity_safety_guard(
        "Which material had the highest total ordered quantity?",
        simple(
            "One aggregate-ranking objective: sum ordered quantity "
            "per material and return the highest."
        ),
    )
    assert result.complexity == QueryComplexity.SIMPLE
    assert choose_rollout_count(result) == 6


def test_direct_vendor_listing_stays_simple():
    result = _apply_complexity_safety_guard(
        "What are the names of all vendors?",
        simple("Direct retrieval with no complex reasoning stages."),
    )
    assert result.complexity == QueryComplexity.SIMPLE
    assert choose_rollout_count(result) == 6


def test_budget_percentage_ranking_forced_complex():
    result = _apply_complexity_safety_guard(
        "Which project has spent the highest percentage of its approved budget?",
        simple(
            "Multiple steps of aggregation and calculation, "
            "making it a complex reasoning task."
        ),
    )
    assert result.complexity == QueryComplexity.COMPLEX
    assert choose_rollout_count(result) == 12


def test_delivery_balance_forced_complex():
    result = _apply_complexity_safety_guard(
        (
            "Which materials have not been fully delivered? "
            "Show project, PO, vendor, ordered quantity, delivered quantity "
            "and remaining quantity."
        ),
        simple(
            "Requires multiple independently aggregated data sets, "
            "making it a complex query."
        ),
    )
    assert result.complexity == QueryComplexity.COMPLEX
    assert choose_rollout_count(result) == 12


def test_two_aggregate_comparison_forced_complex():
    result = _apply_complexity_safety_guard(
        (
            "For each project compare total PO amount with total expenses, "
            "calculate the difference, and identify the largest difference."
        ),
        simple(
            "Requires multiple independently aggregated data sets "
            "and multi-hop reasoning."
        ),
    )
    assert result.complexity == QueryComplexity.COMPLEX
    assert choose_rollout_count(result) == 12
