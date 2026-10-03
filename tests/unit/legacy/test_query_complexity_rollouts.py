"""
Ported from scripts/test_query_complexity_rollouts.py (plan step 0.7).

Checks parsing of the complexity classifier reply and the rollout count
(6 for confident SIMPLE, 12 otherwise).
"""

from __future__ import annotations

import pytest

from app.alpha_sql.query_complexity import (
    QueryComplexity,
    QueryComplexityResult,
    parse_complexity_response,
)
from research.rollout_budget import choose_rollout_count

pytestmark = pytest.mark.unit


def test_simple_high_confidence_gets_6_rollouts():
    parsed = parse_complexity_response(
        "COMPLEXITY: SIMPLE\n"
        "CONFIDENCE: 0.93\n"
        "REASON: One clear retrieval objective."
    )
    assert parsed.complexity == QueryComplexity.SIMPLE
    assert parsed.confidence == 0.93
    assert choose_rollout_count(parsed) == 6


def test_complex_gets_12_rollouts():
    parsed = parse_complexity_response(
        "COMPLEXITY: COMPLEX\n"
        "CONFIDENCE: 0.95\n"
        "REASON: Multiple dependent aggregations."
    )
    assert parsed.complexity == QueryComplexity.COMPLEX
    assert choose_rollout_count(parsed) == 12


def test_simple_low_confidence_gets_12_rollouts():
    low_confidence_simple = QueryComplexityResult(
        complexity=QueryComplexity.SIMPLE,
        confidence=0.79,
        reason="Uncertain simple classification.",
    )
    assert choose_rollout_count(low_confidence_simple) == 12


def test_malformed_reply_falls_back_to_complex():
    malformed = parse_complexity_response("I am not sure.")
    assert malformed.complexity == QueryComplexity.COMPLEX
    assert malformed.confidence == 0.0
    assert choose_rollout_count(malformed) == 12


def test_json_reply_is_tolerated():
    parsed = parse_complexity_response(
        '{"complexity":"simple",'
        '"confidence":0.91,'
        '"reason":"Single objective."}'
    )
    assert parsed.complexity == QueryComplexity.SIMPLE
    assert choose_rollout_count(parsed) == 6


def test_percentage_confidence_is_parsed():
    parsed = parse_complexity_response(
        "COMPLEXITY: SIMPLE\n"
        "CONFIDENCE: 95%\n"
        "REASON: Direct filtering objective."
    )
    assert parsed.complexity == QueryComplexity.SIMPLE
    assert parsed.confidence == 0.95
    assert choose_rollout_count(parsed) == 6


def test_whole_number_confidence_is_parsed():
    parsed = parse_complexity_response(
        "COMPLEXITY: SIMPLE\n"
        "CONFIDENCE: 95\n"
        "REASON: Direct status lookup."
    )
    assert parsed.complexity == QueryComplexity.SIMPLE
    assert parsed.confidence == 0.95
    assert choose_rollout_count(parsed) == 6


def test_active_projects_classification_gets_6_rollouts():
    # The parser receives the model's reply, not the original question.
    parsed = parse_complexity_response(
        "COMPLEXITY: SIMPLE\n"
        "CONFIDENCE: 0.98\n"
        "REASON: "
        "Single direct project-status filtering "
        "objective."
    )
    assert parsed.complexity == QueryComplexity.SIMPLE
    assert choose_rollout_count(parsed) == 6
