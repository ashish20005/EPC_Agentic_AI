"""
Ported from scripts/test_lsh_quality.py (plan step 0.7).

Checks the MinHash LSH value index finds abbreviated/typo'd entity names but not "solar" -> SolarEdge.

The script printed PASS/FAIL per case and a final verdict without failing the
process. Its verdicts are now assertions; the baseline run printed PASS for
every case.
"""

from __future__ import annotations

import pytest

from app.value_retrieval.index import (
    build_value_lsh_index,
    normalize_value_text,
)

pytestmark = pytest.mark.unit


TEST_CASES = [
    (
        "Reinf Barr",
        "Reinforcement Bar",
    ),
    (
        "Solar PV Mod",
        "Solar PV Module",
    ),
    (
        "FlowLe Pip Solutons",
        "FlowLine Piping Solutions",
    ),
    (
        "FoundWorks Inda",
        "FoundationWorks India",
    ),
    (
        "solar comp",
        "SolarEdge Components",
    ),
]


def normalize(value: object) -> str:
    """Normalize a value for case-insensitive comparison."""
    return normalize_value_text(str(value))


def candidate_values(candidates) -> list[str]:
    """Extract readable database values from LSH candidates."""
    return [
        str(candidate.value)
        for candidate in candidates
    ]


def contains_expected(
    candidates,
    expected_value: str,
) -> bool:
    """Check whether the expected DB value is in the LSH shortlist."""
    expected_normalized = normalize(expected_value)

    return any(
        normalize(candidate.value)
        == expected_normalized
        for candidate in candidates
    )


@pytest.fixture(scope="module")
def index():
    return build_value_lsh_index()


@pytest.mark.parametrize(("query", "expected_value"), TEST_CASES)
def test_lsh_recall(index, query: str, expected_value: str) -> None:
    """
    Abbreviation/typo queries retrieve their expected real database entity.
    """
    candidates = index.query(query)

    assert contains_expected(candidates, expected_value), (
        query,
        candidate_values(candidates),
    )


def test_single_token_precision_guard(index) -> None:
    """
    The LSH abbreviation improvements must not make the single word 'solar'
    strongly retrieve SolarEdge Components.
    """
    candidates = index.query("solar")

    assert not contains_expected(
        candidates,
        "SolarEdge Components",
    ), candidate_values(candidates)
