"""
Ported from scripts/test_value_retrieval.py (plan step 0.7).

Checks the value-retrieval pipeline for misspelt entity names: raw LSH pool,
table-context filter, final ranking and strong entity grounding; plus a
single-token precision guard.

The script printed PASS/FAIL without exiting non-zero; every case printed PASS
on the 2026-10-03 baseline, so the PASS conditions are asserted here.
"""

from __future__ import annotations

import pytest

from app.value_retrieval import retriever
from app.value_retrieval.retriever import (
    rebuild_value_index,
    retrieve_lsh_candidates,
    retrieve_relevant_values,
)
from app.value_retrieval.candidates import filter_candidates_by_table_context
from app.value_retrieval.scoring import is_strong_entity_grounding_candidate

pytestmark = pytest.mark.unit

TEST_CASES = [
    {
        "name": "Reinf Barr",
        "question": (
            "Give me the material id, correct material name "
            "and standard cost of Reinf Barr, and show the "
            "purchase order item ids where this material "
            "was ordered."
        ),
        "expected_column": "material_name",
        "expected_value": "Reinforcement Bar",
    },
    {
        "name": "Solar PV Mod",
        "question": (
            "Find Solar PV Mod and show its material id and "
            "correct material name. Then show the PO item id, "
            "PO id, PO number, project id, project name, "
            "vendor id and vendor name for every order "
            "containing this material."
        ),
        "expected_column": "material_name",
        "expected_value": "Solar PV Module",
    },
    {
        "name": "FlowLine typo",
        "question": (
            "Find FlowLe Pip Solutons and show its vendor id, "
            "vendor name, PO ids, PO numbers and the material "
            "ids of everything ordered from this vendor."
        ),
        "expected_column": "vendor_name",
        "expected_value": "FlowLine Piping Solutions",
    },
    {
        "name": "FoundationWorks typo",
        "question": (
            "show me the contractor id of FoundWorks Inda, "
            "its correct contractor name, and all activity ids, "
            "activity names and project ids for activities "
            "handled by this contractor."
        ),
        "expected_column": "contractor_name",
        "expected_value": "FoundationWorks India",
    },
]


def normalize(value: object) -> str:
    return " ".join(str(value).strip().casefold().split())


def candidate_matches(candidate, expected_column: str, expected_value: str) -> bool:
    return candidate.column_name.casefold() == expected_column.casefold() and normalize(
        candidate.value
    ) == normalize(expected_value)


def raw_candidate_matches(
    candidate_data, expected_column: str, expected_value: str
) -> bool:
    return candidate_matches(candidate_data[0], expected_column, expected_value)


@pytest.fixture(scope="module", autouse=True)
def _fresh_value_index():
    """The script rebuilt the MinHash LSH index first; do the same, once."""

    retriever.retrieve_relevant_values.cache_clear()
    index = rebuild_value_index()
    assert len(index.values_by_id) > 0
    yield
    retriever.retrieve_relevant_values.cache_clear()


@pytest.mark.parametrize("case", TEST_CASES, ids=[case["name"] for case in TEST_CASES])
def test_one_case(case):
    question = case["question"]
    expected_column = case["expected_column"]
    expected_value = case["expected_value"]

    # 1. Raw LSH candidates.
    raw_lsh_candidates = retrieve_lsh_candidates(question)
    assert any(
        raw_candidate_matches(data, expected_column, expected_value)
        for data in raw_lsh_candidates.values()
    ), "raw LSH pool does not contain the expected value"

    # 2. Table-context filter.
    filtered_candidates = filter_candidates_by_table_context(
        question=question,
        candidates=raw_lsh_candidates,
    )
    assert any(
        raw_candidate_matches(data, expected_column, expected_value)
        for data in filtered_candidates.values()
    ), "table-context filter dropped the expected value"

    # 3. Complete retriever.
    final_expected_candidate = next(
        (
            candidate
            for candidate in retrieve_relevant_values(question)
            if candidate_matches(candidate, expected_column, expected_value)
        ),
        None,
    )
    assert final_expected_candidate is not None, (
        "final ranking does not contain the expected value"
    )

    # 4. Strong entity grounding.
    assert is_strong_entity_grounding_candidate(final_expected_candidate)


def test_single_token_precision():
    bad_match = False
    for candidate in retrieve_relevant_values("solar"):
        if (
            candidate.column_name.casefold() == "vendor_name"
            and normalize(candidate.value) == normalize("SolarEdge Components")
            and is_strong_entity_grounding_candidate(candidate)
        ):
            bad_match = True

    assert not bad_match, "SolarEdge Components incorrectly became a strong entity"
