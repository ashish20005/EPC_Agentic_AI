from __future__ import annotations

from app.value_retrieval.retriever import (
    filter_candidates_by_table_context,
    format_retrieved_values_for_prompt,
    is_strong_entity_grounding_candidate,
    rebuild_value_index,
    retrieve_lsh_candidates,
    retrieve_relevant_values,
)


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
    return " ".join(
        str(value)
        .strip()
        .casefold()
        .split()
    )


def candidate_matches(
    candidate,
    expected_column: str,
    expected_value: str,
) -> bool:
    return (
        candidate.column_name.casefold()
        == expected_column.casefold()
        and normalize(candidate.value)
        == normalize(expected_value)
    )


def raw_candidate_matches(
    candidate_data,
    expected_column: str,
    expected_value: str,
) -> bool:
    database_value = candidate_data[0]

    return (
        database_value.column_name.casefold()
        == expected_column.casefold()
        and normalize(database_value.value)
        == normalize(expected_value)
    )


def test_one_case(
    name: str,
    question: str,
    expected_column: str,
    expected_value: str,
) -> bool:

    print()
    print("=" * 80)
    print(f"TEST: {name}")
    print("=" * 80)

    print()
    print("QUESTION:")
    print(question)

    print()
    print(
        "EXPECTED:",
        f"{expected_column} = {expected_value!r}",
    )

    # ---------------------------------------------------------
    # 1. RAW LSH CANDIDATES
    # ---------------------------------------------------------

    raw_lsh_candidates = (
        retrieve_lsh_candidates(
            question
        )
    )

    raw_found = any(
        raw_candidate_matches(
            candidate_data,
            expected_column,
            expected_value,
        )
        for candidate_data
        in raw_lsh_candidates.values()
    )

    print()
    print(
        "RAW LSH POOL CONTAINS EXPECTED:",
        raw_found,
    )

    # ---------------------------------------------------------
    # 2. TABLE-CONTEXT FILTER
    # ---------------------------------------------------------

    filtered_candidates = (
        filter_candidates_by_table_context(
            question=question,
            candidates=raw_lsh_candidates,
        )
    )

    filtered_found = any(
        raw_candidate_matches(
            candidate_data,
            expected_column,
            expected_value,
        )
        for candidate_data
        in filtered_candidates.values()
    )

    print(
        "AFTER TABLE CONTEXT CONTAINS EXPECTED:",
        filtered_found,
    )

    # ---------------------------------------------------------
    # 3. COMPLETE RETRIEVER
    # ---------------------------------------------------------

    final_candidates = (
        retrieve_relevant_values(
            question
        )
    )

    final_expected_candidate = None

    for candidate in final_candidates:

        if candidate_matches(
            candidate,
            expected_column,
            expected_value,
        ):
            final_expected_candidate = candidate
            break

    final_found = (
        final_expected_candidate
        is not None
    )

    print(
        "FINAL RANKED RETRIEVER CONTAINS EXPECTED:",
        final_found,
    )

    # ---------------------------------------------------------
    # 4. STRONG ENTITY GROUNDING
    # ---------------------------------------------------------

    strong_grounding = False

    if final_expected_candidate is not None:
        strong_grounding = (
            is_strong_entity_grounding_candidate(
                final_expected_candidate
            )
        )

    print(
        "STRONG ENTITY GROUNDING:",
        strong_grounding,
    )

    # ---------------------------------------------------------
    # PRINT FINAL RANKING
    # ---------------------------------------------------------

    print()
    print("FINAL RANKED CANDIDATES")
    print("-" * 80)

    if not final_candidates:
        print("NONE")

    for rank, candidate in enumerate(
        final_candidates,
        start=1,
    ):

        strong = (
            is_strong_entity_grounding_candidate(
                candidate
            )
        )

        print()
        print(
            f"#{rank} "
            f"{candidate.qualified_column} "
            f"= {candidate.value!r}"
        )

        print(
            "  matched phrase:",
            repr(candidate.matched_phrase),
        )

        print(
            "  edit similarity:",
            f"{candidate.edit_similarity:.3f}",
        )

        print(
            "  normalized edit distance:",
            f"{candidate.normalized_edit_distance:.3f}",
        )

        print(
            "  embedding similarity:",
            f"{candidate.embedding_similarity:.3f}",
        )

        print(
            "  schema score:",
            f"{candidate.schema_context_score:.3f}",
        )

        print(
            "  combined rank:",
            f"{candidate.combined_rank_score:.3f}",
        )

        print(
            "  strong entity:",
            strong,
        )

    # ---------------------------------------------------------
    # RESULT
    # ---------------------------------------------------------

    passed = (
        raw_found
        and filtered_found
        and final_found
        and strong_grounding
    )

    print()
    print(
        "RESULT:",
        "PASS" if passed else "FAIL",
    )

    return passed


def test_single_token_precision() -> bool:

    print()
    print("=" * 80)
    print("SINGLE-TOKEN PRECISION GUARD")
    print("=" * 80)

    question = "solar"

    candidates = (
        retrieve_relevant_values(
            question
        )
    )

    bad_match = False

    print()
    print("QUESTION:", repr(question))

    for rank, candidate in enumerate(
        candidates,
        start=1,
    ):

        strong = (
            is_strong_entity_grounding_candidate(
                candidate
            )
        )

        print(
            f"#{rank}: "
            f"{candidate.qualified_column} "
            f"= {candidate.value!r} "
            f"| strong={strong}"
        )

        if (
            candidate.column_name.casefold()
            == "vendor_name"
            and normalize(candidate.value)
            == normalize(
                "SolarEdge Components"
            )
            and strong
        ):
            bad_match = True

    print()

    print(
        "SolarEdge Components incorrectly "
        "became strong entity:",
        bad_match,
    )

    passed = not bad_match

    print(
        "RESULT:",
        "PASS" if passed else "FAIL",
    )

    return passed


def main() -> None:

    print()
    print("=" * 80)
    print(
        "EPC VALUE RETRIEVAL - "
        "LSH TO STRONG-GROUNDING TEST"
    )
    print("=" * 80)

    print()
    print(
        "Rebuilding MinHash LSH index..."
    )

    index = rebuild_value_index()

    print(
        "Indexed database values:",
        len(index.values_by_id),
    )

    all_passed = True

    for test_case in TEST_CASES:

        passed = test_one_case(
            name=test_case["name"],
            question=test_case["question"],
            expected_column=(
                test_case[
                    "expected_column"
                ]
            ),
            expected_value=(
                test_case[
                    "expected_value"
                ]
            ),
        )

        if not passed:
            all_passed = False

    precision_passed = (
        test_single_token_precision()
    )

    if not precision_passed:
        all_passed = False

    print()
    print("=" * 80)
    print("FINAL RESULT")
    print("=" * 80)

    if all_passed:
        print(
            "PASS - LSH retrieval, table filtering, "
            "reranking and strong entity grounding "
            "all passed."
        )
    else:
        print(
            "FAIL - At least one stage of the "
            "value-retrieval pipeline failed."
        )


if __name__ == "__main__":
    main()