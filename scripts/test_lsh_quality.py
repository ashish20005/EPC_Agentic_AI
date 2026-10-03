from __future__ import annotations

from app.value_retrieval.index import (
    LSH_THRESHOLD,
    build_value_lsh_index,
    normalize_value_text,
)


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


def print_candidates(candidates) -> None:
    """Print returned LSH candidates with their database locations."""
    if not candidates:
        print("Candidates: NONE")
        return

    print("Candidates:")

    for candidate in candidates:
        print(
            "  - "
            f"{candidate.table_name}."
            f"{candidate.column_name}"
            f" = {candidate.value!r}"
        )


def run_positive_tests(index) -> bool:
    """
    Check whether abbreviation/typo queries retrieve
    their expected real database entity.
    """
    print()
    print("=" * 70)
    print("LSH RECALL TESTS")
    print("=" * 70)

    all_passed = True

    for query, expected_value in TEST_CASES:
        print()
        print("-" * 70)
        print(f"QUERY: {query!r}")
        print(f"EXPECTED: {expected_value!r}")

        candidates = index.query(query)

        found = contains_expected(
            candidates,
            expected_value,
        )

        print(f"FOUND: {found}")

        print_candidates(candidates)

        if found:
            print("RESULT: PASS")
        else:
            print("RESULT: FAIL")
            all_passed = False

    return all_passed


def run_single_token_precision_test(index) -> bool:
    """
    Make sure the LSH abbreviation improvements do not
    cause the single word 'solar' to strongly retrieve
    SolarEdge Components.
    """
    print()
    print("=" * 70)
    print("SINGLE-TOKEN PRECISION GUARD")
    print("=" * 70)

    query = "solar"

    candidates = index.query(query)

    solar_edge_found = contains_expected(
        candidates,
        "SolarEdge Components",
    )

    print()
    print(f"QUERY: {query!r}")

    print_candidates(candidates)

    print()
    print(
        "SolarEdge Components incorrectly retrieved:",
        solar_edge_found,
    )

    passed = not solar_edge_found

    if passed:
        print("RESULT: PASS")
    else:
        print("RESULT: FAIL")

    return passed


def main() -> None:
    print()
    print("=" * 70)
    print("EPC VALUE RETRIEVAL - MINHASH LSH QUALITY TEST")
    print("=" * 70)

    print()
    print("Building value LSH index...")

    index = build_value_lsh_index()

    print("LSH index built successfully.")

    print()
    print(
        "LSH threshold:",
        LSH_THRESHOLD,
    )

    print(
        "Indexed database values:",
        len(index.values_by_id),
    )

    recall_passed = run_positive_tests(index)

    precision_passed = (
        run_single_token_precision_test(index)
    )

    print()
    print("=" * 70)
    print("FINAL RESULT")
    print("=" * 70)

    if recall_passed and precision_passed:
        print(
            "PASS - All abbreviation recall tests passed "
            "and the single-token precision guard passed."
        )

    else:
        if not recall_passed:
            print(
                "FAIL - One or more expected database "
                "entities were not retrieved by LSH."
            )

        if not precision_passed:
            print(
                "FAIL - Single-token 'solar' incorrectly "
                "retrieved SolarEdge Components."
            )


if __name__ == "__main__":
    main()