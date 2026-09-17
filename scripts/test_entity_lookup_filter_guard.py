from __future__ import annotations

from types import SimpleNamespace

import app.alpha_sql.action_executor as action_executor


FILTER_QUESTION = (
    "give me contractor name and specilisation for completion percent is 100"
)

FILTER_VARIANTS = (
    FILTER_QUESTION,
    "give me contractor name and specialisation for completion percentage = 100",
    "show vendor names for performance rating >= 4",
    "show project name for approved budget > 100000",
    "show material name for standard cost is 68000",
)

POSITIVE_ENTITY_CASES = (
    (
        "Show me the contractor id of FoundtionWorks Inda, its correct contractor "
        "name, and all activity ids",
        ("contractor_name", "FoundtionWorks Inda"),
    ),
    (
        "Find Sola PV duel and show its material id and correct material name.",
        ("material_name", "Sola PV duel"),
    ),
    (
        "Show me all the details of the vendor whose vendor name is ElectroTech Systems",
        ("vendor_name", "ElectroTech Systems"),
    ),
)


def check(label: str, fn) -> None:
    try:
        fn()
    except Exception:
        print(f"{label}: FAIL")
        raise
    print(f"{label}: PASS")


def test_filter_clauses_are_not_named_entities() -> None:
    for question in FILTER_VARIANTS:
        detected = action_executor._detect_explicit_named_entity_lookup(question)
        if detected is not None:
            raise AssertionError(
                "filter predicate was misclassified as an explicit named entity: "
                f"question={question!r}, detected={detected!r}"
            )


def test_completion_filter_no_longer_forces_contractor_grounding() -> None:
    original_retriever = action_executor.retrieve_relevant_values
    try:
        # Empty retrieval is intentional. If this output-only contractor wording is
        # still falsely treated as an explicit contractor lookup, the fail-closed
        # validator will emit the exact grounding error seen in the runtime log.
        action_executor.retrieve_relevant_values = lambda **_kwargs: []
        state = SimpleNamespace(question=FILTER_QUESTION)
        errors = action_executor.validate_required_retrieved_entity_filter(
            state,
            """
            SELECT c.contractor_name, c.specialisation
            FROM contractors c
            JOIN construction_activities ca
              ON ca.contractor_id = c.contractor_id
            WHERE ca.completion_percentage = 100;
            """.strip(),
        )
    finally:
        action_executor.retrieve_relevant_values = original_retriever

    if errors:
        raise AssertionError(
            "completion_percentage filter should not require a named contractor; "
            f"errors={errors}"
        )


def test_real_named_entity_lookups_still_detected() -> None:
    for question, expected in POSITIVE_ENTITY_CASES:
        detected = action_executor._detect_explicit_named_entity_lookup(question)
        if detected != expected:
            raise AssertionError(
                f"real entity lookup changed: question={question!r}, "
                f"expected={expected!r}, detected={detected!r}"
            )


def test_fail_closed_behavior_is_preserved_for_real_entity_lookup() -> None:
    original_retriever = action_executor.retrieve_relevant_values
    try:
        action_executor.retrieve_relevant_values = lambda **_kwargs: []
        state = SimpleNamespace(
            question=(
                "Show me the contractor id of FoundtionWorks Inda, its correct "
                "contractor name, and all activity ids"
            )
        )
        errors = action_executor.validate_required_retrieved_entity_filter(
            state,
            "SELECT contractor_id, contractor_name FROM contractors;",
        )
    finally:
        action_executor.retrieve_relevant_values = original_retriever

    if not errors or "Explicit entity lookup could not be grounded" not in errors[0]:
        raise AssertionError(
            "real explicit entity lookups must remain fail-closed when retrieval "
            f"cannot ground them; errors={errors}"
        )


def main() -> None:
    print("ENTITY LOOKUP / FILTER-PREDICATE REGRESSION TEST")
    print("=" * 58)
    tests = (
        ("filter predicates are not named entities", test_filter_clauses_are_not_named_entities),
        (
            "completion filter does not force contractor grounding",
            test_completion_filter_no_longer_forces_contractor_grounding,
        ),
        ("real named entity lookups still work", test_real_named_entity_lookups_still_detected),
        (
            "real entity lookup remains fail-closed",
            test_fail_closed_behavior_is_preserved_for_real_entity_lookup,
        ),
    )

    for label, fn in tests:
        check(label, fn)

    print("\nFINAL RESULT: PASS")


if __name__ == "__main__":
    main()
