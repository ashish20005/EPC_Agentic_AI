from __future__ import annotations

from app.alpha_sql.query_complexity import (
    QueryComplexity,
    choose_rollout_count,
    classify_query_complexity,
)
from app.database.schema_reader import format_schema_for_llm


CASES = (
    # Direct retrieval/filter: should clearly stay on the small budget.
    (
        "direct vendor listing",
        "What are the names of all vendors?",
        QueryComplexity.SIMPLE,
        6,
    ),
    (
        "direct status filter",
        "Which projects are active?",
        QueryComplexity.SIMPLE,
        6,
    ),

    # Important edge: JOIN/aggregate alone must NOT automatically mean complex.
    (
        "single aggregate ranking",
        "Which vendor has the most purchase orders?",
        QueryComplexity.SIMPLE,
        6,
    ),
    (
        "single aggregate total ranking",
        "Which material had the highest total ordered quantity?",
        QueryComplexity.SIMPLE,
        6,
    ),

    # Derived metric + ranking is genuinely staged reasoning.
    (
        "budget percentage ranking",
        "Which project has spent the highest percentage of its approved budget?",
        QueryComplexity.COMPLEX,
        12,
    ),

    # Multiple outputs + aggregation + preservation/join requirements.
    (
        "material delivery balance",
        (
            "Which materials have not been fully delivered? "
            "Show project, PO, vendor, ordered quantity, "
            "delivered quantity and remaining quantity."
        ),
        QueryComplexity.COMPLEX,
        12,
    ),

    # Independent aggregates that must be compared.
    (
        "PO-versus-expense comparison",
        (
            "For each project compare total PO amount with total expenses, "
            "calculate the difference, and identify the largest difference."
        ),
        QueryComplexity.COMPLEX,
        12,
    ),
)


def main() -> None:
    schema = format_schema_for_llm()

    passed = 0

    for name, question, expected_class, expected_rollouts in CASES:
        result = classify_query_complexity(
            question=question,
            database_schema=schema,
        )
        rollouts = choose_rollout_count(result)

        print("=" * 88)
        print(f"CASE: {name}")
        print(f"QUESTION: {question}")
        print(
            "CLASSIFIER: "
            f"{result.complexity.value.upper()} "
            f"confidence={result.confidence:.2f}"
        )
        print(f"REASON: {result.reason}")
        print(f"ROLLOUTS: {rollouts}")
        print(
            "EXPECTED: "
            f"{expected_class.value.upper()} / {expected_rollouts}"
        )

        ok = (
            result.complexity == expected_class
            and rollouts == expected_rollouts
        )

        if ok:
            passed += 1
            print("PASS")
        else:
            print("FAIL")

    print("=" * 88)
    print(
        f"QUERY COMPLEXITY LIVE EDGE BENCHMARK: "
        f"{passed}/{len(CASES)} PASSED"
    )

    assert passed == len(CASES), (
        "One or more live classifier edge cases were misclassified. "
        "Use the printed class/confidence/reason to patch the classifier "
        "prompt or deterministic guard; do not change rollout counts blindly."
    )


if __name__ == "__main__":
    main()
