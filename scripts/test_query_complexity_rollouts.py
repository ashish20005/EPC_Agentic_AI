from __future__ import annotations

from app.alpha_sql.query_complexity import (
    QueryComplexity,
    QueryComplexityResult,
    parse_complexity_response,
)
from research.rollout_budget import choose_rollout_count


def main() -> None:
    # ---------------------------------------------------------
    # Standard SIMPLE response
    # ---------------------------------------------------------
    parsed_simple = parse_complexity_response(
        "COMPLEXITY: SIMPLE\n"
        "CONFIDENCE: 0.93\n"
        "REASON: One clear retrieval objective."
    )

    assert (
        parsed_simple.complexity
        == QueryComplexity.SIMPLE
    )
    assert parsed_simple.confidence == 0.93
    assert choose_rollout_count(
        parsed_simple
    ) == 6

    # ---------------------------------------------------------
    # Standard COMPLEX response
    # ---------------------------------------------------------
    parsed_complex = parse_complexity_response(
        "COMPLEXITY: COMPLEX\n"
        "CONFIDENCE: 0.95\n"
        "REASON: Multiple dependent aggregations."
    )

    assert (
        parsed_complex.complexity
        == QueryComplexity.COMPLEX
    )
    assert choose_rollout_count(
        parsed_complex
    ) == 12

    # ---------------------------------------------------------
    # SIMPLE but low confidence
    # ---------------------------------------------------------
    low_confidence_simple = (
        QueryComplexityResult(
            complexity=QueryComplexity.SIMPLE,
            confidence=0.79,
            reason=(
                "Uncertain simple classification."
            ),
        )
    )

    assert choose_rollout_count(
        low_confidence_simple
    ) == 12

    # ---------------------------------------------------------
    # Malformed classifier response
    # ---------------------------------------------------------
    malformed = parse_complexity_response(
        "I am not sure."
    )

    assert (
        malformed.complexity
        == QueryComplexity.COMPLEX
    )
    assert malformed.confidence == 0.0
    assert choose_rollout_count(
        malformed
    ) == 12

    # ---------------------------------------------------------
    # JSON response
    # ---------------------------------------------------------
    parsed_json = parse_complexity_response(
        '{"complexity":"simple",'
        '"confidence":0.91,'
        '"reason":"Single objective."}'
    )

    assert (
        parsed_json.complexity
        == QueryComplexity.SIMPLE
    )
    assert choose_rollout_count(
        parsed_json
    ) == 6

    # ---------------------------------------------------------
    # Percentage confidence:
    # CONFIDENCE: 95%
    # ---------------------------------------------------------
    parsed_percentage = (
        parse_complexity_response(
            "COMPLEXITY: SIMPLE\n"
            "CONFIDENCE: 95%\n"
            "REASON: Direct filtering objective."
        )
    )

    assert (
        parsed_percentage.complexity
        == QueryComplexity.SIMPLE
    )
    assert parsed_percentage.confidence == 0.95
    assert choose_rollout_count(
        parsed_percentage
    ) == 6

    # ---------------------------------------------------------
    # Whole-number confidence:
    # CONFIDENCE: 95
    # ---------------------------------------------------------
    parsed_whole_number = (
        parse_complexity_response(
            "COMPLEXITY: SIMPLE\n"
            "CONFIDENCE: 95\n"
            "REASON: Direct status lookup."
        )
    )

    assert (
        parsed_whole_number.complexity
        == QueryComplexity.SIMPLE
    )
    assert (
        parsed_whole_number.confidence
        == 0.95
    )
    assert choose_rollout_count(
        parsed_whole_number
    ) == 6

    # ---------------------------------------------------------
    # Exact example we care about:
    # "Which projects are active?"
    #
    # The parser receives Qwen's response, not the
    # original question itself.
    # ---------------------------------------------------------
    active_projects_response = (
        parse_complexity_response(
            "COMPLEXITY: SIMPLE\n"
            "CONFIDENCE: 0.98\n"
            "REASON: "
            "Single direct project-status filtering "
            "objective."
        )
    )

    assert (
        active_projects_response.complexity
        == QueryComplexity.SIMPLE
    )
    assert choose_rollout_count(
        active_projects_response
    ) == 6

    print(
        "PASS | SIMPLE high-confidence "
        "-> 6 rollouts"
    )
    print(
        "PASS | COMPLEX "
        "-> 12 rollouts"
    )
    print(
        "PASS | SIMPLE low-confidence "
        "-> 12 rollouts"
    )
    print(
        "PASS | malformed classifier output "
        "-> safe 12-rollout fallback"
    )
    print(
        "PASS | JSON classifier output "
        "is tolerated"
    )
    print(
        "PASS | 95% confidence "
        "-> parsed as 0.95 -> 6 rollouts"
    )
    print(
        "PASS | whole-number 95 confidence "
        "-> parsed as 0.95 -> 6 rollouts"
    )
    print(
        "PASS | active-project classification "
        "-> 6 rollouts"
    )


if __name__ == "__main__":
    main()