from __future__ import annotations

from app.alpha_sql.question_intent import (
    build_question_intent,
    detect_direct_projection_columns,
)
from app.alpha_sql.semantic_validator import validate_sql_semantics


QUESTION = "give me contractor name and specilisation for completion percent is 100"

CORRECT_SQL = """
SELECT DISTINCT
    c.contractor_name,
    c.specialisation
FROM contractors AS c
JOIN construction_activities AS ca
    ON ca.contractor_id = c.contractor_id
WHERE ca.completion_percentage = 100;
""".strip()

NON_DISTINCT_SQL = """
SELECT
    c.contractor_name,
    c.specialisation
FROM contractors AS c
JOIN construction_activities AS ca
    ON ca.contractor_id = c.contractor_id
WHERE ca.completion_percentage = 100;
""".strip()

EXTRA_FILTER_COLUMN_SQL = """
SELECT DISTINCT
    c.contractor_name,
    c.specialisation,
    ca.completion_percentage
FROM contractors AS c
JOIN construction_activities AS ca
    ON ca.contractor_id = c.contractor_id
WHERE ca.completion_percentage = 100;
""".strip()


def check(label: str, fn) -> None:
    try:
        fn()
    except Exception:
        print(f"{label}: FAIL")
        raise
    else:
        print(f"{label}: PASS")


def test_projection_scope() -> None:
    projection = detect_direct_projection_columns(QUESTION)
    assert projection == ["contractor_name", "specialisation"], projection


def test_completion_is_filter_only() -> None:
    intent = build_question_intent(QUESTION)
    assert "contractor_name" in intent.required_output_columns
    assert "specialisation" in intent.required_output_columns
    assert "completion_percentage" not in intent.required_output_columns
    assert "construction_activities" in intent.required_tables
    assert any(
        item.column.split(".")[-1] == "completion_percentage"
        and item.operator == "="
        and item.value == "100"
        and item.value_is_text is False
        for item in intent.required_filters
    ), intent.required_filters


def test_correct_sql_is_high_quality() -> None:
    result = validate_sql_semantics(
        sql=CORRECT_SQL,
        question=QUESTION,
    )
    assert result.is_valid, result.errors
    assert result.quality_score >= 0.95, (
        result.quality_score,
        result.warnings,
    )


def test_duplicate_contractor_rows_are_rejected() -> None:
    result = validate_sql_semantics(
        sql=NON_DISTINCT_SQL,
        question=QUESTION,
    )
    assert not result.is_valid
    assert any(
        "contractor-level" in error.lower()
        or "each contractor once" in error.lower()
        for error in result.errors
    ), result.errors


def test_filter_column_is_not_forced_into_output() -> None:
    result = validate_sql_semantics(
        sql=EXTRA_FILTER_COLUMN_SQL,
        question=QUESTION,
    )
    assert not result.is_valid
    assert any(
        "filter condition" in error.lower()
        and "completion_percentage" in error.lower()
        for error in result.errors
    ), result.errors


def test_explicit_completion_output_still_works() -> None:
    question = (
        "give me contractor name, specialisation and completion percent "
        "where completion percent is 100"
    )
    projection = detect_direct_projection_columns(question)
    assert "contractor_name" in projection
    assert "specialisation" in projection
    assert "completion_percentage" in projection


def test_vendor_id_regression_stays_fixed() -> None:
    projection = detect_direct_projection_columns("Show vendor ids.")
    assert "vendor_id" in projection
    assert "vendor_name" not in projection


def main() -> None:
    tests = [
        ("completion filter is excluded from SELECT projection", test_projection_scope),
        ("completion percentage becomes deterministic filter", test_completion_is_filter_only),
        ("correct DISTINCT contractor SQL is confidence eligible", test_correct_sql_is_high_quality),
        ("duplicate contractor rows are rejected", test_duplicate_contractor_rows_are_rejected),
        ("filter-only completion percentage cannot leak into output", test_filter_column_is_not_forced_into_output),
        ("explicit completion output remains supported", test_explicit_completion_output_still_works),
        ("vendor-id projection regression stays fixed", test_vendor_id_regression_stays_fixed),
    ]

    print("CONTRACTOR COMPLETION-FILTER REGRESSION TEST")
    print("=" * 58)
    for label, fn in tests:
        check(label, fn)
    print("\nFINAL RESULT: PASS")


if __name__ == "__main__":
    main()
