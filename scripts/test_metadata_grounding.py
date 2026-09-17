from __future__ import annotations

from app.alpha_sql.question_intent import build_question_intent
from app.alpha_sql.semantic_validator import validate_sql_semantics


def assert_valid(question: str, sql: str) -> None:
    result = validate_sql_semantics(sql=sql, question=question)
    assert result.is_valid, (sql, result.errors)
    assert result.quality_score > 0.0, (sql, result.quality_score)
    print(f"PASS valid   | score={result.quality_score:.3f} | {sql}")


def assert_invalid(question: str, sql: str) -> None:
    result = validate_sql_semantics(sql=sql, question=question)
    assert not result.is_valid, sql
    assert result.quality_score == 0.0, (sql, result.quality_score)
    print(f"PASS invalid | score={result.quality_score:.3f} | {sql}")
    for error in result.errors:
        print(f"  - {error}")


def main() -> None:
    question = "show me entire database table names"

    intent = build_question_intent(question)
    assert intent.require_database_table_listing
    assert intent.has_contract
    assert "name" in intent.required_output_columns
    print("PASS intent  | database table-listing contract detected")

    # Correct metadata query.
    assert_valid(
        question,
        "SELECT name FROM sqlite_master "
        "WHERE type = 'table' AND name NOT LIKE 'sqlite_%'",
    )

    # The three failure shapes observed in the HITL candidates.
    assert_invalid(
        question,
        "SELECT name FROM sqlite_master WHERE type = 'table'",
    )
    assert_invalid(
        question,
        "SELECT name FROM sqlite_master",
    )
    assert_invalid(
        question,
        "SELECT project_name FROM projects",
    )

    # Regression guard: ordinary EPC row-data intent must stay unchanged.
    normal_intent = build_question_intent("show all active projects")
    assert not normal_intent.require_database_table_listing
    assert "projects" in normal_intent.required_tables
    print("PASS regression | ordinary EPC project intent unaffected")

    print("\nAll metadata-grounding checks passed.")


if __name__ == "__main__":
    main()