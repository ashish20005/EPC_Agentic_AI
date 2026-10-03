from __future__ import annotations

from app.alpha_sql.action_executor import (
    normalize_generated_aggregate_filter_shape,
)
from app.alpha_sql.semantic_validator import (
    validate_sql_semantics,
)


QUESTION = (
    "Which projects have spent more than 80% "
    "of their approved budget?"
)


def assert_valid(sql: str) -> None:
    result = validate_sql_semantics(
        sql=sql,
        question=QUESTION,
        identified_values="FILTERS:\n- None",
        identified_functions=(
            "FUNCTIONS:\n"
            "- SUM(project_expenses.amount)\n"
            "- GROUP BY projects.project_id, projects.project_name\n"
            "- HAVING SUM(project_expenses.amount) "
            "> projects.approved_budget * 0.8"
        ),
    )
    assert result.is_valid, result.errors


def assert_invalid(sql: str) -> None:
    result = validate_sql_semantics(
        sql=sql,
        question=QUESTION,
        identified_values="FILTERS:\n- None",
        identified_functions=(
            "FUNCTIONS:\n"
            "- SUM(project_expenses.amount)\n"
            "- GROUP BY projects.project_id, projects.project_name\n"
            "- HAVING SUM(project_expenses.amount) "
            "> projects.approved_budget * 0.8"
        ),
    )
    assert not result.is_valid


def main() -> None:
    # 1. Missing GROUP BY + HAVING SUM is repaired from the A4 contract.
    broken = """
    SELECT p.project_name
    FROM projects p
    JOIN project_expenses pe
      ON p.project_id = pe.project_id
    HAVING SUM(pe.amount) > p.approved_budget * 0.8
    """

    repaired = normalize_generated_aggregate_filter_shape(
        broken,
        question=QUESTION,
    )
    assert "GROUP BY projects.project_id, projects.project_name" in repaired
    assert "HAVING SUM(pe.amount) > p.approved_budget * 0.8" in repaired
    assert_valid(repaired)

    # 2. A preaggregated outer non-aggregate query must use WHERE, not HAVING.
    broken_outer_having = """
    SELECT p.project_name
    FROM projects p
    JOIN (
        SELECT project_id, SUM(amount) AS total_expenses
        FROM project_expenses
        GROUP BY project_id
    ) s ON p.project_id = s.project_id
    HAVING s.total_expenses > p.approved_budget * 0.8
    """

    repaired_outer = normalize_generated_aggregate_filter_shape(
        broken_outer_having,
        question=QUESTION,
    )
    assert "WHERE s.total_expenses > p.approved_budget * 0.8" in repaired_outer
    assert_valid(repaired_outer)

    # 3. A valid preaggregated WHERE form is accepted.
    preaggregated_where = """
    SELECT p.project_name
    FROM projects p
    JOIN (
        SELECT project_id, SUM(amount) AS total_expenses
        FROM project_expenses
        GROUP BY project_id
    ) s ON p.project_id = s.project_id
    WHERE s.total_expenses > p.approved_budget * 0.8
    """
    assert_valid(preaggregated_where)

    # 4. Raw row-level budget comparison remains invalid.
    row_level = """
    SELECT p.project_name
    FROM projects p
    JOIN project_expenses pe
      ON p.project_id = pe.project_id
    WHERE pe.amount > p.approved_budget * 0.8
    """
    assert_invalid(row_level)

    # 5. Uncorrelated scalar approved_budget remains invalid.
    scalar_budget = """
    SELECT p.project_name
    FROM projects p
    JOIN project_expenses pe
      ON p.project_id = pe.project_id
    GROUP BY p.project_id, p.project_name
    HAVING SUM(pe.amount) >
           (SELECT approved_budget FROM projects) * 0.8
    """
    assert_invalid(scalar_budget)

    print("Aggregate-filter runtime tests: 5/5 passed")


if __name__ == "__main__":
    main()