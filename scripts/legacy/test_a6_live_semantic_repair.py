from __future__ import annotations

from app.alpha_sql.action_executor import (
    execute_action,
    execute_sql_and_update_state,
)
from app.alpha_sql.actions import ActionType
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import format_schema_for_llm


def make_semantically_failed_state(
    *,
    question: str,
    broken_sql: str,
    identified_values: str,
    identified_functions: str,
) -> ReasoningState:
    state = ReasoningState(
        question=question,
        database_schema=format_schema_for_llm(),
        identified_values=identified_values,
        identified_functions=identified_functions,
        generated_sql=broken_sql,
    )

    execute_sql_and_update_state(
        state=state,
        sql=broken_sql,
    )

    assert state.execution_result is not None
    assert state.execution_result.get("success") is True, (
        "This benchmark needs SQL that executes successfully so that "
        "we specifically test A6 semantic repair."
    )
    assert state.execution_error is not None, (
        "The deliberately wrong SQL unexpectedly passed semantic validation."
    )
    return state


def run_case(name: str, state: ReasoningState) -> ReasoningState:
    broken_sql = state.current_sql()

    print("\n" + "=" * 88)
    print(f"A6 SEMANTIC REPAIR CASE: {name}")
    print("=" * 88)
    print("QUESTION:")
    print(state.question)
    print("\nBROKEN SQL:")
    print(broken_sql)
    print("\nSEMANTIC ERROR:")
    print(state.execution_error)

    repaired = execute_action(
        state,
        ActionType.SQL_REVISION,
        0.0,
    )

    print("\nREPAIRED SQL:")
    print(repaired.current_sql())
    print("\nFINAL ERROR:")
    print(repaired.execution_error)

    if repaired.execution_result:
        print("\nROWS:")
        for row in repaired.execution_result.get("rows", []):
            print(row)

    assert repaired.current_sql()
    assert repaired.current_sql().strip().lower() != broken_sql.strip().lower()
    assert repaired.execution_error is None, repaired.execution_error
    assert repaired.execution_result is not None
    assert repaired.execution_result.get("success") is True
    assert repaired.execution_result.get("semantic_success") is True

    print(f"\nPASS: {name}")
    return repaired


def test_reversed_budget_percentage_ratio() -> None:
    question = (
        "Which project has spent the highest percentage "
        "of its approved budget?"
    )

    # Executes, but the percentage direction is deliberately reversed.
    broken_sql = """
SELECT
    p.project_name,
    ROUND(p.approved_budget * 100.0 / SUM(pe.amount), 2) AS percentage_spent
FROM projects AS p
JOIN project_expenses AS pe
  ON p.project_id = pe.project_id
GROUP BY p.project_id, p.project_name, p.approved_budget
ORDER BY percentage_spent DESC
LIMIT 1
""".strip()

    state = make_semantically_failed_state(
        question=question,
        broken_sql=broken_sql,
        identified_values="FILTERS:\n- None",
        identified_functions=(
            "FUNCTIONS:\n"
            "- SUM(project_expenses.amount)\n"
            "- GROUP BY projects.project_id, projects.project_name\n"
            "- ORDER BY percentage_spent DESC\n"
            "- LIMIT 1"
        ),
    )

    repaired = run_case(
        "reversed budget percentage ratio",
        state,
    )

    rows = repaired.execution_result.get("rows", [])
    assert len(rows) == 1
    assert rows[0].get("project_name") == "Project Delta Industrial Warehouse"


def test_row_level_material_ranking_instead_of_total() -> None:
    question = "Which material had the highest total ordered quantity?"

    # Executes, but ranks one PO-item row rather than total quantity per material.
    broken_sql = """
SELECT m.material_name
FROM materials AS m
JOIN purchase_order_items AS poi
  ON m.material_id = poi.material_id
ORDER BY poi.ordered_quantity DESC
LIMIT 1
""".strip()

    state = make_semantically_failed_state(
        question=question,
        broken_sql=broken_sql,
        identified_values="FILTERS:\n- None",
        identified_functions=(
            "FUNCTIONS:\n"
            "- SUM(purchase_order_items.ordered_quantity)\n"
            "- GROUP BY materials.material_name\n"
            "- ORDER BY SUM(purchase_order_items.ordered_quantity) DESC\n"
            "- LIMIT 1"
        ),
    )

    repaired = run_case(
        "row-level material ranking instead of aggregate total",
        state,
    )

    sql = repaired.current_sql().lower()
    assert "sum(" in sql
    assert "ordered_quantity" in sql
    assert "group by" in sql

    rows = repaired.execution_result.get("rows", [])
    assert len(rows) == 1
    assert rows[0].get("material_name") == "Portland Cement"


def main() -> None:
    test_reversed_budget_percentage_ratio()
    test_row_level_material_ranking_instead_of_total()

    print("\n" + "=" * 88)
    print("A6 SEMANTIC REPAIR BENCHMARK: 2/2 PASSED")
    print("=" * 88)


if __name__ == "__main__":
    main()
