from __future__ import annotations

from app.alpha_sql.action_executor import (
    execute_action,
    execute_sql_and_update_state,
)
from app.alpha_sql.actions import ActionType
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import format_schema_for_llm


def make_failed_state(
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

    # Produce the real DB/semantic feedback that A6 would normally receive
    # after a bad A5 candidate.
    execute_sql_and_update_state(
        state=state,
        sql=broken_sql,
    )

    assert state.execution_error is not None, (
        "The deliberately broken SQL unexpectedly passed validation, "
        "so this is not a valid A6 repair test."
    )
    return state


def run_repair_case(
    *,
    name: str,
    state: ReasoningState,
) -> ReasoningState:
    broken_sql = state.current_sql()
    original_error = state.execution_error

    print("\n" + "=" * 88)
    print(f"A6 LIVE REPAIR CASE: {name}")
    print("=" * 88)
    print("QUESTION:")
    print(state.question)
    print("\nBROKEN SQL:")
    print(broken_sql)
    print("\nORIGINAL ERROR:")
    print(original_error)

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

    assert repaired.current_sql(), "A6 returned no SQL."
    assert repaired.current_sql().strip().lower() != broken_sql.strip().lower(), (
        "A6 returned the same broken SQL unchanged."
    )
    assert repaired.execution_error is None, (
        f"A6 repair still failed: {repaired.execution_error}"
    )
    assert repaired.execution_result is not None
    assert repaired.execution_result.get("success") is True
    assert repaired.execution_result.get("semantic_success") is True

    print(f"\nPASS: {name}")
    return repaired


def test_wrong_aggregate_column_owner() -> None:
    question = "Which material had the highest total ordered quantity?"

    broken_sql = """
SELECT m.material_name
FROM materials AS m
JOIN purchase_order_items AS poi
  ON m.material_id = poi.material_id
JOIN purchase_orders AS po
  ON poi.po_id = po.po_id
GROUP BY m.material_name
ORDER BY SUM(po.ordered_quantity) DESC
LIMIT 1
""".strip()

    state = make_failed_state(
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

    repaired = run_repair_case(
        name="wrong aggregate column owner",
        state=state,
    )

    sql = repaired.current_sql().lower()
    assert "purchase_orders.ordered_quantity" not in sql
    assert "sum(" in sql
    assert "ordered_quantity" in sql

    rows = repaired.execution_result.get("rows", [])
    assert len(rows) == 1
    assert rows[0].get("material_name") == "Portland Cement"


def test_invented_vendor_filter() -> None:
    question = "What are the names of all vendors?"

    broken_sql = """
SELECT vendor_name
FROM vendors
WHERE vendor_name = 'None'
""".strip()

    state = make_failed_state(
        question=question,
        broken_sql=broken_sql,
        identified_values="FILTERS:\n- None",
        identified_functions="FUNCTIONS:\n- None",
    )

    repaired = run_repair_case(
        name="invented vendor-name filter",
        state=state,
    )

    sql = repaired.current_sql().lower()
    assert "where vendor_name" not in sql
    assert "'none'" not in sql

    rows = repaired.execution_result.get("rows", [])
    assert len(rows) >= 1
    assert all("vendor_name" in row for row in rows)


def main() -> None:
    # These are intentionally LIVE tests: they call the local A6/Qwen path.
    test_wrong_aggregate_column_owner()
    test_invented_vendor_filter()

    print("\n" + "=" * 88)
    print("A6 LIVE REPAIR BENCHMARK: 2/2 PASSED")
    print("=" * 88)


if __name__ == "__main__":
    main()
