from __future__ import annotations

from dataclasses import dataclass

from app.alpha_sql.semantic_validator import validate_sql_semantics


@dataclass(frozen=True)
class Case:
    name: str
    question: str
    sql: str
    expected_valid: bool


CASES = [
    Case(
        "vendor_total_po_value_correct",
        "Which vendor has the highest total value of purchase orders?",
        """
        SELECT v.vendor_name
        FROM vendors v
        JOIN purchase_orders po
          ON v.vendor_id = po.vendor_id
        GROUP BY v.vendor_id, v.vendor_name
        ORDER BY SUM(po.total_amount) DESC
        LIMIT 1;
        """,
        True,
    ),
    Case(
        "vendor_row_value_wrong",
        "Which vendor has the highest total value of purchase orders?",
        """
        SELECT v.vendor_name, po.po_number
        FROM vendors v
        JOIN purchase_orders po
          ON v.vendor_id = po.vendor_id
        ORDER BY po.total_amount DESC
        LIMIT 1;
        """,
        False,
    ),
    Case(
        "project_po_count_correct",
        "Which project has the largest number of purchase orders?",
        """
        SELECT p.project_name
        FROM projects p
        JOIN purchase_orders po
          ON p.project_id = po.project_id
        GROUP BY p.project_id, p.project_name
        ORDER BY COUNT(po.po_id) DESC
        LIMIT 1;
        """,
        True,
    ),
    Case(
        "project_po_count_max_id_wrong",
        "Which project has the largest number of purchase orders?",
        """
        SELECT p.project_name
        FROM projects p
        JOIN purchase_orders po
          ON p.project_id = po.project_id
        GROUP BY p.project_name
        HAVING COUNT(po.po_id) = (
            SELECT MAX(po_id)
            FROM purchase_orders
        );
        """,
        False,
    ),
    Case(
        "material_total_ordered_quantity_correct",
        "Which material has the largest total ordered quantity across all purchase orders?",
        """
        SELECT m.material_name
        FROM materials m
        JOIN purchase_order_items poi
          ON m.material_id = poi.material_id
        GROUP BY m.material_id, m.material_name
        ORDER BY SUM(poi.ordered_quantity) DESC
        LIMIT 1;
        """,
        True,
    ),
    Case(
        "material_raw_quantity_wrong",
        "Which material has the largest total ordered quantity across all purchase orders?",
        """
        SELECT m.material_name
        FROM materials m
        JOIN purchase_order_items poi
          ON m.material_id = poi.material_id
        ORDER BY poi.ordered_quantity DESC
        LIMIT 1;
        """,
        False,
    ),
    Case(
        "active_vendor_total_po_value_correct",
        "Which vendor supplies the greatest total purchase order value for active projects?",
        """
        SELECT v.vendor_name
        FROM vendors v
        JOIN purchase_orders po
          ON v.vendor_id = po.vendor_id
        JOIN projects p
          ON po.project_id = p.project_id
        WHERE p.project_status = 'Active'
        GROUP BY v.vendor_id, v.vendor_name
        ORDER BY SUM(po.total_amount) DESC
        LIMIT 1;
        """,
        True,
    ),
    Case(
        "active_project_most_delayed_correct",
        "Which active project has the most delayed construction activities?",
        """
        SELECT p.project_name
        FROM projects p
        JOIN construction_activities ca
          ON p.project_id = ca.project_id
        WHERE p.project_status = 'Active'
          AND ca.activity_status = 'Delayed'
        GROUP BY p.project_id, p.project_name
        ORDER BY COUNT(*) DESC
        LIMIT 1;
        """,
        True,
    ),
    Case(
        "active_project_exists_only_wrong",
        "Which active project has the most delayed construction activities?",
        """
        SELECT p.project_name
        FROM projects p
        WHERE p.project_status = 'Active'
          AND EXISTS (
              SELECT 1
              FROM construction_activities ca
              WHERE ca.project_id = p.project_id
                AND ca.activity_status = 'Delayed'
          );
        """,
        False,
    ),
    Case(
        "remaining_budget_inline_preaggregation_correct",
        "For each project, compare approved budget with total expenses and show the remaining budget.",
        """
        SELECT
            p.project_name,
            p.approved_budget,
            COALESCE(e.total_expenses, 0) AS total_expenses,
            p.approved_budget - COALESCE(e.total_expenses, 0) AS remaining_budget
        FROM projects p
        LEFT JOIN (
            SELECT project_id, SUM(amount) AS total_expenses
            FROM project_expenses
            GROUP BY project_id
        ) e
          ON p.project_id = e.project_id;
        """,
        True,
    ),
]


def main() -> None:
    passed = 0

    for case in CASES:
        result = validate_sql_semantics(
            sql=case.sql,
            question=case.question,
        )
        actual_valid = result.is_valid

        if actual_valid != case.expected_valid:
            print(f"FAIL: {case.name}")
            print(f"  expected_valid={case.expected_valid}")
            print(f"  actual_valid={actual_valid}")
            for error in result.errors:
                print(f"  error: {error}")
            for warning in result.warnings:
                print(f"  warning: {warning}")
            continue

        passed += 1
        print(f"PASS: {case.name}")

    print(
        "Generic aggregate-ranking tests: "
        f"{passed}/{len(CASES)} passed"
    )

    if passed != len(CASES):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
