from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import app.alpha_sql.controller as controller
from app.alpha_sql.question_intent import build_question_intent
from app.alpha_sql.semantic_validator import validate_sql_semantics

QUESTION = (
    "Identify active projects that currently have procurement-related delivery "
    "problems. For each project, show the project name, affected purchase order, "
    "material, ordered quantity, delivered quantity, expected delivery date, "
    "actual delivery date and delivery status."
)

GOOD_SQL = """
WITH delivery_totals AS (
    SELECT
        po_item_id,
        SUM(delivered_quantity) AS delivered_quantity,
        MAX(actual_delivery_date) AS actual_delivery_date,
        MAX(delivery_status) AS delivery_status
    FROM material_deliveries
    GROUP BY po_item_id
)
SELECT
    p.project_name,
    po.po_number,
    m.material_name,
    poi.ordered_quantity,
    COALESCE(dt.delivered_quantity, 0) AS delivered_quantity,
    po.expected_delivery_date,
    dt.actual_delivery_date,
    dt.delivery_status
FROM projects p
JOIN purchase_orders po
    ON po.project_id = p.project_id
JOIN purchase_order_items poi
    ON poi.po_id = po.po_id
JOIN materials m
    ON m.material_id = poi.material_id
LEFT JOIN delivery_totals dt
    ON dt.po_item_id = poi.po_item_id
WHERE p.project_status = 'Active'
  AND COALESCE(dt.delivered_quantity, 0) < poi.ordered_quantity
  AND (
        po.expected_delivery_date <= DATE('now')
        OR dt.delivery_status IN ('Delayed', 'Partially Delivered')
      );
""".strip()

BAD_STATUS_NOT_NULL_SQL = """
SELECT
    p.project_name,
    po.po_number,
    m.material_name,
    poi.ordered_quantity,
    COALESCE(md_total.delivered_quantity, 0) AS delivered_quantity,
    po.expected_delivery_date,
    md.actual_delivery_date,
    md.delivery_status
FROM projects p
JOIN purchase_orders po
    ON po.project_id = p.project_id
JOIN purchase_order_items poi
    ON poi.po_id = po.po_id
JOIN materials m
    ON m.material_id = poi.material_id
LEFT JOIN (
    SELECT
        po_item_id,
        SUM(delivered_quantity) AS delivered_quantity
    FROM material_deliveries
    GROUP BY po_item_id
) md_total
    ON md_total.po_item_id = poi.po_item_id
LEFT JOIN material_deliveries md
    ON md.po_item_id = poi.po_item_id
WHERE p.project_status = 'Active'
  AND (
        md.delivery_status IS NOT NULL
        OR COALESCE(md_total.delivered_quantity, 0) < poi.ordered_quantity
      );
""".strip()

BAD_NOT_DELIVERED_SQL = """
SELECT
    projects.project_name,
    purchase_orders.po_number,
    materials.material_name,
    purchase_order_items.ordered_quantity,
    material_deliveries.delivered_quantity,
    purchase_orders.expected_delivery_date,
    material_deliveries.actual_delivery_date,
    material_deliveries.delivery_status
FROM projects
JOIN purchase_orders
    ON purchase_orders.project_id = projects.project_id
JOIN purchase_order_items
    ON purchase_order_items.po_id = purchase_orders.po_id
JOIN materials
    ON materials.material_id = purchase_order_items.material_id
JOIN material_deliveries
    ON material_deliveries.po_item_id = purchase_order_items.po_item_id
WHERE projects.project_status = 'Active'
  AND material_deliveries.delivery_status <> 'Delivered';
""".strip()

EXPECTED_OUTPUTS = {
    "project_name",
    "po_number",
    "material_name",
    "ordered_quantity",
    "delivered_quantity",
    "expected_delivery_date",
    "actual_delivery_date",
    "delivery_status",
}


def test_intent_contract() -> None:
    intent = build_question_intent(QUESTION)

    assert intent.require_current_delivery_problem is True
    assert intent.require_delivery_quantity_aggregation is True

    expected_tables = {
        "projects",
        "purchase_orders",
        "purchase_order_items",
        "materials",
        "material_deliveries",
    }
    assert expected_tables <= intent.required_tables, intent.required_tables

    missing_outputs = EXPECTED_OUTPUTS - intent.required_output_columns
    assert not missing_outputs, sorted(missing_outputs)

    assert any(
        item.column == "project_status"
        and item.operator == "="
        and item.value == "Active"
        for item in intent.required_filters
    ), intent.required_filters


def test_good_sql_is_confidence_eligible() -> None:
    result = validate_sql_semantics(
        sql=GOOD_SQL,
        question=QUESTION,
        identified_values=None,
        identified_functions=None,
    )

    assert result.is_valid, result.errors
    assert result.quality_score >= 0.95, (
        result.quality_score,
        result.warnings,
    )


def test_status_is_not_null_is_rejected() -> None:
    result = validate_sql_semantics(
        sql=BAD_STATUS_NOT_NULL_SQL,
        question=QUESTION,
        identified_values=None,
        identified_functions=None,
    )

    assert result.is_valid is False
    joined = " | ".join(result.errors).lower()
    assert "is not null" in joined or "current delivery-problem" in joined, result.errors


def test_status_not_equal_delivered_is_rejected() -> None:
    result = validate_sql_semantics(
        sql=BAD_NOT_DELIVERED_SQL,
        question=QUESTION,
        identified_values=None,
        identified_functions=None,
    )

    assert result.is_valid is False
    joined = " | ".join(result.errors).lower()
    assert "<> 'delivered'" in joined or "delivered_quantity < ordered_quantity" in joined, result.errors


@dataclass
class FakeState:
    question: str
    sql: str
    execution_result: dict[str, Any]
    execution_error: str | None = None

    def current_sql(self) -> str:
        return self.sql


@dataclass
class FakeNode:
    state: FakeState


def _node(sql: str, rows: list[list[Any]]) -> FakeNode:
    return FakeNode(
        state=FakeState(
            question=QUESTION,
            sql=sql,
            execution_result={
                "success": True,
                "semantic_success": True,
                "semantic_errors": [],
                "semantic_quality_score": 1.0,
                "semantic_warnings": [],
                "value_grounding_success": True,
                "value_grounding_errors": [],
                "columns": [
                    "project_name",
                    "po_number",
                    "material_name",
                    "ordered_quantity",
                    "delivered_quantity",
                    "expected_delivery_date",
                    "actual_delivery_date",
                    "delivery_status",
                ],
                "rows": rows,
            },
        )
    )


def test_five_correct_matching_rollouts_stop_at_five() -> None:
    rows = [
        [
            "Project Alpha Refinery Expansion",
            "PO-ALPHA-002",
            "Carbon Steel Pipe",
            1500,
            1000,
            "2025-06-01",
            "2025-06-18",
            "Partially Delivered",
        ],
        [
            "Project Beta Solar Power Plant",
            "PO-BETA-001",
            "Solar PV Module",
            2000,
            1200,
            "2025-07-31",
            "2025-08-12",
            "Partially Delivered",
        ],
    ]

    # Four repeats of the same SQL are sufficient under the current
    # independent-evidence rule. The fifth node uses a distinct formulation but
    # returns the same database result.
    sql2 = GOOD_SQL.replace("projects p", "projects AS p", 1)
    nodes = [
        _node(GOOD_SQL, rows),
        _node(GOOD_SQL, rows),
        _node(GOOD_SQL, rows),
        _node(GOOD_SQL, rows),
        _node(sql2, rows),
    ]

    stop, reason = controller.should_stop_complex_search_early(
        nodes,
        completed_rollouts=5,
        requested_rollouts=12,
    )

    assert stop is True, reason
    assert "matching=5/5" in reason, reason


def main() -> None:
    print("=" * 72)
    print("CURRENT DELIVERY PROBLEM SEMANTICS TEST")
    print("=" * 72)

    tests = [
        ("intent contract is correct", test_intent_contract),
        ("good current-problem SQL is confidence eligible", test_good_sql_is_confidence_eligible),
        ("delivery_status IS NOT NULL is rejected", test_status_is_not_null_is_rejected),
        ("delivery_status <> 'Delivered' is rejected", test_status_not_equal_delivered_is_rejected),
        ("five correct matching rollouts stop at rollout 5", test_five_correct_matching_rollouts_stop_at_five),
    ]

    failed = False
    for name, test_function in tests:
        try:
            test_function()
            print(f"{name}: PASS")
        except Exception as error:
            failed = True
            print(f"{name}: FAIL")
            print(f"  {type(error).__name__}: {error}")

    print("=" * 72)
    print("FINAL RESULT:", "FAIL" if failed else "PASS")
    print("=" * 72)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
