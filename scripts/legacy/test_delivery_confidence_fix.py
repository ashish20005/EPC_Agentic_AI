from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import app.alpha_sql.controller as controller
from app.alpha_sql.question_intent import build_question_intent
from app.alpha_sql.semantic_validator import (
    calculate_semantic_quality,
    validate_sql_semantics,
)


QUESTION = (
    "Identify active projects that currently have procurement-related delivery "
    "problems. For each project, show the project name, affected purchase order, "
    "material, ordered quantity, delivered quantity, expected delivery date, "
    "actual delivery date and delivery status."
)


CANDIDATE_SQL = """
SELECT
    projects.project_name,
    purchase_orders.po_number,
    materials.material_name,
    purchase_order_items.ordered_quantity,
    COALESCE(SUM(material_deliveries.delivered_quantity), 0) AS delivered_quantity,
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
LEFT JOIN material_deliveries
    ON material_deliveries.po_item_id = purchase_order_items.po_item_id
WHERE projects.project_status = 'Active'
AND purchase_orders.po_status = 'Partially Delivered'
GROUP BY
    projects.project_name,
    purchase_orders.po_number,
    materials.material_name,
    purchase_order_items.ordered_quantity,
    purchase_orders.expected_delivery_date,
    material_deliveries.actual_delivery_date,
    material_deliveries.delivery_status,
    purchase_order_items.po_item_id;
""".strip()


EXPECTED_COLUMNS = [
    "project_name",
    "po_number",
    "material_name",
    "ordered_quantity",
    "delivered_quantity",
    "expected_delivery_date",
    "actual_delivery_date",
    "delivery_status",
]


EXPECTED_ROWS = [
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
        "Project Alpha Refinery Expansion",
        "PO-ALPHA-002",
        "Gate Valve",
        150,
        100,
        "2025-06-01",
        "2025-06-10",
        "Delayed",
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


def test_delivery_output_intent_is_complete() -> None:
    intent = build_question_intent(QUESTION)

    expected = set(EXPECTED_COLUMNS)
    missing = expected - intent.required_output_columns

    assert not missing, (
        "Question intent failed to recognize requested output columns: "
        f"{sorted(missing)}"
    )

    assert any(
        item.column == "project_status"
        and item.operator == "="
        and item.value == "Active"
        for item in intent.required_filters
    ), "active projects must require project_status = 'Active'"

    assert "material_deliveries" in intent.required_tables
    assert "purchase_orders" in intent.required_tables
    assert "projects" in intent.required_tables


def test_correct_delivery_sql_is_high_quality() -> None:
    result = validate_sql_semantics(
        sql=CANDIDATE_SQL,
        question=QUESTION,
        identified_values=None,
        identified_functions=None,
    )

    assert result.is_valid, result.errors
    assert result.quality_score >= 0.95, (
        f"expected confidence-eligible semantic quality, got {result.quality_score}; "
        f"warnings={result.warnings}"
    )

    score, warnings = calculate_semantic_quality(
        sql=CANDIDATE_SQL,
        question=QUESTION,
        identified_values=None,
    )

    assert score == 1.0, (
        f"expected quality 1.0 for the requested projection, got {score}; "
        f"warnings={warnings}"
    )
    assert warnings == [], warnings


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


def _confidence_node(sql: str = CANDIDATE_SQL) -> FakeNode:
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
                "columns": list(EXPECTED_COLUMNS),
                "rows": [list(row) for row in EXPECTED_ROWS],
            },
        )
    )


def test_five_matching_correct_rollouts_stop_at_five() -> None:
    # Four repeats of the same validated SQL are explicitly sufficient under
    # the current independent-evidence rule. Five matching executions therefore
    # must stop at the minimum confidence checkpoint (rollout 5).
    nodes = [_confidence_node() for _ in range(5)]

    stop, reason = controller.should_stop_complex_search_early(
        nodes,
        completed_rollouts=5,
        requested_rollouts=12,
    )

    assert stop is True, reason
    assert "matching=5/5" in reason, reason


def main() -> None:
    print("=" * 72)
    print("DELIVERY CONFIDENCE FIX TEST")
    print("=" * 72)

    tests = [
        (
            "delivery output intent recognizes all requested fields",
            test_delivery_output_intent_is_complete,
        ),
        (
            "correct delivery SQL reaches semantic quality 1.0",
            test_correct_delivery_sql_is_high_quality,
        ),
        (
            "five matching correct rollouts stop at rollout 5",
            test_five_matching_correct_rollouts_stop_at_five,
        ),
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
