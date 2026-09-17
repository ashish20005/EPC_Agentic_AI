from __future__ import annotations

from app.alpha_sql.question_intent import (
    build_question_intent,
    detect_direct_projection_columns,
)
from app.alpha_sql.semantic_validator import calculate_semantic_quality


CONTRACTOR_QUESTION = (
    "Which contractors are responsible for delayed activities on projects "
    "that also have delayed milestones? Show project, contractor, activity "
    "and milestone."
)

CONTRACTOR_SQL = """
SELECT p.project_name,
       c.contractor_name,
       ca.activity_name,
       pm.milestone_name
FROM construction_activities ca
JOIN contractors c
  ON ca.contractor_id = c.contractor_id
JOIN projects p
  ON ca.project_id = p.project_id
JOIN project_milestones pm
  ON pm.project_id = p.project_id
WHERE ca.activity_status = 'Delayed'
  AND pm.milestone_status = 'Delayed';
""".strip()


LATE_DELIVERY_QUESTION = (
    "Show all purchase-order items whose actual delivery occurred after the "
    "purchase order's expected delivery date, including PO number, material "
    "name, expected date, actual date, ordered quantity and delivered quantity."
)

LATE_DELIVERY_SQL = """
SELECT
    po.po_number,
    m.material_name,
    po.expected_delivery_date,
    md.actual_delivery_date,
    poi.ordered_quantity,
    md.delivered_quantity
FROM material_deliveries md
JOIN purchase_order_items poi
    ON md.po_item_id = poi.po_item_id
JOIN purchase_orders po
    ON poi.po_id = po.po_id
JOIN materials m
    ON poi.material_id = m.material_id
WHERE md.actual_delivery_date > po.expected_delivery_date;
""".strip()


def _assert_contains(actual: set[str] | list[str], expected: set[str]) -> None:
    actual_set = set(actual)
    missing = expected - actual_set
    if missing:
        raise AssertionError(
            f"missing output columns: {sorted(missing)} | actual={sorted(actual_set)}"
        )


def test_bare_entity_projection_words() -> None:
    expected = {
        "project_name",
        "contractor_name",
        "activity_name",
        "milestone_name",
    }

    direct = detect_direct_projection_columns(CONTRACTOR_QUESTION)
    intent = build_question_intent(CONTRACTOR_QUESTION)

    _assert_contains(direct, expected)
    _assert_contains(intent.required_output_columns, expected)


def test_contractor_sql_is_high_quality() -> None:
    quality, warnings = calculate_semantic_quality(
        CONTRACTOR_SQL,
        CONTRACTOR_QUESTION,
    )

    if quality < 0.95:
        raise AssertionError(
            f"contractor SQL quality should be >= 0.95, got {quality:.3f}; "
            f"warnings={warnings}"
        )


def test_trailing_including_projection_is_detected() -> None:
    expected = {
        "po_number",
        "material_name",
        "expected_delivery_date",
        "actual_delivery_date",
        "ordered_quantity",
        "delivered_quantity",
    }

    direct = detect_direct_projection_columns(LATE_DELIVERY_QUESTION)
    intent = build_question_intent(LATE_DELIVERY_QUESTION)

    _assert_contains(direct, expected)
    _assert_contains(intent.required_output_columns, expected)


def test_late_delivery_sql_is_high_quality() -> None:
    quality, warnings = calculate_semantic_quality(
        LATE_DELIVERY_SQL,
        LATE_DELIVERY_QUESTION,
    )

    if quality < 0.95:
        raise AssertionError(
            f"late-delivery SQL quality should be >= 0.95, got {quality:.3f}; "
            f"warnings={warnings}"
        )


def test_filter_text_does_not_become_output() -> None:
    question = (
        "Show project name and contractor name whose activity status is Delayed."
    )
    direct = set(detect_direct_projection_columns(question))

    expected = {"project_name", "contractor_name"}
    if direct != expected:
        raise AssertionError(
            f"filter leakage detected: expected={sorted(expected)} actual={sorted(direct)}"
        )


def main() -> None:
    tests = [
        (
            "bare project/contractor/activity/milestone outputs are recognized",
            test_bare_entity_projection_words,
        ),
        (
            "contractor delayed-activity SQL is confidence eligible",
            test_contractor_sql_is_high_quality,
        ),
        (
            "trailing INCLUDING output list is recognized",
            test_trailing_including_projection_is_detected,
        ),
        (
            "late-delivery SQL is confidence eligible",
            test_late_delivery_sql_is_high_quality,
        ),
        (
            "WHOSE filter text does not leak into output projection",
            test_filter_text_does_not_become_output,
        ),
    ]

    print("PROJECTION / CONFIDENCE REGRESSION TEST")
    print("=" * 46)

    passed = 0
    for label, test in tests:
        try:
            test()
        except Exception as exc:
            print(f"{label}: FAIL")
            print(f"  {exc}")
        else:
            passed += 1
            print(f"{label}: PASS")

    print()
    if passed == len(tests):
        print("FINAL RESULT: PASS")
        return

    print(f"FINAL RESULT: FAIL ({passed}/{len(tests)} passed)")
    raise SystemExit(1)


if __name__ == "__main__":
    main()
