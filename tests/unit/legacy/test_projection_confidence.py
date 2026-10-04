"""
Ported from scripts/test_projection_confidence.py (plan step 0.7).

Checks output-column detection from question wording and that matching SQL
gets a semantic quality of at least 0.95.
"""

from __future__ import annotations

import pytest

from app.alpha_sql.intent.detectors.projection import detect_direct_projection_columns
from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.validation.quality import calculate_semantic_quality

pytestmark = pytest.mark.unit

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


def _assert_contains(actual, expected: set[str]) -> None:
    missing = expected - set(actual)
    assert not missing, (
        f"missing output columns: {sorted(missing)} | actual={sorted(set(actual))}"
    )


def test_bare_entity_projection_words():
    expected = {"project_name", "contractor_name", "activity_name", "milestone_name"}

    direct = detect_direct_projection_columns(CONTRACTOR_QUESTION)
    intent = build_question_intent(CONTRACTOR_QUESTION)

    _assert_contains(direct, expected)
    _assert_contains(intent.required_output_columns, expected)


def test_contractor_sql_is_high_quality():
    quality, warnings = calculate_semantic_quality(CONTRACTOR_SQL, CONTRACTOR_QUESTION)
    assert quality >= 0.95, (quality, warnings)


def test_trailing_including_projection_is_detected():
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


def test_late_delivery_sql_is_high_quality():
    quality, warnings = calculate_semantic_quality(
        LATE_DELIVERY_SQL, LATE_DELIVERY_QUESTION
    )
    assert quality >= 0.95, (quality, warnings)


def test_filter_text_does_not_become_output():
    question = "Show project name and contractor name whose activity status is Delayed."
    direct = set(detect_direct_projection_columns(question))
    assert direct == {"project_name", "contractor_name"}
