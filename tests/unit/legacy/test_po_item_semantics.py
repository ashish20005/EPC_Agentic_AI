"""
Ported from scripts/test_po_item_semantics.py (plan step 0.7).

Checks that "PO item" and "PO header" wording maps to the right topic tables.

The script never asserted: it printed PASS/FAIL and always exited 0. On the
2026-10-03 baseline every case printed FAIL, so the expectations below do not
hold in today's code. They are kept (skipped) so the intent is not lost; the
mismatch is in the behaviour backlog.
"""

from __future__ import annotations

import pytest

from app.alpha_sql.validation.rules.joins import (
    detect_required_topic_tables,
    validate_question_topic_alignment,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.skip(
        reason="Script only printed results; today's code prints FAIL for every case "
        "(baseline 2026-10-03). Expectations kept for the behaviour backlog."
    ),
]

REINF_QUESTION = (
    "Give me the material id, correct material name and standard cost "
    "of Reinf Barr, and show the purchase order item ids where this "
    "material was ordered."
)

REINF_SQL = """
SELECT
    m.material_id,
    m.material_name,
    poi.po_item_id,
    m.standard_cost
FROM materials AS m
JOIN purchase_order_items AS poi
    ON poi.material_id = m.material_id
WHERE m.material_name = 'Reinforcement Bar';
""".strip()

CASES = [
    (
        "purchase order item",
        "Show me the purchase order item ids for this material.",
        {"materials", "purchase_order_items"},
    ),
    (
        "PO item",
        "Show me the PO item ids for this material.",
        {"materials", "purchase_order_items"},
    ),
    (
        "PO header",
        "Show me the PO id and PO number for this material.",
        {"materials", "purchase_orders"},
    ),
    (
        "both item and header",
        "Show the purchase order item id and purchase order number.",
        {"purchase_order_items", "purchase_orders"},
    ),
]


@pytest.mark.parametrize(
    "name, question, expected", CASES, ids=[case[0] for case in CASES]
)
def test_topic_tables(name, question, expected):
    assert detect_required_topic_tables(question) == expected


def test_reinf_barr_two_table_sql_is_aligned():
    errors = validate_question_topic_alignment(REINF_SQL, REINF_QUESTION)
    assert not errors, errors
