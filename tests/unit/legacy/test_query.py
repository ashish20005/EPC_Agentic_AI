"""
Ported from scripts/test_query.py (plan step 0.7).

Runs the delayed-materials join for Project Alpha against the seeded test DB.

The script only printed rows. The assertions below pin what it printed on the
2026-10-03 baseline (2 delayed records), which uses the same seed data.
"""

from __future__ import annotations

import pytest

from app.database.connection import get_connection

pytestmark = pytest.mark.unit

QUERY = """
SELECT
    p.project_name,
    m.material_name,
    po.po_number,
    po.expected_delivery_date,
    md.actual_delivery_date,
    md.delivery_status
FROM material_deliveries AS md
JOIN purchase_order_items AS poi
    ON md.po_item_id = poi.po_item_id
JOIN purchase_orders AS po
    ON poi.po_id = po.po_id
JOIN projects AS p
    ON po.project_id = p.project_id
JOIN materials AS m
    ON poi.material_id = m.material_id
WHERE p.project_name = ?
  AND md.delivery_status = 'Delayed'
ORDER BY md.actual_delivery_date;
"""


def test_delayed_materials_query():
    connection = get_connection()
    try:
        rows = connection.execute(
            QUERY, ("Project Alpha Refinery Expansion",)
        ).fetchall()
    finally:
        connection.close()

    summary = [
        (
            row["material_name"],
            row["po_number"],
            row["expected_delivery_date"],
            row["actual_delivery_date"],
            row["delivery_status"],
        )
        for row in rows
    ]
    assert summary == [
        ("Reinforcement Bar", "PO-ALPHA-001", "2025-04-15", "2025-04-20", "Delayed"),
        ("Gate Valve", "PO-ALPHA-002", "2025-06-01", "2025-06-10", "Delayed"),
    ]
