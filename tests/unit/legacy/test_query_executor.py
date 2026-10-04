"""
Ported from scripts/test_query_executor.py (plan step 0.7).

Runs execute_safe_query on a valid query, a DELETE and a join.

The script only printed results. The assertions below pin what it printed on
the 2026-10-03 baseline, which uses the same seed data.
"""

from __future__ import annotations

import pytest

from app.database.query_executor import execute_safe_query

pytestmark = pytest.mark.unit


def test_valid_query():
    sql = """
    SELECT
        project_name,
        approved_budget,
        project_status
    FROM projects
    WHERE project_status = 'Active'
    ORDER BY approved_budget DESC;
    """

    result = execute_safe_query(sql)

    assert result["success"] is True
    assert result["message"] == "Query executed successfully."
    assert result["columns"] == ["project_name", "approved_budget", "project_status"]
    assert result["row_count"] == 3
    assert [row["project_name"] for row in result["rows"]] == [
        "Project Alpha Refinery Expansion",
        "Project Beta Solar Power Plant",
        "Project Gamma Water Treatment Facility",
    ]


def test_invalid_query():
    sql = """
    DELETE FROM projects;
    """

    result = execute_safe_query(sql)

    assert result["success"] is False
    assert (
        result["message"]
        == "Only read-only SELECT queries or WITH queries are allowed."
    )
    assert result["rows"] == []
    assert result["row_count"] == 0


def test_join_query():
    sql = """
    SELECT
        p.project_name,
        m.material_name,
        po.po_number,
        po.expected_delivery_date,
        md.actual_delivery_date
    FROM material_deliveries AS md
    JOIN purchase_order_items AS poi
        ON md.po_item_id = poi.po_item_id
    JOIN purchase_orders AS po
        ON poi.po_id = po.po_id
    JOIN projects AS p
        ON po.project_id = p.project_id
    JOIN materials AS m
        ON poi.material_id = m.material_id
    WHERE md.delivery_status = 'Delayed'
    ORDER BY p.project_name;
    """

    result = execute_safe_query(sql)

    assert result["success"] is True
    assert result["row_count"] == 4
    assert sorted(row["po_number"] for row in result["rows"]) == [
        "PO-ALPHA-001",
        "PO-ALPHA-002",
        "PO-GAMMA-001",
        "PO-GAMMA-002",
    ]
