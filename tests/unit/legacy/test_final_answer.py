"""
Ported from scripts/test_final_answer.py (plan step 0.7).

Checks the deterministic candidate preview counts projects, not delivery rows.
"""

from __future__ import annotations

import pytest

from app.alpha_sql.answer.preview import generate_candidate_preview

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _deterministic_final_answer(monkeypatch):
    # The script set this before importing; conftest sets the same default.
    monkeypatch.setenv("FINAL_ANSWER_USE_LLM", "false")


def _execution_result(rows: list[dict]) -> dict:
    return {
        "success": True,
        "rows": rows,
        "row_count": len(rows),
    }


def test_delivery_rows_are_not_counted_as_projects() -> None:
    question = (
        "Identify active projects that currently have procurement-related "
        "delivery problems. For each project, show the project name, affected "
        "purchase order, material, ordered quantity, delivered quantity, "
        "expected delivery date, actual delivery date and delivery status."
    )

    rows = [
        {
            "project_name": "Project Alpha Refinery Expansion",
            "po_number": "PO-ALPHA-002",
            "material_name": "Carbon Steel Pipe",
            "ordered_quantity": 1500,
            "delivered_quantity": 1000,
            "expected_delivery_date": "2025-06-01",
            "actual_delivery_date": "2025-06-18",
            "delivery_status": "Partially Delivered",
        },
        {
            "project_name": "Project Alpha Refinery Expansion",
            "po_number": "PO-ALPHA-002",
            "material_name": "Gate Valve",
            "ordered_quantity": 150,
            "delivered_quantity": 100,
            "expected_delivery_date": "2025-06-01",
            "actual_delivery_date": "2025-06-10",
            "delivery_status": "Delayed",
        },
        {
            "project_name": "Project Alpha Refinery Expansion",
            "po_number": "PO-ALPHA-003",
            "material_name": "Industrial Control Panel",
            "ordered_quantity": 20,
            "delivered_quantity": 0,
            "expected_delivery_date": "2025-08-15",
            "actual_delivery_date": None,
            "delivery_status": "Pending",
        },
        {
            "project_name": "Project Alpha Refinery Expansion",
            "po_number": "PO-ALPHA-003",
            "material_name": "High-Voltage Cable",
            "ordered_quantity": 1500,
            "delivered_quantity": 0,
            "expected_delivery_date": "2025-08-15",
            "actual_delivery_date": None,
            "delivery_status": "Pending",
        },
        {
            "project_name": "Project Beta Solar Power Plant",
            "po_number": "PO-BETA-001",
            "material_name": "Solar PV Module",
            "ordered_quantity": 2000,
            "delivered_quantity": 1200,
            "expected_delivery_date": "2025-07-31",
            "actual_delivery_date": "2025-08-12",
            "delivery_status": "Partially Delivered",
        },
        {
            "project_name": "Project Beta Solar Power Plant",
            "po_number": "PO-BETA-002",
            "material_name": "Industrial Control Panel",
            "ordered_quantity": 25,
            "delivered_quantity": 0,
            "expected_delivery_date": "2025-09-10",
            "actual_delivery_date": None,
            "delivery_status": "Pending",
        },
        {
            "project_name": "Project Beta Solar Power Plant",
            "po_number": "PO-BETA-002",
            "material_name": "High-Voltage Cable",
            "ordered_quantity": 1500,
            "delivered_quantity": 0,
            "expected_delivery_date": "2025-09-10",
            "actual_delivery_date": None,
            "delivery_status": "Pending",
        },
    ]

    preview = generate_candidate_preview(
        question=question,
        sql="SELECT ...",
        execution_result=_execution_result(rows),
        execution_error=None,
    )

    assert "7 matching projects" not in preview, preview
    assert "7 purchase orders" not in preview, preview
    assert "7 database rows across 2 matching projects" in preview, preview


def test_simple_project_list_keeps_entity_count() -> None:
    rows = [
        {"project_name": "Project A"},
        {"project_name": "Project B"},
        {"project_name": "Project C"},
    ]

    preview = generate_candidate_preview(
        question="Show me all active projects.",
        sql="SELECT project_name FROM projects",
        execution_result=_execution_result(rows),
        execution_error=None,
    )

    assert "3 matching projects" in preview, preview
