"""
Golden snapshots for the user-facing answer text (plan step 0.5).

``generate_final_answer`` (after HITL approval) and
``generate_candidate_preview`` (one per HITL card) turn an execution payload
into prose. Both are deterministic when ``FINAL_ANSWER_USE_LLM`` is false,
which the test harness sets. One extra test turns the flag on with a scripted
fake LLM to record the exact summary prompt and the fallback behaviour.

Inputs: empty, single row, single value, multi-row, many rows (> 8),
mixed-scope (``result_scope``) rows, errors, and numeric / currency /
percentage / date / NULL / bool values. Several cases are taken from
``scripts/test_final_answer.py``.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

from app.alpha_sql.answer import formatting
from app.alpha_sql.answer import generate as final_answer_generate
from app.alpha_sql.answer import preview
from tests.golden.snapshot import assert_golden

pytestmark = pytest.mark.golden


def ok(rows: list[Any]) -> dict[str, Any]:
    """A successful executor payload."""

    return {"success": True, "rows": rows, "row_count": len(rows)}


DELIVERY_QUESTION = (
    "Identify active projects that currently have procurement-related delivery "
    "problems. For each project, show the project name, affected purchase order, "
    "material, ordered quantity, delivered quantity, expected delivery date, actual "
    "delivery date and delivery status."
)

DELIVERY_ROWS = [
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

MANY_VENDOR_ROWS = [
    {"vendor_name": f"Vendor {index:02d}", "performance_rating": 3 + index / 10}
    for index in range(12)
]

SCOPED_ROWS = [
    {
        "result_scope": "target_entity_details",
        "activity_name": "Foundation Work",
        "completion_percentage": 40.5,
        "contractor_name": "BuildCo",
        "project_material_name": None,
        "project_po_number": None,
    },
    {
        "result_scope": "peer_comparison",
        "activity_name": "Steel Erection",
        "completion_percentage": 75,
        "contractor_name": "SteelCo",
        "project_material_name": None,
        "project_po_number": None,
    },
    {
        "result_scope": "peer_comparison",
        "activity_name": "Piping",
        "completion_percentage": 60,
        "contractor_name": None,
        "project_material_name": None,
        "project_po_number": None,
    },
    {
        "result_scope": "project_scope_materials_purchase_orders",
        "activity_name": None,
        "completion_percentage": None,
        "contractor_name": None,
        "project_material_name": "Portland Cement",
        "project_po_number": "PO-ALPHA-001",
    },
]

# (case name, question, execution_result, execution_error)
CASES: list[tuple[str, str, Any, str | None]] = [
    ("execution_error", "Show all projects.", None, "no such column: foo"),
    (
        "success_false_with_message",
        "Show all projects.",
        {"success": False, "message": "  database is locked  "},
        None,
    ),
    ("success_false_without_message", "Show all projects.", {"success": False}, None),
    ("none_result", "Show all vendors.", None, None),
    ("empty_projects", "Show me all active projects.", ok([]), None),
    (
        "empty_budget_threshold",
        "Which projects have spent more than 90% of their approved budget?",
        ok([]),
        None,
    ),
    (
        "empty_budget_threshold_below",
        "Show projects that spent less than 12.5 % of the approved budget",
        ok([]),
        None,
    ),
    ("empty_purchase_orders", "List delayed purchase orders.", ok([]), None),
    ("empty_records", "Anything matching foo?", ok([]), None),
    ("empty_deliveries", "Show late deliveries.", ok([]), None),
    (
        "single_value_count",
        "How many projects are active?",
        ok([{"COUNT(*)": 3}]),
        None,
    ),
    (
        "single_value_total",
        "What is the total expense?",
        ok([{"total_expenses": 130250000.5}]),
        None,
    ),
    (
        "single_value_percentage",
        "What percentage of the budget is spent?",
        ok([{"percentage_spent": 74.4321}]),
        None,
    ),
    (
        "single_value_null",
        "What is the delay reason?",
        ok([{"delay_reason": None}]),
        None,
    ),
    ("single_value_bool", "Is it done?", ok([{"done": True}]), None),
    (
        "single_value_project_name",
        "Which project has the highest budget?",
        ok([{"project_name": "Project Delta"}]),
        None,
    ),
    ("single_empty_row", "Show anything.", ok([{}]), None),
    (
        "single_row_project",
        "Which project has the highest total expenses, and how much of its approved budget "
        "has already been spent as a percentage?",
        ok(
            [
                {
                    "project_name": "Project Delta",
                    "total_expenses": 130250000,
                    "approved_budget": 175000000.0,
                    "percentage_spent": 74.43,
                }
            ]
        ),
        None,
    ),
    (
        "single_row_vendor_question_with_project",
        "Which vendor supplied the most purchase orders for the project?",
        ok(
            [
                {
                    "project_name": "Project Alpha",
                    "vendor_name": "AquaPure Systems",
                    "total_po_amount": 1234567.891,
                    "po_count": 4,
                }
            ]
        ),
        None,
    ),
    (
        "single_row_no_identity",
        "Show the stats.",
        ok(
            [
                {
                    "avg_rating": 4.25,
                    "max_rating": 5,
                    "min_date": "2025-01-01",
                    "payload": {"a": [1, 2]},
                    "flag": False,
                }
            ]
        ),
        None,
    ),
    (
        "single_row_many_columns",
        "Show the activity details.",
        ok(
            [
                {
                    "activity_id": 7,
                    "activity_name": "Piping",
                    "activity_status": "Delayed",
                    "completion_percentage": 33.333,
                    "planned_start_date": "2025-02-01",
                    "planned_end_date": "2025-05-01",
                    "actual_start_date": "2025-02-10",
                    "actual_end_date": None,
                    "delay_reason": "Material shortage",
                    "contractor_name": "PipeCo",
                }
            ]
        ),
        None,
    ),
    (
        "multi_project_list",
        "Show me all active projects.",
        ok(
            [
                {"project_name": "Project A"},
                {"project_name": "Project B"},
                {"project_name": "Project C"},
            ]
        ),
        None,
    ),
    ("multi_delivery_rows", DELIVERY_QUESTION, ok(deepcopy(DELIVERY_ROWS)), None),
    (
        "multi_contractor_activities",
        "Which contractors are responsible for delayed activities?",
        ok(
            [
                {"contractor_name": "BuildCo", "activity_name": "Foundation Work"},
                {"contractor_name": "BuildCo", "activity_name": "Piping"},
                {"contractor_name": "BuildCo", "activity_name": "Steel Erection"},
            ]
        ),
        None,
    ),
    (
        "multi_grouped_totals",
        "How much has each project spent in total?",
        ok(
            [
                {"project_name": "Project A", "total_expenses": 1000.0},
                {"project_name": "Project B", "total_expenses": 2500.75},
                {"project_name": "Project C", "total_expenses": 0},
            ]
        ),
        None,
    ),
    (
        "multi_expense_categories",
        "Show the expense category totals for each project.",
        ok(
            [
                {"expense_category": "Labour", "category_expense": 500},
                {"expense_category": "Materials", "category_expense": 1500.5},
            ]
        ),
        None,
    ),
    (
        "multi_no_identity",
        "Show the numbers.",
        ok([{"x": 1, "y": 2.5}, {"x": 3, "y": None}]),
        None,
    ),
    ("multi_scalar_rows_legacy_list", "Show values.", [1, 2, 3], None),
    (
        "multi_legacy_list_of_dicts",
        "Show vendors.",
        [{"vendor_name": "A"}, {"vendor_name": "B"}],
        None,
    ),
    (
        "many_vendor_rows",
        "List all vendors and their performance ratings.",
        ok(deepcopy(MANY_VENDOR_ROWS)),
        None,
    ),
    (
        "many_rows_dates_currency",
        "Show the purchase orders with amounts and dates.",
        ok(
            [
                {
                    "po_number": f"PO-{index:03d}",
                    "total_amount": 1000.5 * index,
                    "order_date": f"2025-0{1 + index % 9}-15",
                    "po_status": "Open",
                }
                for index in range(10)
            ]
        ),
        None,
    ),
    (
        "scoped_mixed_rows",
        "Show the target activity, compare its progress with other activities, and list "
        "the project-level materials and purchase orders.",
        ok(deepcopy(SCOPED_ROWS)),
        None,
    ),
    (
        "scoped_single_row",
        "Show the target activity details.",
        ok(deepcopy(SCOPED_ROWS[:1])),
        None,
    ),
    (
        "scoped_unknown_scope",
        "Show the scoped rows.",
        ok(
            [
                {
                    "result_scope": "vendor_scope_fallback",
                    "vendor_name": "AquaPure",
                    "po_id": 3,
                },
                {"result_scope": "", "vendor_name": "BuildSteel", "po_id": None},
            ]
        ),
        None,
    ),
    ("rows_not_a_list", "Show anything.", {"success": True, "rows": "oops"}, None),
    ("unsupported_payload", "Show anything.", 42, None),
]


def test_generate_final_answer():
    snapshot = {}
    for name, question, result, error in CASES:
        snapshot[name] = final_answer_generate.generate_final_answer(
            question=question,
            approved_sql="SELECT ...",
            execution_result=deepcopy(result),
            execution_error=error,
        )
    assert_golden("answers__generate_final_answer", snapshot)


def test_generate_candidate_preview():
    snapshot = {}
    for name, question, result, error in CASES:
        snapshot[name] = preview.generate_candidate_preview(
            question=question,
            sql="SELECT ...",
            execution_result=deepcopy(result),
            execution_error=error,
        )
    assert_golden("answers__generate_candidate_preview", snapshot)


def test_final_answer_llm_summary_prompt(monkeypatch, fake_llm):
    """With the LLM flag on, record the exact summary prompt and fallbacks."""

    monkeypatch.setenv(formatting.FINAL_ANSWER_USE_LLM_ENV, "true")
    snapshot: dict[str, Any] = {}

    def generate(name: str) -> str:
        case = {case[0]: case for case in CASES}[name]
        _, question, result, error = case
        return final_answer_generate.generate_final_answer(
            question=question,
            approved_sql="SELECT po_number, total_amount FROM purchase_orders",
            execution_result=deepcopy(result),
            execution_error=error,
        )

    # Default fake LLM is unreachable: the deterministic formatter is used.
    snapshot["llm_unreachable"] = generate("many_rows_dates_currency")

    fake_llm.script = lambda label, messages: "  Ten purchase orders were found.  "
    snapshot["llm_reply"] = generate("many_rows_dates_currency")
    snapshot["llm_reply_wide_rows"] = generate("multi_delivery_rows")

    fake_llm.script = lambda label, messages: "   "
    snapshot["llm_blank_reply"] = generate("many_rows_dates_currency")

    # Small results and scoped results never call the LLM.
    calls_before = len(fake_llm.calls)
    snapshot["small_result_no_llm"] = generate("multi_project_list")
    snapshot["scoped_result_no_llm"] = generate("scoped_mixed_rows")
    snapshot["calls_for_small_and_scoped"] = len(fake_llm.calls) - calls_before

    snapshot["prompts"] = [
        {"label": label, "messages": messages} for label, messages in fake_llm.calls
    ]
    assert_golden("answers__llm_summary_prompt", snapshot)
