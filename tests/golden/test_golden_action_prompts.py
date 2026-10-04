"""
Golden snapshots of the action prompts (A1-A6) sent to the LLM.

Plan §2.2 makes prompt text a frozen contract: if a refactor changes one
character of a prompt we cannot prove offline that the LLM still behaves the
same. These tests therefore capture, byte-for-byte:

* every LLM request (request label + full ``messages``) made by
  ``execute_action`` while walking fixed scenarios A1 -> A7 and A5 -> A6,
  together with the resulting ``ReasoningState`` after each action;
* the prompt builders in ``action_executor`` / ``prompts`` called directly;
* a sha256 sweep of every action prompt over the whole question corpus.

The LLM is the scripted ``fake_llm``: each scenario gives a fixed plausible
reply per request label. Value retrieval runs for real against the test DB
with the deterministic ``HashingEmbedder``.

Prompt text is stored as a list of lines so a snapshot diff points at the
changed line instead of one 20 KB JSON string.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from app.alpha_sql.action_handlers.execution import execute_sql_and_update_state
from app.alpha_sql.action_handlers.executor import execute_action
from app.alpha_sql.action_handlers.grounding import get_cached_value_retrieval_context
from app.alpha_sql.action_handlers.prompt_builders import (
    SQL_REVISION_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_a5_candidate_guidance,
    build_question_intent_constraints,
    build_reasoning_history,
    build_standard_action_prompt,
    build_structured_query_plan,
    build_universal_result_grain_contract,
)
from app.alpha_sql.action_handlers.revision_prompts import (
    build_sql_revision_prompt,
    build_sql_revision_retry_prompt,
)
from app.alpha_sql.action_handlers.support_plan import (
    clear_intermediate_action_cache,
    prepare_shared_support_plan,
)
from app.alpha_sql.actions import ACTION_NAMES, ActionType
from app.alpha_sql.prompts import get_action_prompt
from app.alpha_sql.state import ReasoningState, ReasoningStep
from app.database.schema_reader import format_schema_for_llm
from app.value_retrieval import retriever
from tests.golden.snapshot import assert_golden

pytestmark = pytest.mark.golden

CORPUS_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "corpus.json"

# Reply used for any label a scenario does not script (for example the
# shared "PLAN" request). It has no tags and no SQL, so the shared plan
# fails to parse and the per-action LLM path runs, exactly as in production
# when the model ignores the format.
UNSCRIPTED_REPLY = "I am not able to follow that format."


# ----------------------------------------------------------------------
# Fixtures and small helpers
# ----------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _sorted_lsh_query(monkeypatch):
    """
    datasketch ``MinHashLSH.query`` returns ids built from a set, so the
    order of equally-scored retrieval candidates depends on PYTHONHASHSEED.
    Sort the ids here (test side only) so retrieved-value prompt text is
    reproducible. Production code is unchanged.
    """

    lsh = retriever.get_value_index().lsh
    original_query = lsh.query
    monkeypatch.setattr(
        lsh, "query", lambda signature: sorted(original_query(signature))
    )


@pytest.fixture(autouse=True)
def _clear_action_caches(_sorted_lsh_query):
    """Module-level caches must not leak between tests (test-order safety)."""

    def clear() -> None:
        clear_intermediate_action_cache()
        get_cached_value_retrieval_context.cache_clear()
        retriever.retrieve_relevant_values.cache_clear()

    clear()
    yield
    clear()


def load_questions() -> list[str]:
    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    return corpus["questions"]


def live_schema() -> str:
    return format_schema_for_llm()


def text_lines(text: str) -> list[str]:
    """Lossless: ``"\\n".join(text_lines(t)) == t``."""

    return text.split("\n")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def captured_calls(calls) -> list[dict]:
    """Turn ``fake_llm.calls`` into JSON-friendly records."""

    return [
        {
            "label": label,
            "messages": [
                {
                    "role": message["role"],
                    "content_lines": text_lines(message["content"]),
                }
                for message in messages
            ],
        }
        for label, messages in calls
    ]


def summarize_state(state: ReasoningState, schema: str) -> dict:
    """All ReasoningState fields; the (constant) schema is replaced by a flag."""

    return {
        "question": state.question,
        "database_schema_is_live_schema": state.database_schema == schema,
        "rephrased_question": state.rephrased_question,
        "selected_schema": state.selected_schema,
        "identified_values": state.identified_values,
        "identified_functions": state.identified_functions,
        "generated_sql": state.generated_sql,
        "revised_sql": state.revised_sql,
        "execution_result": state.execution_result,
        "execution_error": state.execution_error,
        "reasoning_history": [
            {
                "action": step.action.value,
                "action_name": step.action_name,
                "output": step.output,
            }
            for step in state.reasoning_history
        ],
        "used_actions": sorted(action.value for action in state.used_actions),
        "is_terminal": state.is_terminal,
    }


def scripted(replies: dict[str, str]):
    """Fake LLM script: a fixed reply per request label."""

    def script(label, messages):
        return replies.get(label, UNSCRIPTED_REPLY)

    return script


def run_actions(fake_llm, state, actions, temperature, schema) -> list[dict]:
    """Run actions in order; record LLM calls and the state after each one."""

    steps = []
    for action in actions:
        fake_llm.calls.clear()
        record = {"action": action.value}
        try:
            state = execute_action(state, action, temperature)
            record["state"] = summarize_state(state, schema)
        except Exception as error:  # snapshot the failure, then stop the path
            record["raised"] = f"{type(error).__name__}: {error}"
        record["llm_calls"] = captured_calls(fake_llm.calls)
        steps.append(record)
        if "raised" in record:
            break
    return steps


# ----------------------------------------------------------------------
# Scenarios: question + scripted replies per request label.
#   path_replies   -> used for the full path A1, A2, A3, A4, A5, A6, A7
#   direct_replies -> used for the short path A5 (fresh root), A6, A7
# ----------------------------------------------------------------------

GOOD_REMAINING_BUDGET_SQL = (
    "SELECT p.project_name, p.approved_budget, COALESCE(e.total_expenses, 0) AS total_expenses, "
    "p.approved_budget - COALESCE(e.total_expenses, 0) AS remaining_budget "
    "FROM projects AS p LEFT JOIN (SELECT project_id, SUM(amount) AS total_expenses "
    "FROM project_expenses GROUP BY project_id) AS e ON p.project_id = e.project_id"
)

GOOD_BUDGET_80_SQL = (
    "SELECT p.project_name FROM projects p JOIN project_expenses pe "
    "ON p.project_id = pe.project_id GROUP BY p.project_id, p.project_name, p.approved_budget "
    "HAVING SUM(pe.amount) > p.approved_budget * 0.8"
)

SCENARIOS: dict[str, dict] = {
    "active_projects_ordered": {
        "question": "Show all active projects ordered by approved budget.",
        "path_replies": {
            "A1": (
                "REPHRASED_QUESTION: List every project whose status is Active, sorted by approved budget.\n\n"
                "CONDITIONS:\n- project_status = 'Active'\n- ORDER BY approved_budget DESC\n- project_status = 'Active'"
            ),
            "A2": (
                "TABLES:\n- projects\n\nCOLUMNS:\n- projects.project_name\n- projects.approved_budget\n"
                "- projects.project_status\n\nRELATIONSHIPS:\n- None"
            ),
            "A3": (
                "FILTERS:\n- projects.project_status = 'active' ORDER BY approved_budget DESC\n"
                "- projects.approved_budget > 1000"
            ),
            "A4": "FUNCTIONS:\n- ORDER BY projects.approved_budget DESC\n- COUNT(*)",
            "A5": (
                "```sql\nSELECT project_name, approved_budget FROM projects "
                "WHERE project_status = 'Active' ORDER BY approved_budget DESC;\n```"
            ),
        },
        "direct_replies": {
            "A5": "SELECT project_name FROM projects WHERE project_status = 'Active'",
            "A6": (
                "SELECT project_name, approved_budget FROM projects "
                "WHERE project_status = 'Active' ORDER BY approved_budget DESC"
            ),
        },
    },
    "budget_over_80_percent": {
        "question": "Which projects have spent more than 80% of their approved budget?",
        "path_replies": {
            "A1": (
                "REPHRASED_QUESTION:\nFind projects whose total expenses exceed 80% of the approved budget.\n\n"
                "CONDITIONS:\n- None"
            ),
            "A2": (
                "TABLES:\n- projects\n- project_expenses\n\nCOLUMNS:\n- projects.project_name\n"
                "- projects.approved_budget\n- project_expenses.amount\n\nRELATIONSHIPS:\n"
                "- project_expenses.project_id = projects.project_id"
            ),
            "A3": "FILTERS:\n- project_expenses.amount > 80\n- None",
            "A4": "FUNCTIONS:\n- SUM(project_expenses.amount)\n- HAVING SUM(amount) > 0.8\n- MAX(amount)",
            "A5": (
                "SELECT p.project_name FROM projects p JOIN project_expenses pe "
                "ON p.project_id = pe.project_id HAVING SUM(pe.amount) > p.approved_budget * 0.8"
            ),
        },
        "direct_replies": {
            "A5": (
                "SELECT p.project_name FROM projects p JOIN project_expenses pe "
                "ON p.project_id = pe.project_id WHERE pe.amount > p.approved_budget * 0.8"
            ),
            "A6": GOOD_BUDGET_80_SQL,
        },
    },
    "remaining_budget": {
        "question": "Show each project with its approved budget, total expenses, and remaining budget.",
        "path_replies": {
            "A1": (
                "REPHRASED_QUESTION:\nFor every project show approved budget, total expenses and remaining budget.\n"
                "CONDITIONS:\n- None"
            ),
            "A2": (
                "TABLES:\n- projects\n- project_expenses\n\nCOLUMNS:\n- projects.project_name\n"
                "- projects.approved_budget\n- project_expenses.amount"
            ),
            "A3": "FILTERS:\n- None",
            "A4": "FUNCTIONS:\n- SUM(project_expenses.amount)\n- GROUP BY projects.project_id",
            "A5": GOOD_REMAINING_BUDGET_SQL,
        },
        "direct_replies": {
            "A5": "SELECT p.project_name, p.approved_budget FROM projects p",
            # First A6 reply has no SQL -> the second-pass "A6-retry" request runs.
            "A6": "I think the query is already fine.",
            "A6-retry": GOOD_REMAINING_BUDGET_SQL,
        },
    },
    "material_highest_quantity": {
        "question": "Which material had the highest total ordered quantity?",
        "path_replies": {
            "A1": "REPHRASED_QUESTION:\nWhich material has the largest summed ordered quantity?\n\nCONDITIONS:\n- None",
            "A2": (
                "TABLES:\n- materials\n- purchase_order_items\n\nCOLUMNS:\n- materials.material_name\n"
                "- purchase_order_items.ordered_quantity"
            ),
            "A3": "FILTERS:\n- None",
            "A4": (
                "FUNCTIONS:\n- SUM(purchase_order_items.ordered_quantity)\n- GROUP BY materials.material_id\n"
                "- ORDER BY SUM(purchase_order_items.ordered_quantity) DESC\n- LIMIT 1"
            ),
            # Wrong column owner: ordered_quantity lives on purchase_order_items.
            "A5": (
                "SELECT m.material_name FROM materials m JOIN purchase_order_items poi "
                "ON m.material_id = poi.material_id JOIN purchase_orders po ON poi.po_id = po.po_id "
                "GROUP BY m.material_id, m.material_name ORDER BY SUM(po.ordered_quantity) DESC LIMIT 1"
            ),
            "A6": (
                "SELECT m.material_name FROM materials m JOIN purchase_order_items poi "
                "ON m.material_id = poi.material_id GROUP BY m.material_id, m.material_name "
                "ORDER BY SUM(poi.ordered_quantity) DESC LIMIT 1"
            ),
        },
        "direct_replies": {
            "A5": (
                "SELECT m.material_name FROM materials m JOIN purchase_order_items poi "
                "ON m.material_id = poi.material_id ORDER BY poi.ordered_quantity DESC LIMIT 1"
            ),
            # A6 repeats the invalid SQL unchanged -> retry is requested.
            "A6": (
                "SELECT m.material_name FROM materials m JOIN purchase_order_items poi "
                "ON m.material_id = poi.material_id ORDER BY poi.ordered_quantity DESC LIMIT 1"
            ),
            "A6-retry": (
                "WITH totals AS (SELECT material_id, SUM(ordered_quantity) AS total_quantity "
                "FROM purchase_order_items GROUP BY material_id) SELECT m.material_name "
                "FROM materials AS m JOIN totals AS t ON m.material_id = t.material_id "
                "ORDER BY t.total_quantity DESC LIMIT 1"
            ),
        },
    },
    "typo_material_lookup": {
        "question": (
            "Find the material called Structral Steal Beam. Show its material id and correct name, "
            "the PO item ids where it appears, the corresponding PO ids and the vendor ids supplying those orders."
        ),
        "path_replies": {
            "A1": (
                "REPHRASED_QUESTION:\nLook up material Structural Steel Beam and its PO items, POs and vendors.\n\n"
                "CONDITIONS:\n- material_name = 'Structural Steel Beam'"
            ),
            "A2": (
                "TABLES:\n- materials\n- purchase_order_items\n- purchase_orders\n\nCOLUMNS:\n"
                "- materials.material_id\n- materials.material_name\n- purchase_order_items.po_item_id\n"
                "- purchase_orders.po_id\n- purchase_orders.vendor_id"
            ),
            "A3": (
                "FILTERS:\n- materials.material_name = 'Structural Steel Beam'\n"
                "- materials.material_name = 'Structral Steal Beam'"
            ),
            "A4": "FUNCTIONS:\n- None",
            "A5": (
                "SELECT m.material_id, m.material_name, poi.po_item_id, po.po_id, po.vendor_id "
                "FROM materials m JOIN purchase_order_items poi ON m.material_id = poi.material_id "
                "JOIN purchase_orders po ON poi.po_id = po.po_id "
                "WHERE m.material_name = 'Structural Steel Beam'"
            ),
        },
        "direct_replies": {
            "A5": (
                "SELECT m.material_id, m.material_name FROM materials m "
                "WHERE m.material_name LIKE '%Structral%'"
            ),
            "A6": (
                "SELECT m.material_id, m.material_name, poi.po_item_id, po.po_id, po.vendor_id "
                "FROM materials m JOIN purchase_order_items poi ON m.material_id = poi.material_id "
                "JOIN purchase_orders po ON poi.po_id = po.po_id "
                "WHERE m.material_name = 'Structural Steel Beam'"
            ),
        },
    },
    "vendor_typo_fail_closed": {
        "question": "give me total amount and po statsu for vender nam Electrk sys inside database",
        "path_replies": {
            "A1": (
                "REPHRASED_QUESTION:\nShow total amount and PO status for vendor ElectroTech Systems.\n\n"
                "CONDITIONS:\n- vendor_name = 'ElectroTech Systems'"
            ),
            "A2": (
                "TABLES:\n- purchase_orders\n- vendors\n\nCOLUMNS:\n- purchase_orders.total_amount\n"
                "- purchase_orders.po_status\n- vendors.vendor_name"
            ),
            "A3": "FILTERS:\n- vendors.vendor_name = 'ElectroTech Systems'",
            "A4": "FUNCTIONS:\n- None",
            "A5": (
                "SELECT po.total_amount, po.po_status FROM purchase_orders po JOIN vendors v "
                "ON po.vendor_id = v.vendor_id WHERE v.vendor_name = 'ElectroTech Systems'"
            ),
        },
        "direct_replies": {
            "A5": (
                "SELECT po.total_amount, po.po_status FROM purchase_orders po JOIN vendors v "
                "ON po.vendor_id = v.vendor_id WHERE v.vendor_name = 'Electrk sys'"
            ),
            "A6": (
                "SELECT po.total_amount, po.po_status FROM purchase_orders po JOIN vendors v "
                "ON po.vendor_id = v.vendor_id WHERE v.vendor_name LIKE '%Electr%'"
            ),
        },
    },
    "purchase_orders_2026": {
        "question": "Show all purchase orders placed in 2026 with the project name and vendor name.",
        "path_replies": {
            "A1": (
                "REPHRASED_QUESTION:\nList purchase orders with order date in 2026, with project and vendor names.\n\n"
                "CONDITIONS:\n- order year is 2026"
            ),
            "A2": (
                "TABLES:\n- purchase_orders\n- projects\n- vendors\n\nCOLUMNS:\n- purchase_orders.po_number\n"
                "- purchase_orders.order_date\n- projects.project_name\n- vendors.vendor_name"
            ),
            "A3": "FILTERS:\n- purchase_orders.order_date = '2026-01-01'",
            "A4": "FUNCTIONS:\n- STRFTIME('%Y', order_date) = '2025'",
            "A5": (
                "SELECT po.po_number, po.order_date, p.project_name, v.vendor_name FROM purchase_orders po "
                "JOIN projects p ON po.project_id = p.project_id JOIN vendors v ON po.vendor_id = v.vendor_id "
                "WHERE STRFTIME('%Y', po.order_date) = '2026'"
            ),
        },
        "direct_replies": {
            "A5": (
                "SELECT po.po_number, p.project_name, v.vendor_name FROM purchase_orders po "
                "JOIN projects p ON po.project_id = p.project_id JOIN vendors v ON po.vendor_id = v.vendor_id "
                "WHERE po.order_date = '2026-01-01'"
            ),
            # Wrong owner for vendor_name: A6 should normalise/reject it.
            "A6": (
                "SELECT po.po_number, p.project_name, po.vendor_name FROM purchase_orders po "
                "JOIN projects p ON po.project_id = p.project_id JOIN vendors v ON po.vendor_id = v.vendor_id "
                "WHERE STRFTIME('%Y', po.order_date) = '2026'"
            ),
            "A6-retry": (
                "SELECT po.po_number, p.project_name, v.vendor_name FROM purchase_orders po "
                "JOIN projects p ON po.project_id = p.project_id JOIN vendors v ON po.vendor_id = v.vendor_id "
                "WHERE STRFTIME('%Y', po.order_date) = '2026'"
            ),
        },
    },
    "vendor_full_details": {
        "question": "Show me all the details of the vendor whose vendor name is ElectroTech Systems",
        "path_replies": {
            "A1": (
                "REPHRASED_QUESTION:\nShow every column of vendor ElectroTech Systems.\n\n"
                "CONDITIONS:\n- vendor_name = 'ElectroTech Systems'"
            ),
            "A2": "TABLES:\n- vendors\n\nCOLUMNS:\n- vendors.*",
            "A3": "FILTERS:\n- vendors.vendor_name = 'ElectroTech Systems'",
            "A4": "FUNCTIONS:\n- None",
            # Enumerated columns: the full-row wildcard rule rewrites them to SELECT *.
            "A5": (
                "SELECT vendor_id, vendor_name, contact_email FROM vendors "
                "WHERE vendor_name = 'ElectroTech Systems'"
            ),
        },
        "direct_replies": {
            "A5": "SELECT vendor_name FROM vendors WHERE vendor_name = 'Electro Tech'",
            "A6": "SELECT * FROM vendors WHERE vendor_name = 'ElectroTech Systems'",
        },
    },
    "site_preparation_scope": {
        "question": (
            "can you tell me what all detials related to Site preparation and excavation like the materials "
            "used , its contractor and the purchace order and compare with the rest and its progress"
        ),
        "path_replies": {
            "A1": (
                "REPHRASED_QUESTION:\nShow details for activity Site preparation and excavation and compare it "
                "with other activities.\n\nCONDITIONS:\n- activity_name = 'Site preparation and excavation'"
            ),
            "A2": (
                "TABLES:\n- construction_activities\n- contractors\n- purchase_orders\n\nCOLUMNS:\n"
                "- construction_activities.activity_name\n- construction_activities.completion_percentage\n"
                "- contractors.contractor_name"
            ),
            "A3": "FILTERS:\n- construction_activities.activity_name = 'Site preparation and excavation'",
            "A4": "FUNCTIONS:\n- None",
            "A5": (
                "SELECT ca.activity_name, ca.completion_percentage, c.contractor_name "
                "FROM construction_activities ca JOIN contractors c ON ca.contractor_id = c.contractor_id "
                "WHERE ca.activity_name = 'Site preparation and excavation'"
            ),
            "A6": (
                "SELECT ca.activity_name, ca.completion_percentage, c.contractor_name "
                "FROM construction_activities ca JOIN contractors c ON ca.contractor_id = c.contractor_id"
            ),
        },
        "direct_replies": {
            "A5": "SELECT * FROM construction_activities",
            "A6": "SELECT ca.activity_name FROM construction_activities ca",
            "A6-retry": "SELECT ca.activity_name, ca.completion_percentage FROM construction_activities ca",
        },
    },
    "percentage_and_top_categories": {
        "question": (
            "Which project has spent the highest percentage of its approved budget, "
            "and what are its three largest expense categories?"
        ),
        "path_replies": {
            "A5": (
                "WITH top_project AS (SELECT p.project_id, p.project_name, "
                "SUM(pe.amount) * 100.0 / p.approved_budget AS percentage_spent FROM projects p "
                "JOIN project_expenses pe ON p.project_id = pe.project_id "
                "GROUP BY p.project_id, p.project_name, p.approved_budget "
                "ORDER BY percentage_spent DESC LIMIT 1) "
                "SELECT tp.project_name, tp.percentage_spent, pe.expense_category, "
                "SUM(pe.amount) AS category_expense FROM top_project tp "
                "JOIN project_expenses pe ON pe.project_id = tp.project_id "
                "GROUP BY tp.project_name, tp.percentage_spent, pe.expense_category "
                "ORDER BY category_expense DESC LIMIT 3"
            ),
        },
        "direct_replies": {
            "A5": (
                "SELECT p.project_name, p.approved_budget * 100.0 / SUM(pe.amount) AS percentage_spent "
                "FROM projects p JOIN project_expenses pe ON p.project_id = pe.project_id "
                "GROUP BY p.project_id, p.project_name, p.approved_budget ORDER BY percentage_spent DESC LIMIT 1"
            ),
            "A6": "Sorry, I cannot repair this query.",
            "A6-retry": "Still no SQL here.",
        },
    },
    "not_fully_delivered": {
        "question": (
            "Which materials have not been fully delivered? Show the project name, purchase order number, "
            "vendor name, material name, ordered quantity, delivered quantity, remaining quantity, "
            "and delivery status."
        ),
        "path_replies": {
            "A5": (
                "SELECT p.project_name, po.po_number, v.vendor_name, m.material_name, poi.ordered_quantity, "
                "md.delivered_quantity, poi.ordered_quantity - md.delivered_quantity AS remaining_quantity, "
                "md.delivery_status FROM purchase_order_items poi "
                "JOIN purchase_orders po ON poi.po_id = po.po_id "
                "JOIN projects p ON po.project_id = p.project_id "
                "JOIN vendors v ON po.vendor_id = v.vendor_id "
                "JOIN materials m ON poi.material_id = m.material_id "
                "JOIN material_deliveries md ON md.po_item_id = poi.po_item_id "
                "WHERE md.delivered_quantity < poi.ordered_quantity"
            ),
        },
        "direct_replies": {
            "A5": "SELECT m.material_name FROM materials m",
            "A6": "SELECT m.material_name, poi.ordered_quantity FROM materials m JOIN purchase_order_items poi ON m.material_id = poi.material_id",
            "A6-retry": "SELECT m.material_name FROM materials m",
        },
    },
    "contractor_completion_filter": {
        "question": "give me contractor name and specialisation for completion percentage = 100",
        "path_replies": {
            "A1": (
                "REPHRASED_QUESTION:\nContractors with an activity at 100% completion.\n\n"
                "CONDITIONS:\n- completion_percentage = 100"
            ),
            "A2": (
                "TABLES:\n- contractors\n- construction_activities\n\nCOLUMNS:\n"
                "- contractors.contractor_name\n- contractors.specialisation\n"
                "- construction_activities.completion_percentage"
            ),
            "A3": (
                "FILTERS:\n- construction_activities.completion_percentage = 100\n"
                "- construction_activities.completion_percentage = 99"
            ),
            "A4": "FUNCTIONS:\n- None",
            "A5": (
                "SELECT c.contractor_name, c.specialisation FROM contractors c "
                "JOIN construction_activities ca ON ca.contractor_id = c.contractor_id "
                "WHERE ca.completion_percentage = 100;"
            ),
        },
        "direct_replies": {
            "A5": (
                "SELECT c.contractor_name, c.specialisation FROM contractors c "
                "WHERE c.contractor_name = 'contractor_name'"
            ),
            "A6": (
                "SELECT DISTINCT c.contractor_name, c.specialisation FROM contractors c "
                "JOIN construction_activities ca ON ca.contractor_id = c.contractor_id "
                "WHERE ca.completion_percentage = 100"
            ),
        },
    },
    "schema_wide_lookup_bypass": {
        "question": "show me all values of tables column values whose project_id is 1",
        "path_replies": {
            "A1": "REPHRASED_QUESTION:\nShow every row in every table with project_id 1.\n\nCONDITIONS:\n- project_id = 1",
            "A2": "TABLES:\n- projects\n\nCOLUMNS:\n- projects.project_id",
            "A3": "FILTERS:\n- projects.project_id = 1",
            "A4": "FUNCTIONS:\n- None",
            "A5": "SELECT * FROM projects WHERE project_id = 1",
        },
        "direct_replies": {
            "A5": "SELECT * FROM projects WHERE project_id = 1",
        },
    },
    "project_expense_vendor_bypass": {
        "question": (
            "show me expense_catogery , expense date and location from table whose project_id is 2 "
            "and has an expence amont of 8700000 and vendor id of 6"
        ),
        "path_replies": {
            "A5": "SELECT * FROM project_expenses",
        },
        "direct_replies": {
            "A5": "SELECT * FROM project_expenses",
        },
    },
}

FULL_PATH = [
    ActionType.QUESTION_REPHRASING,
    ActionType.SCHEMA_SELECTION,
    ActionType.COLUMN_VALUE_IDENTIFICATION,
    ActionType.COLUMN_FUNCTION_IDENTIFICATION,
    ActionType.SQL_GENERATION,
    ActionType.SQL_REVISION,
    ActionType.TERMINATION,
]

DIRECT_PATH = [
    ActionType.SQL_GENERATION,
    ActionType.SQL_REVISION,
    ActionType.TERMINATION,
]


# ----------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------


@pytest.mark.parametrize("scenario_id", sorted(SCENARIOS))
def test_action_prompts_for_scenario(fake_llm, scenario_id):
    """Exact LLM requests and resulting states for one scenario's two paths."""

    scenario = SCENARIOS[scenario_id]
    schema = live_schema()

    fake_llm.script = scripted(scenario["path_replies"])
    full_path = run_actions(
        fake_llm,
        ReasoningState(question=scenario["question"], database_schema=schema),
        FULL_PATH,
        temperature=0.25,
        schema=schema,
    )

    # Fresh caches so the direct path does not reuse the full path's A1-A4.
    clear_intermediate_action_cache()
    fake_llm.script = scripted(scenario["direct_replies"])
    direct_path = run_actions(
        fake_llm,
        ReasoningState(question=scenario["question"], database_schema=schema),
        DIRECT_PATH,
        temperature=0.85,  # above the 0.55 A5 cap on purpose
        schema=schema,
    )

    assert_golden(
        f"actions__scenario__{scenario_id}",
        {
            "question": scenario["question"],
            "full_path_A1_to_A7": full_path,
            "direct_path_A5_A6_A7": direct_path,
        },
    )


def test_shared_support_plan_llm_reply(fake_llm):
    """The one-call "PLAN" request, a tagged reply, and A1-A4 served from it."""

    schema = live_schema()
    question = "Which vendors missed delivery dates?"
    tagged_reply = (
        "<A1>\nREPHRASED_QUESTION:\nList vendors with delayed deliveries.\n\n"
        "CONDITIONS:\n- delivery_status = 'Delayed'\n- ORDER BY vendor_name ASC\n</A1>\n"
        "<A2>\nTABLES:\n- vendors\n- purchase_orders\n- purchase_order_items\n- material_deliveries\n"
        "</A2>\n<A3>\nFILTERS:\n- material_deliveries.delivery_status = 'Delayed'\n</A3>\n"
        "<A4>\nFUNCTIONS:\n- None\n</A4>"
    )
    fake_llm.script = scripted({"PLAN": tagged_reply})

    steps = run_actions(
        fake_llm,
        ReasoningState(question=question, database_schema=schema),
        FULL_PATH[:4],
        temperature=0.0,
        schema=schema,
    )

    # A malformed (untagged) PLAN reply: shared plan fails, per-action calls run.
    clear_intermediate_action_cache()
    fake_llm.script = scripted(
        {
            "PLAN": "<A1>only one block</A1>",
            "A1": "REPHRASED_QUESTION:\nx\nCONDITIONS:\n- None",
        }
    )
    fallback_steps = run_actions(
        fake_llm,
        ReasoningState(question=question, database_schema=schema),
        FULL_PATH[:1],
        temperature=0.0,
        schema=schema,
    )

    assert_golden(
        "actions__shared_support_plan_llm",
        {
            "question": question,
            "tagged_plan_reply": steps,
            "malformed_plan_reply": fallback_steps,
        },
    )


def failing_state(question: str, sql: str, schema: str, **fields) -> ReasoningState:
    """A state whose A5 SQL was executed for real, like the legacy A6 scripts."""

    state = ReasoningState(
        question=question, database_schema=schema, generated_sql=sql, **fields
    )
    state.add_reasoning_step(
        ActionType.SQL_GENERATION, ACTION_NAMES[ActionType.SQL_GENERATION], sql
    )
    execute_sql_and_update_state(state=state, sql=sql)
    return state


A6_CASES = [
    {
        # SQLite reports "no such column: vv.vendor_name"; vendors is already
        # joined, so the column owner is repaired without an LLM call.
        "id": "no_such_column_deterministic_owner_repair",
        "question": "Show purchase orders along with their vendor and project details.",
        "sql": (
            "SELECT po.po_number, p.project_name, vv.vendor_name FROM purchase_orders po "
            "JOIN projects p ON po.project_id = p.project_id JOIN vendors v ON po.vendor_id = v.vendor_id"
        ),
        "replies": {},
    },
    {
        "id": "schema_ownership_error_owner_not_joined",
        "question": "Show all purchase orders placed in 2026 with the project name and vendor name.",
        "sql": "SELECT po.po_number, po.vendor_name FROM purchase_orders po WHERE STRFTIME('%Y', po.order_date) = '2026'",
        "replies": {
            "A6": (
                "SELECT po.po_number, p.project_name, v.vendor_name FROM purchase_orders po "
                "JOIN projects p ON po.project_id = p.project_id JOIN vendors v ON po.vendor_id = v.vendor_id "
                "WHERE STRFTIME('%Y', po.order_date) = '2026'"
            ),
        },
    },
    {
        # The A6 reply has HAVING without GROUP BY; the aggregate normalizer
        # inserts the deterministic GROUP BY before execution.
        "id": "having_without_group_by_repaired_by_normalizer",
        "question": "What is the total expense for each project?",
        "sql": "SELECT p.project_name FROM projects p",
        "replies": {
            "A6": (
                "SELECT p.project_name, SUM(pe.amount) AS total_expenses FROM projects p "
                "JOIN project_expenses pe ON p.project_id = pe.project_id HAVING SUM(pe.amount) > 0"
            ),
        },
    },
    {
        "id": "clean_valid_sql_skips_llm",
        "question": "Show all active projects ordered by approved budget.",
        "sql": (
            "SELECT project_name, approved_budget FROM projects "
            "WHERE project_status = 'Active' ORDER BY approved_budget DESC"
        ),
        "replies": {},
    },
    {
        # "of their approved budget?" is detected as an explicit project name
        # today, so this question is fail-closed and A6 is skipped.
        "id": "explicit_entity_not_grounded_skips_llm",
        "question": "Which projects have spent more than 80% of their approved budget?",
        "sql": (
            "SELECT p.project_name FROM projects p JOIN project_expenses pe ON p.project_id = pe.project_id "
            "GROUP BY p.project_id, p.project_name, p.approved_budget HAVING SUM(pe.amount) > p.approved_budget * 0.8"
        ),
        "replies": {},
    },
    {
        "id": "value_grounding_error_unparseable_repairs",
        "question": "give me total amount and po statsu for vender nam Electrk sys inside database",
        "sql": (
            "SELECT po.total_amount, po.po_status FROM purchase_orders po JOIN vendors v "
            "ON po.vendor_id = v.vendor_id WHERE v.vendor_name = 'Electrk sys'"
        ),
        "replies": {"A6": "No SQL.", "A6-retry": "Still no SQL."},
    },
    {
        "id": "planning_level_error_retry_skipped",
        "question": "Which materials have not been fully delivered? Show project, PO, vendor, ordered quantity, delivered quantity and remaining quantity.",
        "sql": "SELECT m.material_name FROM materials m",
        "replies": {"A6": "SELECT m.material_name, m.material_id FROM materials m"},
    },
    {
        "id": "invalid_sql_and_llm_unavailable",
        "question": "What is the total expense for each project?",
        "sql": "SELECT invalid_column FROM projects;",
        "replies": None,  # every call raises LLMConnectionError
    },
]


def llm_unavailable(label, messages):
    from app.llm.errors import LLMConnectionError

    raise LLMConnectionError("Offline test run: no LLM endpoint.")


def test_a6_revision_cases(fake_llm):
    """A6 repair ladder over fixed failing states (real execution feedback)."""

    schema = live_schema()
    results = {}

    for case in A6_CASES:
        clear_intermediate_action_cache()
        state = failing_state(
            case["question"],
            case["sql"],
            schema,
            identified_values="FILTERS:\n- None",
            identified_functions="FUNCTIONS:\n- None",
        )
        input_state = summarize_state(state, schema)
        if case["replies"] is None:
            fake_llm.script = llm_unavailable
        else:
            fake_llm.script = scripted(case["replies"])
        steps = run_actions(fake_llm, state, [ActionType.SQL_REVISION], 0.0, schema)
        results[case["id"]] = {"input_state": input_state, "a6": steps}

    assert_golden("actions__a6_revision_cases", results)


def test_prompt_builders_direct():
    """Prompt builders and constant prompt texts, called directly."""

    schema = live_schema()
    question = "Which project has the highest total expenses, and how much of its approved budget has already been spent as a percentage?"

    empty_state = ReasoningState(question=question, database_schema=schema)

    history_state = ReasoningState(question=question, database_schema=schema)
    history_state.add_reasoning_step(
        ActionType.QUESTION_REPHRASING,
        "Question Rephrasing",
        "REPHRASED_QUESTION:\nx\n\nCONDITIONS:\n- None",
    )
    history_state.add_reasoning_step(
        ActionType.SCHEMA_SELECTION, "Schema Selection", "TABLES:\n- projects"
    )
    history_state.reasoning_history.append(
        ReasoningStep(
            ActionType.QUESTION_REPHRASING,
            "A5 candidate diversity requirement",
            "  Use another projection.  ",
        )
    )
    history_state.reasoning_history.append(
        ReasoningStep(
            ActionType.QUESTION_REPHRASING,
            "Grounded recovery guidance",
            "RECOVERY MODE. Be exact.",
        )
    )
    history_state.reasoning_history.append(
        ReasoningStep(
            ActionType.QUESTION_REPHRASING, "A5 candidate diversity requirement", "   "
        )
    )

    warning_state = ReasoningState(
        question=question,
        database_schema=schema,
        generated_sql="SELECT p.project_name FROM projects p ORDER BY p.project_name",
        execution_result={
            "success": True,
            "semantic_warnings": [
                "Unrequested ORDER BY lowers SQL quality.",
                "Second warning.",
            ],
        },
    )
    clean_state = ReasoningState(
        question=question,
        database_schema=schema,
        generated_sql="SELECT p.project_name FROM projects p",
        execution_result={"success": True},
    )

    owner_state = ReasoningState(
        question="Show all purchase orders placed in 2026 with the project name and vendor name.",
        database_schema=schema,
        generated_sql="SELECT po.po_number, po.vendor_name FROM purchase_orders po",
        execution_error="no such column: po.vendor_name",
    )

    snapshot = {
        "SYSTEM_PROMPT": text_lines(SYSTEM_PROMPT),
        "SQL_REVISION_SYSTEM_PROMPT": text_lines(SQL_REVISION_SYSTEM_PROMPT),
        "get_action_prompt": {
            action.value: text_lines(get_action_prompt(action)) for action in ActionType
        },
        "build_reasoning_history": {
            "empty": build_reasoning_history(empty_state),
            "with_steps": text_lines(build_reasoning_history(history_state)),
        },
        "build_a5_candidate_guidance": {
            "empty": build_a5_candidate_guidance(empty_state),
            "with_guidance": text_lines(build_a5_candidate_guidance(history_state)),
        },
        "build_standard_action_prompt_with_guidance_A5": text_lines(
            build_standard_action_prompt(history_state, ActionType.SQL_GENERATION)
        ),
        "build_sql_revision_prompt": {
            "no_sql_no_feedback": text_lines(build_sql_revision_prompt(empty_state)),
            "semantic_warnings_only": text_lines(
                build_sql_revision_prompt(warning_state)
            ),
            "clean_no_warnings": text_lines(build_sql_revision_prompt(clean_state)),
            "no_such_column_owner_hint": text_lines(
                build_sql_revision_prompt(owner_state)
            ),
        },
        "build_sql_revision_retry_prompt": {
            "rejected_none": text_lines(
                build_sql_revision_retry_prompt(
                    empty_state,
                    rejected_sql=None,
                    rejection_reason="A6 first repair could not be parsed as SQL.",
                )
            ),
            "rejected_owner_error": text_lines(
                build_sql_revision_retry_prompt(
                    owner_state,
                    rejected_sql="SELECT po.po_number, po.vendor_name FROM purchase_orders po JOIN vendors v ON po.vendor_id = v.vendor_id",
                    rejection_reason="no such column: po.vendor_name",
                )
            ),
        },
    }

    assert_golden("actions__prompt_builders", snapshot)


def test_universal_result_grain_contract_corpus():
    """``build_universal_result_grain_contract`` for every corpus question."""

    snapshot = {
        question: text_lines(build_universal_result_grain_contract(question))
        for question in load_questions()
    }
    assert_golden("actions__universal_result_grain_contract", snapshot)


def test_action_prompt_hashes_corpus(fake_llm):
    """
    sha256 + length of every action prompt for a fresh root state, over the
    whole corpus. Full text for representative questions lives in the
    scenario snapshots; this sweep catches a change for any other question.
    """

    schema = live_schema()
    snapshot = {}

    for question in load_questions():
        clear_intermediate_action_cache()
        state = ReasoningState(question=question, database_schema=schema)

        prompts = {
            action.value: build_standard_action_prompt(state, action)
            for action in FULL_PATH[:5]
        }
        prompts["A6"] = build_sql_revision_prompt(
            ReasoningState(
                question=question,
                database_schema=schema,
                generated_sql="SELECT p.project_name, po.vendor_name FROM projects p JOIN purchase_orders po ON po.project_id = p.project_id",
                execution_error="no such column: po.vendor_name",
            )
        )
        prompts["intent_constraints"] = build_question_intent_constraints(question)
        prompts["structured_query_plan"] = build_structured_query_plan(question)

        # The shared PLAN request is only sent for non-complex questions.
        fake_llm.calls.clear()
        plan_ready = prepare_shared_support_plan(state)
        for label, messages in fake_llm.calls:
            prompts[f"{label}_request"] = json.dumps(
                messages, ensure_ascii=False, sort_keys=True
            )

        snapshot[question] = {
            "shared_plan_ready": plan_ready,
            "prompts": {
                name: {"sha256": sha256(text), "length": len(text)}
                for name, text in prompts.items()
            },
        }

    assert_golden("actions__prompt_hashes_corpus", snapshot)
