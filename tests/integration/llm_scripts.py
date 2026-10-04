"""
Scripted fake-LLM responder shared by the end-to-end replay tests (plan step 0.6).

``scripted_reply(label, messages)`` returns a plausible reply for every kind of
LLM request the backend makes:

* ``""``      (no label): complexity classifier, general chat, chat-context
                resolver, ``/health/llm`` and the final-answer writer;
* ``"PLAN"``  the shared A1-A4 support plan (tagged ``<A1>..<A4>`` blocks);
* ``"A1"``..``"A4"`` per-action fallbacks (only used if PLAN fails);
* ``"A5"``    SQL generation;
* ``"A6"`` / ``"A6-retry"`` SQL repair.

The reply is a PURE function of ``(label, messages)``: no counters, no
randomness, nothing that depends on thread timing. Different MCTS branches send
different prompts, so the SQL variant is picked by a hash of the prompt text;
this gives several distinct candidates per search while staying reproducible.

Each scripted question below exercises one search scenario (simple lookup,
aggregate, join, A6 repair, total failure). Unknown questions get a generic
reply so nothing in the app crashes because of the script itself.
"""

from __future__ import annotations

import hashlib
import json
import re

# --- Scenario questions ------------------------------------------------------

SIMPLE_LOOKUP_QUESTION = "Which projects are active?"
# Today the validator reads this question as a selective projection of
# project_name + approved_budget and rejects every SUM(...) candidate; the
# snapshot records that as-is (behaviour backlog, not fixed here).
AGGREGATE_QUESTION = "What is the total approved budget of all projects?"
JOIN_QUESTION = "Which vendor has the most purchase orders?"
REPAIR_QUESTION = "Which construction activities are delayed?"
ALL_FAIL_QUESTION = "List the warranty claim numbers for every purchase order."

# Each scenario: complexity reply, PLAN reply blocks, A5 variants, A6 variants.
# A5/A6 variants are chosen by a hash of the prompt (see ``_pick``).
SCENARIOS: dict[str, dict[str, object]] = {
    SIMPLE_LOOKUP_QUESTION: {
        "complexity": ("SIMPLE", "0.95", "Single status filter on projects."),
        "plan": {
            "A1": "REPHRASED_QUESTION:\nList the names of projects whose status is Active.\n\nCONDITIONS:\n- project status is Active",
            "A2": "TABLES:\n- projects\n\nCOLUMNS:\n- projects.project_name\n- projects.project_status\n\nRELATIONSHIPS:\n- None",
            "A3": "FILTERS:\n- projects.project_status = 'Active'",
            "A4": "FUNCTIONS:\n- None",
        },
        # Both variants are clean, so this search reaches the confidence
        # early-stop after the 6-rollout checkpoint (no recovery mode).
        "A5": [
            "```sql\nSELECT project_name FROM projects WHERE project_status = 'Active';\n```",
            "SELECT project_name\nFROM projects\nWHERE project_status = 'Active'",
        ],
        "A6": [
            "SELECT project_name FROM projects WHERE project_status = 'Active';",
        ],
    },
    AGGREGATE_QUESTION: {
        "complexity": ("SIMPLE", "0.92", "One straightforward aggregation."),
        "plan": {
            "A1": "REPHRASED_QUESTION:\nCompute the sum of approved_budget over all projects.\n\nCONDITIONS:\n- None",
            "A2": "TABLES:\n- projects\n\nCOLUMNS:\n- projects.approved_budget\n\nRELATIONSHIPS:\n- None",
            "A3": "FILTERS:\n- None",
            "A4": "FUNCTIONS:\n- SUM(projects.approved_budget)",
        },
        "A5": [
            "```sql\nSELECT SUM(approved_budget) AS total_approved_budget FROM projects;\n```",
            "SELECT SUM(p.approved_budget) AS total_budget FROM projects p",
            "```sql\nSELECT ROUND(SUM(approved_budget), 2) AS total_approved_budget FROM projects;\n```",
        ],
        "A6": [
            "SELECT SUM(approved_budget) AS total_approved_budget FROM projects;",
        ],
    },
    JOIN_QUESTION: {
        "complexity": ("SIMPLE", "0.88", "One ranking objective over a join."),
        "plan": {
            "A1": "REPHRASED_QUESTION:\nFind the vendor with the highest number of purchase orders.\n\nCONDITIONS:\n- None",
            "A2": (
                "TABLES:\n- vendors\n- purchase_orders\n\nCOLUMNS:\n- vendors.vendor_name\n"
                "- purchase_orders.po_id\n- purchase_orders.vendor_id\n\nRELATIONSHIPS:\n"
                "- purchase_orders.vendor_id = vendors.vendor_id"
            ),
            "A3": "FILTERS:\n- None",
            "A4": "FUNCTIONS:\n- COUNT(purchase_orders.po_id)\n- GROUP BY vendors.vendor_id\n- ORDER BY count DESC\n- LIMIT 1",
        },
        "A5": [
            (
                "```sql\nSELECT v.vendor_name, COUNT(po.po_id) AS purchase_order_count\n"
                "FROM vendors v JOIN purchase_orders po ON po.vendor_id = v.vendor_id\n"
                "GROUP BY v.vendor_id, v.vendor_name\nORDER BY purchase_order_count DESC\nLIMIT 1;\n```"
            ),
            (
                "SELECT vendors.vendor_name, COUNT(*) AS po_count FROM purchase_orders "
                "JOIN vendors ON vendors.vendor_id = purchase_orders.vendor_id "
                "GROUP BY vendors.vendor_name ORDER BY po_count DESC LIMIT 1"
            ),
            (
                "```sql\nSELECT v.vendor_name, COUNT(po.po_id) AS total_orders FROM purchase_orders po "
                "INNER JOIN vendors v ON v.vendor_id = po.vendor_id GROUP BY v.vendor_name "
                "ORDER BY total_orders DESC;\n```"
            ),
        ],
        "A6": [
            (
                "SELECT v.vendor_name, COUNT(po.po_id) AS purchase_order_count FROM vendors v "
                "JOIN purchase_orders po ON po.vendor_id = v.vendor_id "
                "GROUP BY v.vendor_id, v.vendor_name ORDER BY purchase_order_count DESC LIMIT 1;"
            ),
        ],
    },
    REPAIR_QUESTION: {
        # A5 always references a column that does not exist, so every SQL
        # trajectory needs A6 (first repair, sometimes the A6-retry) to recover.
        "complexity": ("SIMPLE", "0.90", "Single status filter on activities."),
        "plan": {
            "A1": "REPHRASED_QUESTION:\nList construction activities whose status is Delayed.\n\nCONDITIONS:\n- activity status is Delayed",
            "A2": (
                "TABLES:\n- construction_activities\n\nCOLUMNS:\n- construction_activities.activity_name\n"
                "- construction_activities.activity_status\n\nRELATIONSHIPS:\n- None"
            ),
            "A3": "FILTERS:\n- construction_activities.activity_status = 'Delayed'",
            "A4": "FUNCTIONS:\n- None",
        },
        "A5": [
            "```sql\nSELECT activity_name FROM construction_activities WHERE status = 'Delayed';\n```",
            "SELECT activity_name, delay FROM construction_activities WHERE activity_status = 'Delayed'",
        ],
        "A6": [
            "```sql\nSELECT activity_name FROM construction_activities WHERE activity_status = 'Delayed';\n```",
            "SELECT activity_name FROM construction_activities WHERE status_text = 'Delayed'",
            "SELECT activity_name, delay_reason FROM construction_activities WHERE activity_status = 'Delayed';",
        ],
    },
    ALL_FAIL_QUESTION: {
        # Every SQL the fake returns fails, so the search runs the full
        # 12 normal + 3 recovery budget and the HITL display gate fails open.
        "complexity": ("COMPLEX", "0.70", "Requested data may not exist."),
        "plan": {
            "A1": "REPHRASED_QUESTION:\nList warranty claim numbers for each purchase order.\n\nCONDITIONS:\n- None",
            "A2": (
                "TABLES:\n- purchase_orders\n\nCOLUMNS:\n- purchase_orders.po_number\n\n"
                "RELATIONSHIPS:\n- None"
            ),
            "A3": "FILTERS:\n- None",
            "A4": "FUNCTIONS:\n- None",
        },
        "A5": [
            "```sql\nSELECT po_number, warranty_claim_number FROM purchase_orders;\n```",
            "SELECT po.po_number, wc.claim_number FROM purchase_orders po JOIN warranty_claims wc ON wc.po_id = po.po_id",
            "I am not able to write SQL for this question.",
        ],
        "A6": [
            "SELECT po_number, claim_no FROM purchase_orders;",
            "SELECT claim_number FROM warranty_claims;",
            "Sorry, the schema has no warranty data.",
        ],
    },
}

# Chat-context resolver: follow-up message -> standalone rewrite.
FOLLOW_UP_REWRITES = {
    "What about the completed ones?": "Which projects are completed?",
}

_QUESTION_PATTERN = re.compile(
    r"ORIGINAL USER (?:DATABASE )?QUESTION:\s*\n\s*(\S[^\n]*)"
)


# --- Helpers -----------------------------------------------------------------


def prompt_hash(messages: list[dict[str, str]]) -> str:
    """sha256 of the exact prompt, used both for variants and for snapshots."""

    canonical = json.dumps(messages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _pick(options: list[str], messages: list[dict[str, str]]) -> str:
    """Choose one option by prompt hash (deterministic, branch dependent)."""

    return options[int(prompt_hash(messages), 16) % len(options)]


def _all_text(messages: list[dict[str, str]]) -> str:
    return "\n".join(str(message.get("content", "")) for message in messages)


def _find_question(messages: list[dict[str, str]]) -> str | None:
    match = _QUESTION_PATTERN.search(_all_text(messages))
    return match.group(1).strip() if match else None


def _complexity_reply(question: str | None) -> str:
    scenario = SCENARIOS.get(question or "")
    complexity, confidence, reason = (
        scenario["complexity"] if scenario else ("SIMPLE", "0.90", "Direct lookup.")
    )
    return f"COMPLEXITY: {complexity}\nCONFIDENCE: {confidence}\nREASON: {reason}"


def _plan_reply(question: str | None) -> str:
    scenario = SCENARIOS.get(question or "")
    if scenario is None:
        plan = {
            "A1": f"REPHRASED_QUESTION:\n{question}\n\nCONDITIONS:\n- None",
            "A2": "TABLES:\n- projects\n\nCOLUMNS:\n- projects.project_name\n\nRELATIONSHIPS:\n- None",
            "A3": "FILTERS:\n- None",
            "A4": "FUNCTIONS:\n- None",
        }
    else:
        plan = scenario["plan"]
    return "\n\n".join(
        f"<{tag}>\n{plan[tag]}\n</{tag}>" for tag in ("A1", "A2", "A3", "A4")
    )


def _sql_reply(label: str, question: str | None, messages: list[dict[str, str]]) -> str:
    scenario = SCENARIOS.get(question or "")
    key = "A5" if label == "A5" else "A6"
    if scenario is None:
        return "SELECT project_name FROM projects;"
    return _pick(scenario[key], messages)


def _unlabelled_reply(messages: list[dict[str, str]]) -> str:
    system = str(messages[0].get("content", "")) if messages else ""
    user = str(messages[-1].get("content", "")) if messages else ""

    if "query-complexity classifier" in system:
        return _complexity_reply(_find_question(messages))
    if "conversation-context resolver" in system:
        match = re.search(
            r"CURRENT MESSAGE:\s*\n(.*?)\n\nSTANDALONE MESSAGE:", user, re.DOTALL
        )
        current = match.group(1).strip() if match else user
        return FOLLOW_UP_REWRITES.get(current, current)
    if "health-check" in system:
        return "ok"
    if "USER QUESTION:" in user and "Return only SQL." in user:
        # Baseline text-to-SQL (/baseline-query).
        match = re.search(r"USER QUESTION:\s*\n\s*(\S[^\n]*)", user)
        scenario = SCENARIOS.get(match.group(1).strip() if match else "")
        return scenario["A5"][0] if scenario else "SELECT project_name FROM projects;"
    if "ORIGINAL QUESTION:" in user and "APPROVED SQL:" in user:
        return "The approved query returned the rows shown below."
    return "I am the EPC Database Assistant. I can help with EPC project data."


# --- Public entry point ------------------------------------------------------


def scripted_reply(label: str, messages: list[dict[str, str]]) -> str:
    """Deterministic fake LLM reply for one request."""

    question = _find_question(messages)

    if label == "PLAN":
        return _plan_reply(question)
    if label in {"A1", "A2", "A3", "A4"}:
        plan = SCENARIOS.get(question or "", {}).get("plan") or {}
        return plan.get(label, "None")
    if label in {"A5", "A6", "A6-retry"}:
        return _sql_reply(label, question, messages)
    return _unlabelled_reply(messages)
