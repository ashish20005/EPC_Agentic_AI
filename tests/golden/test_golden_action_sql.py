"""
Golden snapshots of the deterministic (non-LLM) logic in ``action_executor``.

Frozen contracts covered (plan §2.2):

* sanitizers that clean A1/A3/A4 LLM output and extract SQL from replies;
* deterministic SQL repair (aggregate-clause normalizer) and value grounding;
* ``execute_sql_and_update_state`` (ownership preflight, grounding, SQLite
  execution, semantic validation) on corpus SQL against the test DB;
* SQL built without the LLM: the schema-wide lookup and
  project/expense/vendor bypasses inside ``execute_action`` (A5/A6);
* the deterministic shared A1-A4 support plan and action generation settings.

The LLM is never needed here: where ``execute_action`` would call it, the
default fake raises ``LLMConnectionError`` and the snapshot records that.

Result rows are truncated to the first ``ROW_SAMPLE`` rows (``row_count`` is
kept) so the snapshots stay small; the SQL text and columns are complete.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from app.alpha_sql.action_handlers.execution import execute_sql_and_update_state
from app.alpha_sql.action_handlers.executor import (
    execute_action,
    get_action_generation_settings,
)
from app.alpha_sql.action_handlers.grounding import (
    extract_retrieved_value_map,
    extract_sql_text_filters,
    get_cached_value_retrieval_context,
    get_value_retrieval_context,
    validate_required_retrieved_entity_filter,
    validate_sql_value_grounding,
)
from app.alpha_sql.action_handlers.sanitizers import (
    clean_filter_expression,
    remove_sorting_from_conditions,
    safely_extract_sql,
    sanitize_a3_output,
    sanitize_a4_output,
)
from app.alpha_sql.action_handlers.sql_repair import (
    normalize_generated_aggregate_filter_shape,
)
from app.alpha_sql.action_handlers.support_plan import (
    clear_intermediate_action_cache,
    prepare_shared_support_plan,
)
from app.alpha_sql.actions import ActionType
from app.alpha_sql.validation.rules.schema_lookup import (
    build_schema_wide_column_lookup_sql,
)
from app.alpha_sql.state import ReasoningState
from app.database.schema_reader import format_schema_for_llm
from app.value_retrieval import retriever
from tests.golden.snapshot import assert_golden
from app.alpha_sql.context import current_search_context

pytestmark = pytest.mark.golden

CORPUS_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "corpus.json"
ROW_SAMPLE = 5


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


def load_corpus() -> dict:
    return json.loads(CORPUS_PATH.read_text(encoding="utf-8"))


def outcome(function, *args, **kwargs):
    """Call ``function``; return its value or a ``raised`` record."""

    try:
        return function(*args, **kwargs)
    except Exception as error:
        return {"raised": f"{type(error).__name__}: {error}"}


def compact_execution(result):
    """Copy an execution_result with rows truncated to ``ROW_SAMPLE``."""

    if not isinstance(result, dict):
        return result
    compact = deepcopy(result)
    if isinstance(compact.get("rows"), list):
        compact["rows"] = compact["rows"][:ROW_SAMPLE]
    for result_set in compact.get("result_sets") or []:
        if isinstance(result_set, dict) and isinstance(result_set.get("rows"), list):
            result_set["rows"] = result_set["rows"][:ROW_SAMPLE]
    return compact


def state_outcome(state: ReasoningState) -> dict:
    return {
        "generated_sql": state.generated_sql,
        "revised_sql": state.revised_sql,
        "execution_error": state.execution_error,
        "execution_result": compact_execution(state.execution_result),
        "identified_values": state.identified_values,
        "identified_functions": state.identified_functions,
        "reasoning_history": [
            {
                "action": step.action.value,
                "action_name": step.action_name,
                "output": step.output,
            }
            for step in state.reasoning_history
        ],
    }


# Questions whose intent drives the aggregate normalizer / grounding checks.
AGGREGATE_QUESTIONS = [
    "Which projects have spent more than 80% of their approved budget?",
    "What is the total expense for each project?",
    "Show each project with its approved budget, total expenses, and remaining budget.",
    "Which project has spent the highest percentage of its approved budget?",
    "Show all active projects.",  # no GROUP BY contract -> SQL unchanged
]

GROUNDING_QUESTIONS = [
    "Show all active projects.",
    "Show me all project expenses.",
    "Show me all database table names.",
    "Show all purchase orders placed in 2026 with the project name and vendor name.",
    "Show me all the details of the vendor whose vendor name is ElectroTech Systems",
    "give me total amount and po statsu for vender nam Electrk sys inside database",
    "Which materials were delivered late for Project Alpha Refinery Expansion?",
    "show me all values of Kerala Petrochemicals Ltd inside the database",
]

# Hand-written SQL aimed at the grounding rules (LIKE, placeholders, dates).
GROUNDING_EXTRA_SQL = [
    "SELECT * FROM vendors WHERE vendor_name LIKE '%Electro%'",
    "SELECT * FROM vendors WHERE LOWER(vendor_name) = 'electrotech systems'",
    "SELECT * FROM vendors WHERE vendor_name = 'electrotech systems'",
    "SELECT * FROM vendors WHERE vendor_name = 'vendor name'",
    "SELECT po.po_number FROM purchase_orders po WHERE po.order_date LIKE '2026-%'",
    "SELECT po.po_number FROM purchase_orders po WHERE po.order_date = '2026-03-01'",
    "SELECT po.po_number FROM purchase_orders po WHERE po.expected_delivery_date = '2026'",
    "SELECT po.po_number FROM purchase_orders po WHERE STRFTIME('%Y', po.order_date) = '2026'",
    'SELECT * FROM projects WHERE client_name = "Kerala Petrochemicals Ltd"',
    "SELECT m.material_name FROM materials m JOIN purchase_order_items poi ON m.material_id = poi.material_id "
    "JOIN purchase_orders po ON poi.po_id = po.po_id JOIN projects p ON po.project_id = p.project_id "
    "WHERE p.project_name = 'Alpha Refinery Expansion'",
]


# ----------------------------------------------------------------------
# Sanitizers
# ----------------------------------------------------------------------

A1_RAW_OUTPUTS = [
    "REPHRASED_QUESTION: List active projects by budget.\n\nCONDITIONS:\n- project_status = 'Active'\n- ORDER BY approved_budget DESC",
    "REPHRASED_QUESTION:\nShow vendors.\nCONDITIONS:\n- sorted by vendor_name\n- vendor_category = 'Electrical'\n- vendor_category = 'Electrical'\n- rating desc",
    "Just list all the projects please.",
    "REPHRASED_QUESTION:\nWhich project spent most?\n\nCONDITIONS:\n- None",
    "Some preamble line\nREPHRASED_QUESTION:\nTotal per project\nCONDITIONS:\nnot a bullet\n- amount > 100\n- ordered by amount",
    "",
    "CONDITIONS:\n- project_status = 'Active'",
]

FILTER_EXPRESSIONS = [
    "project_status = 'Active' AND ORDER BY approved_budget DESC",
    "project_status = 'Active' AND approved_budget DESC",
    "project_status = 'Active' ORDER BY approved_budget",
    "projects.project_status = 'Active' projects.approved_budget asc",
    "vendor_name = 'ElectroTech Systems'",
    "  amount > 100   ",
    "ORDER BY x DESC",
]

A3_CASES = [
    (
        "Show all active projects ordered by approved budget.",
        "FILTERS:\n- projects.project_status = 'active' ORDER BY approved_budget DESC\n- projects.approved_budget > 1000\n- None",
    ),
    (
        "Show purchase orders placed on 2025-02-10.",
        "FILTERS:\n- purchase_orders.order_date = '2025-02-10'\n- purchase_orders.order_date = '2025-01-10'",
    ),
    (
        "Show all purchase orders placed in 2026 with the project name and vendor name.",
        "FILTERS:\n- purchase_orders.order_date = '2026-01-01'\n- order_date >= 2026",
    ),
    (
        "give me contractor name and specialisation for completion percentage = 100",
        "FILTERS:\n- construction_activities.completion_percentage = 100\n- completion_percentage = 100.0\n- completion_percentage >= 99",
    ),
    (
        "Show me all the details of the vendor whose vendor name is ElectroTech Systems",
        "FILTERS:\n- vendors.vendor_name = \"electrotech systems\"\n- vendor_name != 'ElectroTech Systems'\n- vendor_name > 'ElectroTech Systems'\n- vendor_name = 'all vendors'",
    ),
    (
        "Which materials were delivered late?",
        "FILTERS:\n- material_deliveries.delivery_status = 'Delayed'\n- delivery_status = 'Late'\n- LOWER(delivery_status) = 'delayed'",
    ),
    (
        "give me total amount and po statsu for vender nam Electrk sys inside database",
        "FILTERS:\n- vendors.vendor_name = 'Electrk sys'\n- vendors.vendor_name = 'ElectroTech Systems'",
    ),
    (
        "show vendors with performance rating above 3",
        "FILTERS:\n- vendors.performance_rating > 3\n- vendors.performance_rating > 3.0\n- -3 = -3",
    ),
    ("Which projects are active?", "No filters needed."),
]

A4_RAW_OUTPUTS = [
    "FUNCTIONS:\n- None",
    "FUNCTIONS:\n- ORDER BY projects.approved_budget DESC\n- COUNT(*)\n- projects.project_name\n- LIMIT 5\n- ORDER BY projects.approved_budget DESC",
    "FUNCTIONS:\n- MAX(project_expenses.amount)\n- GROUP BY project_expenses.project_id\n- HAVING SUM(amount) > 10\n- STRFTIME('%Y', order_date) = '2020'",
    "No operations required.",
]


def test_remove_sorting_from_conditions():
    snapshot = {raw: remove_sorting_from_conditions(raw) for raw in A1_RAW_OUTPUTS}
    assert_golden("actions__remove_sorting_from_conditions", snapshot)


def test_clean_filter_expression():
    snapshot = {raw: clean_filter_expression(raw) for raw in FILTER_EXPRESSIONS}
    assert_golden("actions__clean_filter_expression", snapshot)


def test_sanitize_a3_output():
    """A3 cleaning with the real retrieved-value context and a fixed one."""

    snapshot = {}
    for question, raw in A3_CASES:
        context = get_value_retrieval_context(
            ReasoningState(question=question, database_schema="")
        )
        snapshot[f"{question} || {raw}"] = sanitize_a3_output(
            raw, question=question, retrieved_context=context
        )

    fixed_context = (
        "- purchase_orders.order_date = '2025-02-10'\n"
        "- purchase_orders.order_date = '2025-01-10'\n"
        "- purchase_orders.expected_delivery_date = '2025-06-01'\n"
        '- vendors.vendor_name = "O\'Brien Supplies"'
    )
    fixed_cases = [
        (
            "Show all purchase orders placed in 2026 with the project name and vendor name.",
            "FILTERS:\n- purchase_orders.order_date = '2025-02-10'\n- purchase_orders.expected_delivery_date = '2025-06-01'",
        ),
        (
            "Show purchase orders placed on 2025-02-10.",
            "FILTERS:\n- purchase_orders.order_date = '2025-02-10'",
        ),
        (
            "Show orders from O'Brien Supplies",
            'FILTERS:\n- vendor_name = "o\'brien supplies"',
        ),
    ]
    for question, raw in fixed_cases:
        snapshot[f"[fixed context] {question} || {raw}"] = sanitize_a3_output(
            raw, question=question, retrieved_context=fixed_context
        )

    assert_golden("actions__sanitize_a3_output", snapshot)


def test_sanitize_a4_output_corpus():
    """A4 cleaning: every corpus question with an empty reply, plus raw replies."""

    corpus = load_corpus()
    snapshot = {
        "empty_reply_per_question": {
            question: outcome(
                sanitize_a4_output, "FUNCTIONS:\n- None", question=question
            )
            for question in corpus["questions"]
        },
        "raw_replies": {
            f"{question} || {raw}": outcome(sanitize_a4_output, raw, question=question)
            for question in AGGREGATE_QUESTIONS[:3]
            + ["Show all active projects ordered by approved budget."]
            for raw in A4_RAW_OUTPUTS
        },
    }
    assert_golden("actions__sanitize_a4_output", snapshot)


SQL_REPLIES = [
    "SELECT * FROM projects",
    "```sql\nSELECT project_name FROM projects;\n```",
    "Here is the query:\nSELECT vendor_name FROM vendors WHERE vendor_id = 1;\nThis returns the vendor.",
    "with x as (select 1 as a) select a from x",
    "I cannot answer that.",
    "",
    "   ",
    "SELECT * FROM projects;\nDELETE FROM vendors;",
    "```\nSELECT 1\n```\n```sql\nSELECT 2\n```",
    "DELETE FROM vendors",
]


def test_safely_extract_sql():
    snapshot = {reply: list(safely_extract_sql(reply)) for reply in SQL_REPLIES}
    assert_golden("actions__safely_extract_sql", snapshot)


# ----------------------------------------------------------------------
# Deterministic SQL repair and grounding
# ----------------------------------------------------------------------

LEGACY_AGGREGATE_SQL = [
    # From scripts/test_aggregate_filter_runtime.py
    "\n    SELECT p.project_name\n    FROM projects p\n    JOIN project_expenses pe\n      ON p.project_id = pe.project_id\n"
    "    HAVING SUM(pe.amount) > p.approved_budget * 0.8\n    ",
    "\n    SELECT p.project_name\n    FROM projects p\n    JOIN (\n        SELECT project_id, SUM(amount) AS total_expenses\n"
    "        FROM project_expenses\n        GROUP BY project_id\n    ) s ON p.project_id = s.project_id\n"
    "    HAVING s.total_expenses > p.approved_budget * 0.8\n    ",
    "SELECT p.project_name FROM projects p JOIN project_expenses pe ON p.project_id = pe.project_id "
    "WHERE SUM(pe.amount) > p.approved_budget * 0.8 ORDER BY p.project_name",
    "SELECT p.project_name FROM projects p JOIN project_expenses pe ON p.project_id = pe.project_id "
    "WHERE SUM(pe.amount) > p.approved_budget * 0.8 GROUP BY p.project_id ORDER BY p.project_name LIMIT 3",
    "SELECT p.project_name FROM projects p JOIN project_expenses pe ON p.project_id = pe.project_id "
    "WHERE SUM(pe.amount) > 5 AND p.project_id > 1",
    "SELECT p.project_name FROM projects p WHERE SUM(x) > 1 HAVING SUM(pe.amount) > 2;",
    "SELECT 'having' AS word FROM projects p HAVING SUM(p.approved_budget) > 0",
]


def test_normalize_generated_aggregate_filter_shape():
    corpus = load_corpus()
    sql_inputs = corpus["sql"] + LEGACY_AGGREGATE_SQL
    snapshot = {
        question: {
            sql: outcome(
                normalize_generated_aggregate_filter_shape, sql, question=question
            )
            for sql in sql_inputs
        }
        for question in AGGREGATE_QUESTIONS
    }
    assert_golden("actions__normalize_generated_aggregate_filter_shape", snapshot)


def test_extract_sql_text_filters_corpus():
    corpus = load_corpus()
    snapshot = {
        sql: [list(item) for item in extract_sql_text_filters(sql)]
        for sql in corpus["sql"] + GROUNDING_EXTRA_SQL
    }
    assert_golden("actions__extract_sql_text_filters", snapshot)


def test_value_retrieval_context_and_value_map_corpus():
    """Retrieved-value prompt context (deterministic embedder) and its parse."""

    corpus = load_corpus()
    snapshot = {}
    for question in corpus["questions"]:
        context = get_value_retrieval_context(
            ReasoningState(question=question, database_schema="")
        )
        snapshot[question] = {
            "context_lines": context.split("\n"),
            "value_map": extract_retrieved_value_map(context),
        }

    handwritten = (
        "- material_deliveries.delivery_status = 'Delayed'\n  [edit_rank=1]\n"
        '  - vendor_name = "ElectroTech Systems"\n'
        "- projects.project_status='Active'\n"
        "- bad line without value\n"
        "* projects.location = 'Kochi'\n"
        "- a.b.c = 'x'"
    )
    snapshot["[handwritten context]"] = {
        "context_lines": handwritten.split("\n"),
        "value_map": extract_retrieved_value_map(handwritten),
    }
    assert_golden("actions__value_retrieval_context", snapshot)


def test_validate_sql_value_grounding_and_entity_filter():
    """Grounding errors for every corpus SQL against fixed questions."""

    corpus = load_corpus()
    sql_inputs = corpus["sql"] + GROUNDING_EXTRA_SQL
    snapshot = {}
    for question in GROUNDING_QUESTIONS:
        state = ReasoningState(question=question, database_schema="")
        snapshot[question] = {
            sql: {
                "value_grounding": outcome(validate_sql_value_grounding, state, sql),
                "required_entity_filter": outcome(
                    validate_required_retrieved_entity_filter, state, sql
                ),
            }
            for sql in sql_inputs
        }
    assert_golden("actions__sql_value_grounding", snapshot)


# (question, SQL) pairs that mirror the legacy scripts' intent.
EXECUTION_PAIRS = [
    (
        "Show all active projects.",
        "SELECT project_name FROM projects WHERE project_status = 'Active'",
    ),
    (
        "Show all active projects ordered by approved budget.",
        "SELECT project_name, approved_budget FROM projects WHERE project_status = 'Active' ORDER BY approved_budget DESC;",
    ),
    ("Show me all project expenses.", "SELECT * FROM project_expenses"),
    ("Show me all project expenses.", "SELECT amount FROM project_expenses"),
    (
        "Show me all project expenses.",
        "SELECT p.project_name FROM projects p JOIN project_expenses pe ON p.project_id = pe.project_id WHERE pe.expense_category = 'Project Expenses'",
    ),
    (
        "Show me all database table names.",
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'",
    ),
    (
        "Which projects have spent more than 80% of their approved budget?",
        "SELECT p.project_name FROM projects p JOIN project_expenses pe ON p.project_id = pe.project_id "
        "GROUP BY p.project_id, p.project_name, p.approved_budget HAVING SUM(pe.amount) > p.approved_budget * 0.8",
    ),
    (
        "What is the total expense for each project?",
        "SELECT p.project_name, COALESCE(SUM(pe.amount), 0) AS total_expenses FROM projects p "
        "LEFT JOIN project_expenses pe ON p.project_id = pe.project_id GROUP BY p.project_id, p.project_name",
    ),
    (
        "Which material had the highest total ordered quantity?",
        "SELECT m.material_name FROM materials m JOIN purchase_order_items poi ON m.material_id = poi.material_id "
        "JOIN purchase_orders po ON poi.po_id = po.po_id GROUP BY m.material_id ORDER BY SUM(po.ordered_quantity) DESC LIMIT 1",
    ),
    (
        "Show purchase orders along with their vendor and project details.",
        "SELECT po.po_number, p.project_name, vv.vendor_name FROM purchase_orders po "
        "JOIN projects p ON po.project_id = p.project_id JOIN vendors v ON po.vendor_id = v.vendor_id",
    ),
    (
        "Show me all the details of the vendor whose vendor name is ElectroTech Systems",
        "SELECT * FROM vendors WHERE vendor_name = 'ElectroTech Systems'",
    ),
    (
        "give me total amount and po statsu for vender nam Electrk sys inside database",
        "SELECT po.total_amount, po.po_status FROM purchase_orders po JOIN vendors v ON po.vendor_id = v.vendor_id "
        "WHERE v.vendor_name = 'ElectroTech Systems'",
    ),
    (
        "give me contractor name and specialisation for completion percentage = 100",
        "SELECT c.contractor_name, c.specialisation FROM contractors c JOIN construction_activities ca "
        "ON ca.contractor_id = c.contractor_id WHERE ca.completion_percentage = 100;",
    ),
    (
        "Show all purchase orders placed in 2026 with the project name and vendor name.",
        "SELECT po.po_number, p.project_name, v.vendor_name FROM purchase_orders po JOIN projects p "
        "ON po.project_id = p.project_id JOIN vendors v ON po.vendor_id = v.vendor_id WHERE po.order_date LIKE '2026-%'",
    ),
    (
        "show me all values of tables column values whose project_id is 1",
        "SELECT * FROM projects WHERE project_id = 1",
    ),
    ("Show all projects", "select * from"),
]


def test_execute_sql_and_update_state():
    """Ownership preflight, grounding, execution and semantic validation."""

    corpus = load_corpus()
    snapshot = {"pairs": {}, "corpus_sql_for_generic_question": {}}

    schema_wide_question = (
        "show me all values of tables column values whose project_id is 1"
    )
    pairs = list(EXECUTION_PAIRS)
    pairs.append(
        (
            schema_wide_question,
            build_schema_wide_column_lookup_sql(
                question=schema_wide_question, identified_values=None
            ),
        )
    )

    for question, sql in pairs:
        state = ReasoningState(question=question, database_schema="")
        result = outcome(execute_sql_and_update_state, state, sql)
        record = state_outcome(state)
        if isinstance(result, dict):
            record["raised"] = result["raised"]
        snapshot["pairs"][f"{question} || {sql}"] = record

    for sql in corpus["sql"]:
        state = ReasoningState(question="Show all projects", database_schema="")
        result = outcome(execute_sql_and_update_state, state, sql)
        record = {
            "execution_error": state.execution_error,
            "execution_result": compact_execution(state.execution_result),
        }
        if isinstance(result, dict):
            record["raised"] = result["raised"]
        snapshot["corpus_sql_for_generic_question"][sql] = record

    assert_golden("actions__execute_sql_and_update_state", snapshot)


# ----------------------------------------------------------------------
# SQL built without the LLM inside execute_action
# ----------------------------------------------------------------------


def run_action(state: ReasoningState, action: ActionType, fake_llm) -> dict:
    fake_llm.calls.clear()
    try:
        new_state = execute_action(state, action, 0.25)
        record = state_outcome(new_state)
    except Exception as error:
        record = {"raised": f"{type(error).__name__}: {error}"}
    record["llm_labels"] = [label for label, _ in fake_llm.calls]
    return record


# Both bypass questions in the corpus, plus every 5th corpus question
# (~25 in total) to keep this file's runtime around two minutes.
BYPASS_QUESTIONS = [
    "show me all values of tables column values whose project_id is 1",
    "show me expense_catogery , expense date and location from table whose project_id is 2 "
    "and has an expence amont of 8700000 and vendor id of 6",
    "show me all values from table whose project_id is 2 and has an expence amont of 8700000 and vendor id of 6",
]


def bypass_sample_questions() -> list[str]:
    sample = list(BYPASS_QUESTIONS)
    for question in load_corpus()["questions"][::5]:
        if question not in sample:
            sample.append(question)
    return sample


def test_a5_a6_deterministic_bypass_sample(fake_llm):
    """
    A5 and A6 for a sample of corpus questions with the LLM unavailable: either a
    deterministic bypass SQL (schema-wide lookup, project/expense/vendor
    projection) is built and executed, or the LLM call is attempted and fails.
    """

    schema = format_schema_for_llm()
    snapshot = {}

    for question in bypass_sample_questions():
        clear_intermediate_action_cache()
        root = ReasoningState(question=question, database_schema=schema)

        failed = ReasoningState(
            question=question,
            database_schema=schema,
            generated_sql="SELECT invalid_column FROM projects;",
            execution_error="no such column: invalid_column",
            execution_result={
                "success": False,
                "message": "no such column: invalid_column",
            },
        )

        snapshot[question] = {
            "A5_from_root": run_action(root, ActionType.SQL_GENERATION, fake_llm),
            "A6_from_failed_sql": run_action(failed, ActionType.SQL_REVISION, fake_llm),
        }

    assert_golden("actions__a5_a6_deterministic_bypass", snapshot)


def test_termination_action(fake_llm):
    """A7 never calls the LLM; it closes the path with or without SQL."""

    schema = format_schema_for_llm()
    question = "Show all active projects."
    with_sql = ReasoningState(
        question=question,
        database_schema=schema,
        generated_sql="SELECT project_name FROM projects WHERE project_status = 'Active'",
    )
    snapshot = {
        "no_sql": run_action(
            ReasoningState(question=question, database_schema=schema),
            ActionType.TERMINATION,
            fake_llm,
        ),
        "with_sql": run_action(with_sql, ActionType.TERMINATION, fake_llm),
    }

    used = ReasoningState(question=question, database_schema=schema)
    used.add_reasoning_step(ActionType.QUESTION_REPHRASING, "Question Rephrasing", "x")
    snapshot["action_already_used"] = run_action(
        used, ActionType.QUESTION_REPHRASING, fake_llm
    )

    assert_golden("actions__termination_and_reuse", snapshot)


def test_get_action_generation_settings():
    temperatures = [-1.0, 0.0, 0.25, 0.55, 0.85, 1.0]
    snapshot = {
        action.value: {
            str(t): list(get_action_generation_settings(action, t))
            for t in temperatures
        }
        for action in ActionType
    }
    assert_golden("actions__generation_settings", snapshot)


def test_prepare_shared_support_plan_corpus(fake_llm):
    """
    Shared A1-A4 plan with the LLM unavailable: recognised complex questions
    get a deterministic plan (no LLM call); others try the "PLAN" request,
    fail, and are remembered as failed.
    """

    corpus = load_corpus()
    snapshot = {}

    for question in corpus["questions"]:
        clear_intermediate_action_cache()
        fake_llm.calls.clear()
        state = ReasoningState(question=question, database_schema="")

        first = prepare_shared_support_plan(state)
        second = prepare_shared_support_plan(state)
        plans = list(current_search_context().shared_support_plan_cache.values())

        snapshot[question] = {
            "first_call": first,
            "second_call": second,
            "llm_labels": [label for label, _ in fake_llm.calls],
            "deterministic_plan": (
                {action.value: text for action, text in plans[0].items()}
                if plans
                else None
            ),
        }

    assert_golden("actions__shared_support_plan_deterministic", snapshot)
