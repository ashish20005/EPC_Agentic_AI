"""
Characterization tests for Phase 4 Pass 2 branches that no golden snapshot runs.

Pass 2 (plan step 4.10) decomposed six large functions. The golden suite pins
most of their behaviour, but the branches below were not executed by it, so
these tests drive each one and pin its observable outcome:

* A6 SQL revision (``handlers/sql_revision.py``, formerly inline in
  ``executor._execute_action_impl``): ungrounded-entity skip with no execution
  result; column-owner normalisation of the first LLM repair; the full-row
  wildcard rewrite of the first repair; column-owner normalisation of the
  retry; a deterministic owner repair that still fails, so A6 continues from
  the trial state.
* the A5/A6 token budget when ``build_query_plan`` raises (plan treated as None).
* ``run_mcts_search``: the three argument ValueErrors and the
  recovery-exhausted confidence reason.
* the ``LIMIT n`` operation of the project budget utilisation plan.
* ``calculate_semantic_quality``: anchor fallback to the SQL literal filters,
  the duplicate GROUP BY penalty and the ORDER-BY-a-filter-column penalty.

A6 is driven through the public ``execute_action`` so the same tests run on the
pre-refactor code. Two A6 defensive branches cannot be reached from any input
(``execute_sql_and_update_state`` always leaves a non-empty
``execution_result`` and a non-empty ``execution_error`` behind a rejected
repair); they are pinned by direct calls to the extracted helpers, which only
exist after the refactor.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import re
import time
from copy import deepcopy

import pytest

from app.alpha_sql.action_handlers.execution import execute_sql_and_update_state
from app.alpha_sql.action_handlers.executor import execute_action
from app.alpha_sql.action_handlers.prompt_builders import SQL_REVISION_SYSTEM_PROMPT
from app.alpha_sql.actions import ACTION_NAMES, ActionType
from app.alpha_sql.planning.planner import build_query_plan
from app.alpha_sql.search import engine
from app.alpha_sql.state import ReasoningState
from app.alpha_sql.validation.quality import calculate_semantic_quality
from app.database.schema_reader import format_schema_for_llm

pytestmark = pytest.mark.unit

# Logger used by the A6 handler (kept unchanged by the handler split).
A6_LOGGER = "app.alpha_sql.action_handlers.executor"
ENGINE_LOGGER = "app.alpha_sql.search.engine"

NO_FILTERS = "FILTERS:\n- None"
NO_FUNCTIONS = "FUNCTIONS:\n- None"
UNSCRIPTED_REPLY = "I am not able to follow that format."

PO_VENDOR_QUESTION = "Show purchase orders along with their vendor details."
PO_VENDOR_JOINED_SQL = (
    "SELECT po.po_number, v.vendor_name FROM purchase_orders po "
    "JOIN vendors v ON po.vendor_id = v.vendor_id"
)
PO_VENDOR_WRONG_OWNER_SQL = (
    "SELECT po.po_number, vv.vendor_name FROM purchase_orders po "
    "JOIN vendors v ON po.vendor_id = v.vendor_id"
)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def scripted(replies: dict[str, str]):
    def script(label, messages):
        return replies.get(label, UNSCRIPTED_REPLY)

    return script


def failing_state(question: str, sql: str, **fields) -> ReasoningState:
    """A state whose A5 SQL was executed for real (as in the golden A6 cases)."""

    state = ReasoningState(
        question=question,
        database_schema=format_schema_for_llm(),
        generated_sql=sql,
        identified_values=fields.pop("identified_values", NO_FILTERS),
        identified_functions=fields.pop("identified_functions", NO_FUNCTIONS),
        **fields,
    )
    state.add_reasoning_step(
        ActionType.SQL_GENERATION, ACTION_NAMES[ActionType.SQL_GENERATION], sql
    )
    execute_sql_and_update_state(state=state, sql=sql)
    return state


def run_a6(fake_llm, state: ReasoningState, replies: dict[str, str]):
    fake_llm.calls.clear()
    fake_llm.script = scripted(replies)
    return execute_action(state, ActionType.SQL_REVISION, 0.0)


def history(state: ReasoningState) -> list[tuple[str, str]]:
    return [(step.action.value, step.output) for step in state.reasoning_history]


def call_summary(calls) -> list[dict]:
    """Label, system prompt check and user-prompt hash of each LLM call."""

    summary = []
    for label, messages in calls:
        assert [message["role"] for message in messages] == ["system", "user"]
        assert messages[0]["content"] == SQL_REVISION_SYSTEM_PROMPT.strip()
        summary.append({"label": label, "user_sha256": sha256(messages[1]["content"])})
    return summary


def a6_log_lines(caplog) -> list[str]:
    return [
        record.getMessage() for record in caplog.records if record.name == A6_LOGGER
    ]


def execution_summary(result: dict | None) -> dict | None:
    if result is None:
        return None
    return {
        key: result.get(key)
        for key in (
            "success",
            "message",
            "columns",
            "row_count",
            "semantic_success",
            "semantic_errors",
            "semantic_warnings",
            "semantic_quality_score",
            "value_grounding_success",
        )
    }


@pytest.fixture
def a6_logs(caplog):
    caplog.set_level(logging.INFO, logger=A6_LOGGER)
    return caplog


# ----------------------------------------------------------------------
# A6 (a): ungrounded explicit entity, no execution_result
# ----------------------------------------------------------------------


def test_a6_ungrounded_entity_skip_without_execution_result(fake_llm, a6_logs):
    error = (
        "Explicit entity lookup could not be grounded: no retrieved value "
        "matched 'Zeta Plant'."
    )
    sql = "SELECT project_name FROM projects WHERE project_name = 'Zeta Plant'"
    state = ReasoningState(
        question="Show the budget of Zeta Plant.",
        database_schema="",
        generated_sql=sql,
        execution_error=error,
    )
    before = deepcopy(state)

    result = run_a6(fake_llm, state, {})

    assert fake_llm.calls == []
    assert result.revised_sql == sql
    assert result.execution_result is None
    assert result.execution_error == error
    assert history(result) == [("A6", sql)]
    assert result.used_actions == {ActionType.SQL_REVISION}
    assert not result.is_terminal
    # The caller's state is not mutated.
    assert state == before
    assert a6_log_lines(a6_logs) == [
        "[AlphaSQL A6] skipped: unresolved explicit entity is a "
        "value-retrieval failure, not an SQL-revision target | sql=" + sql
    ]


# ----------------------------------------------------------------------
# A6 (b): first LLM repair changed by column-owner normalisation
# ----------------------------------------------------------------------


def test_a6_first_repair_column_owner_normalisation(fake_llm, a6_logs):
    current_sql = "SELECT po.po_number, vv.vendor_name FROM purchase_orders po"
    state = failing_state(PO_VENDOR_QUESTION, current_sql)
    assert state.execution_error == "no such column: vv.vendor_name"

    result = run_a6(fake_llm, state, {"A6": PO_VENDOR_WRONG_OWNER_SQL})

    assert call_summary(fake_llm.calls) == [
        {"label": "A6", "user_sha256": PINNED["b_user"]},
    ]
    user_prompt = fake_llm.calls[0][1][1]["content"]
    assert current_sql in user_prompt
    assert "no such column: vv.vendor_name" in user_prompt

    assert result.generated_sql == current_sql
    assert result.revised_sql == PO_VENDOR_JOINED_SQL
    assert result.execution_error is None
    assert execution_summary(result.execution_result) == PINNED["b_execution"]
    assert history(result) == [("A5", current_sql), ("A6", PO_VENDOR_JOINED_SQL)]

    logs = a6_log_lines(a6_logs)
    assert (
        "[AlphaSQL A6] schema column-owner normalization | before="
        + PO_VENDOR_WRONG_OWNER_SQL
        + " | after="
        + PO_VENDOR_JOINED_SQL
    ) in logs
    assert logs[-2:] == [
        "[AlphaSQL A6] first repair | sql=" + PO_VENDOR_JOINED_SQL,
        "[AlphaSQL A6] first repair accepted",
    ]


# ----------------------------------------------------------------------
# A6 (c): first repair rewritten to the strict full-row wildcard
# ----------------------------------------------------------------------


def test_a6_first_repair_full_row_wildcard(fake_llm, a6_logs):
    question = (
        "Show me all the details of the vendor whose vendor name is ElectroTech Systems"
    )
    current_sql = "SELECT bogus FROM vendors WHERE vendor_name = 'ElectroTech Systems'"
    reply = (
        "SELECT vendor_name, vendor_id FROM vendors "
        "WHERE vendor_name = 'ElectroTech Systems'"
    )
    wildcard_sql = "SELECT * FROM vendors WHERE vendor_name = 'ElectroTech Systems'"
    state = failing_state(
        question,
        current_sql,
        identified_values=("FILTERS:\n- vendors.vendor_name = 'ElectroTech Systems'"),
    )
    assert state.execution_error == "no such column: bogus"

    result = run_a6(fake_llm, state, {"A6": reply})

    assert call_summary(fake_llm.calls) == [
        {"label": "A6", "user_sha256": PINNED["c_user"]},
    ]
    assert result.revised_sql == wildcard_sql
    assert result.execution_error is None
    assert execution_summary(result.execution_result) == PINNED["c_execution"]
    assert history(result) == [("A5", current_sql), ("A6", wildcard_sql)]

    logs = a6_log_lines(a6_logs)
    assert (
        "[AlphaSQL SQL normalize] A6 strict full-row wildcard | before="
        + reply
        + " | after="
        + wildcard_sql
    ) in logs
    assert not any("column-owner normalization" in line for line in logs)
    assert logs[-1] == "[AlphaSQL A6] first repair accepted"


# ----------------------------------------------------------------------
# A6 (d): retry SQL changed by column-owner normalisation
# ----------------------------------------------------------------------


def test_a6_retry_column_owner_normalisation(fake_llm, a6_logs):
    current_sql = "SELECT po.po_number, bogus_col FROM purchase_orders po"
    first_reply = "SELECT po.po_number, vv.vendor_name FROM purchase_orders po"
    state = failing_state(PO_VENDOR_QUESTION, current_sql)
    assert state.execution_error == "no such column: bogus_col"

    result = run_a6(
        fake_llm,
        state,
        {"A6": first_reply, "A6-retry": PO_VENDOR_WRONG_OWNER_SQL},
    )

    assert call_summary(fake_llm.calls) == [
        {"label": "A6", "user_sha256": PINNED["d_user"]},
        {"label": "A6-retry", "user_sha256": PINNED["d_retry_user"]},
    ]
    retry_prompt = fake_llm.calls[1][1][1]["content"]
    assert first_reply in retry_prompt
    assert "no such column: vv.vendor_name" in retry_prompt

    assert result.revised_sql == PO_VENDOR_JOINED_SQL
    assert result.execution_error is None
    assert execution_summary(result.execution_result) == PINNED["b_execution"]
    assert history(result) == [("A5", current_sql), ("A6", PO_VENDOR_JOINED_SQL)]

    logs = a6_log_lines(a6_logs)
    # The first repair is NOT owner-normalised: its feedback had no qualifier.
    assert not any(
        line.startswith("[AlphaSQL A6] schema column-owner normalization")
        for line in logs
    )
    assert logs[-5:] == [
        "[AlphaSQL A6] first repair | sql=" + first_reply,
        "[AlphaSQL A6] first repair rejected | no such column: vv.vendor_name",
        "[AlphaSQL A6-retry] schema column-owner normalization | before="
        + PO_VENDOR_WRONG_OWNER_SQL
        + " | after="
        + PO_VENDOR_JOINED_SQL,
        "[AlphaSQL A6] retry repair | sql=" + PO_VENDOR_JOINED_SQL,
        "[AlphaSQL A6] retry accepted",
    ]


# ----------------------------------------------------------------------
# A6 (g): deterministic owner repair still fails -> A6 continues from it
# ----------------------------------------------------------------------


def test_a6_deterministic_owner_repair_that_still_fails(fake_llm, a6_logs):
    current_sql = (
        "SELECT po.po_number, vv.vendor_name, bogus_col FROM purchase_orders po "
        "JOIN vendors v ON po.vendor_id = v.vendor_id"
    )
    owner_repaired_sql = (
        "SELECT po.po_number, v.vendor_name, bogus_col FROM purchase_orders po "
        "JOIN vendors v ON po.vendor_id = v.vendor_id"
    )
    state = failing_state(PO_VENDOR_QUESTION, current_sql)
    assert state.execution_error == "no such column: vv.vendor_name"

    result = run_a6(fake_llm, state, {"A6": PO_VENDOR_JOINED_SQL})

    # The single LLM call is built from the trial state (repaired SQL and its
    # fresh error), not from the caller's state.
    assert call_summary(fake_llm.calls) == [
        {"label": "A6", "user_sha256": PINNED["g_user"]},
    ]
    user_prompt = fake_llm.calls[0][1][1]["content"]
    assert owner_repaired_sql in user_prompt
    assert "no such column: bogus_col" in user_prompt
    assert "vv.vendor_name" not in user_prompt

    assert result.generated_sql == current_sql
    assert result.revised_sql == PO_VENDOR_JOINED_SQL
    assert result.execution_error is None
    assert execution_summary(result.execution_result) == PINNED["b_execution"]
    assert history(result) == [("A5", current_sql), ("A6", PO_VENDOR_JOINED_SQL)]

    logs = a6_log_lines(a6_logs)
    assert logs[0] == (
        "[AlphaSQL A6] deterministic column-owner repair | sql=" + owner_repaired_sql
    )
    assert logs[1:3] == [
        "[AlphaSQL A6] input | sql=" + owner_repaired_sql,
        "[AlphaSQL A6] feedback | no such column: bogus_col",
    ]
    assert logs[-1] == "[AlphaSQL A6] first repair accepted"
    # The caller's state still holds the original failure.
    assert state.revised_sql is None
    assert state.execution_error == "no such column: vv.vendor_name"


# ----------------------------------------------------------------------
# A6 (e), (f): defensive branches unreachable through execute_action
# ----------------------------------------------------------------------


def _sql_revision_module():
    return pytest.importorskip("app.alpha_sql.action_handlers.handlers.sql_revision")


def test_a6_merge_retry_error_with_empty_execution_result():
    """(e) unreachable via execute_action: execution always sets a non-empty result."""

    module = _sql_revision_module()
    state = ReasoningState(question="q", database_schema="")
    state.execution_error = "no such column: x"
    state.execution_result = {}

    module._merge_retry_validation_error(state, "first reason")

    assert state.execution_error == (
        "A6 retry still failed after the first repair was rejected. "
        "First rejection: first reason; "
        "Retry validation feedback: no such column: x"
    )
    assert state.execution_result == {}


@pytest.mark.parametrize(
    ("error", "result", "expected_error", "expected_result"),
    [
        # (f) both unreachable via execute_action: the feedback-preserving exit
        # only follows an executed repair, which leaves a non-empty error and
        # result.
        (None, None, "first reason", None),
        (None, {}, "first reason", {}),
        ("kept", {"message": "old"}, "kept", {"message": "kept"}),
    ],
)
def test_a6_preserve_first_repair_feedback_edges(
    error, result, expected_error, expected_result
):
    module = _sql_revision_module()
    state = ReasoningState(question="q", database_schema="")
    state.execution_error = error
    state.execution_result = result

    assert (
        module._preserve_first_repair_feedback(state, "SELECT 1", "first reason", "raw")
        == "SELECT 1"
    )
    output = module._preserve_first_repair_feedback(state, None, "first reason", "raw")
    assert output == "raw"
    assert state.execution_error == expected_error
    assert state.execution_result == expected_result


# ----------------------------------------------------------------------
# base.py: build_query_plan raising -> plan None -> default token budget
# ----------------------------------------------------------------------


MATERIAL_QUESTION = (
    "Which materials have not been fully delivered? Show project, PO, vendor, "
    "ordered quantity, delivered quantity and remaining quantity."
)


def _budget_module():
    """Module whose ``build_query_plan`` name the A5/A6 token budget looks up."""

    try:
        return importlib.import_module("app.alpha_sql.action_handlers.handlers.base")
    except ModuleNotFoundError:  # pre-refactor layout
        return importlib.import_module("app.alpha_sql.action_handlers.executor")


def _record_max_tokens(monkeypatch, fake_llm) -> list[tuple[str, int]]:
    seen: list[tuple[str, int]] = []
    original = fake_llm.complete

    def complete(messages, temperature=0.0, max_tokens=200, **kwargs):
        seen.append((kwargs.get("request_label") or "", max_tokens))
        return original(
            messages, temperature=temperature, max_tokens=max_tokens, **kwargs
        )

    monkeypatch.setattr(fake_llm, "complete", complete)
    return seen


@pytest.mark.parametrize("plan_raises", [False, True])
def test_generation_budget_when_build_query_plan_raises(
    fake_llm, monkeypatch, plan_raises
):
    assert build_query_plan(MATERIAL_QUESTION).is_complex

    seen = _record_max_tokens(monkeypatch, fake_llm)
    if plan_raises:

        def raising_plan(question):
            raise RuntimeError("planner failure (test)")

        monkeypatch.setattr(_budget_module(), "build_query_plan", raising_plan)

    state = failing_state(MATERIAL_QUESTION, "SELECT m.material_name FROM materials m")
    result = run_a6(
        fake_llm,
        state,
        {"A6": "SELECT m.material_name, m.material_id FROM materials m"},
    )

    # Complex plan widens the A6 ceiling to 320; a planner failure is treated
    # as "no plan" and keeps the A6 default of 220. Nothing else changes.
    assert seen == [("A6", 220 if plan_raises else 320)]
    assert call_summary(fake_llm.calls) == [
        {"label": "A6", "user_sha256": PINNED["plan_user"]},
    ]
    assert (
        result.revised_sql == "SELECT m.material_name, m.material_id FROM materials m"
    )
    assert sha256(result.execution_error) == PINNED["plan_error"]


# ----------------------------------------------------------------------
# run_mcts_search: argument validation and the recovery-exhausted reason
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rollouts", "samples", "steps", "message"),
    [
        (0, 3, 10, "number_of_rollouts must be greater than zero."),
        (-1, 3, 10, "number_of_rollouts must be greater than zero."),
        (12, 0, 10, "expansion_samples must be greater than zero."),
        (12, -5, 10, "expansion_samples must be greater than zero."),
        (12, 3, 0, "max_simulation_steps must be greater than zero."),
        (12, 3, -2, "max_simulation_steps must be greater than zero."),
        # Checked in this order: the first failing argument wins.
        (0, 0, 0, "number_of_rollouts must be greater than zero."),
        (1, 0, 0, "expansion_samples must be greater than zero."),
    ],
)
def test_run_mcts_search_rejects_non_positive_budgets(
    fake_llm, caplog, rollouts, samples, steps, message
):
    caplog.set_level(logging.INFO)
    executed = []

    def executor(state, action, temperature):  # pragma: no cover - never called
        executed.append(action)
        raise AssertionError("no action may run")

    with pytest.raises(ValueError, match="^" + re.escape(message) + "$"):
        engine.run_mcts_search(
            initial_state=ReasoningState(
                question="Show all projects.", database_schema=""
            ),
            action_executor=executor,
            number_of_rollouts=rollouts,
            expansion_samples=samples,
            max_simulation_steps=steps,
            random_seed=7,
            # Already expired: validation must fail before the deadline check.
            deadline_monotonic=time.perf_counter() - 1.0,
        )

    assert executed == []
    assert fake_llm.calls == []
    assert caplog.records == []


SEARCH_QUESTION = "Show all active projects ordered by approved budget."
SEARCH_SQLS = [
    "SELECT project_name, approved_budget FROM projects "
    "WHERE project_status = 'Active' ORDER BY approved_budget DESC",
    "SELECT project_name FROM projects WHERE project_status = 'Active'",
    "SELECT project_name, project_status FROM projects",
]


def _invalid_sql_executor():
    """Every A5 result executes but is rejected by validation (never confident)."""

    counter = 0

    def executor(state: ReasoningState, action: ActionType, temperature: float):
        nonlocal counter
        child = deepcopy(state)
        output = f"Simulated {ACTION_NAMES[action]}"
        if action == ActionType.SQL_GENERATION:
            sql = SEARCH_SQLS[counter % len(SEARCH_SQLS)]
            counter += 1
            child.generated_sql = sql
            child.execution_result = {
                "success": True,
                "message": "Query executed successfully.",
                "sql": sql,
                "columns": ["project_name"],
                "rows": [{"project_name": "Project Alpha"}],
                "row_count": 1,
                "semantic_success": False,
                "semantic_errors": ["rejected by validation (test)"],
                "semantic_warnings": [],
                "semantic_quality_score": 0.0,
                "value_grounding_success": True,
                "value_grounding_errors": [],
            }
            child.execution_error = None
            output = sql
        elif action == ActionType.SQL_REVISION:
            child.revised_sql = child.current_sql()
            output = child.revised_sql or ""
        elif action == ActionType.TERMINATION:
            child.is_terminal = True
            output = child.current_sql() or ""
        child.add_reasoning_step(
            action=action, action_name=ACTION_NAMES[action], output=output
        )
        return child

    return executor


def test_run_mcts_search_recovery_exhausted_reason(caplog):
    caplog.set_level(logging.INFO, logger=ENGINE_LOGGER)

    result = engine.run_mcts_search(
        initial_state=ReasoningState(question=SEARCH_QUESTION, database_schema=""),
        action_executor=_invalid_sql_executor(),
        number_of_rollouts=12,
        expansion_samples=3,
        max_simulation_steps=10,
        random_seed=7,
        deadline_monotonic=time.perf_counter() + 600.0,
    )

    assert len(result.rollout_results) == 12
    assert len(result.terminal_nodes) == 15
    assert [candidate.rank for candidate in result.ranked_candidates] == [1, 2, 3]

    summaries = [
        record.getMessage()
        for record in caplog.records
        if record.name == ENGINE_LOGGER
        and record.getMessage().startswith("[AlphaSQL performance] search_total=")
    ]
    assert len(summaries) == 1
    summary = re.sub(r"=\d+\.\d\ds\b", "=<t>s", summaries[0])
    assert summary == (
        "[AlphaSQL performance] search_total=<t>s | rollouts_completed=12 | "
        "parallel_rounds=PINNED_ROUNDS | recovery_attempts=3 | confident=False | "
        "confidence_reason=recovery attempt budget exhausted at 3 without "
        "convergence | final_A5_temperature=0.55 | ranking=<t>s | "
        "hitl_candidates=3 | full_budget_fallback=True"
    ).replace("PINNED_ROUNDS", str(PINNED["rounds"]))
    assert caplog.records[-1].getMessage() == summaries[0]


# ----------------------------------------------------------------------
# Budget utilisation plan: LIMIT operation
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "operations", "outputs", "objective"),
    [
        (
            "For each project show the approved budget, total expenses and "
            "remaining budget, and which project has the highest total expenses?",
            (
                "LEFT JOIN expense totals to projects",
                "COALESCE missing total_expenses to 0",
                "remaining_budget = approved_budget - total_expenses",
                "ORDER BY total_expenses DESC",
                "LIMIT 1",
            ),
            ("project_name", "approved_budget", "total_expenses", "remaining_budget"),
            "Join aggregated expense totals to every project and calculate "
            "remaining budget.",
        ),
        (
            "For each project show approved budget, total expenses and percentage "
            "spent; which project has the highest percentage of budget spent?",
            (
                "LEFT JOIN expense totals to projects",
                "COALESCE missing total_expenses to 0",
                "percentage_spent = total_expenses * 100.0 / approved_budget",
                "ORDER BY percentage_spent DESC",
                "LIMIT 1",
            ),
            ("project_name", "approved_budget", "total_expenses", "percentage_spent"),
            "Join aggregated expense totals to every project and calculate "
            "percentage spent.",
        ),
        (
            # Control: no limit in the intent -> no LIMIT operation.
            "For every project show approved budget, total spent, percentage of "
            "budget spent, ordered by highest percentage spent.",
            (
                "LEFT JOIN expense totals to projects",
                "COALESCE missing total_expenses to 0",
                "percentage_spent = total_expenses * 100.0 / approved_budget",
                "ORDER BY percentage_spent DESC",
            ),
            ("project_name", "approved_budget", "total_expenses", "percentage_spent"),
            "Join aggregated expense totals to every project and calculate "
            "percentage spent.",
        ),
    ],
)
def test_budget_utilisation_report_limit(question, operations, outputs, objective):
    plan = build_query_plan(question)

    assert plan.kind == "project_budget_utilisation_report"
    assert plan.complexity == "medium"
    assert [stage.name for stage in plan.stages] == ["expense_totals", "budget_report"]
    report = plan.stages[1]
    assert report.operations == operations
    assert report.outputs == outputs
    assert report.objective == objective
    assert report.tables == ("projects",)
    assert sha256(plan.to_prompt()) == PINNED["plan_prompt"][question[:30]]


# ----------------------------------------------------------------------
# calculate_semantic_quality
# ----------------------------------------------------------------------


ANCHOR_QUESTION = (
    "can you tell me what all detials related to Site preparation and excavation "
    "like the materials used , its contractor and the purchace order and compare "
    "with the rest and its progress"
)
ANCHOR_SQL = (
    "SELECT ca.activity_name, ca.planned_start_date, ca.completion_percentage, "
    "ca.activity_status FROM construction_activities ca "
    "WHERE ca.activity_name = 'Site preparation and excavation'"
)


@pytest.mark.parametrize(
    ("identified_values", "expected"),
    [
        # No anchors in identified values -> anchors come from the SQL's
        # literal filter (construction_activities): every column is requested.
        (None, (1.0, [])),
        (NO_FILTERS, (1.0, [])),
        # Anchors from identified values: the SQL is not consulted.
        (
            "FILTERS:\n- construction_activities.activity_name = "
            "'Site preparation and excavation'",
            (1.0, []),
        ),
        (
            "FILTERS:\n- vendors.vendor_name = 'X'",
            (
                0.76,
                [
                    "The query selects unnecessary column(s): planned_start_date, "
                    "activity_status."
                ],
            ),
        ),
    ],
)
def test_quality_scoped_anchor_fallback_to_sql(identified_values, expected):
    result = calculate_semantic_quality(ANCHOR_SQL, ANCHOR_QUESTION, identified_values)
    assert result == expected


GROUP_SQL = (
    "SELECT p.project_name, SUM(pe.amount) AS total_expenses FROM projects p "
    "JOIN project_expenses pe ON p.project_id = pe.project_id GROUP BY "
)
DUPLICATE_WARNING = "The GROUP BY clause repeats an expression that is already grouped."


@pytest.mark.parametrize(
    ("group_by", "expected"),
    [
        ("p.project_name", (1.0, [])),
        ("p.project_name, p.project_name", (0.98, [DUPLICATE_WARNING])),
        ("p.project_name, P.PROJECT_NAME, p.project_name", (0.96, [DUPLICATE_WARNING])),
        # Capped at 0.06 (three duplicates).
        (", ".join(["p.project_name"] * 6), (0.94, [DUPLICATE_WARNING])),
    ],
)
def test_quality_duplicate_group_by_penalty(group_by, expected):
    assert (
        calculate_semantic_quality(
            GROUP_SQL + group_by, "What is the total expense for each project?"
        )
        == expected
    )


ORDER_WARNING = "The query adds ORDER BY even though the user did not request sorting."


@pytest.mark.parametrize(
    ("order_by", "expected"),
    [
        (
            "project_status",
            (
                0.83,
                [
                    ORDER_WARNING,
                    "The query orders by project_status, but that column is "
                    "already fixed by the WHERE filter.",
                ],
            ),
        ),
        ("project_name", (0.88, [ORDER_WARNING])),
    ],
)
def test_quality_order_by_filter_column_penalty(order_by, expected):
    sql = (
        "SELECT project_name FROM projects WHERE project_status = 'Active' "
        "ORDER BY " + order_by
    )
    assert (
        calculate_semantic_quality(
            sql,
            "Show the names of active projects.",
            "FILTERS:\n- project_status = 'Active'",
        )
        == expected
    )


# ----------------------------------------------------------------------
# Pinned values (prompt hashes, execution summaries) recorded at 10af7e9 and
# verified identical on the pre-refactor commit 37ddb11.
# ----------------------------------------------------------------------

_PO_VENDOR_EXECUTION = {
    "success": True,
    "message": "Query executed successfully.",
    "columns": ["po_number", "vendor_name"],
    "row_count": 8,
    "semantic_success": True,
    "semantic_errors": [],
    "semantic_warnings": [],
    "semantic_quality_score": 1.0,
    "value_grounding_success": True,
}

PINNED: dict = {
    "b_user": "9b4145227e92f60e4c797ea1cc98f14ff5783e6245a23bb6a028150c502f0a4a",
    "b_execution": _PO_VENDOR_EXECUTION,
    "c_user": "900181ed51cdf1aca1ef44a89b6c6a2c9fbbd2bbb70a3a6afddb578c7a835a15",
    "c_execution": {
        "success": True,
        "message": "Query executed successfully.",
        "columns": [
            "vendor_id",
            "vendor_name",
            "vendor_category",
            "contact_email",
            "performance_rating",
        ],
        "row_count": 1,
        "semantic_success": True,
        "semantic_errors": [],
        "semantic_warnings": [],
        "semantic_quality_score": 1.0,
        "value_grounding_success": True,
    },
    "d_user": "ff6cc806af68bc59eb9109dd279f08ebfd11ae1df59d6f25725585af71428a77",
    "d_retry_user": "d5b87118507c53866542bb0a69b0d2c57b92a5a19d5744660149bd15654c795a",
    "g_user": "84c8d94b855e5dba5d795b7f2c5e155fead911c411b23c691179704760b10c8f",
    "plan_user": "c7a28d82d360ab1696f12ca761c5f24a82fb0f552001d0db85ae0c3f810aa318",
    "plan_error": "8ef5f529f34a8b115bbb36031071476e57a7486cf6e5db74be37c8735a536bfd",
    "plan_prompt": {
        "For each project show the appr": (
            "c5ea2f5b564a0a71b598c0671b02ffa6291823b6d52a67b0166ff3eea9b765c2"
        ),
        "For each project show approved": (
            "615acc7d44312a2ee3bfe7bcdbbf81cd90a2317972053165ef972c79a17129b9"
        ),
        "For every project show approve": (
            "f7a0bfcbf138ed81acbb549ee71f44abccd437c73d5038e7c1643c76fd5b7877"
        ),
    },
    "rounds": 4,
}
