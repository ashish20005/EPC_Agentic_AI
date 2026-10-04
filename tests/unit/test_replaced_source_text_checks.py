"""
Behavioural replacements for legacy scripts that asserted on source text
(plan step 0.7).

The original scripts (now in scripts/legacy/) read app source files as text,
or loaded them from a wrong path. Each test below checks the same property by
calling the code instead. Properties that cannot be expressed as behaviour, or
no longer hold today, are listed in scripts/legacy/README.md.
"""

from __future__ import annotations

import threading

import pytest

from app.alpha_sql.action_handlers import executor
from app.alpha_sql.action_handlers import grounding as ae_grounding
from app.alpha_sql.search import policy
from app.alpha_sql.search import recovery as controller_recovery
from app.alpha_sql.action_handlers import grounding
from app.alpha_sql.search import recovery
from app.alpha_sql.actions import ActionType
from app.alpha_sql.intent.detectors.output_scope import _direct_output_scope
from app.alpha_sql.intent.detectors.projection import detect_direct_projection_columns
from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.state import ReasoningState
from app.api.chat import ChatRequest, process_chat_message
from app.services.chat_service import ChatService, looks_like_epc_database_query

pytestmark = pytest.mark.unit

LOCATION_QUESTION = (
    "show me activity name , completion percentage and delay reason "
    "for location kochi , kerala"
)
TYPO_SELECTIVE_QUESTION = (
    "give me order data , delivy date and po status of orded quantit is 20"
)


def _filters(intent) -> set[tuple[str, str, str]]:
    return {(f.column, f.operator, f.value) for f in intent.required_filters}


# --------------------------------------------------------------------------
# scripts/legacy/test_intent_filter_v15.py
# --------------------------------------------------------------------------


def test_v15_location_filter_is_not_an_output_column():
    """From test_intent_filter_v15: 'for location ...' stays a filter, not output."""

    intent = build_question_intent(LOCATION_QUESTION)

    assert _direct_output_scope(LOCATION_QUESTION) == (
        "show me activity name , completion percentage and delay reason"
    )
    assert detect_direct_projection_columns(LOCATION_QUESTION) == [
        "activity_name",
        "completion_percentage",
        "delay_reason",
    ]
    assert intent.require_exact_direct_projection is True
    assert intent.exact_direct_output_columns == [
        "activity_name",
        "completion_percentage",
        "delay_reason",
    ]
    assert intent.required_output_columns == {
        "activity_name",
        "completion_percentage",
        "delay_reason",
    }
    assert {"construction_activities", "projects"} <= intent.required_tables


def test_v15_typo_selective_projection_still_works():
    """From test_intent_filter_v15: V10 typo-tolerant selective projection."""

    intent = build_question_intent(TYPO_SELECTIVE_QUESTION)

    assert intent.exact_direct_output_columns == [
        "order_date",
        "expected_delivery_date",
        "po_status",
    ]
    assert any(
        item.column == "ordered_quantity" and item.value == "20"
        for item in intent.required_filters
    )


def test_v15_filter_predicates_are_not_entity_lookups(monkeypatch):
    """From test_intent_filter_v15: 'location kochi' is a filter, not a named entity."""

    # The script ran these helpers with detect_referenced_tables stubbed out.
    monkeypatch.setattr(grounding, "detect_referenced_tables", lambda _question: set())

    assert ae_grounding._looks_like_filter_predicate("location kochi") is True
    assert ae_grounding._looks_like_filter_predicate("status Active") is True
    assert ae_grounding._detect_explicit_named_entity_lookup(LOCATION_QUESTION) is None


def test_v15_typoed_vendor_name_uses_typed_fallback(monkeypatch):
    """From test_intent_filter_v15: a typoed 'vender nam X' still binds to vendor_name."""

    monkeypatch.setattr(
        grounding,
        "detect_referenced_tables",
        lambda q: {"vendors"} if "vender" in q.casefold() else set(),
    )

    detected = ae_grounding._detect_explicit_named_entity_lookup(
        "give me total amount and po statsu for vender nam Electrk sys inside database"
    )
    assert detected is not None
    assert detected[0] == "vendor_name"


def test_v15_a6_skips_llm_for_ungrounded_explicit_entity(fake_llm):
    """
    From test_intent_filter_v15 (source text '[AlphaSQL A6] skipped: unresolved
    explicit entity' / 'explicit entity lookup could not be grounded'):
    A6 does not call the LLM and keeps the current SQL when the error is an
    ungrounded explicit entity.
    """

    sql = "SELECT vendor_id FROM vendors WHERE vendor_name = 'Electrk sys'"
    state = ReasoningState(question="show vendor id of Electrk sys", database_schema="")
    state.generated_sql = sql
    state.execution_result = {"success": False, "message": "x"}
    state.execution_error = (
        "Explicit entity lookup could not be grounded: vendor_name='Electrk sys'."
    )

    result = executor.execute_action(state, ActionType.SQL_REVISION)

    assert fake_llm.calls == []
    assert result.current_sql() == sql
    assert result.execution_error == state.execution_error
    assert result.execution_result["message"] == state.execution_error
    assert ActionType.SQL_REVISION in result.used_actions


# --------------------------------------------------------------------------
# scripts/legacy/test_intent_owner_v17.py
# --------------------------------------------------------------------------


def test_v17_typoed_contractor_contact_email():
    """From test_intent_owner_v17: contractor + contact email with a typoed shorthand filter."""

    intent = build_question_intent(
        "give me contrackot name and cpntack email for completion percentag 72 inside database"
    )
    assert intent.require_exact_direct_projection is True
    assert intent.exact_direct_output_columns == ["contractor_name", "contact_email"]
    assert intent.required_output_columns == {"contractor_name", "contact_email"}
    assert intent.required_tables == {"contractors", "construction_activities"}
    assert ("completion_percentage", "=", "72") in _filters(intent)
    assert "vendors" not in intent.required_tables
    assert "purchase_orders" not in intent.required_tables
    assert "projects" not in intent.required_tables


def test_v17_contact_email_follows_vendor_owner():
    """From test_intent_owner_v17: ambiguous contact_email follows the co-mentioned owner."""

    intent = build_question_intent(
        "give me vendor name and contact email for performance rating 4.5"
    )
    assert intent.required_tables == {"vendors"}
    assert intent.exact_direct_output_columns == ["vendor_name", "contact_email"]
    assert ("performance_rating", "=", "4.5") in _filters(intent)


def test_v17_contact_email_follows_contractor_owner():
    """From test_intent_owner_v17: 'contrackot name' makes contractors the owner."""

    intent = build_question_intent(
        "give me contact email for contrackot name VoltPro Contractors"
    )
    assert "contractors" in intent.required_tables
    assert "vendors" not in intent.required_tables


def test_v17_typo_selective_projection_tables():
    """From test_intent_owner_v17: V10 typo selective projection keeps its tables and filter."""

    intent = build_question_intent(TYPO_SELECTIVE_QUESTION)
    assert intent.exact_direct_output_columns == [
        "order_date",
        "expected_delivery_date",
        "po_status",
    ]
    assert intent.required_tables == {"purchase_orders", "purchase_order_items"}
    assert ("ordered_quantity", "=", "20") in _filters(intent)


def test_v17_location_filter_boundary():
    """From test_intent_owner_v17: V15 location filter boundary and delay_reason output."""

    intent = build_question_intent(LOCATION_QUESTION)
    assert intent.exact_direct_output_columns == [
        "activity_name",
        "completion_percentage",
        "delay_reason",
    ]
    assert intent.required_tables == {"construction_activities", "projects"}


# --------------------------------------------------------------------------
# scripts/legacy/test_parallel_mcts_v14.py
# --------------------------------------------------------------------------


def test_v14_recovery_constants():
    """From test_parallel_mcts_v14: 3 recovery attempts at temperature 0.55."""

    assert policy.MCTS_MAX_RECOVERY_ATTEMPTS == 3
    assert policy.MCTS_RECOVERY_MAX_TEMPERATURE == 0.55


def _record_recovery_workers(monkeypatch):
    """Replace the per-attempt recovery builder and record how it was called."""

    calls = []
    deadline_events = []

    def fake_build_recovery_terminal_node(**kwargs):
        calls.append(
            {
                "recovery_attempt": kwargs["recovery_attempt"],
                "temperature": kwargs["temperature"],
                "thread": threading.current_thread().name,
            }
        )
        return None

    monkeypatch.setattr(
        recovery, "build_recovery_terminal_node", fake_build_recovery_terminal_node
    )
    monkeypatch.setattr(
        recovery, "set_search_deadline", lambda d: deadline_events.append(("set", d))
    )
    monkeypatch.setattr(
        recovery, "clear_search_deadline", lambda: deadline_events.append(("clear",))
    )
    return calls, deadline_events


def test_v14_recovery_runs_all_attempts_as_one_parallel_batch(monkeypatch):
    """
    From test_parallel_mcts_v14: recovery submits attempts 1..3 to a
    ThreadPoolExecutor ('alphasql-recovery') at temperature 0.55, then checks
    confidence once (the old sequential loop is gone).
    """

    calls, _ = _record_recovery_workers(monkeypatch)
    stop_checks = []

    def fake_should_stop(terminal_nodes, *, recovery_nodes):
        stop_checks.append(len(calls))
        return False, "test"

    monkeypatch.setattr(
        recovery, "should_stop_recovery_search_early", fake_should_stop
    )

    stopped, temperature, attempts = controller_recovery.run_recovery_until_confident(
        initial_state=None,
        root=None,
        terminal_nodes=[],
        action_executor=None,
        deadline_monotonic=None,
        starting_temperature=0.25,
    )

    assert (stopped, temperature, attempts) == (False, 0.55, 3)
    assert sorted(call["recovery_attempt"] for call in calls) == [0, 1, 2]
    assert {call["temperature"] for call in calls} == {0.55}
    assert all(call["thread"].startswith("alphasql-recovery") for call in calls)
    # Confidence is checked once, after all three workers ran.
    assert stop_checks == [3]


def test_v14_recovery_workers_propagate_search_deadline(monkeypatch):
    """From test_parallel_mcts_v14: each worker sets and clears the request deadline."""

    _, deadline_events = _record_recovery_workers(monkeypatch)
    monkeypatch.setattr(
        recovery, "should_stop_recovery_search_early", lambda *a, **k: (False, "test")
    )

    far_future = 10**12
    controller_recovery.run_recovery_until_confident(
        initial_state=None,
        root=None,
        terminal_nodes=[],
        action_executor=None,
        deadline_monotonic=far_future,
        starting_temperature=0.25,
    )

    assert deadline_events.count(("set", far_future)) == 3
    assert deadline_events.count(("clear",)) == 3


# --------------------------------------------------------------------------
# scripts/legacy/test_mcts_only_runtime.py
# --------------------------------------------------------------------------


def test_mcts_only_default_rollouts_is_12():
    """From test_mcts_only_runtime: the 12-rollout MCTS budget is retained."""

    assert policy.DEFAULT_NUMBER_OF_ROLLOUTS == 12


def test_mcts_only_a5_generates_sql_with_the_llm(fake_llm):
    """
    From test_mcts_only_runtime ('generate_chat_completion(' and
    'ActionType.SQL_GENERATION' in action_executor, no canonical/fast-path SQL):
    A5 asks the LLM for SQL even for a question the planner has canonical SQL for.
    """

    llm_sql = "SELECT project_name FROM projects"
    fake_llm.script = lambda label, messages: llm_sql
    question = "Show each project with its approved budget, total expenses, and remaining budget."
    state = ReasoningState(question=question, database_schema="")

    result = executor.execute_action(state, ActionType.SQL_GENERATION)

    assert len(fake_llm.calls) >= 1
    assert result.generated_sql.strip().rstrip(";") == llm_sql


@pytest.mark.parametrize(
    "message",
    [
        "Which projects are active?",
        "Show all purchase orders for vendor FlowLine Piping Solutions",
    ],
)
def test_mcts_only_epc_database_requests_route_to_mcts(message, fake_llm):
    """From test_mcts_only_runtime: obvious EPC database requests route to MCTS."""

    assert looks_like_epc_database_query(message) is True

    response = process_chat_message(
        ChatRequest(message=message), chat_service=ChatService()
    )

    assert response.should_run_mcts is True
    assert fake_llm.calls == []
