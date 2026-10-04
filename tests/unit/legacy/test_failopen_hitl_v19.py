"""
Ported from scripts/test_failopen_hitl_v19.py (plan step 0.7).

Checks V19 intent parsing (trailing UI role marker) and the fail-open HITL policy after the full 12+3 attempt budget.

The script's intent checks are ported as they were. Its checks on the text of
app/alpha_sql/controller.py are replaced by behavioural tests of the same
properties:

* ``rank_full_budget_hitl_candidates`` scores with ``calculate_terminal_reward``,
  does not gate on ``is_valid_terminal_node`` (validity is kept only as
  metadata), prefers different SQL first and guarantees three cards;
* invalid recovery attempts are retained for HITL (``retained_for_hitl_fallback``);
  only valid recovery attempts count as recovery evidence;
* after the full 12+3 budget, ``run_mcts_search`` surfaces three cards even
  when validation rejected every attempt (``full_fifteen_attempt_budget_finished``).

The "full-budget-hitl-fallback-v19 controller loaded" banner check is dropped:
it is an import-time print, not behaviour.
"""

from __future__ import annotations

import time
from copy import deepcopy

import pytest

from app.alpha_sql.search import candidates
from app.alpha_sql.search import engine
from app.alpha_sql.search import ranking
from app.alpha_sql.search import recovery as controller_recovery
from app.alpha_sql.search import recovery
from app.alpha_sql.actions import ACTION_NAMES, ActionType
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.intent.pipeline import build_question_intent
from app.alpha_sql.scoring.reward_cache import clear_reward_cache
from app.alpha_sql.scoring.terminal_reward import calculate_terminal_reward
from app.alpha_sql.state import ReasoningState

QUESTION = "Show all active projects ordered by approved budget."

SQL_A = (
    "SELECT project_name, approved_budget FROM projects "
    "WHERE project_status = 'Active' ORDER BY approved_budget DESC"
)
SQL_B = "SELECT project_name FROM projects WHERE project_status = 'Active'"
SQL_C = "SELECT project_name, project_status FROM projects"

ROWS = [{"project_name": "Project Alpha", "approved_budget": 5000000}]


@pytest.fixture(autouse=True)
def _fresh_caches():
    clear_reward_cache()
    yield
    clear_reward_cache()


# --- helpers -------------------------------------------------------------------


def execution_payload(sql: str, *, valid: bool) -> dict:
    """A query-executor style result; invalid = executed but rejected by validation."""

    return {
        "success": True,
        "message": "Query executed successfully.",
        "sql": sql,
        "columns": list(ROWS[0]),
        "rows": list(ROWS),
        "row_count": len(ROWS),
        "semantic_success": valid,
        "semantic_errors": [] if valid else ["rejected by validation (test)"],
        "semantic_warnings": [],
        "semantic_quality_score": 1.0 if valid else 0.0,
        "value_grounding_success": True,
        "value_grounding_errors": [],
    }


def add_terminal(root: MCTSNode, sql: str, *, valid: bool) -> MCTSNode:
    """Add root -> A5 -> A7 for ``sql`` and return the A7 node."""

    sql_state = deepcopy(root.state)
    sql_state.generated_sql = sql
    sql_state.execution_result = execution_payload(sql, valid=valid)
    sql_state.execution_error = None
    sql_state.add_reasoning_step(
        action=ActionType.SQL_GENERATION,
        action_name=ACTION_NAMES[ActionType.SQL_GENERATION],
        output=sql,
    )
    sql_node = root.add_child(state=sql_state, action=ActionType.SQL_GENERATION)

    terminal_state = deepcopy(sql_node.state)
    terminal_state.is_terminal = True
    terminal_state.add_reasoning_step(
        action=ActionType.TERMINATION,
        action_name=ACTION_NAMES[ActionType.TERMINATION],
        output=sql,
    )
    return sql_node.add_child(state=terminal_state, action=ActionType.TERMINATION)


def new_root() -> MCTSNode:
    return MCTSNode(state=ReasoningState(question=QUESTION, database_schema=""))


def make_executor(sqls: list[str], *, valid: bool):
    """Fake action executor: A5 cycles through ``sqls``; every result has the given validity."""

    counter = 0

    def executor(state: ReasoningState, action: ActionType, temperature: float):
        nonlocal counter
        child_state = deepcopy(state)
        output = f"Simulated {ACTION_NAMES[action]}"

        if action == ActionType.SQL_GENERATION:
            sql = sqls[counter % len(sqls)]
            counter += 1
            child_state.generated_sql = sql
            child_state.execution_result = execution_payload(sql, valid=valid)
            child_state.execution_error = None
            output = sql
        elif action == ActionType.SQL_REVISION:
            child_state.revised_sql = child_state.current_sql()
            output = child_state.revised_sql or ""
        elif action == ActionType.TERMINATION:
            child_state.is_terminal = True
            output = child_state.current_sql() or ""

        child_state.add_reasoning_step(
            action=action,
            action_name=ACTION_NAMES[action],
            output=output,
        )
        return child_state

    return executor


# --- intent checks (ported unchanged) -------------------------------------------


@pytest.mark.unit
def test_trailing_ui_role_marker_is_not_filter_data() -> None:
    # Exact failing query from runtime: trailing UI role marker must not become data.
    q = "show me activity id and delay reason for expense catogry is labour U"
    intent = build_question_intent(q)
    assert intent.question.endswith("labour"), intent.question
    assert intent.exact_direct_output_columns == ["activity_id", "delay_reason"], (
        intent.exact_direct_output_columns
    )
    assert {
        "construction_activities",
        "project_expenses",
        "projects",
    } <= intent.required_tables
    assert any(
        f.column == "expense_category"
        and f.operator == "="
        and f.value.casefold() == "labour"
        for f in intent.required_filters
    ), [(f.column, f.operator, f.value) for f in intent.required_filters]
    assert not any(f.value.casefold() == "labour u" for f in intent.required_filters)


@pytest.mark.unit
def test_v17_typo_contractor_regression() -> None:
    q2 = "give me contrackot name and cpntack email for completion percentag 72 inside database"
    i2 = build_question_intent(q2)
    assert i2.exact_direct_output_columns == ["contractor_name", "contact_email"]
    assert i2.required_tables == {"contractors", "construction_activities"}
    assert any(
        f.column == "completion_percentage" and f.value == "72"
        for f in i2.required_filters
    )


@pytest.mark.unit
def test_v15_v18_location_regression() -> None:
    q3 = "show me activity name , completion percentage and delay reason for location kochi , kerala"
    i3 = build_question_intent(q3)
    assert i3.exact_direct_output_columns == [
        "activity_name",
        "completion_percentage",
        "delay_reason",
    ]
    assert {"construction_activities", "projects"} <= i3.required_tables


# --- rank_full_budget_hitl_candidates (replaces source-text checks) ------------


@pytest.mark.unit
def test_full_budget_ranking_does_not_gate_on_validity() -> None:
    root = new_root()
    terminals = [
        add_terminal(root, SQL_A, valid=False),
        add_terminal(root, SQL_B, valid=False),
        add_terminal(root, SQL_C, valid=False),
    ]
    assert not any(candidates.is_valid_terminal_node(node) for node in terminals)

    # The normal (pre-budget) ranking drops every invalid attempt ...
    assert ranking.rank_distinct_candidates(terminals) == []

    # ... the full-budget ranking still surfaces all three for the human.
    ranked = ranking.rank_full_budget_hitl_candidates(terminals)
    assert [candidate.rank for candidate in ranked] == [1, 2, 3]
    assert {candidate.sql for candidate in ranked} == {SQL_A, SQL_B, SQL_C}

    # Validity is kept only as metadata on the execution payload.
    for candidate in ranked:
        execution = candidate.terminal_node.state.execution_result
        assert execution["hitl_fallback_eligible"] is True
        assert execution["hitl_fallback_full_budget"] is True
        assert execution["hitl_fallback_validation_bypassed"] is True


@pytest.mark.unit
def test_full_budget_ranking_marks_valid_attempts_as_not_bypassed() -> None:
    root = new_root()
    valid_node = add_terminal(root, SQL_A, valid=True)
    invalid_node = add_terminal(root, SQL_B, valid=False)

    ranking.rank_full_budget_hitl_candidates([valid_node, invalid_node])

    assert (
        valid_node.state.execution_result["hitl_fallback_validation_bypassed"] is False
    )
    assert (
        invalid_node.state.execution_result["hitl_fallback_validation_bypassed"] is True
    )


@pytest.mark.unit
def test_full_budget_ranking_scores_with_calculate_terminal_reward() -> None:
    root = new_root()
    terminals = [
        add_terminal(root, SQL_A, valid=True),
        add_terminal(root, SQL_A, valid=True),
        add_terminal(root, SQL_B, valid=False),
        add_terminal(root, SQL_C, valid=True),
    ]

    ranked = ranking.rank_full_budget_hitl_candidates(terminals)

    for candidate in ranked:
        expected = float(
            calculate_terminal_reward(
                node=candidate.terminal_node,
                terminal_nodes=terminals,
            )
        )
        assert candidate.reward == expected
    rewards = [candidate.reward for candidate in ranked]
    assert rewards == sorted(rewards, reverse=True)


@pytest.mark.unit
def test_full_budget_ranking_prefers_different_sql_first() -> None:
    root = new_root()
    terminals = [
        add_terminal(root, SQL_A, valid=True),
        add_terminal(root, SQL_A, valid=True),
        add_terminal(root, SQL_A, valid=True),
        add_terminal(root, SQL_B, valid=False),
        add_terminal(root, SQL_C, valid=False),
    ]

    ranked = ranking.rank_full_budget_hitl_candidates(terminals)

    # Three distinct SQL strings exist, so three distinct cards are shown even
    # though SQL_A alone could fill every slot.
    assert len(ranked) == 3
    assert {candidate.sql for candidate in ranked} == {SQL_A, SQL_B, SQL_C}
    occurrences = {candidate.sql: candidate.occurrence_count for candidate in ranked}
    assert occurrences == {SQL_A: 3, SQL_B: 1, SQL_C: 1}


@pytest.mark.unit
def test_full_budget_ranking_guarantees_three_real_attempt_cards() -> None:
    root = new_root()
    terminals = [
        add_terminal(root, SQL_A, valid=False),
        add_terminal(root, SQL_A, valid=False),
        add_terminal(root, SQL_B, valid=False),
    ]

    ranked = ranking.rank_full_budget_hitl_candidates(terminals)

    # Only two distinct SQL strings: the third card repeats a real attempt;
    # no SQL is invented.
    assert len(ranked) == 3
    assert sorted(candidate.sql for candidate in ranked) == sorted(
        [SQL_A, SQL_A, SQL_B]
    )
    assert {id(candidate.terminal_node) for candidate in ranked} == {
        id(node) for node in terminals
    }


@pytest.mark.unit
def test_full_budget_ranking_skips_non_select_sql() -> None:
    root = new_root()
    terminals = [
        add_terminal(root, SQL_A, valid=False),
        add_terminal(root, "DELETE FROM projects", valid=False),
    ]

    ranked = ranking.rank_full_budget_hitl_candidates(terminals)

    assert [candidate.sql for candidate in ranked] == [SQL_A]


# --- recovery (replaces 'retained_for_hitl_fallback' / 'recovery_nodes.append') --


@pytest.mark.unit
def test_invalid_recovery_attempt_is_retained_for_hitl() -> None:
    root = new_root()

    terminal_node = controller_recovery.build_recovery_terminal_node(
        initial_state=root.state,
        root=root,
        action_executor=make_executor([SQL_A], valid=False),
        temperature=0.55,
        existing_sql_queries=[],
        recovery_attempt=0,
    )

    assert terminal_node is not None
    assert candidates.is_valid_terminal_node(terminal_node) is False
    execution = terminal_node.state.execution_result
    assert execution["hitl_fallback_eligible"] is True
    assert execution["hitl_fallback_validation_bypassed"] is True


@pytest.mark.unit
@pytest.mark.parametrize(
    ("valid", "expected_recovery_nodes"),
    [(True, 3), (False, 0)],
)
def test_only_valid_recovery_attempts_count_as_recovery_evidence(
    monkeypatch, valid, expected_recovery_nodes
) -> None:
    seen: dict[str, int] = {}

    def spy(terminal_nodes, *, recovery_nodes):
        seen["recovery_nodes"] = len(recovery_nodes)
        seen["terminal_nodes"] = len(terminal_nodes)
        return False, "spy"

    monkeypatch.setattr(recovery, "should_stop_recovery_search_early", spy)

    root = new_root()
    terminal_nodes: list[MCTSNode] = []

    confident, _temperature, attempts = controller_recovery.run_recovery_until_confident(
        initial_state=root.state,
        root=root,
        terminal_nodes=terminal_nodes,
        action_executor=make_executor([SQL_A, SQL_B, SQL_C], valid=valid),
        deadline_monotonic=None,
        starting_temperature=0.55,
    )

    assert confident is False
    assert attempts == 3
    # Every attempt (valid or not) is kept for HITL ...
    assert len(terminal_nodes) == 3
    assert seen["terminal_nodes"] == 3
    # ... but only valid ones are recovery evidence.
    assert seen["recovery_nodes"] == expected_recovery_nodes


# --- whole search (replaces 'full_fifteen_attempt_budget_finished' checks) -------


def run_search_with_invalid_sql(deadline_monotonic):
    return engine.run_mcts_search(
        initial_state=ReasoningState(question=QUESTION, database_schema=""),
        action_executor=make_executor([SQL_A, SQL_B, SQL_C], valid=False),
        number_of_rollouts=12,
        expansion_samples=3,
        max_simulation_steps=10,
        random_seed=7,
        deadline_monotonic=deadline_monotonic,
    )


@pytest.mark.integration
def test_full_fifteen_attempt_budget_fails_open_to_hitl() -> None:
    result = run_search_with_invalid_sql(time.perf_counter() + 600.0)

    # 12 normal rollouts + 3 retained recovery attempts.
    assert len(result.rollout_results) == 12
    assert len(result.terminal_nodes) == 15
    assert not any(
        candidates.is_valid_terminal_node(node) for node in result.terminal_nodes
    )

    # Validation rejected everything, yet three cards reach the reviewer.
    assert [candidate.rank for candidate in result.ranked_candidates] == [1, 2, 3]
    assert {candidate.sql for candidate in result.ranked_candidates} == {
        SQL_A,
        SQL_B,
        SQL_C,
    }
    for candidate in result.ranked_candidates:
        execution = candidate.terminal_node.state.execution_result
        assert execution["hitl_fallback_full_budget"] is True
        assert execution["hitl_fallback_validation_bypassed"] is True


@pytest.mark.integration
def test_without_full_budget_invalid_attempts_stay_hidden() -> None:
    # No deadline -> recovery is skipped -> budget is 12, not 15 -> the
    # validity gate still applies.
    result = run_search_with_invalid_sql(None)

    assert len(result.terminal_nodes) == 12
    assert result.ranked_candidates == []
