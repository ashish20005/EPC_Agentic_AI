"""
Characterization tests for ``build_recovery_terminal_node`` (search/recovery.py).

Pass 2 (plan step 4.10) split the function into guidance / action-step / HITL
helpers. The suite only drove the happy path and the invalid-result HITL path,
so these tests pin the remaining branches through the PUBLIC function: the
exact guidance text (strategy rotation, last-three previous SQL), the A6 step
taken only after an execution error, a non-deadline failure at each step
(returns None and logs) and the deadline re-raise at each step. They use only
the public function, so the same file passes on the pre-split code.
"""

from __future__ import annotations

import logging
from copy import deepcopy

import pytest

from app.alpha_sql.actions import ActionType
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.search import recovery
from app.alpha_sql.state import ReasoningState
from app.llm.errors import LLMDeadlineExceeded

pytestmark = pytest.mark.unit

LOGGER = "app.alpha_sql.search.recovery"
SQL = "SELECT project_name FROM projects"

GUIDANCE_HEAD = (
    "RECOVERY MODE. Answer the ORIGINAL USER QUESTION exactly. "
    "Generate a real grounded SQLite candidate using only the live schema "
    "and retrieved database values. Preserve every explicitly requested "
    "output, filter, relationship, aggregation, date meaning, ordering "
    "direction and LIMIT requirement. Do not add dummy CTEs, marker "
    "columns, placeholder predicates, unrelated joins or structure-only "
    "wrappers.\n\nRECOVERY STRATEGY:\n"
)
STRATEGIES = [
    "Preserve the exact requested output fields and filters. Prefer the "
    "minimum schema-declared join path needed to answer the question.",
    "If another correct SQL formulation exists, vary only legitimate SQL "
    "structure while preserving the exact database answer.",
    "Re-check column ownership, join keys and grounded literal values. "
    "Do not invent a value, table, column, ordering clause or extra join.",
    "For aggregate/ranking questions, preserve the exact grouping, "
    "aggregate, ordering direction and LIMIT semantics.",
]
PREVIOUS_TAIL = (
    "\n\nA repeated SQL is allowed when it is genuinely the best answer; "
    "repeated high-quality validated evidence can itself establish confidence."
)


def _valid_result(sql: str) -> dict:
    return {
        "success": True,
        "message": "Query executed successfully.",
        "sql": sql,
        "columns": ["project_name"],
        "rows": [{"project_name": "Project Alpha"}],
        "row_count": 1,
        "semantic_success": True,
        "semantic_errors": [],
        "semantic_warnings": [],
        "semantic_quality_score": 1.0,
        "value_grounding_success": True,
        "value_grounding_errors": [],
    }


def _executor(calls, *, fail_at=None, error=ValueError("boom"), execution_error=None):
    """Fake A5/A6/A7 executor that records (action, temperature, last guidance)."""

    def execute(state, action, temperature):
        calls.append((action, temperature, state.reasoning_history[-1].output))
        if action == fail_at:
            raise error
        child = deepcopy(state)
        if action == ActionType.SQL_GENERATION:
            child.generated_sql = SQL
            child.execution_result = _valid_result(SQL)
            child.execution_error = execution_error
        elif action == ActionType.SQL_REVISION:
            child.revised_sql = SQL
            child.execution_error = None
        else:
            child.is_terminal = True
        child.add_reasoning_step(action=action, action_name="step", output=SQL)
        return child

    return execute


def _build(executor, *, existing=(), attempt=0):
    root = MCTSNode(state=ReasoningState(question="Which projects?", database_schema=""))
    node = recovery.build_recovery_terminal_node(
        initial_state=root.state,
        root=root,
        action_executor=executor,
        temperature=0.55,
        existing_sql_queries=list(existing),
        recovery_attempt=attempt,
    )
    return root, node


@pytest.mark.parametrize("attempt", [0, 1, 2, 3, 4, 7])
def test_guidance_rotates_strategy_without_previous_sql(attempt):
    calls: list = []
    root, node = _build(_executor(calls), attempt=attempt)

    assert calls[0] == (
        ActionType.SQL_GENERATION,
        0.55,
        GUIDANCE_HEAD + STRATEGIES[attempt % 4],
    )
    assert root.state.reasoning_history == []
    assert [a.value for a in node.get_path_actions()] == [
        ActionType.QUESTION_REPHRASING.value,
        ActionType.SQL_GENERATION.value,
        ActionType.TERMINATION.value,
    ]
    assert node.state.execution_result.get("hitl_fallback_eligible") is None


def test_guidance_lists_only_last_three_previous_sql():
    calls: list = []
    _build(_executor(calls), existing=["s1", "s2", "s3", "s4"], attempt=1)

    assert calls[0][2] == (
        GUIDANCE_HEAD
        + STRATEGIES[1]
        + "\n\nPREVIOUS VALID SQL CANDIDATES:\ns2\n\ns3\n\ns4"
        + PREVIOUS_TAIL
    )


def test_previous_sql_of_empty_strings_is_omitted():
    calls: list = []
    _build(_executor(calls), existing=[""], attempt=0)

    assert calls[0][2] == GUIDANCE_HEAD + STRATEGIES[0]


def test_execution_error_runs_revision_before_termination():
    calls: list = []
    _root, node = _build(_executor(calls, execution_error="no such column: x"))

    assert [(action, temperature) for action, temperature, _ in calls] == [
        (ActionType.SQL_GENERATION, 0.55),
        (ActionType.SQL_REVISION, 0.0),
        (ActionType.TERMINATION, 0.0),
    ]
    assert [a.value for a in node.get_path_actions()] == [
        ActionType.QUESTION_REPHRASING.value,
        ActionType.SQL_GENERATION.value,
        ActionType.SQL_REVISION.value,
        ActionType.TERMINATION.value,
    ]


@pytest.mark.parametrize(
    ("fail_at", "label", "execution_error"),
    [
        (ActionType.SQL_GENERATION, "generation_error", None),
        (ActionType.SQL_REVISION, "revision_error", "bad sql"),
        (ActionType.TERMINATION, "termination_error", None),
    ],
)
def test_step_failure_abandons_attempt_and_logs(caplog, fail_at, label, execution_error):
    calls: list = []
    with caplog.at_level(logging.INFO, logger=LOGGER):
        _root, node = _build(
            _executor(calls, fail_at=fail_at, execution_error=execution_error),
            attempt=2,
        )

    assert node is None
    assert calls[-1][0] == fail_at
    assert [r.getMessage() for r in caplog.records if r.name == LOGGER] == [
        f"[AlphaSQL recovery] attempt=3 | {label}=boom"
    ]


@pytest.mark.parametrize(
    ("fail_at", "execution_error"),
    [
        (ActionType.SQL_GENERATION, None),
        (ActionType.SQL_REVISION, "bad sql"),
        (ActionType.TERMINATION, None),
    ],
)
def test_deadline_is_reraised_at_every_step(caplog, fail_at, execution_error):
    calls: list = []
    with caplog.at_level(logging.INFO, logger=LOGGER):
        with pytest.raises(LLMDeadlineExceeded, match="^late$"):
            _build(
                _executor(
                    calls,
                    fail_at=fail_at,
                    error=LLMDeadlineExceeded("late"),
                    execution_error=execution_error,
                )
            )

    assert calls[-1][0] == fail_at
    assert [r for r in caplog.records if r.name == LOGGER] == []


def test_invalid_result_without_dict_execution_is_kept_unflagged(caplog):
    """A non-dict execution result is retained for HITL without flags."""

    def execute(state, action, temperature):
        child = deepcopy(state)
        child.generated_sql = SQL
        child.execution_result = None
        child.is_terminal = action == ActionType.TERMINATION
        return child

    with caplog.at_level(logging.INFO, logger=LOGGER):
        _root, node = _build(execute, attempt=0)

    assert node is not None
    assert node.state.execution_result is None
    assert [r.getMessage() for r in caplog.records if r.name == LOGGER] == [
        "[AlphaSQL recovery] attempt=1 | rejected=invalid | retained_for_hitl_fallback=True"
    ]
