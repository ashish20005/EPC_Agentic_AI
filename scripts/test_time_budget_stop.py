from __future__ import annotations

import threading
import time

import app.alpha_sql.controller as controller
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState
from app.llm.client import LLMDeadlineExceeded


def _make_state() -> ReasoningState:
    return ReasoningState(
        question="test time budget policy",
        database_schema="",
    )


class _Patched:
    """Swap controller functions for one test and restore them afterwards."""

    # The real recovery function, for tests that exercise it end to end.
    originals_holder = {
        "run_recovery_until_confident": controller.run_recovery_until_confident,
    }

    NAMES = (
        "run_single_rollout",
        "should_stop_complex_search_early",
        "run_recovery_until_confident",
        "rank_distinct_candidates",
        "fill_with_independent_valid_rollouts",
        "rank_full_budget_hitl_candidates",
        "_high_quality_confidence_node",
    )

    def __init__(self, **replacements):
        self.replacements = replacements
        self.originals = {}

    def __enter__(self):
        for name in self.NAMES:
            self.originals[name] = getattr(controller, name)
        controller.should_stop_complex_search_early = (
            lambda *args, **kwargs: (False, "test-no-confidence")
        )
        controller.rank_distinct_candidates = lambda nodes: []
        controller.fill_with_independent_valid_rollouts = (
            lambda terminal_nodes, candidates: candidates
        )
        for name, value in self.replacements.items():
            setattr(controller, name, value)
        return self

    def __exit__(self, *exc):
        for name, value in self.originals.items():
            setattr(controller, name, value)
        return False


def _counting_rollout(counter, *, fail_at: int | None = None):
    lock = threading.Lock()

    def fake_rollout(*, root, terminal_nodes, **kwargs):
        with lock:
            counter["count"] += 1
            number = counter["count"]
        if fail_at is not None and number == fail_at:
            raise LLMDeadlineExceeded("test hard deadline")
        state = _make_state()
        state.is_terminal = True
        node = MCTSNode(state=state, parent=root)
        terminal_nodes.append(node)
        return node, 0.0

    return fake_rollout


def test_time_budget_stop_after_six_skips_recovery() -> None:
    counter = {"count": 0}
    recovery_calls: list[int] = []

    with _Patched(
        run_single_rollout=_counting_rollout(counter),
        run_recovery_until_confident=(
            lambda *a, **k: recovery_calls.append(1) or (True, 0.55, 3)
        ),
        _high_quality_confidence_node=lambda node: 1.0,
    ):
        result = controller.run_mcts_search(
            initial_state=_make_state(),
            number_of_rollouts=12,
            expansion_samples=1,
            # 60s left: already inside the 105s window.
            deadline_monotonic=time.perf_counter() + 60.0,
        )

    assert counter["count"] == 6, counter
    assert len(result.rollout_results) == 6
    assert recovery_calls == []


def test_no_time_budget_stop_without_high_quality_candidate() -> None:
    counter = {"count": 0}
    recovery_calls: list[int] = []

    with _Patched(
        run_single_rollout=_counting_rollout(counter),
        run_recovery_until_confident=(
            lambda *a, **k: recovery_calls.append(1) or (True, 0.55, 3)
        ),
        _high_quality_confidence_node=lambda node: None,
    ):
        controller.run_mcts_search(
            initial_state=_make_state(),
            number_of_rollouts=12,
            expansion_samples=1,
            deadline_monotonic=time.perf_counter() + 60.0,
        )

    assert counter["count"] == 12, counter
    assert recovery_calls == [1]


def test_no_time_budget_stop_with_plenty_of_time() -> None:
    counter = {"count": 0}

    with _Patched(
        run_single_rollout=_counting_rollout(counter),
        run_recovery_until_confident=lambda *a, **k: (True, 0.55, 3),
        _high_quality_confidence_node=lambda node: 1.0,
    ):
        controller.run_mcts_search(
            initial_state=_make_state(),
            number_of_rollouts=12,
            expansion_samples=1,
            deadline_monotonic=time.perf_counter() + 200.0,
        )

    assert counter["count"] == 12, counter


def test_hard_deadline_returns_top_three_instead_of_error() -> None:
    counter = {"count": 0}
    recovery_calls: list[int] = []
    fallback_calls: list[dict] = []
    fake_candidates = [object(), object(), object()]

    def fake_fallback(terminal_nodes, **kwargs):
        fallback_calls.append(kwargs)
        return fake_candidates

    with _Patched(
        # Rollout 7 hits the hard deadline mid-round.
        run_single_rollout=_counting_rollout(counter, fail_at=7),
        run_recovery_until_confident=(
            lambda *a, **k: recovery_calls.append(1) or (True, 0.55, 3)
        ),
        rank_full_budget_hitl_candidates=fake_fallback,
        _high_quality_confidence_node=lambda node: None,
    ):
        result = controller.run_mcts_search(
            initial_state=_make_state(),
            number_of_rollouts=12,
            expansion_samples=1,
            deadline_monotonic=time.perf_counter() + 200.0,
        )

    assert result.ranked_candidates == fake_candidates
    assert len(fallback_calls) == 1
    assert fallback_calls[0]["full_budget"] is False
    # R8 and R9 finished in the same round, R7 was cut off.
    assert len(result.rollout_results) == 8
    assert recovery_calls == []


def test_hard_deadline_with_no_sql_still_raises_timeout() -> None:
    counter = {"count": 0}

    with _Patched(
        run_single_rollout=_counting_rollout(counter, fail_at=1),
        rank_full_budget_hitl_candidates=lambda terminal_nodes, **k: [],
        _high_quality_confidence_node=lambda node: None,
    ):
        try:
            controller.run_mcts_search(
                initial_state=_make_state(),
                number_of_rollouts=12,
                expansion_samples=1,
                deadline_monotonic=time.perf_counter() + 200.0,
            )
        except controller.MCTSSearchDeadlineExceeded:
            pass
        else:
            raise AssertionError(
                "No SQL before the deadline must keep the timeout error."
            )


def _sql_terminal(sql: str) -> MCTSNode:
    state = _make_state()
    state.generated_sql = sql
    state.is_terminal = True
    return MCTSNode(state=state)


def _recovery_worker_hitting_deadline_on(attempt_to_fail: int):
    def fake_worker(*, attempt_number, **kwargs):
        if attempt_number == attempt_to_fail:
            raise LLMDeadlineExceeded("test hard deadline in recovery")
        return controller._ParallelRecoveryWorkerResult(
            attempt_number=attempt_number,
            terminal_node=_sql_terminal(f"SELECT {attempt_number}"),
            elapsed_seconds=0.0,
        )

    return fake_worker


def test_recovery_deadline_keeps_finished_attempts() -> None:
    original_worker = controller._run_parallel_recovery_worker
    controller._run_parallel_recovery_worker = (
        _recovery_worker_hitting_deadline_on(2)
    )
    terminal_nodes: list[MCTSNode] = []
    try:
        controller.run_recovery_until_confident(
            initial_state=_make_state(),
            root=MCTSNode(state=_make_state()),
            terminal_nodes=terminal_nodes,
            action_executor=lambda *args, **kwargs: _make_state(),
            deadline_monotonic=time.perf_counter() + 30.0,
            starting_temperature=0.55,
        )
    except LLMDeadlineExceeded:
        pass
    else:
        raise AssertionError("The recovery deadline must still be reported.")
    finally:
        controller._run_parallel_recovery_worker = original_worker

    kept = sorted(node.state.current_sql() for node in terminal_nodes)
    assert kept == ["SELECT 1", "SELECT 3"], kept


def test_recovery_deadline_sends_rollouts_and_finished_recovery_to_hitl() -> None:
    counter = {"count": 0}
    fallback_calls: list[tuple[int, dict]] = []
    original_worker = controller._run_parallel_recovery_worker

    def fake_fallback(terminal_nodes, **kwargs):
        fallback_calls.append((len(terminal_nodes), kwargs))
        return [object(), object(), object()]

    controller._run_parallel_recovery_worker = (
        _recovery_worker_hitting_deadline_on(3)
    )
    try:
        with _Patched(
            run_single_rollout=_counting_rollout(counter),
            rank_full_budget_hitl_candidates=fake_fallback,
            _high_quality_confidence_node=lambda node: None,
        ):
            controller.run_recovery_until_confident = (
                _Patched.originals_holder["run_recovery_until_confident"]
            )
            result = controller.run_mcts_search(
                initial_state=_make_state(),
                number_of_rollouts=12,
                expansion_samples=1,
                deadline_monotonic=time.perf_counter() + 200.0,
            )
    finally:
        controller._run_parallel_recovery_worker = original_worker

    assert len(result.ranked_candidates) == 3
    assert len(fallback_calls) == 1
    # 12 MCTS rollouts + recovery attempts 1 and 2 (attempt 3 was cut off).
    assert fallback_calls[0][0] == 14, fallback_calls
    assert fallback_calls[0][1]["full_budget"] is False


def test_deadline_hitl_shows_three_highest_scores() -> None:
    scores = {"SELECT 1": 0.2, "SELECT 2": 0.9, "SELECT 3": 0.5, "SELECT 4": 0.7}
    nodes = [_sql_terminal(sql) for sql in scores]
    original_reward = controller.calculate_terminal_reward
    controller.calculate_terminal_reward = (
        lambda node, terminal_nodes: scores[node.state.current_sql()]
    )
    try:
        ranked = controller.rank_full_budget_hitl_candidates(
            nodes,
            full_budget=False,
        )
    finally:
        controller.calculate_terminal_reward = original_reward

    assert [candidate.sql for candidate in ranked] == [
        "SELECT 2",
        "SELECT 4",
        "SELECT 3",
    ]
    assert [candidate.reward for candidate in ranked] == [0.9, 0.7, 0.5]
