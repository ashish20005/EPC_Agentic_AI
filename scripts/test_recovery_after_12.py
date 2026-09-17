from __future__ import annotations

import time
from types import SimpleNamespace

import app.alpha_sql.controller as controller
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState


def _make_state() -> ReasoningState:
    return ReasoningState(
        question="test recovery policy",
        database_schema="",
    )


def _make_invalid_terminal(root: MCTSNode) -> MCTSNode:
    state = _make_state()
    state.is_terminal = True
    return MCTSNode(state=state, parent=root)


def test_recovery_only_after_12() -> None:
    """Recovery must not start before all 12 normal MCTS rollouts finish."""

    original_rollout = controller.run_single_rollout
    original_stop = controller.should_stop_complex_search_early
    original_recovery = controller.run_recovery_until_confident
    original_rank = controller.rank_distinct_candidates
    original_fill = controller.fill_with_independent_valid_rollouts

    rollout_counter = {"count": 0}
    recovery_calls: list[int] = []

    def fake_rollout(*, root, terminal_nodes, **kwargs):
        rollout_counter["count"] += 1
        node = _make_invalid_terminal(root)
        terminal_nodes.append(node)
        return node, 0.0

    def never_confident(*args, **kwargs):
        return False, "test-no-confidence"

    def fake_recovery(*args, **kwargs):
        recovery_calls.append(rollout_counter["count"])
        return True, 1.0, 2

    try:
        controller.run_single_rollout = fake_rollout
        controller.should_stop_complex_search_early = never_confident
        controller.run_recovery_until_confident = fake_recovery
        controller.rank_distinct_candidates = lambda nodes: []
        controller.fill_with_independent_valid_rollouts = (
            lambda terminal_nodes, candidates: candidates
        )

        controller.run_mcts_search(
            initial_state=_make_state(),
            number_of_rollouts=12,
            expansion_samples=1,
            initial_checkpoint_rollouts=6,
            deadline_monotonic=time.perf_counter() + 30.0,
        )

        assert rollout_counter["count"] == 12, rollout_counter
        assert recovery_calls == [12], recovery_calls

    finally:
        controller.run_single_rollout = original_rollout
        controller.should_stop_complex_search_early = original_stop
        controller.run_recovery_until_confident = original_recovery
        controller.rank_distinct_candidates = original_rank
        controller.fill_with_independent_valid_rollouts = original_fill


def test_early_confidence_skips_recovery() -> None:
    """Grounded confidence during normal MCTS must avoid recovery entirely."""

    original_rollout = controller.run_single_rollout
    original_stop = controller.should_stop_complex_search_early
    original_recovery = controller.run_recovery_until_confident
    original_rank = controller.rank_distinct_candidates
    original_fill = controller.fill_with_independent_valid_rollouts

    rollout_counter = {"count": 0}
    recovery_calls: list[int] = []

    def fake_rollout(*, root, terminal_nodes, **kwargs):
        rollout_counter["count"] += 1
        node = _make_invalid_terminal(root)
        terminal_nodes.append(node)
        return node, 0.0

    def stop_at_five(terminal_nodes, *, completed_rollouts, requested_rollouts):
        if completed_rollouts >= 5:
            return True, "test-confidence"
        return False, "not-yet"

    def fake_recovery(*args, **kwargs):
        recovery_calls.append(rollout_counter["count"])
        return True, 1.0, 1

    try:
        controller.run_single_rollout = fake_rollout
        controller.should_stop_complex_search_early = stop_at_five
        controller.run_recovery_until_confident = fake_recovery
        controller.rank_distinct_candidates = lambda nodes: []
        controller.fill_with_independent_valid_rollouts = (
            lambda terminal_nodes, candidates: candidates
        )

        controller.run_mcts_search(
            initial_state=_make_state(),
            number_of_rollouts=12,
            expansion_samples=1,
            initial_checkpoint_rollouts=6,
            deadline_monotonic=time.perf_counter() + 30.0,
        )

        assert rollout_counter["count"] == 5, rollout_counter
        assert recovery_calls == [], recovery_calls

    finally:
        controller.run_single_rollout = original_rollout
        controller.should_stop_complex_search_early = original_stop
        controller.run_recovery_until_confident = original_recovery
        controller.rank_distinct_candidates = original_rank
        controller.fill_with_independent_valid_rollouts = original_fill


def test_recovery_hard_stops_after_12_attempts() -> None:
    """Attempt 12 is the hard recovery ceiling; attempt 13 must never run."""

    original_builder = controller.build_recovery_terminal_node
    original_stop = controller.should_stop_recovery_search_early

    build_calls = {"count": 0}

    def fake_builder(*args, **kwargs):
        build_calls["count"] += 1
        # Even failed/empty recovery attempts count toward the hard budget.
        return None

    def never_confident(*args, **kwargs):
        return False, "test-no-confidence"

    try:
        controller.build_recovery_terminal_node = fake_builder
        controller.should_stop_recovery_search_early = never_confident

        root = MCTSNode(state=_make_state())
        terminal_nodes: list[MCTSNode] = []

        confident, _, attempts = controller.run_recovery_until_confident(
            initial_state=_make_state(),
            root=root,
            terminal_nodes=terminal_nodes,
            action_executor=lambda *args, **kwargs: _make_state(),
            deadline_monotonic=time.perf_counter() + 30.0,
            starting_temperature=0.80,
        )

        assert confident is False
        assert controller.MCTS_MAX_RECOVERY_ATTEMPTS == 12
        assert attempts == 12
        assert build_calls["count"] == 12, build_calls

    finally:
        controller.build_recovery_terminal_node = original_builder
        controller.should_stop_recovery_search_early = original_stop


def test_recovery_can_stop_before_12_on_confidence() -> None:
    """Recovery may stop before attempt 12 when grounded confidence is reached."""

    original_builder = controller.build_recovery_terminal_node
    original_stop = controller.should_stop_recovery_search_early

    build_calls = {"count": 0}

    def fake_builder(*args, **kwargs):
        build_calls["count"] += 1
        return None

    def stop_on_fourth_attempt(*args, **kwargs):
        if build_calls["count"] >= 4:
            return True, "test-recovery-confidence"
        return False, "not-yet"

    try:
        controller.build_recovery_terminal_node = fake_builder
        controller.should_stop_recovery_search_early = stop_on_fourth_attempt

        root = MCTSNode(state=_make_state())
        terminal_nodes: list[MCTSNode] = []

        confident, _, attempts = controller.run_recovery_until_confident(
            initial_state=_make_state(),
            root=root,
            terminal_nodes=terminal_nodes,
            action_executor=lambda *args, **kwargs: _make_state(),
            deadline_monotonic=time.perf_counter() + 30.0,
            starting_temperature=0.80,
        )

        assert confident is True
        assert attempts == 4
        assert build_calls["count"] == 4

    finally:
        controller.build_recovery_terminal_node = original_builder
        controller.should_stop_recovery_search_early = original_stop


def test_hitl_receives_top_three_highest_final_reward_candidates() -> None:
    """
    HITL must receive the three DISTINCT valid SQL candidates with the highest
    FINAL reward scores across the accumulated normal + recovery candidates.

    Provisional MCTS average_reward must not decide the top three.
    Occurrence count is used only after final reward as a tie-breaker.
    """

    original_is_valid = controller.is_valid_terminal_node
    original_reward = controller.calculate_terminal_reward

    class FakeState:
        def __init__(self, sql: str):
            self._sql = sql

        def current_sql(self) -> str:
            return self._sql

    def fake_node(sql: str, provisional_reward: float):
        return SimpleNamespace(
            state=FakeState(sql),
            average_reward=provisional_reward,
            visits=1,
        )

    # SELECT 2 deliberately has two occurrences:
    # - occurrence A has a HIGH provisional score but LOWER final reward;
    # - occurrence B has a LOW provisional score but HIGHEST final reward.
    #
    # This proves the controller chooses the representative and the top three
    # using FINAL reward, not provisional MCTS reward.
    select_1 = fake_node("SELECT 1", 0.99)
    select_2_a = fake_node("SELECT 2", 0.98)
    select_2_b = fake_node("SELECT 2", 0.20)
    select_3 = fake_node("SELECT 3", 0.95)
    select_4 = fake_node("SELECT 4", 0.10)

    nodes = [
        select_1,
        select_2_a,
        select_2_b,
        select_3,
        select_4,
    ]

    final_rewards_by_node_id = {
        id(select_1): 0.71,
        id(select_2_a): 0.80,
        id(select_2_b): 0.98,
        id(select_3): 0.90,
        id(select_4): 0.95,
    }

    try:
        controller.is_valid_terminal_node = lambda node: True
        controller.calculate_terminal_reward = (
            lambda *, node, terminal_nodes: final_rewards_by_node_id[id(node)]
        )

        ranked = controller.rank_distinct_candidates(nodes)
        ranked = controller.fill_with_independent_valid_rollouts(
            terminal_nodes=nodes,
            candidates=ranked,
        )

        assert len(ranked) == 3

        # Highest FINAL rewards are 0.98, 0.95, 0.90.
        assert [candidate.sql for candidate in ranked] == [
            "SELECT 2",
            "SELECT 4",
            "SELECT 3",
        ]

        assert [round(candidate.reward, 2) for candidate in ranked] == [
            0.98,
            0.95,
            0.90,
        ]

        # The repeated SELECT 2 group should use the 0.98 final-reward node,
        # despite that node having the lower provisional average_reward.
        assert ranked[0].terminal_node is select_2_b
        assert ranked[0].occurrence_count == 2
        assert [candidate.rank for candidate in ranked] == [1, 2, 3]

    finally:
        controller.is_valid_terminal_node = original_is_valid
        controller.calculate_terminal_reward = original_reward


def test_no_deadline_does_not_start_recovery() -> None:
    """A direct controller call without a deadline must not start recovery."""

    original_rollout = controller.run_single_rollout
    original_stop = controller.should_stop_complex_search_early
    original_recovery = controller.run_recovery_until_confident
    original_rank = controller.rank_distinct_candidates
    original_fill = controller.fill_with_independent_valid_rollouts

    rollout_counter = {"count": 0}
    recovery_calls: list[int] = []

    def fake_rollout(*, root, terminal_nodes, **kwargs):
        rollout_counter["count"] += 1
        node = _make_invalid_terminal(root)
        terminal_nodes.append(node)
        return node, 0.0

    def fake_recovery(*args, **kwargs):
        recovery_calls.append(rollout_counter["count"])
        return False, 1.0, 12

    try:
        controller.run_single_rollout = fake_rollout
        controller.should_stop_complex_search_early = (
            lambda *args, **kwargs: (False, "test-no-confidence")
        )
        controller.run_recovery_until_confident = fake_recovery
        controller.rank_distinct_candidates = lambda nodes: []
        controller.fill_with_independent_valid_rollouts = (
            lambda terminal_nodes, candidates: candidates
        )

        controller.run_mcts_search(
            initial_state=_make_state(),
            number_of_rollouts=12,
            expansion_samples=1,
            initial_checkpoint_rollouts=6,
            deadline_monotonic=None,
        )

        assert rollout_counter["count"] == 12, rollout_counter
        assert recovery_calls == [], recovery_calls

    finally:
        controller.run_single_rollout = original_rollout
        controller.should_stop_complex_search_early = original_stop
        controller.run_recovery_until_confident = original_recovery
        controller.rank_distinct_candidates = original_rank
        controller.fill_with_independent_valid_rollouts = original_fill


def main() -> None:
    print("=" * 72)
    print("RECOVERY AFTER ROLLOUT 12 + HITL TOP-3 FINAL REWARD TEST")
    print("=" * 72)

    tests = [
        (
            "recovery starts only after 12 normal rollouts",
            test_recovery_only_after_12,
        ),
        (
            "early confidence skips recovery",
            test_early_confidence_skips_recovery,
        ),
        (
            "recovery hard-stops after attempt 12",
            test_recovery_hard_stops_after_12_attempts,
        ),
        (
            "recovery can stop before 12 on confidence",
            test_recovery_can_stop_before_12_on_confidence,
        ),
        (
            "HITL receives top 3 highest FINAL reward candidates",
            test_hitl_receives_top_three_highest_final_reward_candidates,
        ),
        (
            "no deadline does not start recovery",
            test_no_deadline_does_not_start_recovery,
        ),
    ]

    failed = False

    for name, test_function in tests:
        try:
            test_function()
            print(f"{name}: PASS")
        except Exception as error:
            failed = True
            print(f"{name}: FAIL")
            print(f"  {type(error).__name__}: {error}")

    print("=" * 72)
    print("FINAL RESULT:", "FAIL" if failed else "PASS")
    print("=" * 72)

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
