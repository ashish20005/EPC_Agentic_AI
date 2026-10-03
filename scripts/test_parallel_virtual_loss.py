import random

import app.alpha_sql.controller as controller
from app.alpha_sql.actions import ActionType
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState
from scripts.test_mcts_controller import fake_controller_executor


QUESTION = "Show all active projects ordered by approved budget."


def _root() -> MCTSNode:
    return MCTSNode(state=ReasoningState(question=QUESTION, database_schema=""))


def test_first_round_workers_expand_different_actions():
    plans = controller.plan_parallel_round(
        _root(),
        worker_count=3,
        samples_per_action=1,
        random_generator=random.Random(1),
    )
    actions = [plan.action for plan in plans]
    assert actions[0] == ActionType.SQL_GENERATION
    assert len(set(actions)) == 3, actions
    assert all(plan.path == () for plan in plans)


def test_virtual_loss_sends_workers_down_different_branches():
    root = _root()
    for action in (
        ActionType.QUESTION_REPHRASING,
        ActionType.SCHEMA_SELECTION,
        ActionType.COLUMN_VALUE_IDENTIFICATION,
        ActionType.COLUMN_FUNCTION_IDENTIFICATION,
        ActionType.SQL_GENERATION,
    ):
        child = root.add_child(state=root.state, action=action)
        child.visits = 1
        child.total_reward = 0.8
    root.visits = 5

    # Every root action already has its sample, so workers must descend.
    for seed in range(20):
        plans = controller.plan_parallel_round(
            root,
            worker_count=3,
            samples_per_action=1,
            random_generator=random.Random(seed),
        )
        first_steps = [plan.path[0] for plan in plans]
        assert len(set(first_steps)) == 3, (seed, first_steps)


def test_open_actions_are_assigned_before_descending():
    root = _root()
    for action, reward in (
        (ActionType.QUESTION_REPHRASING, 0.1),
        (ActionType.SQL_GENERATION, 0.9),
    ):
        child = root.add_child(state=root.state, action=action)
        child.visits = 1
        child.total_reward = reward
    root.visits = 2

    plans = controller.plan_parallel_round(
        root,
        worker_count=1,
        samples_per_action=1,
        random_generator=random.Random(0),
    )
    assert plans[0].path == ()
    assert plans[0].action in {
        ActionType.SCHEMA_SELECTION,
        ActionType.COLUMN_VALUE_IDENTIFICATION,
        ActionType.COLUMN_FUNCTION_IDENTIFICATION,
    }


def test_first_worker_still_follows_the_best_branch():
    root = _root()
    best_index = None
    for action in (
        ActionType.QUESTION_REPHRASING,
        ActionType.SCHEMA_SELECTION,
        ActionType.COLUMN_VALUE_IDENTIFICATION,
        ActionType.COLUMN_FUNCTION_IDENTIFICATION,
        ActionType.SQL_GENERATION,
    ):
        child = root.add_child(state=root.state, action=action)
        child.visits = 4
        child.total_reward = 4 * (0.95 if action == ActionType.SCHEMA_SELECTION else 0.2)
        if action == ActionType.SCHEMA_SELECTION:
            best_index = len(root.children) - 1
    root.visits = 20

    plans = controller.plan_parallel_round(
        root,
        worker_count=3,
        samples_per_action=1,
        random_generator=random.Random(0),
    )
    # A clearly better branch keeps attracting workers (one virtual loss does
    # not outweigh 0.95 vs 0.2), but they split one level down: no two workers
    # get the same (path, action).
    assert plans[0].path[0] == best_index
    assert len({(plan.path, plan.action) for plan in plans}) == 3


def test_full_search_first_round_rollouts_take_different_paths():
    result = controller.run_mcts_search(
        initial_state=ReasoningState(question=QUESTION, database_schema=""),
        action_executor=fake_controller_executor,
        number_of_rollouts=12,
        expansion_samples=1,
        random_seed=7,
    )
    paths = {
        item.rollout_number: tuple(
            action.value for action in item.terminal_node.get_path_actions()
        )
        for item in result.rollout_results
    }
    first_round = [paths[1], paths[2], paths[3]]
    assert first_round[0][0] == "A5", first_round
    assert len({path[0] for path in first_round}) == 3, first_round
    for round_start in (4, 7, 10):
        if round_start in paths:
            round_paths = [paths[n] for n in range(round_start, round_start + 3) if n in paths]
            assert len(set(round_paths)) == len(round_paths), round_paths
