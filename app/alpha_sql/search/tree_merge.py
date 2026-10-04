"""Tree snapshot/delta merge for round-synchronous parallel MCTS: merges each
worker's new visits, rewards and children into the global tree. Used by ``search.engine``.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from app.alpha_sql.expansion import (
    create_state_fingerprint,
)
from app.alpha_sql.node import (
    MCTSNode,
)


def _parallel_node_key(node: MCTSNode) -> tuple[Any, ...]:
    """Stable child identity used when merging worker-tree deltas."""

    return (
        node.action.value if node.action is not None else "ROOT",
        create_state_fingerprint(node.state),
    )


def _find_matching_child(
    parent: MCTSNode,
    source_child: MCTSNode,
) -> MCTSNode | None:
    key = _parallel_node_key(source_child)
    for child in parent.children:
        if _parallel_node_key(child) == key:
            return child
    return None


def _find_baseline_child(
    baseline_parent: MCTSNode | None,
    source_child: MCTSNode,
) -> MCTSNode | None:
    if baseline_parent is None:
        return None
    key = _parallel_node_key(source_child)
    for child in baseline_parent.children:
        if _parallel_node_key(child) == key:
            return child
    return None


def _clone_worker_subtree(
    source: MCTSNode,
    parent: MCTSNode,
) -> MCTSNode:
    """Clone a worker-only subtree without copying its old parent graph."""

    cloned = MCTSNode(
        state=deepcopy(source.state),
        parent=parent,
        action=source.action,
    )
    cloned.visits = source.visits
    cloned.total_reward = source.total_reward
    for child in source.children:
        cloned.children.append(_clone_worker_subtree(child, cloned))
    return cloned


def _merge_worker_tree_delta(
    global_node: MCTSNode,
    baseline_node: MCTSNode | None,
    worker_node: MCTSNode,
) -> None:
    """Merge only one worker's NEW visits/reward/children into global tree.

    Each worker begins from the same frozen baseline tree. Subtracting baseline
    Q/N statistics prevents previous-round evidence from being counted again.
    """

    baseline_visits = baseline_node.visits if baseline_node is not None else 0
    baseline_reward = baseline_node.total_reward if baseline_node is not None else 0.0
    visit_delta = max(0, worker_node.visits - baseline_visits)
    reward_delta = worker_node.total_reward - baseline_reward

    if visit_delta:
        global_node.visits += visit_delta
        global_node.total_reward += reward_delta

    for worker_child in worker_node.children:
        baseline_child = _find_baseline_child(
            baseline_node,
            worker_child,
        )
        global_child = _find_matching_child(
            global_node,
            worker_child,
        )

        if global_child is None:
            if baseline_child is not None:
                # This should be rare: the global tree is expected to contain
                # every baseline child. Re-create it defensively, then merge.
                global_child = _clone_worker_subtree(
                    baseline_child,
                    global_node,
                )
                global_node.children.append(global_child)
                _merge_worker_tree_delta(
                    global_child,
                    baseline_child,
                    worker_child,
                )
            else:
                global_node.children.append(
                    _clone_worker_subtree(
                        worker_child,
                        global_node,
                    )
                )
            continue

        _merge_worker_tree_delta(
            global_child,
            baseline_child,
            worker_child,
        )
