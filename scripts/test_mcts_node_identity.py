from __future__ import annotations

from copy import deepcopy

from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState


def chain(depth: int) -> MCTSNode:
    root = MCTSNode(state=ReasoningState(question="q", database_schema="s"))
    node = root
    for _ in range(depth):
        node = node.add_child(state=deepcopy(node.state), action=None)
    return node


def test_nodes_compare_by_identity_not_value():
    leaf = chain(5)  # realistic MCTS depth; equal-valued copies looped forever before
    copy_of_leaf = deepcopy(leaf)  # equal data, different node (as in worker trees)

    # Value equality walked parent/children recursively and raised RecursionError.
    assert leaf not in [copy_of_leaf] * 50
    assert leaf in [copy_of_leaf, leaf]
    assert {leaf, copy_of_leaf}  # hashable by identity
