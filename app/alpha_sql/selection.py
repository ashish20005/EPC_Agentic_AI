import math
import random

from app.alpha_sql.node import MCTSNode


DEFAULT_EXPLORATION_CONSTANT = math.sqrt(2)
DEFAULT_EXPANSION_SAMPLES = 3


def calculate_uct_score(
    parent: MCTSNode,
    child: MCTSNode,
    exploration_constant: float = DEFAULT_EXPLORATION_CONSTANT,
) -> float:
    """
    Calculate the UCT score for one child node.
    """

    if child.visits == 0:
        return float("inf")

    if parent.visits == 0:
        return float("inf")

    exploitation = (
        child.total_reward / child.visits
    )

    exploration = (
        exploration_constant
        * math.sqrt(
            math.log(parent.visits)
            / child.visits
        )
    )

    return exploitation + exploration


def select_best_child(
    node: MCTSNode,
    exploration_constant: float = DEFAULT_EXPLORATION_CONSTANT,
) -> MCTSNode:
    """
    Select the child node with the highest UCT score.
    """

    if not node.children:
        raise ValueError(
            "Cannot select from a node with no children."
        )

    scored_children = [
        (
            child,
            calculate_uct_score(
                parent=node,
                child=child,
                exploration_constant=(
                    exploration_constant
                ),
            ),
        )
        for child in node.children
    ]

    highest_score = max(
        score
        for _, score in scored_children
    )

    best_children = [
        child
        for child, score in scored_children
        if score == highest_score
    ]

    return random.choice(best_children)


def select_node_for_expansion(
    root: MCTSNode,
    exploration_constant: float = DEFAULT_EXPLORATION_CONSTANT,
    samples_per_action: int = DEFAULT_EXPANSION_SAMPLES,
) -> MCTSNode:
    """
    Traverse the tree until reaching a node that:

    - is terminal,
    - still requires expansion samples, or
    - has no children.

    Fully sampled nodes are traversed using UCT.
    """

    current_node = root

    while True:
        if current_node.is_terminal:
            return current_node

        actions_needing_samples = (
            current_node.get_actions_needing_samples(
                samples_per_action
            )
        )

        if actions_needing_samples:
            return current_node

        if not current_node.children:
            return current_node

        current_node = select_best_child(
            node=current_node,
            exploration_constant=(
                exploration_constant
            ),
        )