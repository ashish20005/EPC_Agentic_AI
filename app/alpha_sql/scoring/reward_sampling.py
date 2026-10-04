"""Alpha-SQL paper reward-sampling settings and the SQL-producing (A5/A6) trajectory lookup.

Used by ``scoring.reward_cache`` (cache key) and ``research.paper_reward`` (offline sampling).
"""

from __future__ import annotations

from collections.abc import Callable

from app.alpha_sql.actions import ActionType
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.state import ReasoningState


# ============================================================
# Alpha-SQL paper reward settings
# ============================================================
#
# Original paper:
#   N_reward = 5
#   T_reward = 1.0
#
# The paper states that, at the terminal node, the action
# (A5 or A6) that produced the final SQL is identified and
# that SQL-producing action is sampled N_reward times using
# T_reward. The sampled SQL execution results are compared
# with the terminal SQL execution result.
# ============================================================

DEFAULT_REWARD_SAMPLES = 5
DEFAULT_REWARD_TEMPERATURE = 1.0

# Keep paper-style offline sampling single-flight on a local GPU.
# Production ranking does not call paper sampling at all.
DEFAULT_REWARD_MAX_WORKERS = 1

# The paper filters invalid sampled SQL queries. With a small
# local model, an occasional malformed sample is possible.
# We allow a limited number of extra attempts to obtain the
# requested five valid samples.
DEFAULT_MAX_REWARD_SAMPLE_ATTEMPTS = DEFAULT_REWARD_SAMPLES

ActionExecutor = Callable[
    [ReasoningState, ActionType, float],
    ReasoningState,
]


# ============================================================
# Find the SQL-producing action from the MCTS trajectory
# ============================================================


def find_sql_producing_node(
    terminal_node: MCTSNode,
) -> MCTSNode | None:
    """
    Walk backward from A7 and find the node whose incoming
    action produced the final SQL.

    According to Alpha-SQL, the final SQL-producing action is
    either:

        A5 - SQL Generation
        A6 - SQL Revision

    For a path:
        A3 -> A2 -> A5 -> A7

    this returns the A5 node.

    For a path:
        A2 -> A5 -> A6 -> A7

    this returns the A6 node.
    """

    current: MCTSNode | None = terminal_node

    while current is not None:
        action = getattr(
            current,
            "action",
            None,
        )

        if action in {
            ActionType.SQL_GENERATION,
            ActionType.SQL_REVISION,
        }:
            return current

        current = getattr(
            current,
            "parent",
            None,
        )

    return None


def get_reward_sampling_source(
    terminal_node: MCTSNode,
) -> (
    tuple[
        ReasoningState,
        ActionType,
    ]
    | None
):
    """
    Return:

        state immediately BEFORE the SQL-producing action,
        SQL-producing action (A5 or A6)

    This lets reward sampling re-run the SAME action from the
    SAME reasoning context, which is closer to Algorithm 1
    than issuing unrelated generic Text-to-SQL prompts.
    """

    producing_node = find_sql_producing_node(terminal_node)

    if producing_node is None:
        return None

    parent = getattr(
        producing_node,
        "parent",
        None,
    )

    if parent is None:
        return None

    action = getattr(
        producing_node,
        "action",
        None,
    )

    if action not in {
        ActionType.SQL_GENERATION,
        ActionType.SQL_REVISION,
    }:
        return None

    return (
        parent.state,
        action,
    )


# ============================================================
# Paper-style reward sampling
# ============================================================
