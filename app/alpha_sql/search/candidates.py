"""Result types (RolloutResult, RankedCandidate, MCTSResult) and SQL / terminal-node
validity helpers (normalize_sql, is_valid_terminal_node, ...) for the MCTS search.
Used by ranking, early_stop, recovery and engine; MCTSResult is used by the API services.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.alpha_sql.node import (
    MCTSNode,
)
from app.alpha_sql.scoring.terminal_reward import (
    calculate_terminal_reward,
)
from app.common.sql_text import (
    remove_sql_comments,
)


@dataclass
class RolloutResult:
    """
    Stores the output of one MCTS rollout.
    """

    rollout_number: int
    terminal_node: MCTSNode
    provisional_reward: float

    @property
    def sql(self) -> str:
        """
        Return the terminal SQL query.
        """

        return self.terminal_node.state.current_sql() or ""

    @property
    def execution_result(self) -> Any:
        """
        Return the SQL execution result.
        """

        return self.terminal_node.state.execution_result

    @property
    def execution_error(self) -> str | None:
        """
        Return the SQL execution error.
        """

        return self.terminal_node.state.execution_error

    @property
    def path(self) -> list[str]:
        """
        Return the action path used by the rollout.
        """

        return [action.value for action in self.terminal_node.get_path_actions()]


@dataclass
class RankedCandidate:
    """
    Stores one ranked SQL candidate.
    """

    rank: int
    sql: str
    reward: float
    terminal_node: MCTSNode
    occurrence_count: int

    @property
    def execution_result(self) -> Any:
        return self.terminal_node.state.execution_result

    @property
    def execution_error(self) -> str | None:
        return self.terminal_node.state.execution_error

    @property
    def path(self) -> list[str]:
        return [action.value for action in self.terminal_node.get_path_actions()]


@dataclass
class MCTSResult:
    """
    Stores the complete result of the MCTS search.
    """

    root: MCTSNode
    rollout_results: list[RolloutResult]
    terminal_nodes: list[MCTSNode]
    ranked_candidates: list[RankedCandidate]


def get_single_table_reference(
    sql: str,
) -> tuple[str, str | None] | None:
    """
    Return (table_name, alias) when SQL uses exactly one
    base table and contains no JOIN.

    Qualifier removal is intentionally restricted to
    single-table queries. In JOIN queries, qualifiers can
    be semantically important.
    """

    cleaned = remove_sql_comments(sql)

    if re.search(
        r"\bjoin\b",
        cleaned,
        flags=re.IGNORECASE,
    ):
        return None

    from_match = re.search(
        (
            r"\bfrom\s+"
            r"([a-zA-Z_][a-zA-Z0-9_]*)"
            r"(?:\s+(?:as\s+)?"
            r"([a-zA-Z_][a-zA-Z0-9_]*))?"
        ),
        cleaned,
        flags=re.IGNORECASE,
    )

    if not from_match:
        return None

    table_name = from_match.group(1)
    alias = from_match.group(2)

    reserved_words = {
        "where",
        "group",
        "order",
        "limit",
        "having",
        "union",
        "intersect",
        "except",
    }

    if alias and alias.lower() in reserved_words:
        alias = None

    return table_name, alias


def normalize_sql(
    sql: str,
) -> str:
    """
    Create a canonical SQL fingerprint for duplicate
    detection.

    For simple one-table queries, cosmetic qualifiers are
    ignored. Therefore:

        SELECT project_name FROM projects

    and:

        SELECT projects.project_name FROM projects

    are considered equivalent.

    JOIN queries keep their qualifiers because removing
    them could change meaning.
    """

    normalized = remove_sql_comments(sql)

    while normalized.endswith(";"):
        normalized = normalized[:-1].rstrip()

    single_table = get_single_table_reference(normalized)

    if single_table is not None:
        table_name, alias = single_table

        qualifiers = [table_name]

        if alias:
            qualifiers.append(alias)

        for qualifier in qualifiers:
            normalized = re.sub(
                rf"\b{re.escape(qualifier)}\.",
                "",
                normalized,
                flags=re.IGNORECASE,
            )

        if alias:
            normalized = re.sub(
                (
                    rf"\bfrom\s+"
                    rf"{re.escape(table_name)}"
                    rf"\s+(?:as\s+)?"
                    rf"{re.escape(alias)}\b"
                ),
                f"FROM {table_name}",
                normalized,
                flags=re.IGNORECASE,
            )

    normalized = normalized.lower()

    normalized = re.sub(
        r"\s+",
        " ",
        normalized,
    )

    return normalized.strip()


def remove_final_semicolon(
    sql: str,
) -> str:
    """
    Remove the final SQL semicolon.
    """

    cleaned = sql.strip()

    while cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()

    return cleaned


def is_select_query(
    sql: str,
) -> bool:
    """
    Check whether the SQL is a SELECT or WITH query.
    """

    normalized = sql.lstrip().upper()

    return normalized.startswith("SELECT") or normalized.startswith("WITH")


def is_valid_real_execution_result(
    execution_result: dict[str, Any],
) -> bool:
    """
    Validate the dictionary returned by the real
    SQLite query executor.
    """

    if execution_result.get("success") is not True:
        return False

    semantic_success = execution_result.get(
        "semantic_success",
        True,
    )

    if semantic_success is not True:
        return False

    semantic_errors = execution_result.get(
        "semantic_errors",
        [],
    )

    if semantic_errors:
        return False

    if (
        execution_result.get(
            "value_grounding_success",
            True,
        )
        is not True
    ):
        return False

    if execution_result.get(
        "value_grounding_errors",
        [],
    ):
        return False

    return True


def is_valid_terminal_node(
    node: MCTSNode,
) -> bool:
    """
    Check whether a terminal node contains a usable,
    executed and semantically valid SQL query.

    Supports:

    - real dictionary execution results;
    - list or tuple results used by older unit tests.
    """

    state = node.state

    sql = state.current_sql()

    if not sql or not sql.strip():
        return False

    if not is_select_query(sql):
        return False

    if state.execution_error is not None:
        return False

    execution_result = state.execution_result

    if execution_result is None:
        return False

    if isinstance(execution_result, dict):
        return is_valid_real_execution_result(execution_result)

    if isinstance(
        execution_result,
        (list, tuple),
    ):
        return True

    return False


def choose_representative_node(
    matching_nodes: list[MCTSNode],
    terminal_nodes: list[MCTSNode],
) -> tuple[MCTSNode, float]:
    """
    Select the strongest representative from a group
    of nodes containing the same normalized SQL.
    """

    if not matching_nodes:
        raise ValueError("matching_nodes cannot be empty.")

    scored_nodes: list[tuple[MCTSNode, float]] = []

    for node in matching_nodes:
        reward = calculate_terminal_reward(
            node=node,
            terminal_nodes=terminal_nodes,
        )

        scored_nodes.append(
            (
                node,
                reward,
            )
        )

    scored_nodes.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    return scored_nodes[0]
