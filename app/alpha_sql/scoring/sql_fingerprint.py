"""Reward-side SQL text normaliser and candidate-SQL fingerprint (exact-SQL support term).

Deliberately separate from the search-side SQL normaliser (plan section 8). Called by
``scoring.terminal_reward`` and ``scoring.reward_cache``.
"""

from __future__ import annotations

from app.alpha_sql.node import MCTSNode


# ============================================================
# Deterministic semantic-quality layer
# ============================================================


def normalize_sql_text(
    sql: str,
) -> str:
    """
    Normalize SQL for lightweight semantic checks and candidate support.

    Cosmetic whitespace and one trailing semicolon are ignored so equivalent
    SQL text is counted as the same exact candidate form.
    """

    normalized = sql.strip().rstrip(";").strip().lower()
    return " ".join(normalized.split())


def get_sql_candidate_fingerprint(
    node: MCTSNode,
) -> str | None:
    """Return a normalized fingerprint of the terminal candidate SQL."""

    if not node.is_terminal:
        return None

    sql = (node.state.current_sql() or "").strip()
    if not sql:
        return None

    return normalize_sql_text(sql)
