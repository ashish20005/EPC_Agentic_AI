"""
Former controller fallback builders that synthesised SQL candidates.
Not used by the backend (HITL fail-open only shows real attempts).

Moved from ``app.alpha_sql.controller`` in plan step 1.7. Only research scripts and tests
import it; ``app/`` never does.
"""

from __future__ import annotations

import re
from app.alpha_sql.actions import ActionType
from app.alpha_sql.node import MCTSNode
from app.alpha_sql.semantic_validator import validate_sql_semantics
from app.database.query_executor import execute_safe_query
from copy import deepcopy
from typing import Any
from app.alpha_sql.controller import (
    RankedCandidate,
)


def strip_final_semicolon(
    sql: str,
) -> str:
    """
    Remove trailing SQL semicolons.
    """

    cleaned = sql.strip()

    while cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()

    return cleaned


def get_root_node(
    node: MCTSNode,
) -> MCTSNode:
    """
    Return the root of a candidate's MCTS path.
    """

    current = node

    while current.parent is not None:
        current = current.parent

    return current


def simple_column_name(
    expression: str,
) -> str | None:
    """
    Return the bare column name for a simple SQL column expression.
    """

    cleaned = expression.strip()

    cleaned = re.sub(
        r"\s+AS\s+[a-zA-Z_][a-zA-Z0-9_]*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()

    cleaned = re.sub(
        r"\s+[a-zA-Z_][a-zA-Z0-9_]*$",
        "",
        cleaned,
    ).strip()

    match = re.fullmatch(
        (
            r"(?:[a-zA-Z_][a-zA-Z0-9_]*\.)?"
            r"([a-zA-Z_][a-zA-Z0-9_]*)"
        ),
        cleaned,
        flags=re.IGNORECASE,
    )

    if not match:
        return None

    return match.group(1).lower()


def split_top_level_select_items(
    select_clause: str,
) -> list[str]:
    """
    Split SELECT expressions on top-level commas.
    """

    items: list[str] = []
    current: list[str] = []
    depth = 0

    for character in select_clause:
        if character == "(":
            depth += 1
        elif character == ")":
            depth = max(
                depth - 1,
                0,
            )

        if (
            character == ","
            and depth == 0
        ):
            item = "".join(
                current
            ).strip()

            if item:
                items.append(item)

            current = []
            continue

        current.append(character)

    final_item = "".join(
        current
    ).strip()

    if final_item:
        items.append(final_item)

    return items


def build_projection_fallback_sql(
    sql: str,
) -> list[str]:
    """
    Build useful same-query projection alternatives.

    For non-aggregate SELECT queries, columns already used in
    WHERE or ORDER BY are good HITL alternatives to expose in the
    result table. Example:

        SELECT project_name, approved_budget ...
        WHERE project_status = 'Active'

    can produce:

        SELECT project_name, approved_budget, project_status ...

    The filtering and ordering semantics stay unchanged.
    """

    base = strip_final_semicolon(
        sql
    )

    if not re.match(
        r"^\s*SELECT\b",
        base,
        flags=re.IGNORECASE,
    ):
        return []

    match = re.match(
        (
            r"^\s*SELECT\s+"
            r"(.*?)"
            r"\s+FROM\s+"
            r"(.*)$"
        ),
        base,
        flags=(
            re.IGNORECASE
            | re.DOTALL
        ),
    )

    if not match:
        return []

    select_clause = match.group(1).strip()
    from_and_after = match.group(2).strip()

    # Do not rewrite aggregate/distinct/star projections here.
    # Structural fallbacks below handle those safely.
    if (
        "*" in select_clause
        or re.search(
            r"\b(?:SUM|COUNT|AVG|MIN|MAX)\s*\(",
            select_clause,
            flags=re.IGNORECASE,
        )
        or re.match(
            r"^DISTINCT\b",
            select_clause,
            flags=re.IGNORECASE,
        )
    ):
        return []

    selected_items = split_top_level_select_items(
        select_clause
    )

    selected_columns = {
        column
        for item in selected_items
        if (
            column
            := simple_column_name(item)
        )
        is not None
    }

    extra_expressions: list[str] = []
    seen_extra_columns: set[str] = set()

    where_match = re.search(
        (
            r"\bWHERE\b"
            r"(.*?)"
            r"(?=\bGROUP\s+BY\b|"
            r"\bORDER\s+BY\b|"
            r"\bLIMIT\b|$)"
        ),
        base,
        flags=(
            re.IGNORECASE
            | re.DOTALL
        ),
    )

    if where_match:
        where_clause = where_match.group(1)

        for column_match in re.finditer(
            (
                r"\b("
                r"(?:[a-zA-Z_][a-zA-Z0-9_]*\.)?"
                r"[a-zA-Z_][a-zA-Z0-9_]*"
                r")\s*"
                r"(?:=|!=|<>|>=|<=|>|<|\bLIKE\b|\bIS\b)"
            ),
            where_clause,
            flags=re.IGNORECASE,
        ):
            expression = column_match.group(1)
            bare = expression.split(".")[-1].lower()

            if (
                bare not in selected_columns
                and bare not in seen_extra_columns
            ):
                extra_expressions.append(
                    expression
                )
                seen_extra_columns.add(
                    bare
                )

    order_match = re.search(
        (
            r"\bORDER\s+BY\b"
            r"(.*?)"
            r"(?=\bLIMIT\b|$)"
        ),
        base,
        flags=(
            re.IGNORECASE
            | re.DOTALL
        ),
    )

    if order_match:
        for order_item in split_top_level_select_items(
            order_match.group(1)
        ):
            cleaned_order_item = re.sub(
                r"\s+(?:ASC|DESC)\b.*$",
                "",
                order_item.strip(),
                flags=re.IGNORECASE,
            ).strip()

            bare = simple_column_name(
                cleaned_order_item
            )

            if (
                bare
                and bare not in selected_columns
                and bare not in seen_extra_columns
            ):
                extra_expressions.append(
                    cleaned_order_item
                )
                seen_extra_columns.add(
                    bare
                )

    if not extra_expressions:
        return []

    variants: list[str] = []

    running_items = list(
        selected_items
    )

    for expression in extra_expressions[
        :2
    ]:
        running_items.append(
            expression
        )

        variant = (
            "SELECT "
            + ", ".join(running_items)
            + "\nFROM "
            + from_and_after
            + ";"
        )

        variants.append(
            variant
        )

    return variants


def build_exact_result_structural_sql(
    sql: str,
) -> list[str]:
    """
    Build structurally different read-only SQL alternatives whose
    outer query remains the original SQL.

    These are last-resort HITL candidates only. Because the original
    query remains unchanged after the WITH clause, filtering,
    aggregation, ordering and LIMIT semantics are preserved.

    Runtime execution is compared with the source candidate before a
    variant is accepted.
    """

    base = strip_final_semicolon(
        sql
    )

    return [
        (
            "WITH hitl_context AS (\n"
            "    SELECT 1 AS marker\n"
            ")\n"
            f"{base};"
        ),
        (
            "WITH hitl_context AS (\n"
            "    SELECT 1 AS marker\n"
            "),\n"
            "hitl_context_2 AS (\n"
            "    SELECT marker FROM hitl_context\n"
            ")\n"
            f"{base};"
        ),
    ]


def execution_payload_matches(
    left: Any,
    right: Any,
) -> bool:
    """
    Compare the actual result table returned by two queries.
    """

    if (
        not isinstance(left, dict)
        or not isinstance(right, dict)
    ):
        return False

    if (
        left.get("success") is not True
        or right.get("success") is not True
    ):
        return False

    return (
        left.get("columns", [])
        == right.get("columns", [])
        and left.get("rows", [])
        == right.get("rows", [])
    )


def build_fallback_candidate(
    source_candidate: RankedCandidate,
    sql: str,
    *,
    require_semantic_validation: bool,
) -> RankedCandidate | None:
    """
    Execute and validate one deterministic HITL fallback SQL.

    Projection variants pass the normal semantic validator.

    Structural exact-result variants are accepted only when they
    return exactly the same columns and rows as an already validated
    source candidate. This avoids trusting a syntactic rewrite merely
    because it executes.
    """

    cleaned_sql = sql.strip()

    if not cleaned_sql:
        return None

    execution = execute_safe_query(
        sql=cleaned_sql,
        row_limit=100,
    )

    if execution.get(
        "success"
    ) is not True:
        return None

    source_state = (
        source_candidate
        .terminal_node
        .state
    )

    if require_semantic_validation:
        semantic_result = (
            validate_sql_semantics(
                sql=cleaned_sql,
                question=source_state.question,
                identified_values=(
                    source_state.identified_values
                ),
                identified_functions=(
                    source_state.identified_functions
                ),
            )
        )

        if not semantic_result.is_valid:
            return None

        quality_score = (
            semantic_result.quality_score
        )
        semantic_warnings = list(
            semantic_result.warnings
        )

    else:
        if not execution_payload_matches(
            source_state.execution_result,
            execution,
        ):
            return None

        quality_score = 1.0
        semantic_warnings = []

    execution[
        "semantic_success"
    ] = True

    execution[
        "semantic_errors"
    ] = []

    execution[
        "semantic_warnings"
    ] = semantic_warnings

    execution[
        "semantic_quality_score"
    ] = quality_score

    execution[
        "value_grounding_success"
    ] = True

    execution[
        "value_grounding_errors"
    ] = []

    generated_state = deepcopy(
        source_state
    )

    generated_state.generated_sql = (
        cleaned_sql
    )
    generated_state.revised_sql = None
    generated_state.execution_result = (
        execution
    )
    generated_state.execution_error = None
    generated_state.is_terminal = False

    root = get_root_node(
        source_candidate.terminal_node
    )

    generated_node = MCTSNode(
        state=generated_state,
        parent=root,
        action=ActionType.SQL_GENERATION,
    )

    terminal_state = deepcopy(
        generated_state
    )
    terminal_state.is_terminal = True

    terminal_node = MCTSNode(
        state=terminal_state,
        parent=generated_node,
        action=ActionType.TERMINATION,
    )

    # Projection variants can change displayed columns, so reduce the
    # source score only by the deterministic semantic quality factor.
    # Exact-result structural variants inherit the source score because
    # their actual database answer is verified to be identical.
    reward = round(
        source_candidate.reward
        * max(
            min(
                quality_score,
                1.0,
            ),
            0.0,
        ),
        6,
    )

    return RankedCandidate(
        rank=0,
        sql=cleaned_sql,
        reward=reward,
        terminal_node=terminal_node,
        occurrence_count=1,
    )
