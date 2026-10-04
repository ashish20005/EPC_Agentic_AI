"""Execution-result normalisation and fingerprinting used for reward consensus.

Called by ``scoring.terminal_reward``, ``scoring.reward_cache``, ``search.early_stop`` and
``research.paper_reward``.
"""

from __future__ import annotations

import json
import re
from typing import Any

from app.alpha_sql.node import MCTSNode
from app.alpha_sql.intent.pipeline import build_question_intent


# ============================================================
# Generic normalization helpers
# ============================================================


def normalize_value(
    value: Any,
) -> Any:
    """
    Convert a value into a stable JSON-safe representation.
    """

    if isinstance(value, dict):
        return {str(key): normalize_value(item) for key, item in value.items()}

    if isinstance(value, list):
        return [normalize_value(item) for item in value]

    if isinstance(value, tuple):
        return [normalize_value(item) for item in value]

    if isinstance(value, set):
        normalized_items = [normalize_value(item) for item in value]

        return sorted(
            normalized_items,
            key=lambda item: json.dumps(
                item,
                sort_keys=True,
                ensure_ascii=False,
                default=str,
            ),
        )

    if isinstance(value, float):
        return round(value, 8)

    return value


def execution_result_is_valid(
    execution_result: Any,
) -> bool:
    """
    Return True when an execution result can participate in
    Alpha-SQL execution-consistency scoring.

    Real project execution results are dictionaries.

    list/tuple support is retained for the project's older
    fake-controller unit tests.
    """

    if execution_result is None:
        return False

    if isinstance(execution_result, dict):
        if execution_result.get("success") is not True:
            return False

        if (
            execution_result.get(
                "semantic_success",
                True,
            )
            is not True
        ):
            return False

        if execution_result.get(
            "semantic_errors",
            [],
        ):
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

    return isinstance(
        execution_result,
        (
            list,
            tuple,
            set,
            str,
            int,
            float,
            bool,
        ),
    )


def result_rows_as_values(
    execution_result: dict[str, Any],
) -> list[Any]:
    """
    Extract the actual database answer while ignoring SQL text, status
    messages and validation metadata.

    Two semantically equivalent SQL candidates may project the same answer
    columns in a different SELECT order, for example:

        SELECT project_name, percentage_spent ...
        SELECT percentage_spent, project_name ...

    Column order is not part of the user's answer semantics, so when reliable
    column metadata is available we canonicalize the projection order before
    fingerprinting.  Row order is kept unchanged here; normalize_execution_result()
    decides separately whether row order matters for the user's question.

    Column labels themselves are still not included in the final fingerprint,
    which preserves the existing behaviour that equivalent aliases do not
    automatically make two result sets disagree.
    """

    rows = execution_result.get(
        "rows",
        [],
    )

    columns = execution_result.get(
        "columns",
        [],
    )

    # Canonicalize projection order only when the column metadata is usable.
    # Duplicate labels are ambiguous (for example SELECT a.id, b.id), so keep
    # the original order in that rare case rather than guessing.
    canonical_indices: list[int] | None = None
    canonical_columns: list[Any] | None = None

    if isinstance(columns, (list, tuple)) and columns:
        normalized_column_names = [str(column).strip().lower() for column in columns]

        if len(set(normalized_column_names)) == len(normalized_column_names):
            canonical_indices = sorted(
                range(len(columns)),
                key=lambda index: (
                    normalized_column_names[index],
                    index,
                ),
            )
            canonical_columns = [columns[index] for index in canonical_indices]

    normalized_rows: list[Any] = []

    for row in rows:
        if isinstance(row, dict):
            if canonical_columns is not None:
                normalized_rows.append(
                    [normalize_value(row.get(column)) for column in canonical_columns]
                )
            elif columns:
                normalized_rows.append(
                    [normalize_value(row.get(column)) for column in columns]
                )
            else:
                normalized_rows.append(
                    [normalize_value(value) for value in row.values()]
                )

        elif isinstance(
            row,
            (list, tuple),
        ):
            if canonical_indices is not None and len(row) == len(columns):
                normalized_rows.append(
                    [normalize_value(row[index]) for index in canonical_indices]
                )
            else:
                normalized_rows.append([normalize_value(value) for value in row])

        else:
            normalized_rows.append(normalize_value(row))

    return normalized_rows


def extract_execution_answer(
    execution_result: Any,
) -> Any:
    """
    Extract the comparable database answer.
    """

    if not execution_result_is_valid(execution_result):
        return None

    if isinstance(
        execution_result,
        dict,
    ):
        return result_rows_as_values(execution_result)

    return normalize_value(execution_result)


def question_requires_order_sensitive_result(
    question: str,
) -> bool:
    """
    Return True when row order is part of the user's requested answer.

    For ordinary listing/filtering questions, SQL row order is not semantic
    unless the user explicitly asks for ranking/sorting. Treating unordered
    answers as ordered caused equivalent SQL candidates to look inconsistent.
    """

    intent = build_question_intent(question)
    if intent.order_by is not None:
        return True

    normalized_question = " ".join(question.lower().split())
    return bool(
        re.search(
            r"\b(order(?:ed)?|sort(?:ed)?|ascending|descending|"
            r"alphabetical(?:ly)?|highest|lowest|largest|smallest|"
            r"most|least|top\s+\d+|bottom\s+\d+)\b",
            normalized_question,
        )
    )


def normalize_execution_result(
    execution_result: Any,
    *,
    preserve_row_order: bool = True,
) -> str | None:
    """
    Return a stable execution-result fingerprint.

    Row order is preserved only when it is semantically required. For ordinary
    unordered questions, the outer row collection is sorted deterministically
    before fingerprinting so equivalent result sets can agree even if SQLite
    happens to return them in a different physical order.
    """

    answer = extract_execution_answer(execution_result)

    if answer is None:
        return None

    if not preserve_row_order and isinstance(answer, list):
        answer = sorted(
            answer,
            key=lambda row: json.dumps(
                normalize_value(row),
                sort_keys=True,
                ensure_ascii=False,
                default=str,
            ),
        )

    return json.dumps(
        answer,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )


def get_result_fingerprint(
    node: MCTSNode,
) -> str | None:
    """
    Return the terminal node's execution-answer fingerprint.
    """

    state = node.state

    if not node.is_terminal:
        return None

    if not state.current_sql():
        return None

    if state.execution_error is not None:
        return None

    return normalize_execution_result(
        state.execution_result,
        preserve_row_order=(question_requires_order_sensitive_result(state.question)),
    )
