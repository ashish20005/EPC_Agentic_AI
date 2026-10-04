"""
generate_final_answer: the natural-language answer after HITL approval.
Called by ``services.alpha_sql_service``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from app.alpha_sql.answer.formatting import (
    _extract_rows,
)
from app.alpha_sql.answer.formatters import (
    _build_empty_answer,
    _build_multi_row_answer,
    _build_single_row_answer,
)
from app.alpha_sql.answer.llm_summary import (
    _generate_llm_summary,
)


def generate_final_answer(
    *,
    question: str,
    approved_sql: str,
    execution_result: Any,
    execution_error: str | None = None,
) -> str:
    """
    Produce the final natural-language answer after HITL approval.

    The function never executes SQL. It consumes only the already-approved
    candidate and its existing execution payload.
    """

    if execution_error:
        return (
            "The SQL candidate was approved, but its database execution "
            f"reported an error: {execution_error}"
        )

    if isinstance(execution_result, Mapping):
        success = execution_result.get("success")

        if success is False:
            message = execution_result.get("message")

            if isinstance(message, str) and message.strip():
                return (
                    "The approved SQL could not return a database answer: "
                    f"{message.strip()}"
                )

            return "The approved SQL could not return a database answer."

    rows = _extract_rows(execution_result)

    if not rows:
        return _build_empty_answer(question)

    if len(rows) == 1:
        return _build_single_row_answer(
            rows[0],
            question,
        )

    llm_answer = _generate_llm_summary(
        question=question,
        approved_sql=approved_sql,
        rows=rows,
    )

    if llm_answer is not None:
        return llm_answer

    return _build_multi_row_answer(
        rows,
        question,
    )
