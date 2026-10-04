"""
generate_candidate_preview: provisional, deterministic wording for each HITL candidate.
Called by ``services.alpha_sql_service``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from app.alpha_sql.answer.formatting import (
    _entity_word,
    _extract_rows,
    _normalize_question,
)
from app.alpha_sql.answer.formatters import (
    _build_multi_row_answer,
    _build_single_row_answer,
)


def _build_empty_candidate_preview(
    question: str,
) -> str:
    """
    Explain an empty candidate result without making the candidate sound
    already approved.

    This is intentionally deterministic. Candidate previews run for every
    HITL option, so they must not add three extra local-LLM calls.
    """

    q = _normalize_question(question)

    budget_match = re.search(
        (
            r"\bprojects?\b.*?\bspent\b.*?"
            r"(more than|greater than|over|above|at least|"
            r"less than|below|under|at most)\s+"
            r"(\d+(?:\.\d+)?)\s*%.*?"
            r"\bapproved\s+budget\b"
        ),
        q,
    )

    if budget_match:
        comparison = budget_match.group(1)
        percentage = budget_match.group(2)
        return (
            "This candidate found no projects that have spent "
            f"{comparison} {percentage}% of their approved budget."
        )

    entity = _entity_word(question)

    if entity == "records":
        return (
            "This candidate found no database records matching the requested condition."
        )

    return f"This candidate found no {entity} matching the requested condition."


def _candidateize_deterministic_answer(
    answer: str,
    *,
    row_count: int,
) -> str:
    """
    Turn a deterministic final-answer sentence into provisional HITL wording.

    The preview describes only what THIS SQL candidate returned. It does not
    claim that the database answer is correct until a human approves it.
    """

    cleaned = answer.strip()

    if not cleaned:
        return (
            "This candidate executed successfully. Review its SQL and "
            "database result below before approval."
        )

    if cleaned.startswith("I found "):
        return "This candidate returned " + cleaned[len("I found ") :]

    if row_count == 1:
        return "This candidate returned one database row. " + cleaned

    return f"This candidate returned {row_count} database rows. " + cleaned


def generate_candidate_preview(
    *,
    question: str,
    sql: str,
    execution_result: Any,
    execution_error: str | None = None,
) -> str:
    """
    Produce a provisional natural-language preview for one HITL candidate.

    Important design rules:
    - Never execute SQL here; use the candidate's existing execution payload.
    - Never call the LLM here; three candidate previews must add effectively
      no inference latency.
    - Use provisional wording such as "This candidate..." because the human
      has not approved the SQL yet.
    - The ``sql`` parameter is kept for interface symmetry and future audit
      logging, but it is not interpreted or modified by this formatter.
    """

    _ = sql

    if execution_error:
        return (
            "This candidate could not produce a usable database result "
            f"because execution reported an error: {execution_error}"
        )

    if isinstance(execution_result, Mapping):
        success = execution_result.get("success")

        if success is False:
            message = execution_result.get("message")

            if isinstance(message, str) and message.strip():
                return (
                    "This candidate could not produce a database answer: "
                    f"{message.strip()}"
                )

            return "This candidate could not produce a database answer."

    rows = _extract_rows(execution_result)

    if not rows:
        return _build_empty_candidate_preview(question)

    if len(rows) == 1:
        deterministic_answer = _build_single_row_answer(
            rows[0],
            question,
        )
    else:
        deterministic_answer = _build_multi_row_answer(
            rows,
            question,
        )

    return _candidateize_deterministic_answer(
        deterministic_answer,
        row_count=len(rows),
    )
