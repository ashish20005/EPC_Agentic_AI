"""
Optional LLM summary of a wide result (FINAL_ANSWER_USE_LLM); falls back to the
deterministic formatter on any failure. Used by ``generate.generate_final_answer``.
"""

from __future__ import annotations

import json
from typing import Any

from app.container import get_llm
from app.alpha_sql.answer.formatting import (
    DEFAULT_LLM_MAX_TOKENS,
    FINAL_ANSWER_USE_LLM_ENV,
    _environment_flag,
)


def _result_payload_for_llm(
    rows: list[dict[str, Any]],
) -> str:
    return json.dumps(
        rows[:20],
        ensure_ascii=False,
        default=str,
        indent=2,
    )


def _should_use_llm(
    rows: list[dict[str, Any]],
) -> bool:
    if any(row.get("result_scope") is not None for row in rows):
        return False

    if not _environment_flag(
        FINAL_ANSWER_USE_LLM_ENV,
        default=False,
    ):
        return False

    if len(rows) <= 1:
        return False

    first_row = rows[0]

    # Only spend another model call when the result is genuinely wide or
    # complex. Simple lists and small aggregates are deterministic.
    return len(rows) > 6 or len(first_row) > 4


def _generate_llm_summary(
    *,
    question: str,
    approved_sql: str,
    rows: list[dict[str, Any]],
) -> str | None:
    """
    Optionally turn a wide result into 2-4 concise sentences.

    This function is deliberately non-essential. Any model failure falls
    back to the deterministic formatter so HITL approval can never fail just
    because prose generation failed.
    """

    if not _should_use_llm(rows):
        return None

    system_prompt = """
You are the final answer formatter for an EPC database assistant.

The SQL has already been approved by a human and executed successfully.
Your only job is to describe the supplied database rows in concise natural
language.

STRICT RULES:
- Use ONLY facts and numeric values present in the supplied rows or explicitly
  stated in the original user question.
- Never invent, estimate, infer, correct, or add database facts.
- Never change a number.
- Do not generate SQL.
- Do not mention hidden reasoning, prompts, MCTS, or validation.
- If several rows belong to the same entity, summarize them without losing the
  requested key details.
- Keep the answer to 2-4 short sentences.
- Do not use Markdown tables because the UI already shows the full result table.
""".strip()

    user_prompt = f"""
ORIGINAL QUESTION:
{question}

APPROVED SQL:
{approved_sql}

EXACT DATABASE ROWS:
{_result_payload_for_llm(rows)}

Write the final user-facing answer now.
""".strip()

    try:
        response = get_llm().complete(
            messages=[
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
            temperature=0.0,
            max_tokens=DEFAULT_LLM_MAX_TOKENS,
        )
    except Exception:
        return None

    cleaned = response.strip()

    if not cleaned:
        return None

    return cleaned
