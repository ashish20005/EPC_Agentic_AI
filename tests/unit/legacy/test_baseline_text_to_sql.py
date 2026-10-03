"""
Ported from scripts/test_baseline_text_to_sql.py (plan step 0.7).

Checks the single-shot baseline text-to-SQL path fails cleanly when the LLM is unreachable.

The script only printed the result dicts; in the baseline run the LLM was
unreachable and every question returned the failure dict pinned below.
"""

import pytest

from app.llm.client import LLMConnectionError
from app.llm.text_to_sql import generate_baseline_sql

pytestmark = pytest.mark.unit


TEST_QUESTIONS = [
    "Show all active projects ordered by approved budget.",
    (
        "Which materials were delivered late for "
        "Project Alpha Refinery Expansion?"
    ),
    (
        "Which vendor has the highest performance rating?"
    ),
]

UNREACHABLE_MESSAGE = "Could not connect to the chat API (test)."


def test_baseline(fake_llm) -> None:
    def unreachable(label, messages):
        raise LLMConnectionError(UNREACHABLE_MESSAGE)

    fake_llm.script = unreachable

    for question in TEST_QUESTIONS:
        result = generate_baseline_sql(question)

        assert result == {
            "execution": None,
            "generated_sql": None,
            "message": UNREACHABLE_MESSAGE,
            "question": question,
            "raw_llm_response": None,
            "success": False,
        }
