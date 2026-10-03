"""
Ported from scripts/test_conversation_history_v22.py (plan step 0.7).

Checks follow-up questions are rewritten with chat history and that the history window is bounded.
"""

from __future__ import annotations

import pytest

import app.api.chat as chat_module
from app.api.chat import ChatHistoryItem

pytestmark = pytest.mark.unit


def test_message_without_history_is_unchanged() -> None:
    unchanged, used = chat_module._resolve_message_with_history(
        message="Show all vendors",
        history=[],
    )
    assert unchanged == "Show all vendors"
    assert used is False


def test_follow_up_is_resolved_with_history(monkeypatch) -> None:
    # Same patch as the script: the chat module's LLM function returns the rewrite.
    monkeypatch.setattr(
        chat_module,
        "generate_chat_completion",
        lambda **_: "show me the unit price for the material Gate Valve",
    )

    resolved, used = chat_module._resolve_message_with_history(
        message="what about unit price?",
        history=[
            ChatHistoryItem(
                role="user",
                content="show ordered quantity for Gate Valve",
            )
        ],
    )

    assert resolved == (
        "show me the unit price for the material Gate Valve"
    )
    assert used is True


def test_history_context_is_bounded() -> None:
    # Context is bounded. The endpoint never stores history itself.
    long_history = [
        ChatHistoryItem(
            role="user" if index % 2 == 0 else "assistant",
            content=f"turn {index}",
        )
        for index in range(20)
    ]
    transcript = chat_module._format_history_for_context(long_history)
    assert "turn 0" not in transcript
    assert "turn 7" not in transcript
    assert "turn 8" in transcript
    assert "turn 19" in transcript
