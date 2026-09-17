from __future__ import annotations

import app.api.chat as chat_module
from app.api.chat import ChatHistoryItem


def main() -> None:
    unchanged, used = chat_module._resolve_message_with_history(
        message="Show all vendors",
        history=[],
    )
    assert unchanged == "Show all vendors"
    assert used is False

    original_generator = chat_module.generate_chat_completion

    try:
        chat_module.generate_chat_completion = lambda **_: (
            "show me the unit price for the material Gate Valve"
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
    finally:
        chat_module.generate_chat_completion = original_generator

    print("ALL CONVERSATION HISTORY V22 TESTS PASSED")


if __name__ == "__main__":
    main()
