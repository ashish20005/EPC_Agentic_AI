"""
The LLM port (plan step 2.1, Ports & Adapters).

Everything in the app that needs a chat completion depends on this interface,
never on HTTP code. ``app.container`` decides which implementation is used:
``WrenchChatClient`` in the backend, ``FakeLLMClient`` in tests.
"""

from typing import Protocol


class LLMClient(Protocol):
    def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 200,
        retries: int = 0,
        timeout_seconds: float | None = None,
        request_label: str | None = None,
    ) -> str:
        """Return the assistant text, or raise ``LLMConnectionError``."""
        ...
