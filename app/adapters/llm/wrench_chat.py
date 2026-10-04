"""
Real LLM adapter: the organisation's Wrench chat endpoint (plan step 2.1).

It delegates to ``app.llm.transport.generate_chat_completion``, the existing,
unchanged HTTP transport (payload, timeouts, deadline handling, retries).
"""

from app.llm import transport


class WrenchChatClient:
    def complete(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 200,
        retries: int = 0,
        timeout_seconds: float | None = None,
        request_label: str | None = None,
    ) -> str:
        return transport.generate_chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            retries=retries,
            timeout_seconds=timeout_seconds,
            request_label=request_label,
        )
