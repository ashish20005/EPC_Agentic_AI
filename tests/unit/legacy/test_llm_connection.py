"""
Ported from scripts/test_llm_connection.py (plan step 0.7).

Checks the real LLM client: it raises LLMConnectionError when the endpoint is unreachable.

The script sent one message with the real client and printed either the reply
or the LLMConnectionError. Offline (baseline run) it printed the connection
error. The unit test keeps that offline outcome; the live variant only runs
with --run-live-llm.
"""

import pytest

from app.llm.client import LLMConnectionError

MESSAGES = [
    {
        "role": "system",
        "content": (
            "You are a helpful assistant. "
            "Answer briefly."
        ),
    },
    {
        "role": "user",
        "content": (
            "Reply with exactly: "
            "llama.cpp Qwen connection successful"
        ),
    },
]


@pytest.mark.unit
def test_llm_connection_unreachable_endpoint_raises(fake_llm) -> None:
    # fake_llm keeps the real client in ``_real``. conftest points the real
    # client at a closed loopback port, so no request leaves the machine.
    real_generate_chat_completion = fake_llm._real

    with pytest.raises(LLMConnectionError):
        real_generate_chat_completion(
            messages=MESSAGES,
            temperature=0.0,
            max_tokens=50,
        )


@pytest.mark.live_llm
def test_llm_connection_live() -> None:
    from app.llm.client import generate_chat_completion

    response = generate_chat_completion(
        messages=MESSAGES,
        temperature=0.0,
        max_tokens=50,
    )

    assert isinstance(response, str)
