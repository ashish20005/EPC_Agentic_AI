"""
Ported from scripts/test_general_chat.py (plan step 0.7).

Checks general-chat replies: instant canned replies, and the fallback text when the LLM is unreachable.

The script only printed the replies. The expected replies below are the ones
it printed in the baseline run (LLM unreachable, same as the default fake).
"""

import pytest

from app.services.general_chat import generate_general_reply

pytestmark = pytest.mark.unit


UNAVAILABLE = "The general-chat model is currently unavailable. Please try again."

EXPECTED_REPLIES = {
    "Hi": "Hi! How can I help you today?",
    "How's your day going?": UNAVAILABLE,
    "Are you a chatbot?": UNAVAILABLE,
    "What can you do?": (
        "I can chat with you and help answer questions about projects, "
        "materials, vendors, activities and expenses stored in the EPC database."
    ),
    "Thanks": UNAVAILABLE,
    "Bye": UNAVAILABLE,
}


def test_general_chat() -> None:
    messages = [
        "Hi",
        "How's your day going?",
        "Are you a chatbot?",
        "What can you do?",
        "Thanks",
        "Bye",
    ]

    for message in messages:
        reply = generate_general_reply(message)

        assert reply == EXPECTED_REPLIES[message], message
