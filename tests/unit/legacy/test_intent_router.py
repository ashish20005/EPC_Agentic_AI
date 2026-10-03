"""
Ported from scripts/test_intent_router.py (plan step 0.7).

Checks the message router sends small talk to general chat and data questions to the database path.

The script only printed the intents. The expected values below are the ones
it printed in the baseline run.
"""

import pytest

from app.services.intent_router import classify_message

pytestmark = pytest.mark.unit


EXPECTED_INTENTS = {
    "Hi": "general_chat",
    "How's your day going?": "general_chat",
    "Are you a chatbot?": "general_chat",
    "Show all active projects": "database_query",
    "Which vendors missed delivery dates?": "database_query",
    "Calculate the total project expenses": "database_query",
    "Tell me about it": "general_chat",
}


def test_intent_router() -> None:
    messages = [
        "Hi",
        "How's your day going?",
        "Are you a chatbot?",
        "Show all active projects",
        "Which vendors missed delivery dates?",
        "Calculate the total project expenses",
        "Tell me about it",
    ]

    for message in messages:
        intent = classify_message(message)

        assert intent.value == EXPECTED_INTENTS[message], message
