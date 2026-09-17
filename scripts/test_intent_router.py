from app.services.intent_router import classify_message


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

        print(f"Message: {message}")
        print(f"Intent:  {intent.value}")
        print("-" * 60)


if __name__ == "__main__":
    test_intent_router()