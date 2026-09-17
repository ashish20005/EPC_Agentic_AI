from app.services.general_chat import generate_general_reply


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

        print(f"User:      {message}")
        print(f"Assistant: {reply}")
        print("-" * 70)


if __name__ == "__main__":
    test_general_chat()