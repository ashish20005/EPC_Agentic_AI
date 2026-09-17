from app.llm.client import (
    LLMConnectionError,
    generate_chat_completion,
)


def test_llm_connection() -> None:
    messages = [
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

    try:
        response = generate_chat_completion(
            messages=messages,
            temperature=0.0,
            max_tokens=50,
        )

        print("LLM connection successful.")
        print("\nModel response:")
        print(response)

    except LLMConnectionError as error:
        print("LLM connection failed.")
        print(error)


if __name__ == "__main__":
    test_llm_connection()