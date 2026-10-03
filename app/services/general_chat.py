from __future__ import annotations

import re
import unicodedata

from app.llm.client import (
    LLMConnectionError,
    generate_chat_completion,
)


GENERAL_CHAT_SYSTEM_PROMPT = """
You are the conversational assistant inside an EPC
project-monitoring application.

Your name is EPC Database Assistant.

Respond only in clear, simple English.

Rules:

- Reply briefly and naturally.
- Do not generate SQL unless specifically asked.
- Do not claim that you queried the EPC database.
- Do not output source code unless requested.
- Do not output random symbols, mixed languages,
  internal tokens, XML, debugging text or corrupted text.
- Return only the final response.
""".strip()


def normalize_message(
    message: str,
) -> str:
    """
    Normalize a user message for intent matching.
    """

    normalized = message.strip().lower()

    normalized = re.sub(
        r"[^\w\s']",
        "",
        normalized,
    )

    normalized = re.sub(
        r"\s+",
        " ",
        normalized,
    )

    return normalized.strip()


def get_instant_application_reply(
    message: str,
) -> str | None:
    """
    Answer basic application and assistant identity
    questions immediately without calling the LLM.

    These responses should be deterministic because they
    describe the application itself.
    """

    normalized = normalize_message(
        message
    )

    greeting_messages = {
        "hi",
        "hello",
        "hey",
        "heyy",
        "hii",
        "good morning",
        "good afternoon",
        "good evening",
    }

    if normalized in greeting_messages:
        return (
            "Hi! How can I help you today?"
        )

    name_questions = {
        "what is your name",
        "whats your name",
        "what's your name",
        "tell me your name",
        "who are you",
    }

    if normalized in name_questions:
        return (
            "I’m the EPC Database Assistant."
        )

    age_questions = {
        "how old are you",
        "what is your age",
        "whats your age",
        "what's your age",
    }

    if normalized in age_questions:
        return (
            "I don’t have an age like a person. "
            "I’m an AI assistant."
        )

    wellbeing_questions = {
        "how are you",
        "how are you doing",
        "hows your day",
        "how is your day",
    }

    if normalized in wellbeing_questions:
        return (
            "I’m doing well, thank you! "
            "How can I help you?"
        )

    creator_questions = {
        "who created you",
        "who made you",
        "who developed you",
    }

    if normalized in creator_questions:
        return (
            "I’m the AI assistant integrated into this "
            "EPC project-monitoring application."
        )

    capability_questions = {
        "what can you do",
        "how can you help me",
        "what do you do",
    }

    if normalized in capability_questions:
        return (
            "I can chat with you and help answer questions "
            "about projects, materials, vendors, activities "
            "and expenses stored in the EPC database."
        )

    india_president_patterns = {
        "who is the current president of india",
        "who is the president of india",
        "current president of india",
        "president of india",
    }

    if normalized in india_president_patterns:
        return "The current President of India is Draupadi Murmu."

    return None


def remove_control_characters(
    text: str,
) -> str:
    """
    Remove invisible and control characters.
    """

    cleaned_characters: list[str] = []

    for character in text:
        if character in {
            "\n",
            "\t",
        }:
            cleaned_characters.append(
                character
            )
            continue

        category = unicodedata.category(
            character
        )

        if category.startswith("C"):
            continue

        cleaned_characters.append(
            character
        )

    return "".join(
        cleaned_characters
    )


def clean_model_reply(
    text: str,
) -> str:
    """
    Remove hidden reasoning, code fences and excessive
    whitespace from a model response.
    """

    cleaned = remove_control_characters(
        text
    )

    cleaned = re.sub(
        r"<think>.*?</think>",
        "",
        cleaned,
        flags=(
            re.IGNORECASE
            | re.DOTALL
        ),
    )

    cleaned = re.sub(
        r"```.*?```",
        "",
        cleaned,
        flags=re.DOTALL,
    )

    cleaned = re.sub(
        r"\s+",
        " ",
        cleaned,
    ).strip()

    return cleaned


def is_corrupted_reply(
    text: str,
) -> bool:
    """
    Detect malformed or corrupted model output.
    """

    if not text:
        return True

    if len(text) > 700:
        return True

    lowered = text.lower()

    suspicious_fragments = {
        "handlerequest",
        "navcontroller",
        "import-data",
        "eventsystems",
        "vectorizer",
        "frameodynam",
        "tmpworkflow",
        "processEvent".lower(),
        "host::",
        "\\api",
        "\\quote",
        "answerpio",
        "doonestly",
    }

    if any(
        fragment in lowered
        for fragment in suspicious_fragments
    ):
        return True

    visible_characters = [
        character
        for character in text
        if not character.isspace()
    ]

    if not visible_characters:
        return True

    accepted_count = sum(
        1
        for character in visible_characters
        if (
            character.isascii()
            and (
                character.isalnum()
                or character
                in ".,!?'-:;()/%"
            )
        )
    )

    readable_ratio = (
        accepted_count
        / len(visible_characters)
    )

    if readable_ratio < 0.78:
        return True

    unusual_count = sum(
        1
        for character in visible_characters
        if (
            not character.isalnum()
            and character
            not in ".,!?'-:;()/%"
        )
    )

    unusual_ratio = (
        unusual_count
        / len(visible_characters)
    )

    if unusual_ratio > 0.10:
        return True

    return False


def generate_general_reply(
    message: str,
) -> str:
    """
    Return a fast general-chat response.

    Basic application questions are answered instantly.

    Other questions receive only one short LLM request.
    A corrupted response is rejected without performing
    another slow retry.
    """

    cleaned_message = message.strip()

    if not cleaned_message:
        raise RuntimeError(
            "The message cannot be empty."
        )

    instant_reply = (
        get_instant_application_reply(
            cleaned_message
        )
    )

    if instant_reply is not None:
        return instant_reply

    try:
        response = generate_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": (
                        GENERAL_CHAT_SYSTEM_PROMPT
                    ),
                },
                {
                    "role": "user",
                    "content": cleaned_message,
                },
            ],
            temperature=0.0,
            max_tokens=48,
            retries=0,
        )

    except LLMConnectionError as error:
        print(
            "[GENERAL_CHAT] LLM error: "
            f"{error}"
        )

        return (
            "The general-chat model is currently "
            "unavailable. Please try again."
        )

    cleaned_response = clean_model_reply(
        response
    )

    if is_corrupted_reply(
        cleaned_response
    ):
        print(
            "[GENERAL_CHAT] Corrupted model response "
            "was blocked."
        )

        return (
            "I could not generate a reliable response "
            "to that question."
        )

    return cleaned_response