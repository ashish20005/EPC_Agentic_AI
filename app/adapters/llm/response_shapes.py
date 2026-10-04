"""
Extract the assistant text from the chat endpoint's JSON response (plan
step 2.1). Moved unchanged from ``app.llm.client``; it accepts the several
response formats documented in ``extract_response_content``.
"""

from typing import Any

from app.llm.errors import LLMConnectionError


def _clean_content(
    content: Any,
) -> str | None:
    """Return non-empty assistant text when content is text."""

    if not isinstance(
        content,
        str,
    ):
        return None

    cleaned = content.strip()

    return cleaned or None


def extract_response_content(
    response_data: Any,
) -> str:
    """
    Extract assistant text from the Wrench API response.

    The exact response schema was not included with the curl example, so the
    client accepts the common formats below without changing the calling code:

    1. OpenAI-compatible:
       {"choices": [{"message": {"content": "..."}}]}

    2. Message object:
       {"message": {"content": "..."}}

    3. Simple proxy forms:
       {"content": "..."}
       {"response": "..."}
       {"reply": "..."}
       {"text": "..."}

    4. A JSON string response.
    """

    direct = _clean_content(response_data)
    if direct is not None:
        return direct

    if not isinstance(
        response_data,
        dict,
    ):
        raise LLMConnectionError(
            "The Wrench chat API returned an unexpected response format."
        )

    # OpenAI-compatible response.
    choices = response_data.get("choices")
    if (
        isinstance(
            choices,
            list,
        )
        and choices
    ):
        first_choice = choices[0]

        if isinstance(
            first_choice,
            dict,
        ):
            message = first_choice.get("message")

            if isinstance(
                message,
                dict,
            ):
                content = _clean_content(message.get("content"))
                if content is not None:
                    return content

            content = _clean_content(first_choice.get("text"))
            if content is not None:
                return content

    # Common proxy response shapes.
    message = response_data.get("message")
    if isinstance(
        message,
        dict,
    ):
        content = _clean_content(message.get("content"))
        if content is not None:
            return content

    for key in (
        "content",
        "response",
        "reply",
        "text",
        "answer",
    ):
        content = _clean_content(response_data.get(key))

        if content is not None:
            return content

    # Some proxies nest the real payload under "data".
    data = response_data.get("data")
    if isinstance(
        data,
        dict,
    ):
        for key in (
            "content",
            "response",
            "reply",
            "text",
            "answer",
        ):
            content = _clean_content(data.get(key))

            if content is not None:
                return content

        nested_message = data.get("message")
        if isinstance(
            nested_message,
            dict,
        ):
            content = _clean_content(nested_message.get("content"))
            if content is not None:
                return content

    raise LLMConnectionError(
        "The Wrench chat API returned valid JSON but no "
        "assistant text could be found in the response."
    )
