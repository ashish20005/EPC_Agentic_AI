from __future__ import annotations
from app.alpha_sql.performance import timed

import atexit
import os
import threading
import time
from typing import Any

import httpx

from app.config import LLM_TIMEOUT_SECONDS


# ------------------------------------------------------------------
# Remote Wrench chat API
# ------------------------------------------------------------------
# Defaults match the curl request supplied for the EPC project.
#
# These use NEW environment variable names on purpose so an old .env entry
# such as LLM_BASE_URL=http://127.0.0.1:8001/v1 or LLM_MODEL=qwen...
# cannot silently route the project back to llama.cpp/Qwen.
WRENCH_CHAT_URL = os.getenv(
    "WRENCH_CHAT_URL",
    "https://llm-endpoint.invalid/chat",
).strip()

WRENCH_CHAT_MODEL = os.getenv(
    "WRENCH_CHAT_MODEL",
    "gpt-5.2-chat",
).strip()

# The supplied curl request has no Authorization header.
# Leave this blank unless the server later requires a bearer token.
WRENCH_CHAT_API_KEY = os.getenv(
    "WRENCH_CHAT_API_KEY",
    "",
).strip()

# The supplied API contract only demonstrates:
#   {"model": "...", "messages": [...]}
#
# Therefore optional OpenAI-style fields such as temperature/max_tokens are
# NOT sent by default. If the server is later confirmed to support them, set:
#   WRENCH_CHAT_SEND_OPTIONAL_PARAMS=true
WRENCH_CHAT_SEND_OPTIONAL_PARAMS = (
    os.getenv(
        "WRENCH_CHAT_SEND_OPTIONAL_PARAMS",
        "false",
    )
    .strip()
    .lower()
    in {"1", "true", "yes", "on"}
)


class LLMConnectionError(Exception):
    """
    Raised when the configured remote LLM API cannot be reached
    or returns an invalid response.
    """


class LLMDeadlineExceeded(LLMConnectionError):
    """
    Raised when the active Alpha-SQL search has exhausted
    its backend time budget.
    """


# Alpha-SQL runs one search at a time, but general chat may use the same
# process concurrently. Keep the deadline thread-local so a database-search
# deadline never leaks into an unrelated request.
_search_deadline_local = threading.local()

# Aggregated token usage keyed by the active Alpha-SQL rollout context.
# Each rollout can trigger multiple model calls, and the final trace block needs
# the combined usage for that rollout rather than the last single request.
_ROLLOUT_TOKEN_USAGE: dict[tuple[str, str], dict[str, int]] = {}


def _safe_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def get_rollout_token_usage(*, phase: str, label: str) -> tuple[int | None, int | None]:
    key = (str(phase), str(label))
    usage = _ROLLOUT_TOKEN_USAGE.get(key)
    if usage is None:
        return None, None
    return usage.get("prompt_tokens"), usage.get("completion_tokens")


def clear_rollout_token_usage() -> None:
    _ROLLOUT_TOKEN_USAGE.clear()


def set_search_deadline(
    deadline_monotonic: float,
) -> None:
    """Set the absolute monotonic deadline for the current request thread."""

    _search_deadline_local.deadline_monotonic = float(
        deadline_monotonic
    )


def clear_search_deadline() -> None:
    """Remove the current request thread's Alpha-SQL deadline."""

    if hasattr(
        _search_deadline_local,
        "deadline_monotonic",
    ):
        delattr(
            _search_deadline_local,
            "deadline_monotonic",
        )


def get_search_deadline_remaining_seconds() -> float | None:
    """Return seconds remaining for the active Alpha-SQL search."""

    deadline = getattr(
        _search_deadline_local,
        "deadline_monotonic",
        None,
    )

    if deadline is None:
        return None

    return deadline - time.perf_counter()


def _effective_llm_timeout_seconds(
    timeout_seconds: float | None,
) -> float:
    """
    Clamp one remote-API request to the remaining Alpha-SQL search budget.

    This preserves the existing backend deadline behavior when the model
    provider changes from local Qwen to the Wrench chat API.
    """

    configured = (
        float(timeout_seconds)
        if timeout_seconds is not None
        else float(LLM_TIMEOUT_SECONDS)
    )

    remaining = get_search_deadline_remaining_seconds()

    if remaining is None:
        return configured

    if remaining <= 0:
        raise LLMDeadlineExceeded(
            "Alpha-SQL backend time limit reached."
        )

    return min(
        configured,
        remaining,
    )


def _build_default_headers() -> dict[str, str]:
    """
    Match the supplied curl request.

    Authorization is added only when WRENCH_CHAT_API_KEY is explicitly set.
    """

    headers = {
        "Content-Type": "application/json",
    }

    if WRENCH_CHAT_API_KEY:
        headers["Authorization"] = (
            f"Bearer {WRENCH_CHAT_API_KEY}"
        )

    return headers


_http_client = httpx.Client(
    limits=httpx.Limits(
        max_connections=10,
        max_keepalive_connections=5,
        keepalive_expiry=60.0,
    ),
    headers=_build_default_headers(),
)


def close_llm_client() -> None:
    """Close the persistent HTTP client when Python exits."""

    try:
        _http_client.close()
    except Exception:
        pass


atexit.register(
    close_llm_client
)


def get_chat_completion_endpoint() -> str:
    """
    Return the exact /chat endpoint supplied by the user.

    Important:
    Do NOT append /chat/completions.  This API is called directly at /chat.
    """

    if not WRENCH_CHAT_URL:
        raise LLMConnectionError(
            "WRENCH_CHAT_URL is empty."
        )

    return WRENCH_CHAT_URL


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

    direct = _clean_content(
        response_data
    )
    if direct is not None:
        return direct

    if not isinstance(
        response_data,
        dict,
    ):
        raise LLMConnectionError(
            "The Wrench chat API returned an unexpected "
            "response format."
        )

    # OpenAI-compatible response.
    choices = response_data.get(
        "choices"
    )
    if isinstance(
        choices,
        list,
    ) and choices:
        first_choice = choices[0]

        if isinstance(
            first_choice,
            dict,
        ):
            message = first_choice.get(
                "message"
            )

            if isinstance(
                message,
                dict,
            ):
                content = _clean_content(
                    message.get(
                        "content"
                    )
                )
                if content is not None:
                    return content

            content = _clean_content(
                first_choice.get(
                    "text"
                )
            )
            if content is not None:
                return content

    # Common proxy response shapes.
    message = response_data.get(
        "message"
    )
    if isinstance(
        message,
        dict,
    ):
        content = _clean_content(
            message.get(
                "content"
            )
        )
        if content is not None:
            return content

    for key in (
        "content",
        "response",
        "reply",
        "text",
        "answer",
    ):
        content = _clean_content(
            response_data.get(
                key
            )
        )

        if content is not None:
            return content

    # Some proxies nest the real payload under "data".
    data = response_data.get(
        "data"
    )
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
            content = _clean_content(
                data.get(
                    key
                )
            )

            if content is not None:
                return content

        nested_message = data.get(
            "message"
        )
        if isinstance(
            nested_message,
            dict,
        ):
            content = _clean_content(
                nested_message.get(
                    "content"
                )
            )
            if content is not None:
                return content

    raise LLMConnectionError(
        "The Wrench chat API returned valid JSON but no "
        "assistant text could be found in the response."
    )


def build_timeout(
    timeout_seconds: float | None,
) -> httpx.Timeout:
    """
    Build the HTTP timeout while preserving the existing Alpha-SQL policy.
    """

    read_timeout = (
        float(timeout_seconds)
        if timeout_seconds is not None
        else float(LLM_TIMEOUT_SECONDS)
    )

    if read_timeout <= 0:
        raise ValueError(
            "timeout_seconds must be greater than zero."
        )

    return httpx.Timeout(
        connect=10.0,
        read=read_timeout,
        write=30.0,
        pool=10.0,
    )


def _build_payload(
    messages: list[dict[str, str]],
    *,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    """
    Build the API body.

    Default body intentionally matches the supplied curl exactly:
        model + messages

    temperature/max_tokens remain accepted by generate_chat_completion so no
    Alpha-SQL caller has to change. They are sent only when the remote API is
    explicitly configured to accept optional OpenAI-style parameters.
    """

    payload: dict[str, Any] = {
        "model": WRENCH_CHAT_MODEL,
        "messages": messages,
    }

    if WRENCH_CHAT_SEND_OPTIONAL_PARAMS:
        payload.update(
            {
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )

    return payload


def _validate_wrench_chat_configuration() -> None:
    """Fail fast with a clear message when the Wrench backend is not configured."""

    # WRENCH_CHAT_API_KEY is optional: the Wrench endpoint accepts requests
    # without an Authorization header (see _build_default_headers).
    if not WRENCH_CHAT_URL:
        raise LLMConnectionError("WRENCH_CHAT_URL is empty.")


@timed("model_call")
def generate_chat_completion(
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 200,
    retries: int = 0,
    timeout_seconds: float | None = None,
    request_label: str | None = None,
) -> str:
    """
    Send the project's existing chat messages to:

        POST https://llm-endpoint.invalid/chat

    using model:

        gpt-5.2-chat

    The function signature is intentionally unchanged, so Alpha-SQL,
    complexity classification, A5/A6, and general-chat callers can continue
    importing generate_chat_completion without any other code changes.
    """

    if not messages:
        raise ValueError(
            "messages cannot be empty."
        )

    if max_tokens <= 0:
        raise ValueError(
            "max_tokens must be greater than zero."
        )

    if retries < 0:
        raise ValueError(
            "retries cannot be negative."
        )

    safe_temperature = max(
        0.0,
        min(
            float(temperature),
            1.0,
        ),
    )

    _validate_wrench_chat_configuration()

    payload = _build_payload(
        messages,
        temperature=safe_temperature,
        max_tokens=max_tokens,
    )


    print("payloadpayloadpayloadpayload",payload)


    endpoint = (
        get_chat_completion_endpoint()
    )

    effective_timeout_seconds = (
        _effective_llm_timeout_seconds(
            timeout_seconds
        )
    )

    request_timeout = build_timeout(
        effective_timeout_seconds
    )

    last_error: Exception | None = None

    error_message = (
        "The Wrench chat API request failed."
    )

    for attempt in range(
        retries + 1
    ):
        started_at = (
            time.perf_counter()
        )

        try:
            response = _http_client.post(
                endpoint,
                json=payload,
                timeout=request_timeout,
            )

            print("response.response",response)

            response.raise_for_status()

            try:
                response_data = (
                    response.json()
                )

            except ValueError as error:
                # If the server returns plain text rather than JSON, accept it.
                plain_text = _clean_content(
                    response.text
                )

                if plain_text is None:
                    raise LLMConnectionError(
                        "The Wrench chat API returned neither "
                        "valid JSON nor non-empty text."
                    ) from error

                response_data = plain_text

            content = extract_response_content(
                response_data
            )

            elapsed_seconds = (
                time.perf_counter()
                - started_at
            )

            usage = (
                response_data.get("usage")
                if isinstance(
                    response_data,
                    dict,
                )
                else None
            )

            prompt_tokens = None
            completion_tokens = None

            if isinstance(
                usage,
                dict,
            ):
                prompt_tokens = _safe_int(
                    usage.get(
                        "prompt_tokens"
                    )
                )
                completion_tokens = _safe_int(
                    usage.get(
                        "completion_tokens"
                    )
                )

            try:
                from app.alpha_sql import action_trace as trace
                trace_context = trace.get_active_trace_context()
                if trace_context is not None:
                    phase = trace_context["phase"]
                    label = trace_context["label"]
                    if phase and label:
                        key = (str(phase), str(label))
                        current = _ROLLOUT_TOKEN_USAGE.setdefault(
                            key,
                            {"prompt_tokens": 0, "completion_tokens": 0},
                        )
                        if prompt_tokens is not None:
                            current["prompt_tokens"] += prompt_tokens
                        if completion_tokens is not None:
                            current["completion_tokens"] += completion_tokens
            except Exception:
                pass

            label_text = (
                request_label
                or "unlabeled"
            ).strip() or "unlabeled"

            token_text = ""

            if (
                prompt_tokens is not None
                or completion_tokens is not None
            ):
                token_text = (
                    f" | prompt_tokens={prompt_tokens}"
                    f" | completion_tokens={completion_tokens}"
                )

            optional_text = (
                "sent"
                if WRENCH_CHAT_SEND_OPTIONAL_PARAMS
                else "not-sent"
            )

            print(
                f"[LLM:{label_text}] "
                f"{elapsed_seconds:.2f}s | "
                f"provider=wrench-chat | "
                f"model={WRENCH_CHAT_MODEL} | "
                f"max_tokens={max_tokens} | "
                f"temperature={safe_temperature} | "
                f"sampling_params={optional_text}"
                f"{token_text}"
            )

            return content

        except httpx.ConnectError as error:
            last_error = error

            error_message = (
                "Could not connect to the Wrench chat API at "
                f"{endpoint}."
            )

        except httpx.TimeoutException as error:
            last_error = error

            remaining = (
                get_search_deadline_remaining_seconds()
            )

            if (
                remaining is not None
                and remaining <= 0.05
            ):
                raise LLMDeadlineExceeded(
                    "Alpha-SQL backend time limit reached "
                    "during a Wrench chat API request."
                ) from error

            error_message = (
                "The Wrench chat API request timed out."
            )

        except httpx.HTTPStatusError as error:
            last_error = error

            response_text = (
                error.response.text
            )

            status_code = error.response.status_code
            status_detail = response_text.strip() or "empty response body"

            if status_code == 403:
                error_message = (
                    "The Wrench chat API rejected the request with HTTP 403. "
                    "This usually means the Wrench backend is blocking your IP or the "
                    "WRENCH_CHAT_API_KEY is missing/invalid. Response: "
                    f"{status_code} {status_detail}"
                )
            else:
                error_message = (
                    "The Wrench chat API returned an error: "
                    f"{status_code} {status_detail}"
                )

        except LLMConnectionError as error:
            last_error = error
            error_message = str(error)

        if attempt < retries:
            remaining = (
                get_search_deadline_remaining_seconds()
            )

            if (
                remaining is not None
                and remaining <= 0.05
            ):
                raise LLMDeadlineExceeded(
                    "Alpha-SQL backend time limit reached "
                    "before an LLM retry."
                ) from last_error

            retry_delay = (
                0.25 * (attempt + 1)
            )

            if remaining is not None:
                retry_delay = min(
                    retry_delay,
                    max(
                        0.0,
                        remaining,
                    ),
                )

            time.sleep(
                retry_delay
            )

            continue

        raise LLMConnectionError(
            error_message
        ) from last_error

    raise LLMConnectionError(
        error_message
    )
