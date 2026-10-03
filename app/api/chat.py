from __future__ import annotations

import re
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.llm.client import LLMConnectionError, generate_chat_completion
from app.services.general_chat import generate_general_reply
from app.services.intent_router import MessageIntent, classify_message


router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
)


print("[Conversation patch] history-context-v22 chat loaded")


# Routing guard only. This does NOT generate SQL or answer a database question.
# It prevents obvious EPC database requests from being mistaken for general chat.
# After this guard returns DATABASE_QUERY, the normal Alpha-SQL MCTS search runs.
_EPC_DATABASE_ENTITY_PATTERN = re.compile(
    r"\b("
    r"projects?|vendors?|suppliers?|materials?|"
    r"purchase\s+orders?|po(?:s)?|"
    r"deliver(?:y|ies|ed)?|contractors?|"
    r"construction\s+activit(?:y|ies)|activities?|"
    r"project\s+expenses?|expenses?|costs?|"
    r"project\s+milestones?|milestones?|"
    r"approved\s+budget|budgets?"
    r")\b",
    flags=re.IGNORECASE,
)

_EPC_DATABASE_REQUEST_PATTERN = re.compile(
    r"\b("
    r"show|list|give|display|find|"
    r"count|total|sum|average|avg|highest|lowest|largest|smallest|"
    r"compare|calculate|spent|delayed|active|completed|planning|"
    r"pending|delivered|remaining|percentage|status|names?|details?|"
    r"assigned|working|supplied|awarded|ordered|all"
    r")\b",
    flags=re.IGNORECASE,
)

_CONTEXT_PREFIX_PATTERN = re.compile(
    r"^(?:standalone(?:\s+(?:message|question))?|rewritten(?:\s+message)?|"
    r"resolved(?:\s+message)?|answer)\s*:\s*",
    flags=re.IGNORECASE,
)

_MAX_HISTORY_ITEMS = 12
_MAX_HISTORY_ITEM_CHARS = 1800
_MAX_RESOLVED_MESSAGE_CHARS = 2400


def looks_like_epc_database_query(message: str) -> bool:
    """Return True for a clear request about EPC database data."""

    from app.database.project_profile import is_wrench_schema
    if is_wrench_schema():
        from app.services.intent_router import is_database_query
        return is_database_query(message)


    normalized = " ".join(message.strip().split())

    if not normalized:
        return False

    return bool(
        _EPC_DATABASE_ENTITY_PATTERN.search(normalized)
        and _EPC_DATABASE_REQUEST_PATTERN.search(normalized)
    )


class ChatHistoryItem(BaseModel):
    """One compact conversational turn supplied by the active UI chat."""

    role: Literal["user", "assistant"]
    content: str = Field(
        min_length=1,
        max_length=4000,
    )


class ChatRequest(BaseModel):
    message: str = Field(
        min_length=1,
        description="Message entered by the user",
    )
    history: list[ChatHistoryItem] = Field(
        default_factory=list,
        description=(
            "Recent turns from the currently active chat only. "
            "The backend does not persist this history."
        ),
    )


class ChatResponse(BaseModel):
    intent: MessageIntent
    reply: str
    should_run_mcts: bool
    should_run_classification: bool
    resolved_message: str
    context_used: bool


def _format_history_for_context(
    history: list[ChatHistoryItem],
) -> str:
    """Build a bounded transcript for contextual follow-up resolution."""

    bounded_history = history[-_MAX_HISTORY_ITEMS:]
    transcript_lines: list[str] = []

    for item in bounded_history:
        content = " ".join(item.content.strip().split())
        if not content:
            continue

        if len(content) > _MAX_HISTORY_ITEM_CHARS:
            content = content[:_MAX_HISTORY_ITEM_CHARS].rstrip() + "…"

        speaker = "USER" if item.role == "user" else "ASSISTANT"
        transcript_lines.append(f"{speaker}: {content}")

    return "\n".join(transcript_lines)


def _clean_context_resolution(
    generated_text: str,
    fallback_message: str,
) -> str:
    """Keep the resolver output small, plain-text, and safe to route."""

    resolved = generated_text.strip().strip("`").strip()
    resolved = _CONTEXT_PREFIX_PATTERN.sub("", resolved).strip()

    if (
        not resolved
        or len(resolved) > _MAX_RESOLVED_MESSAGE_CHARS
    ):
        return fallback_message

    # The resolver is asked for one standalone message only. Collapse accidental
    # formatting while preserving the actual wording and database values.
    resolved = " ".join(resolved.split())
    return resolved or fallback_message


def _resolve_message_with_history(
    message: str,
    history: list[ChatHistoryItem],
) -> tuple[str, bool]:
    """
    Resolve a follow-up into one standalone message before intent routing.

    This layer never executes SQL and never changes Alpha-SQL/MCTS logic. It only
    supplies the existing pipeline with enough conversational context for inputs
    such as "what about unit price?" or "and its delivery status?".
    """

    from app.alpha_sql.question_intent import detect_direct_projection_columns
    from app.alpha_sql.question_intent import QuestionIntent
    from app.alpha_sql.derived_contract import populate_derived_outputs
    def output_signature(text):
        derived = populate_derived_outputs(QuestionIntent(question=text)).derived_outputs
        return (tuple(detect_direct_projection_columns(text)),
                tuple((item.expression,item.grain) for item in derived))
    current_signature = output_signature(message)
    current_outputs = any(current_signature)
    inherits_details = bool(re.search(r"\b(?:same|previous|those)\s+(?:details|fields|columns|information)\b",message,re.I))
    from app.alpha_sql.schema_resolution import mentions_back_reference
    references_history = bool(re.search(
        r"\b(?:it|its|their|they|those|them|these|same|previous)\b|"
        r"\bthat\s+(?:project|vendor|material|contractor|activity|order)\b|"
        r"^\s*(?:what about|how about|and|also)\b",message,re.I)
        # "the above table", "that project", "these records": a referring
        # word + a live-schema noun (table names, aliases, generic nouns).
        or mentions_back_reference(message))
    # A complete current request has no reason to inherit a prior projection.
    if not references_history and not inherits_details:
        return message, False

    transcript = _format_history_for_context(history)
    if not transcript:
        return message, False

    system_prompt = (
        "You are a conversation-context resolver for an EPC database assistant. "
        "Rewrite ONLY the CURRENT MESSAGE into one standalone user message using "
        "the prior conversation when needed. Do not answer the question. Do not "
        "write SQL. Do not invent a project, vendor, material, activity, value, "
        "filter, table, or column. Preserve every requested output and filter from "
        "the current message. Resolve pronouns and omitted subjects such as 'it', "
        "'that', 'those', 'what about', 'and its', or similar follow-ups from the "
        "history. If the current message is already self-contained, return it "
        "essentially unchanged. Never add a project restriction to all-table requests. "
        "Preserve explanation/definition intent and do not copy formatted percentages as facts. Preserve user spellings and literal database-value "
        "wording unless the prior assistant response explicitly supplied the exact "
        "canonical value. Return ONLY the standalone rewritten message."
    )

    user_prompt = (
        "PRIOR CONVERSATION:\n"
        f"{transcript}\n\n"
        "CURRENT MESSAGE:\n"
        f"{message}\n\n"
        "STANDALONE MESSAGE:"
    )

    try:
        generated = generate_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_tokens=180,
            retries=0,
            timeout_seconds=25,
        )
    except (LLMConnectionError, RuntimeError, TimeoutError) as error:
        print(
            "[Conversation context] resolver fallback | "
            f"reason={type(error).__name__}: {error}"
        )
        return message, False
    except Exception as error:  # Context failure must never block normal routing.
        print(
            "[Conversation context] resolver fallback | "
            f"reason={type(error).__name__}: {error}"
        )
        return message, False

    resolved = _clean_context_resolution(
        generated_text=generated,
        fallback_message=message,
    )

    if current_outputs and not inherits_details:
        if output_signature(resolved) != current_signature:
            # Do not route a broadened or narrowed question to the SQL planner.
            # The original request remains authoritative when resolution fails.
            print(
                "[Conversation context] rewrite discarded (requested outputs changed) | "
                f"current={message!r} outputs={current_signature[0]} | "
                f"rewrite={resolved!r} outputs={output_signature(resolved)[0]}"
            )
            return message, False

    context_used = resolved.strip() != message.strip()

    print(
        "[Conversation context] resolved | "
        f"history_items={min(len(history), _MAX_HISTORY_ITEMS)} | "
        f"context_used={context_used} | "
        f"current={message!r} | resolved={resolved!r}"
    )

    return resolved, context_used


@router.post(
    "",
    response_model=ChatResponse,
)
def process_chat_message(
    request: ChatRequest,
) -> ChatResponse:
    """
    Route the message to general chat, Alpha-SQL, or classification.

    Recent history belongs only to the active frontend chat. It is used to turn a
    contextual follow-up into a standalone message, then the existing routing and
    Alpha-SQL logic continue unchanged.
    """

    message = request.message.strip()

    if not message:
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty.",
        )

    resolved_message, context_used = _resolve_message_with_history(
        message=message,
        history=request.history,
    )

    if looks_like_epc_database_query(resolved_message):
        intent = MessageIntent.DATABASE_QUERY
    else:
        intent = classify_message(resolved_message)

    if intent == MessageIntent.GENERAL_CHAT:
        try:
            # The standalone resolution carries the relevant conversation into
            # the existing general-chat service without changing that service.
            reply = generate_general_reply(resolved_message)
        except RuntimeError as error:
            raise HTTPException(
                status_code=503,
                detail=str(error),
            ) from error

        return ChatResponse(
            intent=intent,
            reply=reply,
            should_run_mcts=False,
            should_run_classification=False,
            resolved_message=resolved_message,
            context_used=context_used,
        )

    if intent == MessageIntent.DATABASE_QUERY:
        return ChatResponse(
            intent=intent,
            reply=(
                "This request requires information "
                "from the EPC database."
            ),
            should_run_mcts=True,
            should_run_classification=False,
            resolved_message=resolved_message,
            context_used=context_used,
        )

    return ChatResponse(
        intent=MessageIntent.CLASSIFICATION,
        reply=(
            "This request should be processed by "
            "the classification workflow."
        ),
        should_run_mcts=False,
        should_run_classification=True,
        resolved_message=resolved_message,
        context_used=context_used,
    )
