"""
HTTP layer for chat (plan step 2.6): request/response models and a thin route.
The logic lives in ``app.services.chat_service.ChatService``.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.container import get_chat_service
from app.services.chat_service import (
    ChatService,
    ChatUnavailableError,
    EmptyMessageError,
)
from app.services.intent_router import MessageIntent


router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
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


@router.post(
    "",
    response_model=ChatResponse,
)
def process_chat_message(
    request: ChatRequest,
    chat_service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """
    Route the message to general chat, Alpha-SQL, or classification.

    Recent history belongs only to the active frontend chat. It is used to turn a
    contextual follow-up into a standalone message, then the existing routing and
    Alpha-SQL logic continue unchanged.
    """

    try:
        outcome = chat_service.handle(request.message, request.history)
    except EmptyMessageError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error
    except ChatUnavailableError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from error

    return ChatResponse(
        intent=outcome.intent,
        reply=outcome.reply,
        should_run_mcts=outcome.should_run_mcts,
        should_run_classification=outcome.should_run_classification,
        resolved_message=outcome.resolved_message,
        context_used=outcome.context_used,
    )
