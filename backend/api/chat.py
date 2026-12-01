"""Question answering route."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from backend.schemas.chat import ChatResponse, QuestionRequest
from backend.services.chat_service import ChatService

router = APIRouter(tags=["chat"])


def get_chat(request: Request) -> ChatService:
    return request.app.state.chat


Chat = Annotated[ChatService, Depends(get_chat)]


@router.post("/chat")
def ask_question(request: QuestionRequest, chat: Chat) -> ChatResponse:
    return chat.chat(request)
