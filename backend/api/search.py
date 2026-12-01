"""Retrieval-only route."""

from fastapi import APIRouter

from backend.api.chat import Chat
from backend.schemas.chat import QuestionRequest, SearchResponse

router = APIRouter(tags=["search"])


@router.post("/search")
def search(request: QuestionRequest, chat: Chat) -> SearchResponse:
    return chat.search(request)
