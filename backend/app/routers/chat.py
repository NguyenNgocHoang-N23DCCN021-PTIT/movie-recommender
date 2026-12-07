from fastapi import APIRouter

from app.database import get_user_by_id, get_user_ratings
from app.schemas import ChatRequest
from app.state import app_state

router = APIRouter(prefix="/api/chat", tags=["LLM RAG Chatbot"])


@router.post("")
async def chat_with_concierge(payload: ChatRequest):
    user = get_user_by_id(payload.user_id)
    user_name = user["display_name"].split("(")[0].strip() if user else "bạn"
    user_ratings = get_user_ratings(payload.user_id)

    return await app_state.chatbot.reply(
        message=payload.message,
        user_id=payload.user_id,
        user_name=user_name,
        user_ratings=user_ratings,
        history=payload.history,
        override_gemini_key=payload.gemini_api_key,
    )
