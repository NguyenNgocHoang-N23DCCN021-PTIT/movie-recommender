from fastapi import APIRouter

from app.database import get_dismissed_movie_ids, get_user_by_id, get_user_ratings
from app.schemas import ChatRequest
from app.state import app_state

router = APIRouter(prefix="/api/chat", tags=["Local LLM RAG Chatbot"])


@router.get("/ollama-status")
async def get_ollama_status():
    """Kiểm tra trạng thái Ollama Local LLM và danh sách mô hình đã cài trên máy."""
    return await app_state.chatbot.check_ollama_status()


@router.post("")
async def chat_with_concierge(payload: ChatRequest):
    user = get_user_by_id(payload.user_id)
    user_name = user["display_name"].split("(")[0].strip() if user else "bạn"
    user_ratings = get_user_ratings(payload.user_id)
    extra_excluded = user.get("excluded_genres", []) if user else []
    dismissed_ids = get_dismissed_movie_ids(payload.user_id) if user else []

    # Truyền thêm ràng buộc hôm nay của user để Chatbot không gợi ý phim thuộc thể loại bị chặn
    enriched_msg = payload.message
    if extra_excluded and not any(g.lower() in payload.message.lower() for g in extra_excluded):
        enriched_msg = f"{payload.message} (không {', '.join(extra_excluded)})"

    res = await app_state.chatbot.reply(
        message=enriched_msg,
        user_id=payload.user_id,
        user_name=user_name,
        user_ratings=user_ratings,
        history=payload.history,
        override_ollama_model=payload.ollama_model,
    )
    if dismissed_ids:
        res["recommended_movies"] = [m for m in res["recommended_movies"] if m["id"] not in dismissed_ids]
    return res
