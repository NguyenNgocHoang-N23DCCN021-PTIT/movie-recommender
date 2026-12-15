from fastapi import APIRouter

from app.database import (
    get_dismissed_movie_ids,
    get_user_by_id,
    get_user_ratings,
    log_user_event,
    update_bandit_genre_arm,
    update_user_constraints,
)
from app.ml.continual_learning import get_current_time_context, get_event_spec
from app.schemas import ChatRequest
from app.state import app_state

router = APIRouter(prefix="/api/chat", tags=["Model 1 · Local LLM Chatbot & NLP"])


@router.get("/ollama-status")
async def get_ollama_status():
    """Kiểm tra trạng thái Model 1 (Ollama Local LLM) và danh sách mô hình đã cài trên máy."""
    return await app_state.chatbot.check_ollama_status()


@router.post("")
async def chat_with_concierge(payload: ChatRequest):
    user = get_user_by_id(payload.user_id)
    user_name = user["display_name"].split("(")[0].strip() if user else "bạn"
    user_ratings = get_user_ratings(payload.user_id)
    existing_excluded = user.get("excluded_genres", []) if user else []
    existing_moods = user.get("today_moods", []) if user else []
    dismissed_ids = get_dismissed_movie_ids(payload.user_id) if user else []

    res = await app_state.chatbot.reply(
        message=payload.message,
        user_id=payload.user_id,
        user_name=user_name,
        user_ratings=user_ratings,
        history=payload.history,
        override_ollama_model=payload.ollama_model,
        extra_excluded_genres=existing_excluded,
    )
    if dismissed_ids:
        res["recommended_movies"] = [m for m in res["recommended_movies"] if m["id"] not in dismissed_ids]

    # ĐỒNG BỘ TỨC THỜI THEO PHIÊN (Model 1 Chatbot -> Model 2 Web Homepage!):
    # Nếu Model 1 trích xuất được thể loại thích / thể loại tránh / tâm trạng mới trong cuộc chat,
    # tự động cập nhật ràng buộc phiên + log hành vi `chat_like` / `chat_dislike` + Bandit cho Model 2!
    nlp_info = res.get("nlp_analysis", {})
    inc_genres = nlp_info.get("included_genres", [])
    exc_genres = [g for g in nlp_info.get("excluded_genres", []) if g not in existing_excluded]
    new_moods = nlp_info.get("moods", [])

    profile_updated = False
    synced_signals = {"moods": new_moods, "included_genres": inc_genres, "excluded_genres": exc_genres}
    if user and res.get("intent") == "recommend_movie" and (inc_genres or exc_genres or new_moods):
        merged_excluded = sorted(set(existing_excluded) | set(exc_genres))
        merged_moods = sorted(set(existing_moods) | set(new_moods)) if new_moods else existing_moods
        update_user_constraints(
            user_id=payload.user_id,
            excluded_genres=merged_excluded,
            today_moods=merged_moods,
            only_today=True,
            rule_text=payload.message[:140],
        )

        time_ctx = get_current_time_context()
        if inc_genres:
            spec_like = get_event_spec("chat_like")
            top_mid = res["recommended_movies"][0]["id"] if res.get("recommended_movies") else 0
            log_user_event(
                user_id=payload.user_id,
                movie_id=top_mid,
                event_type="chat_like",
                weight=float(spec_like["weight"]),
                genres=inc_genres,
                time_slot=time_ctx["slot"],
            )
            update_bandit_genre_arm(
                user_id=payload.user_id,
                genres=inc_genres,
                delta_alpha=float(spec_like["d_alpha"]),
                delta_beta=0.0,
            )
        if exc_genres:
            spec_dis = get_event_spec("chat_dislike")
            log_user_event(
                user_id=payload.user_id,
                movie_id=0,
                event_type="chat_dislike",
                weight=float(spec_dis["weight"]),
                genres=exc_genres,
                time_slot=time_ctx["slot"],
            )
            update_bandit_genre_arm(
                user_id=payload.user_id,
                genres=exc_genres,
                delta_alpha=0.0,
                delta_beta=float(spec_dis["d_beta"]),
            )
        app_state.record_new_interaction()
        profile_updated = True

    res["profile_updated"] = profile_updated
    res["synced_signals"] = synced_signals
    return res
