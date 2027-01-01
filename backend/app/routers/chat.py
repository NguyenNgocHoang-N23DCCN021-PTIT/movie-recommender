from functools import partial
from typing import Optional

from fastapi import APIRouter, Request

from app import chat_history
from app.admin import ai1
from app.admin.activity import readers_of
from app.config import ARTIFACTS_DIR, settings
from app.database import (
    export_dpo_feedback_jsonl,
    get_chat_feedback_stats,
    get_dismissed_movie_ids,
    get_user_by_id,
    get_user_positive_chat_memories,
    get_user_ratings,
    insert_chat_feedback,
    log_user_event,
    update_bandit_genre_arm,
    update_user_constraints,
)
from app.ml.continual_learning import get_current_time_context, get_event_spec
from app.schemas import ChatFeedbackRequest, ChatRequest
from app.auth import AuthToken, optional_user_id, resolve_user_id
from app.security import check_llm_model, client_ip, limiter, redact_pii
from app.personal_ranking import Draw, personal_scores, show_on_home
from app.state import app_state

router = APIRouter(prefix="/api/chat", tags=["Model 1 · Local LLM Chatbot & NLP"])
SHARED_ACCOUNT = ("Cảm ơn góp ý của bạn. Tài khoản dùng thử có nhiều người dùng chung nên câu chat không được lưu. "
                  "Đăng ký tài khoản riêng để trợ lý nhớ phong cách bạn thích nhé!")


@router.get("/ollama-status")
async def get_ollama_status():
    """Kiểm tra trạng thái Model 1 (Ollama Local LLM) và danh sách mô hình đã cài trên máy."""
    return await app_state.chatbot.check_ollama_status()


@router.post("")
async def chat_with_concierge(payload: ChatRequest, request: Request, x_auth_token: Optional[str] = AuthToken):
    # Khách (không token) vẫn chat được nhưng không đọc/ghi hồ sơ của bất kỳ ai
    authed_user_id = optional_user_id(payload.user_id, x_auth_token)
    limiter.check(f"llm:{authed_user_id or client_ip(request)}", limit=settings.CHAT_LIMIT_PER_MINUTE, window_s=60)
    payload.user_id = authed_user_id
    user = get_user_by_id(authed_user_id) if authed_user_id else None
    user_name = user["display_name"].split("(")[0].strip() if user else "bạn"
    user_ratings = get_user_ratings(payload.user_id) if user else []
    existing_excluded = user.get("excluded_genres", []) if user else []
    existing_moods = user.get("today_moods", []) if user else []
    dismissed_ids = get_dismissed_movie_ids(payload.user_id) if user else []
    # Tài khoản dùng thử có nhiều người dùng chung: câu cũ có thể là chat của người khác
    user_memories = get_user_positive_chat_memories(payload.user_id, limit=3) if user and not user["is_demo"] else []

    draw = Draw()  # mỗi câu hỏi một lượt bốc phim mới, chỉ lên trang chủ khi câu trả lời có đưa phim
    _, res = await ai1.answer_chat(
        payload.message,
        readers_of(user, x_auth_token),
        user_id=payload.user_id,
        user_name=user_name,
        user_ratings=user_ratings,
        history=[h.model_dump() for h in payload.history],
        override_ollama_model=check_llm_model(payload.ollama_model),
        dismissed_movie_ids=dismissed_ids,
        extra_excluded_genres=existing_excluded,
        user_memories=user_memories,
        # Model 1 đọc câu xong thì hỏi Model 2 điểm của từng phim, kèm điều vừa đọc được
        personal_scores=partial(personal_scores, user, draw) if user else None,
        today_moods=existing_moods,
    )

    # ĐỒNG BỘ TỨC THỜI THEO PHIÊN (Model 1 Chatbot -> Model 2 Web Homepage!):
    # Nếu Model 1 trích xuất được thể loại thích / thể loại tránh / tâm trạng mới trong cuộc chat,
    # tự động cập nhật ràng buộc phiên + log hành vi `chat_like` / `chat_dislike` + Bandit cho Model 2!
    nlp_info = res.get("nlp_analysis", {})
    inc_genres = nlp_info.get("included_genres", [])
    exc_genres = [g for g in nlp_info.get("excluded_genres", []) if g not in existing_excluded]
    new_moods = nlp_info.get("moods", [])

    profile_updated = False
    synced_signals = {"moods": new_moods, "included_genres": inc_genres, "excluded_genres": exc_genres}
    # Chỉ ghi vào hồ sơ khi: người dùng ĐÃ xác thực (không ghi thay người khác) và bộ hiểu câu hỏi đủ chắc chắn
    # (C3: thể hiện thông minh theo mức chắc chắn — câu hiểu mơ hồ không được làm lệch hồ sơ)
    confident = float(nlp_info.get("confidence", 1.0)) >= 0.7
    if (
        user
        and authed_user_id == payload.user_id
        and confident
        and res.get("intent") == "recommend_movie"
        and (inc_genres or exc_genres or new_moods)
    ):
        merged_excluded = sorted(set(existing_excluded) | set(exc_genres))
        # Điều vừa nói thay cho điều nói trước đó: lúc nãy buồn, giờ muốn phim hành động thì theo câu mới
        merged_moods = sorted({*new_moods, *inc_genres}) or existing_moods
        update_user_constraints(
            user_id=payload.user_id,
            excluded_genres=merged_excluded,
            today_moods=merged_moods,
            only_today=True,
            rule_text="",  # chỉ lưu sở thích đã hiểu, không lưu câu chat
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

    # Câu chỉ hỏi thông tin phim hoặc chưa hiểu thì trang chủ giữ nguyên
    shown = [movie["id"] for movie in res.get("recommended_movies", [])] if res.pop("ranked", False) else []
    res["home_updated"] = bool(user and shown)
    if res["home_updated"]:
        show_on_home(payload.user_id, draw, shown)
    res["profile_updated"] = profile_updated
    res["synced_signals"] = synced_signals
    if user and not user["is_demo"] and payload.history_id is not None:
        return chat_history.keep_turn(authed_user_id, payload.history_id, payload.message, res)
    return res


@router.post("/feedback")
def submit_chat_feedback(payload: ChatFeedbackRequest, x_auth_token: Optional[str] = AuthToken):
    """
    ĐỀ XUẤT 1 — Ghi nhận phản hồi 👍 (+1) / 👎 (-1) cho câu trả lời Chatbot & AI Review của Model 1:
    - 👍: Lưu vào Episodic Memory để Model 1 tự thích nghi phong cách giao tiếp ở các lượt sau.
    - 👎: Lưu để tạo cặp (chosen 👍, rejected 👎) xuất ra `backend/artifacts/dpo_feedback.jsonl` cho DPO Fine-tuning.
    """
    payload.user_id = resolve_user_id(payload.user_id, x_auth_token)
    if get_user_by_id(payload.user_id)["is_demo"]:
        return {"status": "ok", "message": SHARED_ACCOUNT}
    saved = insert_chat_feedback(
        user_id=payload.user_id,
        prompt=redact_pii(payload.prompt),
        response=redact_pii(payload.response),
        rating_vote=payload.rating_vote,
        target_type=payload.target_type,
        movie_id=payload.movie_id,
        comment=redact_pii(payload.comment),
    )
    dpo_exported = export_dpo_feedback_jsonl(ARTIFACTS_DIR / "dpo_feedback.jsonl")
    stats = get_chat_feedback_stats(payload.user_id)
    return {
        "status": "ok",
        "feedback": saved,
        "stats": stats,
        "dpo_exported_pairs": dpo_exported,
        "message": (
            "🧠 Model 1 đã ghi nhớ phong cách câu trả lời bạn thích vào Episodic Memory!"
            if saved["rating_vote"] == 1
            else "📝 Đã ghi nhận phản hồi 👎 và cập nhật tập cặp DPO để tinh chỉnh Model 1 tốt hơn!"
        ),
    }
