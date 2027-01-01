from typing import Optional

from fastapi import APIRouter

from app.database import (
    get_bandit_stats,
    get_movie_by_id,
    get_user_events,
    get_user_ratings_with_time,
    insert_review,
    log_user_event,
    update_bandit_genre_arm,
    upsert_rating,
)
from app.ml.continual_learning import (
    build_temporal_signals,
    get_current_time_context,
    get_event_spec,
)
from app.schemas import RatingRequest, ReviewRequest, UserEventRequest
from app.auth import AuthToken, resolve_user_id
from app.security import limiter, redact_pii
from app.state import app_state

router = APIRouter(prefix="/api/interactions", tags=["Interactions & Continual Learning"])


def _record_event_and_bandit(user_id: int, movie_id: int, event_type: str, dwell_seconds: float = 0.0) -> dict:
    movie = get_movie_by_id(movie_id)
    genres = movie["genres"] if movie else []
    spec = get_event_spec(event_type)
    time_ctx = get_current_time_context()

    ev = log_user_event(
        user_id=user_id,
        movie_id=movie_id,
        event_type=event_type,
        weight=float(spec["weight"]),
        genres=genres,
        time_slot=time_ctx["slot"],
        dwell_seconds=dwell_seconds,
    )
    update_bandit_genre_arm(
        user_id=user_id,
        genres=genres,
        delta_alpha=float(spec["d_alpha"]),
        delta_beta=float(spec["d_beta"]),
    )
    mlops = app_state.record_new_interaction()
    return {"event": ev, "spec": spec, "mlops": mlops}


@router.post("/event")
def track_implicit_event(payload: UserEventRequest, x_auth_token: Optional[str] = AuthToken):
    """
    Ghi nhận hành vi ngầm theo thời gian thực:
    - `view_detail`: mở xem chi tiết phim (+0.25)
    - `ai_review_viewed`: mở xem AI Review (+0.35)
    - `review_bounce`: mở xem review phim rồi bấm X đóng ra không đánh giá/chọn -> tín hiệu KHÔNG THÍCH (-0.65)!
    - `quick_bounce`: mở chi tiết rồi đóng ngay <5s (-0.30)
    """
    payload.user_id = resolve_user_id(payload.user_id, x_auth_token)
    res = _record_event_and_bandit(
        user_id=payload.user_id,
        movie_id=payload.movie_id,
        event_type=payload.event_type,
        dwell_seconds=payload.dwell_seconds,
    )
    return {
        "status": "ok",
        "event": res["event"],
        "label_vi": res["spec"]["label_vi"],
        "weight": res["spec"]["weight"],
        "mlops": res["mlops"],
    }


@router.get("/learning-profile/{user_id}")
def get_learning_profile(user_id: int, x_auth_token: Optional[str] = AuthToken):
    """Trả về toàn bộ trạng thái tự học theo thời gian của người dùng (Time-Decay, Implicit Events, Bandit, Time Context)."""
    user_id = resolve_user_id(user_id, x_auth_token)
    ratings_t = get_user_ratings_with_time(user_id)
    events = get_user_events(user_id, limit=30)
    bandit = get_bandit_stats(user_id)
    time_ctx = get_current_time_context()
    temporal = build_temporal_signals(ratings_t, events, time_ctx["slot"])

    # Enrich events with Vietnamese human-readable labels
    enriched_events = []
    for ev in events[:15]:
        spec = get_event_spec(ev["event_type"])
        enriched_events.append({
            **ev,
            "label_vi": spec["label_vi"],
        })

    # Format Bandit arms sorted by expected reward (alpha / (alpha + beta))
    bandit_arms = []
    for genre, st in bandit.items():
        a, b = st["alpha"], st["beta"]
        bandit_arms.append({
            "genre": genre,
            "alpha": round(a, 2),
            "beta": round(b, 2),
            "win_rate_pct": round((a / (a + b)) * 100.0, 1),
        })
    bandit_arms.sort(key=lambda x: -x["win_rate_pct"])

    return {
        "user_id": user_id,
        "time_context": time_ctx,
        "maturity_pct": temporal["maturity_pct"],
        "explicit_ratings_count": len(ratings_t),
        "implicit_events_count": temporal["total_events"],
        "review_bounce_count": temporal["review_bounce_count"],
        "positive_implicit_count": temporal["positive_implicit_count"],
        "short_term_active": len(temporal["short_term_items"]) > 0,
        "bandit_arms": bandit_arms[:10],
        "recent_events": enriched_events,
        "pending_for_retrain": app_state.pending_new_interactions,
        "retrain_threshold": app_state.auto_retrain_threshold,
    }


@router.post("/rate")
def rate_movie(payload: RatingRequest, x_auth_token: Optional[str] = AuthToken):
    payload.user_id = resolve_user_id(payload.user_id, x_auth_token)
    upsert_rating(payload.user_id, payload.movie_id, payload.rating)
    ev_type = "rate_high" if payload.rating >= 4.0 else ("rate_low" if payload.rating <= 2.5 else "rate_mid")
    tracked = _record_event_and_bandit(payload.user_id, payload.movie_id, ev_type)
    app_state.request_retrain()
    return {
        "status": "ok",
        "message": "Đã ghi nhận đánh giá, cập nhật Bandit & học lại mô hình theo thời gian thực!",
        "user_id": payload.user_id,
        "movie_id": payload.movie_id,
        "rating": payload.rating,
        "mlops": tracked["mlops"],
    }


@router.post("/review")
async def submit_review(payload: ReviewRequest, x_auth_token: Optional[str] = AuthToken):
    payload.user_id = resolve_user_id(payload.user_id, x_auth_token)
    limiter.check(f"review:{payload.user_id}", limit=10, window_s=60)
    payload.content = redact_pii(payload.content)  # bình luận hiển thị công khai
    # Không hỏi Qwen: kém chính xác hơn mô hình đã huấn luyện và chậm hơn hơn 100 lần (docs/model1_upgrade.md)
    sent = app_state.engine.nlp.analyze_sentiment(payload.content).to_dict()
    effective_rating = payload.rating if payload.rating is not None else sent["implied_rating"]
    upsert_rating(payload.user_id, payload.movie_id, effective_rating)

    saved_review = insert_review(
        user_id=payload.user_id,
        movie_id=payload.movie_id,
        content=payload.content,
        rating=effective_rating,
        sentiment=sent,
    )
    ev_type = "review_pos" if sent["label"] == "POS" else ("review_neg" if sent["label"] == "NEG" else "rate_mid")
    tracked = _record_event_and_bandit(payload.user_id, payload.movie_id, ev_type)
    app_state.request_retrain()

    return {
        "status": "ok",
        "review": saved_review,
        "sentiment_analysis": sent,
        "mlops": tracked["mlops"],
        "message": "Model 1 đã phân tích cảm xúc & đồng bộ sang Model 2 cập nhật gợi ý!",
    }
