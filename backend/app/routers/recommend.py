from typing import Optional

from fastapi import APIRouter, HTTPException, Query

from app.database import (
    clear_user_constraints,
    dismiss_movie_for_user,
    get_bandit_stats,
    get_demo_users,
    get_dismissed_movie_ids,
    get_movie_by_id,
    get_user_by_id,
    get_user_events,
    get_user_ratings,
    get_user_ratings_with_time,
    get_user_reviews,
    log_user_event,
    reset_user_profile,
    update_bandit_genre_arm,
    update_user_constraints,
    update_user_onboarding,
)
from app.ml.continual_learning import get_current_time_context, get_event_spec
from app.schemas import (
    ConstraintsRequest,
    DismissMovieRequest,
    MoodSearchRequest,
    NaturalConstraintRequest,
    OnboardingRequest,
)
from app.auth import AuthToken, resolve_user_id, viewer_id
from app.state import app_state

router = APIRouter(prefix="/api/recommend", tags=["Recommendations"])


@router.get("/users")
def list_demo_users():
    return {"users": get_demo_users()}


@router.get("/personalized/{user_id}")
def get_personalized(user_id: int, top_k: int = Query(default=12, ge=10, le=30), x_auth_token: Optional[str] = AuthToken):
    user_id = resolve_user_id(user_id, x_auth_token)
    user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="Không tìm thấy người dùng")

    user_ratings = get_user_ratings(user_id)
    user_ratings_t = get_user_ratings_with_time(user_id)
    user_reviews = get_user_reviews(user_id)
    user_events = get_user_events(user_id, limit=60)
    bandit_stats = get_bandit_stats(user_id)
    dismissed_ids = get_dismissed_movie_ids(user_id)

    rec = app_state.engine.recommend_for_user(
        user_id=user_id,
        user_ratings=user_ratings,
        user_reviews=user_reviews,
        preferred_genres=user.get("preferred_genres", []),
        preferred_moods=user.get("preferred_moods", []),
        excluded_genres=user.get("excluded_genres", []),
        today_moods=user.get("today_moods", []),
        dismissed_movie_ids=dismissed_ids,
        ratings_with_time=user_ratings_t,
        user_events=user_events,
        bandit_stats=bandit_stats,
        enable_exploration=True,
        top_k=max(10, top_k),
    )
    rec["user"] = user
    rec["needs_onboarding"] = user.get("onboarding_status") == "pending" and len(user_ratings) == 0
    return rec


@router.post("/mood-search")
def mood_search(payload: MoodSearchRequest, x_auth_token: Optional[str] = AuthToken):
    payload.user_id = viewer_id(payload.user_id, x_auth_token)
    user = get_user_by_id(payload.user_id) if payload.user_id else None
    user_ratings = get_user_ratings(payload.user_id) if payload.user_id else []
    dismissed_ids = get_dismissed_movie_ids(payload.user_id) if payload.user_id else []
    extra_excluded = user.get("excluded_genres", []) if user else []

    return app_state.engine.mood_semantic_search(
        query=payload.query,
        user_id=payload.user_id,
        user_ratings=user_ratings,
        extra_excluded_genres=extra_excluded,
        dismissed_movie_ids=dismissed_ids,
        top_k=max(10, payload.top_k),
    )


@router.post("/onboarding")
def save_onboarding(payload: OnboardingRequest, x_auth_token: Optional[str] = AuthToken):
    payload.user_id = resolve_user_id(payload.user_id, x_auth_token)
    user = get_user_by_id(payload.user_id)
    if not user:
        raise HTTPException(status_code=404, detail="Không tìm thấy người dùng")

    update_user_onboarding(
        user_id=payload.user_id,
        preferred_genres=payload.preferred_genres,
        liked_movie_ids=payload.liked_movie_ids,
        preferred_moods=payload.preferred_moods,
        excluded_genres=payload.excluded_genres,
        skipped=payload.skipped,
    )
    if payload.liked_movie_ids:
        app_state.request_retrain()

    updated_user = get_user_by_id(payload.user_id)
    return {
        "status": "ok",
        "user": updated_user,
        "message": (
            "Đã bỏ qua khảo sát — bạn luôn có thể tùy chỉnh gu xem phim bất cứ lúc nào!"
            if payload.skipped
            else "Đã lưu hồ sơ sở thích ban đầu và cập nhật mô hình gợi ý!"
        ),
    }


@router.post("/constraints")
def save_constraints(payload: ConstraintsRequest, x_auth_token: Optional[str] = AuthToken):
    payload.user_id = resolve_user_id(payload.user_id, x_auth_token)
    user = get_user_by_id(payload.user_id)
    if not user:
        raise HTTPException(status_code=404, detail="Không tìm thấy người dùng")

    update_user_constraints(
        user_id=payload.user_id,
        excluded_genres=payload.excluded_genres,
        today_moods=payload.today_moods,
        only_today=payload.only_today,
        rule_text=payload.rule_text,
    )
    return {
        "status": "ok",
        "user": get_user_by_id(payload.user_id),
        "message": "Đã áp dụng ràng buộc đề xuất mới cho bạn!",
    }


@router.post("/constraints/natural")
def apply_natural_constraint(payload: NaturalConstraintRequest, x_auth_token: Optional[str] = AuthToken):
    """Cho phép user cũ nhập tự nhiên: 'Không được đề xuất phim kinh dị cho tôi hôm nay, muốn phim chữa lành'."""
    payload.user_id = resolve_user_id(payload.user_id, x_auth_token)
    user = get_user_by_id(payload.user_id)
    if not user:
        raise HTTPException(status_code=404, detail="Không tìm thấy người dùng")

    parsed = app_state.engine.parse_constraint_rule(payload.rule_text)
    merged_excluded = sorted(set(user.get("excluded_genres", [])) | set(parsed["excluded_genres"]))
    # "muốn xem phim hài" -> ưu tiên thể loại Hài hước hôm nay (trước đây thể loại muốn xem bị bỏ qua)
    wanted = set(parsed["today_moods"]) | set(parsed["included_genres"])
    merged_moods = sorted(wanted) if wanted else user.get("today_moods", [])

    update_user_constraints(
        user_id=payload.user_id,
        excluded_genres=merged_excluded,
        today_moods=merged_moods,
        only_today=parsed["only_today"] or True,
        rule_text=payload.rule_text,
    )
    return {
        "status": "ok",
        "parsed": parsed,
        "user": get_user_by_id(payload.user_id),
        "message": "AI đã hiểu yêu cầu tiếng Việt và cập nhật danh sách đề xuất ngay lập tức!",
    }


@router.post("/constraints/clear/{user_id}")
def reset_constraints(user_id: int, x_auth_token: Optional[str] = AuthToken):
    user_id = resolve_user_id(user_id, x_auth_token)
    clear_user_constraints(user_id)
    return {
        "status": "ok",
        "user": get_user_by_id(user_id),
        "message": "Đã đặt lại toàn bộ bộ lọc hôm nay & danh sách phim đã ẩn.",
    }


@router.post("/dismiss")
def dismiss_movie(payload: DismissMovieRequest, x_auth_token: Optional[str] = AuthToken):
    payload.user_id = resolve_user_id(payload.user_id, x_auth_token)
    dismiss_movie_for_user(payload.user_id, payload.movie_id, payload.reason)
    movie = get_movie_by_id(payload.movie_id)
    genres = movie["genres"] if movie else []
    spec = get_event_spec("dismiss")
    log_user_event(
        user_id=payload.user_id,
        movie_id=payload.movie_id,
        event_type="dismiss",
        weight=float(spec["weight"]),
        genres=genres,
        time_slot=get_current_time_context()["slot"],
    )
    update_bandit_genre_arm(payload.user_id, genres, delta_alpha=0.0, delta_beta=float(spec["d_beta"]))
    app_state.record_new_interaction()
    return {"status": "ok", "message": "Đã ẩn phim này và cập nhật tín hiệu học ngầm (Bandit β) cho bạn."}


@router.post("/reset-user/{user_id}")
def reset_cold_start(user_id: int, x_auth_token: Optional[str] = AuthToken):
    user_id = resolve_user_id(user_id, x_auth_token)
    reset_user_profile(user_id)
    app_state.request_retrain()
    return {
        "status": "ok",
        "user": get_user_by_id(user_id),
        "message": "Đã đưa hồ sơ người dùng về trạng thái Cold-Start (0 tương tác).",
    }
