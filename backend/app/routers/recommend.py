from fastapi import APIRouter, HTTPException

from app.database import (
    get_demo_users,
    get_user_by_id,
    get_user_ratings,
    get_user_reviews,
    reset_user_profile,
    update_user_onboarding,
)
from app.schemas import MoodSearchRequest, OnboardingRequest
from app.state import app_state

router = APIRouter(prefix="/api/recommend", tags=["Recommendations"])


@router.get("/users")
def list_demo_users():
    return {"users": get_demo_users()}


@router.get("/personalized/{user_id}")
def get_personalized(user_id: int, top_k: int = 12):
    user = get_user_by_id(user_id)
    if not user:
        raise HTTPException(status_code=404, detail="Không tìm thấy người dùng")

    user_ratings = get_user_ratings(user_id)
    user_reviews = get_user_reviews(user_id)
    rec = app_state.engine.recommend_for_user(
        user_id=user_id,
        user_ratings=user_ratings,
        user_reviews=user_reviews,
        preferred_genres=user.get("preferred_genres", []),
        top_k=top_k,
    )
    rec["user"] = user
    return rec


@router.post("/mood-search")
def mood_search(payload: MoodSearchRequest):
    user_ratings = get_user_ratings(payload.user_id) if payload.user_id else []
    return app_state.engine.mood_semantic_search(
        query=payload.query,
        user_id=payload.user_id,
        user_ratings=user_ratings,
        top_k=payload.top_k,
    )


@router.post("/onboarding")
def save_onboarding(payload: OnboardingRequest):
    user = get_user_by_id(payload.user_id)
    if not user:
        raise HTTPException(status_code=404, detail="Không tìm thấy người dùng")
    update_user_onboarding(payload.user_id, payload.preferred_genres, payload.liked_movie_ids)
    # Huấn luyện lại nhanh để NCF/SVD cập nhật người dùng mới
    app_state.retrain()
    return {"status": "ok", "message": "Đã cập nhật hồ sơ sở thích ban đầu và huấn luyện lại mô hình!"}


@router.post("/reset-user/{user_id}")
def reset_cold_start(user_id: int):
    reset_user_profile(user_id)
    app_state.retrain()
    return {"status": "ok", "message": "Đã đưa hồ sơ người dùng về trạng thái Cold-Start (0 tương tác)."}
