from fastapi import APIRouter

from app.database import insert_review, upsert_rating
from app.schemas import RatingRequest, ReviewRequest
from app.state import app_state

router = APIRouter(prefix="/api/interactions", tags=["Interactions"])


@router.post("/rate")
def rate_movie(payload: RatingRequest):
    upsert_rating(payload.user_id, payload.movie_id, payload.rating)
    app_state.retrain()
    return {
        "status": "ok",
        "message": "Đã ghi nhận đánh giá và cập nhật lại mô hình gợi ý theo thời gian thực!",
        "user_id": payload.user_id,
        "movie_id": payload.movie_id,
        "rating": payload.rating,
    }


@router.post("/review")
def submit_review(payload: ReviewRequest):
    # Phân tích cảm xúc bình luận tiếng Việt ngay lập tức
    sent = app_state.engine.nlp.analyze_sentiment(payload.content).to_dict()

    # Nếu user không chọn sao riêng, dùng implied_rating từ NLP Sentiment làm tín hiệu ẩn
    effective_rating = payload.rating if payload.rating is not None else sent["implied_rating"]
    upsert_rating(payload.user_id, payload.movie_id, effective_rating)

    saved_review = insert_review(
        user_id=payload.user_id,
        movie_id=payload.movie_id,
        content=payload.content,
        rating=effective_rating,
        sentiment=sent,
    )
    app_state.retrain()

    return {
        "status": "ok",
        "review": saved_review,
        "sentiment_analysis": sent,
        "message": "Đã phân tích cảm xúc tiếng Việt và cập nhật hồ sơ gợi ý!",
    }
