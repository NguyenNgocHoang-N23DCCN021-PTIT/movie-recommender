from typing import Optional
from fastapi import APIRouter, HTTPException, Query, Request

from app.auth import AuthToken, viewer_id
from app.config import settings
from app.database import (
    get_all_movies,
    get_conn,
    get_movie_by_id,
    get_movie_reviews,
    get_user_by_id,
    get_user_positive_chat_memories,
    get_user_ratings,
)
from app.ml.hybrid_engine import format_revenue_short
from app.ml.vietnamese_nlp import normalize_vi, strip_accents
from app.schemas import AIReviewRequest
from app.security import check_llm_model, client_ip, limiter
from app.state import app_state

router = APIRouter(prefix="/api/movies", tags=["Movies"])


@router.get("")
def list_movies(
    genre: Optional[str] = Query(default=None),
    country: Optional[str] = Query(default=None),
    q: Optional[str] = Query(default=None),
    sort: Optional[str] = Query(default="popularity"),
    limit: int = Query(default=60, ge=1, le=1000),
):
    movies = get_all_movies()
    if genre and genre != "Tất cả":
        movies = [m for m in movies if genre in m["genres"]]
    if country and country != "Tất cả":
        movies = [m for m in movies if m["country"] == country]
    if q and q.strip():
        qn = strip_accents(normalize_vi(q))
        movies = [
            m
            for m in movies
            if qn in strip_accents(normalize_vi(m["title_vi"] + " " + m["title_en"] + " " + m["director"]))
        ]

    if sort == "revenue":
        movies.sort(key=lambda m: -(m.get("revenue") or 0))
    elif sort == "critics":
        movies.sort(key=lambda m: -((m.get("metascore") or 0) * 0.6 + (m.get("rotten_tomatoes") or 0) * 0.4))
    elif sort == "rating":
        movies.sort(key=lambda m: -(m.get("vote_average") or 0))
    elif sort == "year":
        movies.sort(key=lambda m: -(m.get("year") or 0))
    else:
        movies.sort(key=lambda m: -(m.get("trending_score") or m.get("popularity") or 0))

    total = len(movies)
    return {"total": total, "movies": movies[:limit]}


@router.get("/rankings")
def get_movie_rankings(top_n: int = Query(default=12, ge=10, le=20)):
    """
    Các bảng xếp hạng chuẩn web điện ảnh thực tế (Netflix / IMDb / Box Office Mojo / Rotten Tomatoes):
    - Top Trending hiện tại
    - Top Doanh thu phòng vé toàn cầu (Box Office)
    - Top Chuyên gia đánh giá cao nhất (Metacritic + Rotten Tomatoes)
    - Top Khán giả yêu thích nhất (Bayesian Weighted Rating chuẩn IMDb Top 250)
    - Top Phim đoạt giải Oscar
    """
    movies = get_all_movies()

    def _enrich(m: dict, rank: int, badge: str) -> dict:
        out = dict(m)
        out["rank"] = rank
        out["rank_badge"] = badge
        out["revenue_formatted"] = format_revenue_short(m.get("revenue") or 0)
        return out

    # 1. Top Trending hiện tại
    trending_sorted = sorted(
        movies,
        key=lambda m: -(m.get("trending_score") or m.get("popularity") or 0.0),
    )[:top_n]
    trending = [_enrich(m, i + 1, f"#{i + 1} Trending") for i, m in enumerate(trending_sorted)]

    # 2. Top Doanh thu phòng vé cao nhất (Box Office Mojo style)
    rev_sorted = sorted(
        [m for m in movies if (m.get("revenue") or 0) > 0],
        key=lambda m: -(m.get("revenue") or 0),
    )[:top_n]
    box_office = [
        _enrich(m, i + 1, format_revenue_short(m.get("revenue") or 0))
        for i, m in enumerate(rev_sorted)
    ]

    # 3. Top Chuyên gia đánh giá cao nhất (Critics' Choice: Metascore + Rotten Tomatoes)
    critics_pool = [
        m for m in movies if m.get("metascore") is not None and m.get("rotten_tomatoes") is not None
    ]
    critics_sorted = sorted(
        critics_pool,
        key=lambda m: -(0.55 * m["metascore"] + 0.45 * m["rotten_tomatoes"] + 0.2 * m["vote_average"]),
    )[:top_n]
    critics_choice = [
        _enrich(m, i + 1, f"MC {m['metascore']} · 🍅 {m['rotten_tomatoes']}%")
        for i, m in enumerate(critics_sorted)
    ]

    # 4. Top Khán giả bình chọn cao nhất (IMDb Bayesian Weighted Rating)
    C = sum(m["vote_average"] for m in movies) / max(1, len(movies))
    min_votes = 1500
    def _bayes_rating(m: dict) -> float:
        v = max(100, int(m.get("vote_count") or 0))
        R = float(m.get("vote_average") or 7.0)
        return (v / (v + min_votes)) * R + (min_votes / (v + min_votes)) * C

    top_rated_sorted = sorted(movies, key=lambda m: -_bayes_rating(m))[:top_n]
    top_rated = [_enrich(m, i + 1, f"★ {m['vote_average']}/10") for i, m in enumerate(top_rated_sorted)]

    # 5. Top Phim đoạt giải Oscar
    oscar_pool = [
        m for m in movies if "won" in (m.get("awards") or "").lower() and "oscar" in (m.get("awards") or "").lower()
    ]
    oscar_sorted = sorted(
        oscar_pool,
        key=lambda m: -((m.get("metascore") or 75) * 0.5 + (m.get("vote_average") or 7.5) * 5.0),
    )[:top_n]
    oscar_winners = [_enrich(m, i + 1, "🏆 Oscar") for i, m in enumerate(oscar_sorted)]

    # Chỉ gắn nhãn "(dữ liệu mẫu)" khi đang chạy bộ 60 phim seed cục bộ (chưa nạp 999 phim thật TMDB/OMDb)
    sample_tag = " (dữ liệu mẫu)" if len(movies) <= 100 else ""

    return {
        "total_catalog": len(movies),
        "is_sample_catalog": len(movies) <= 100,
        "charts": {
            "trending": {
                "title": "Top Trending Hiện Tại",
                "subtitle": "Những bộ phim đang được tìm kiếm & quan tâm nhiều nhất tuần này",
                "items": trending,
            },
            "box_office": {
                "title": f"Top Doanh Thu Phòng Vé Toàn Cầu{sample_tag}",
                "subtitle": "Bảng xếp hạng bom tấn ăn khách nhất lịch sử điện ảnh (Box Office USD)",
                "items": box_office,
            },
            "critics_choice": {
                "title": f"Top Chuyên Gia Đánh Giá Cao Nhất{sample_tag}",
                "subtitle": "Tuyển chọn kiệt tác dẫn đầu Metacritic (Metascore) & Rotten Tomatoes",
                "items": critics_choice,
            },
            "top_rated": {
                "title": "Top Khán Giả Yêu Thích Nhất",
                "subtitle": "Xếp hạng theo điểm bình chọn trọng số chuẩn IMDb Top 250",
                "items": top_rated,
            },
            "oscar_winners": {
                "title": f"Kiệt Tác Đoạt Giải Oscar{sample_tag}",
                "subtitle": "Những tác phẩm xuất sắc từng chiến thắng tượng vàng Viện Hàn Lâm",
                "items": oscar_winners,
            },
        },
    }


@router.get("/genres")
def list_genres():
    movies = get_all_movies()
    genres = sorted({g for m in movies for g in m["genres"]})
    countries = sorted({m["country"] for m in movies})
    return {"genres": genres, "countries": countries}


@router.get("/{movie_id}")
def movie_detail(movie_id: int, user_id: Optional[int] = None, x_auth_token: Optional[str] = AuthToken):
    movie = get_movie_by_id(movie_id)
    if not movie:
        raise HTTPException(status_code=404, detail="Không tìm thấy bộ phim")
    movie["revenue_formatted"] = format_revenue_short(movie.get("revenue") or 0)

    sim_pairs = app_state.engine.semantic.get_similar_movies(movie_id, top_k=6)
    similar_movies = []
    for sim_id, sim_score in sim_pairs:
        sm = app_state.engine.movie_by_id.get(sim_id)
        if sm:
            similar_movies.append({
                "movie": sm,
                "similarity": round(float(sim_score), 3),
                "match_percent": min(99, max(60, int(round(55 + sim_score * 50)))),
            })

    reviews = get_movie_reviews(movie_id)
    uid = viewer_id(user_id, x_auth_token)
    user_ratings = dict(get_user_ratings(uid)) if uid else {}

    pos_cnt = sum(1 for r in reviews if r["sentiment_label"] == "POS")
    neg_cnt = sum(1 for r in reviews if r["sentiment_label"] == "NEG")
    neu_cnt = len(reviews) - pos_cnt - neg_cnt

    return {
        "movie": movie,
        "user_rating": user_ratings.get(movie_id),
        "similar_movies": similar_movies,
        "reviews": reviews,
        "sentiment_summary": {
            "total": len(reviews),
            "positive": pos_cnt,
            "neutral": neu_cnt,
            "negative": neg_cnt,
        },
    }


@router.post("/{movie_id}/ai-review")
async def generate_ai_movie_review(
    movie_id: int, payload: AIReviewRequest, request: Request, x_auth_token: Optional[str] = AuthToken
):
    uid = viewer_id(payload.user_id, x_auth_token)
    limiter.check(f"llm:{uid or client_ip(request)}", limit=settings.CHAT_LIMIT_PER_MINUTE, window_s=60)
    movie = get_movie_by_id(movie_id)
    if not movie:
        raise HTTPException(status_code=404, detail="Không tìm thấy bộ phim")

    # Lấy thống kê đánh giá thực tế từ cộng đồng MovieLens cho bộ phim này
    conn = get_conn()
    row = conn.execute(
        "SELECT COUNT(*) AS cnt, AVG(rating) AS avg_r FROM ratings WHERE movie_id = ?",
        (movie_id,),
    ).fetchone()
    conn.close()
    ml_stats = {
        "count": int(row["cnt"] or 0) if row else 0,
        "avg_rating": round(float(row["avg_r"]), 2) if row and row["avg_r"] is not None else None,
    }

    community_reviews = get_movie_reviews(movie_id, limit=10)
    predicted_score = round(app_state.engine.lightgcn.predict(uid, movie_id), 2) if uid else None

    # Tài khoản dùng thử có nhiều người dùng chung: câu cũ có thể là chat của người khác
    user_memories = get_user_positive_chat_memories(uid, limit=2) if uid and not get_user_by_id(uid)["is_demo"] else []
    return await app_state.chatbot.generate_dual_movie_review(
        movie=movie,
        perspective=payload.perspective,
        ml_stats=ml_stats,
        community_reviews=community_reviews,
        user_predicted_score=predicted_score,
        override_ollama_model=check_llm_model(payload.ollama_model),
        user_memories=user_memories,
    )
