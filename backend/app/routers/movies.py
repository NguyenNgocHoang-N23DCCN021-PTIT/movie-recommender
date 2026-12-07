from typing import Optional
from fastapi import APIRouter, HTTPException, Query

from app.database import get_all_movies, get_movie_by_id, get_movie_reviews, get_user_ratings
from app.ml.vietnamese_nlp import normalize_vi, strip_accents
from app.state import app_state

router = APIRouter(prefix="/api/movies", tags=["Movies"])


@router.get("")
def list_movies(
    genre: Optional[str] = Query(default=None),
    country: Optional[str] = Query(default=None),
    q: Optional[str] = Query(default=None),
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
    return {"total": len(movies), "movies": movies}


@router.get("/genres")
def list_genres():
    movies = get_all_movies()
    genres = sorted({g for m in movies for g in m["genres"]})
    countries = sorted({m["country"] for m in movies})
    return {"genres": genres, "countries": countries}


@router.get("/{movie_id}")
def movie_detail(movie_id: int, user_id: int = 1):
    movie = get_movie_by_id(movie_id)
    if not movie:
        raise HTTPException(status_code=404, detail="Không tìm thấy bộ phim")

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
    user_ratings = dict(get_user_ratings(user_id))

    # Tính thống kê cảm xúc cộng đồng cho bộ phim này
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
