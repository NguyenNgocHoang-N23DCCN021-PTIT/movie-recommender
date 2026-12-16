r"""
Nạp toàn bộ dữ liệu thật từ MovieLens 100K + TMDB tiếng Việt (`movielens_tmdb_vi.json` & `ratings.csv`)
vào cơ sở dữ liệu `backend/data/cinemind.db`.

Chạy:
    cd backend
    .\.venv\Scripts\python.exe data/load_movielens_to_db.py
"""

from __future__ import annotations
import json
import random
import sys
from pathlib import Path
import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.database import get_conn, init_db
from app.ml.vietnamese_nlp import VietnameseNLP
from data.seed_dataset import DEMO_USERS, TASTE_CLUSTERS

EXTERNAL_DIR = BACKEND_DIR / "data" / "external"
TMDB_JSON = EXTERNAL_DIR / "movielens_tmdb_vi.json"
RATINGS_CSV = EXTERNAL_DIR / "ml-latest-small" / "ratings.csv"

# Ánh xạ thể loại TMDB tiếng Việt -> Thể loại chuẩn của hệ thống NLP & UI
TMDB_GENRE_MAP = {
    "Phim Hài": "Hài hước",
    "Phim Chính Kịch": "Tâm lý",
    "Phim Lãng Mạn": "Lãng mạn",
    "Phim Hình Sự": "Hình sự",
    "Phim Hành Động": "Hành động",
    "Phim Phiêu Lưu": "Phiêu lưu",
    "Phim Khoa Học Viễn Tưởng": "Khoa học viễn tưởng",
    "Phim Kinh Dị": "Kinh dị",
    "Phim Gây Cấn": "Giật gân",
    "Phim Bí Ẩn": "Bí ẩn",
    "Phim Hoạt Hình": "Hoạt hình",
    "Phim Gia Đình": "Gia đình",
    "Phim Giả Tượng": "Giả tưởng",
    "Phim Lịch Sử": "Lịch sử",
    "Phim Chiến Tranh": "Lịch sử",
    "Phim Nhạc": "Âm nhạc",
    "Phim Tài Liệu": "Tâm lý",
    "Phim Miền Tây": "Phiêu lưu",
    "Comedy": "Hài hước",
    "Drama": "Tâm lý",
    "Romance": "Lãng mạn",
    "Crime": "Hình sự",
    "Action": "Hành động",
    "Adventure": "Phiêu lưu",
    "Science Fiction": "Khoa học viễn tưởng",
    "Horror": "Kinh dị",
    "Thriller": "Giật gân",
    "Mystery": "Bí ẩn",
    "Animation": "Hoạt hình",
    "Family": "Gia đình",
    "Fantasy": "Giả tưởng",
    "History": "Lịch sử",
    "War": "Lịch sử",
    "Music": "Âm nhạc",
}

GENRE_TO_MOODS = {
    "Khoa học viễn tưởng": ["hack não", "mãn nhãn", "sáng tạo"],
    "Bí ẩn": ["bí ẩn", "hack não", "căng thẳng"],
    "Giật gân": ["căng thẳng", "kịch tính"],
    "Hoạt hình": ["chữa lành", "nhẹ nhàng", "ấm áp"],
    "Gia đình": ["ấm áp", "chữa lành", "gia đình", "cảm động"],
    "Hài hước": ["vui vẻ", "nhẹ nhàng"],
    "Lãng mạn": ["lãng mạn", "cảm động", "sâu lắng"],
    "Tâm lý": ["sâu lắng", "cảm động", "truyền cảm hứng"],
    "Hành động": ["mãn nhãn", "kịch tính", "căng thẳng"],
    "Kinh dị": ["rùng rợn", "u ám", "căng thẳng"],
    "Phiêu lưu": ["hùng tráng", "kỳ diệu"],
    "Giả tưởng": ["kỳ diệu", "sáng tạo"],
    "Âm nhạc": ["chữa lành", "truyền cảm hứng", "ấm áp"],
    "Hình sự": ["kịch tính", "căng thẳng", "u ám"],
    "Lịch sử": ["sâu lắng", "hùng tráng"],
}


def map_genres(raw_genres: list[str]) -> list[str]:
    mapped = []
    for g in raw_genres:
        canon = TMDB_GENRE_MAP.get(g, g.replace("Phim ", "").strip())
        if canon and canon not in mapped:
            mapped.append(canon)
    return mapped or ["Tâm lý"]


def infer_moods(genres: list[str], overview: str) -> list[str]:
    moods = []
    for g in genres:
        for m in GENRE_TO_MOODS.get(g, []):
            if m not in moods:
                moods.append(m)
    ov_low = overview.lower()
    if any(k in ov_low for k in ["giấc mơ", "thời gian", "bí mật", "lừa", "ảo giác", "tâm trí"]):
        if "hack não" not in moods:
            moods.insert(0, "hack não")
    if any(k in ov_low for k in ["chữa lành", "bình yên", "tuổi thơ", "tình bạn", "ấm áp"]):
        if "chữa lành" not in moods:
            moods.insert(0, "chữa lành")
    return moods[:5] or ["sâu lắng"]


def load_real_dataset():
    if not TMDB_JSON.exists():
        raise FileNotFoundError(f"Không tìm thấy {TMDB_JSON}. Hãy chạy fetch_movielens_tmdb.py trước.")
    if not RATINGS_CSV.exists():
        raise FileNotFoundError(f"Không tìm thấy {RATINGS_CSV}.")

    movies_raw = json.loads(TMDB_JSON.read_text(encoding="utf-8"))
    ratings_df = pd.read_csv(RATINGS_CSV)

    valid_movie_ids = {int(m["id"]) for m in movies_raw}
    ratings_df = ratings_df[ratings_df["movieId"].isin(valid_movie_ids)].copy()

    init_db()
    conn = get_conn()
    cur = conn.cursor()

    # Xóa dữ liệu mẫu cũ để nạp sạch dữ liệu thật MovieLens + TMDB
    cur.executescript("DELETE FROM reviews; DELETE FROM ratings; DELETE FROM movies; DELETE FROM users;")

    # Nạp sẵn cache chuyên gia & doanh thu nếu đã từng tải
    critic_cache = {}
    critic_file = EXTERNAL_DIR / "critic_scores.json"
    if critic_file.exists():
        critic_cache = json.loads(critic_file.read_text(encoding="utf-8"))
    rev_cache = {}
    rev_file = EXTERNAL_DIR / "revenue_cache.json"
    if rev_file.exists():
        rev_cache = json.loads(rev_file.read_text(encoding="utf-8"))

    # 1. Nạp danh sách phim tiếng Việt từ TMDB
    normalized_movies = []
    for m in movies_raw:
        genres = map_genres(m.get("genres", []))
        overview = (m.get("overview_vi") or "").strip() or f"Bộ phim {m['title_vi']} ({m.get('year', 2000)})."
        moods = infer_moods(genres, overview)
        if "hack não" in moods and "Hack não" not in genres and any(g in genres for g in ["Khoa học viễn tưởng", "Bí ẩn", "Giật gân"]):
            genres.append("Hack não")

        cinfo = critic_cache.get(str(m["id"]), {})
        rinfo = rev_cache.get(str(m["id"]), {})
        pop = float(rinfo.get("popularity") or m.get("popularity") or 50.0)
        year = int(m.get("year") or 2000)
        vc = int(rinfo.get("vote_count") or m.get("vote_count") or 0)
        tr_score = round(pop * 1.4 + max(0.0, (year - 1995) * 0.65) + min(30.0, vc / 800.0), 2)

        rec = {
            "id": int(m["id"]),
            "title_vi": m["title_vi"],
            "title_en": m["title_en"],
            "year": year,
            "runtime": int(m.get("runtime") or 110),
            "genres": genres,
            "director": m.get("director") or "Đang cập nhật",
            "cast": m.get("cast") or [],
            "moods": moods,
            "overview_vi": overview,
            "poster_url": m.get("poster_url") or "",
            "backdrop_url": m.get("backdrop_url") or "",
            "vote_average": float(rinfo.get("vote_average") or m.get("vote_average") or 7.5),
            "popularity": pop,
            "country": "Quốc tế",
            "metascore": cinfo.get("metascore"),
            "rotten_tomatoes": cinfo.get("rotten_tomatoes"),
            "awards": cinfo.get("awards", ""),
            "revenue": int(rinfo.get("revenue") or m.get("revenue") or 0),
            "budget": int(rinfo.get("budget") or m.get("budget") or 0),
            "vote_count": vc,
            "trending_score": tr_score,
        }
        normalized_movies.append(rec)
        cur.execute(
            """
            INSERT OR REPLACE INTO movies
            (id, title_vi, title_en, year, runtime, genres, director, cast_list, moods,
             overview_vi, poster_url, backdrop_url, vote_average, popularity, country,
             metascore, rotten_tomatoes, awards, revenue, budget, vote_count, trending_score)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec["id"],
                rec["title_vi"],
                rec["title_en"],
                rec["year"],
                rec["runtime"],
                json.dumps(rec["genres"], ensure_ascii=False),
                rec["director"],
                json.dumps(rec["cast"], ensure_ascii=False),
                json.dumps(rec["moods"], ensure_ascii=False),
                rec["overview_vi"],
                rec["poster_url"],
                rec["backdrop_url"],
                rec["vote_average"],
                rec["popularity"],
                rec["country"],
                rec["metascore"],
                rec["rotten_tomatoes"],
                rec["awards"],
                rec["revenue"],
                rec["budget"],
                rec["vote_count"],
                rec["trending_score"],
            ),
        )

    # 2. Nạp 4 Demo Users (ID 1..4) để giữ tính năng đổi hồ sơ demo mượt mà trên Web UI
    for u in DEMO_USERS:
        status = "pending" if u["id"] == 4 else "completed"
        cur.execute(
            "INSERT INTO users (id, username, display_name, cluster, is_demo, onboarding_status) VALUES (?, ?, ?, ?, 1, ?)",
            (u["id"], u["username"], u["display_name"], u["cluster"], status),
        )

    # Sinh lịch sử rating + review tiếng Việt mẫu cho 3 Demo Users đầu từ 500 phim thật (User 4 giữ Cold-Start)
    rng = random.Random(42)
    nlp = VietnameseNLP()
    demo_reviews_count = 0
    for u in DEMO_USERS[:3]:
        cluster = TASTE_CLUSTERS[u["cluster"]]
        preferred = [m["id"] for m in normalized_movies if set(m["genres"]) & cluster["preferred_genres"]]
        others = [m["id"] for m in normalized_movies if m["id"] not in preferred]

        for mid in rng.sample(preferred, min(14, len(preferred))):
            score = rng.choice([4.0, 4.5, 5.0])
            cur.execute("INSERT OR REPLACE INTO ratings (user_id, movie_id, rating) VALUES (?, ?, ?)", (u["id"], mid, score))
            if rng.random() < 0.4:
                txt = rng.choice(cluster["sample_reviews_pos"])
                sent = nlp.analyze_sentiment(txt)
                cur.execute(
                    """
                    INSERT INTO reviews
                    (user_id, movie_id, content, rating, sentiment_label, sentiment_label_vi,
                     sentiment_score, confidence, implied_rating, nlp_engine)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (u["id"], mid, txt, score, sent.label, sent.label_vi, sent.score, sent.confidence, sent.implied_rating, sent.engine),
                )
                demo_reviews_count += 1

        for mid in rng.sample(others, min(4, len(others))):
            score = rng.choice([1.5, 2.0, 2.5])
            cur.execute("INSERT OR REPLACE INTO ratings (user_id, movie_id, rating) VALUES (?, ?, ?)", (u["id"], mid, score))

    # 3. Nạp toàn bộ người dùng & ratings thật từ MovieLens 100K (dịch ID +100 để không trùng Demo Users)
    ml_users = sorted(ratings_df["userId"].unique())
    cur.executemany(
        "INSERT OR REPLACE INTO users (id, username, display_name, cluster, is_demo) VALUES (?, ?, ?, -1, 0)",
        [(int(uid) + 100, f"ml_user_{int(uid)}", f"MovieLens User #{int(uid)}") for uid in ml_users],
    )

    # Giữ timestamp gốc của MovieLens làm updated_at để có thể chia train/test THEO THỜI GIAN (tránh rò rỉ tương lai)
    rating_rows = [
        (
            int(row.userId) + 100,
            int(row.movieId),
            float(row.rating),
            pd.to_datetime(int(row.timestamp), unit="s").strftime("%Y-%m-%d %H:%M:%S"),
        )
        for row in ratings_df.itertuples(index=False)
    ]
    cur.executemany(
        "INSERT OR REPLACE INTO ratings (user_id, movie_id, rating, updated_at) VALUES (?, ?, ?, ?)",
        rating_rows,
    )

    conn.commit()
    conn.close()

    print("=" * 60)
    print("ĐÃ NẠP DỮ LIỆU THẬT MOVIELENS + TMDB TIẾNG VIỆT VÀO SQLITE!")
    print(f"  • Số phim tiếng Việt: {len(normalized_movies)}")
    print(f"  • Số người dùng thật (MovieLens): {len(ml_users)} (+ 4 Demo Users)")
    print(f"  • Tổng số ratings thật MovieLens: {len(rating_rows):,}")
    print(f"  • Reviews tiếng Việt mẫu cho Demo Users: {demo_reviews_count}")
    print("=" * 60)


if __name__ == "__main__":
    load_real_dataset()
