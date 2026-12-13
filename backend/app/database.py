"""
Tầng Cơ sở dữ liệu SQLite (users, movies, ratings, reviews, user_preferences).
Tự động khởi tạo và seed dữ liệu tiếng Việt + đánh giá + phân tích cảm xúc bình luận lần đầu chạy.
"""

from __future__ import annotations
import json
import sqlite3
from typing import Dict, List, Optional, Tuple

from app.config import DB_PATH
from app.ml.vietnamese_nlp import VietnameseNLP
from data.seed_dataset import MOVIES_DATA, generate_synthetic_interactions


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(force_reseed: bool = False):
    conn = get_conn()
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            display_name TEXT NOT NULL,
            cluster INTEGER DEFAULT -1,
            is_demo INTEGER DEFAULT 0,
            preferred_genres TEXT DEFAULT '[]',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS movies (
            id INTEGER PRIMARY KEY,
            title_vi TEXT NOT NULL,
            title_en TEXT NOT NULL,
            year INTEGER NOT NULL,
            runtime INTEGER DEFAULT 110,
            genres TEXT NOT NULL,
            director TEXT NOT NULL,
            cast_list TEXT NOT NULL,
            moods TEXT NOT NULL,
            overview_vi TEXT NOT NULL,
            poster_url TEXT NOT NULL,
            backdrop_url TEXT NOT NULL,
            vote_average REAL DEFAULT 7.5,
            popularity REAL DEFAULT 80.0,
            country TEXT DEFAULT 'Mỹ',
            metascore INTEGER,
            rotten_tomatoes INTEGER,
            awards TEXT DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS ratings (
            user_id INTEGER NOT NULL,
            movie_id INTEGER NOT NULL,
            rating REAL NOT NULL,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (user_id, movie_id)
        );

        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            movie_id INTEGER NOT NULL,
            content TEXT NOT NULL,
            rating REAL,
            sentiment_label TEXT DEFAULT 'NEU',
            sentiment_label_vi TEXT DEFAULT 'Trung lập',
            sentiment_score REAL DEFAULT 0.0,
            confidence REAL DEFAULT 0.5,
            implied_rating REAL DEFAULT 3.0,
            nlp_engine TEXT DEFAULT 'vietnamese-nlp-hybrid-lexicon',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    conn.commit()

    # Migration an toàn cho CSDL cũ: thêm cột điểm chuyên gia nếu chưa có
    existing_cols = {row[1] for row in cur.execute("PRAGMA table_info(movies)").fetchall()}
    if "metascore" not in existing_cols:
        cur.execute("ALTER TABLE movies ADD COLUMN metascore INTEGER")
    if "rotten_tomatoes" not in existing_cols:
        cur.execute("ALTER TABLE movies ADD COLUMN rotten_tomatoes INTEGER")
    if "awards" not in existing_cols:
        cur.execute("ALTER TABLE movies ADD COLUMN awards TEXT DEFAULT ''")
    conn.commit()

    count = cur.execute("SELECT COUNT(*) FROM movies").fetchone()[0]
    if count == 0 or force_reseed:
        if force_reseed:
            cur.executescript("DELETE FROM reviews; DELETE FROM ratings; DELETE FROM movies; DELETE FROM users;")
        _seed_data(conn)
    conn.close()


def _seed_data(conn: sqlite3.Connection):
    cur = conn.cursor()
    nlp = VietnameseNLP()

    for m in MOVIES_DATA:
        cur.execute(
            """
            INSERT OR REPLACE INTO movies
            (id, title_vi, title_en, year, runtime, genres, director, cast_list, moods,
             overview_vi, poster_url, backdrop_url, vote_average, popularity, country)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                m["id"],
                m["title_vi"],
                m["title_en"],
                m["year"],
                m["runtime"],
                json.dumps(m["genres"], ensure_ascii=False),
                m["director"],
                json.dumps(m["cast"], ensure_ascii=False),
                json.dumps(m["moods"], ensure_ascii=False),
                m["overview_vi"],
                m["poster_url"],
                m["backdrop_url"],
                m["vote_average"],
                m["popularity"],
                m["country"],
            ),
        )

    users, ratings, reviews = generate_synthetic_interactions(seed=42, num_synthetic_users=220)

    for u in users:
        cur.execute(
            """
            INSERT OR REPLACE INTO users (id, username, display_name, cluster, is_demo)
            VALUES (?, ?, ?, ?, ?)
            """,
            (u["id"], u["username"], u["display_name"], u["cluster"], u["is_demo"]),
        )

    cur.executemany(
        "INSERT OR REPLACE INTO ratings (user_id, movie_id, rating) VALUES (?, ?, ?)",
        ratings,
    )

    for uid, mid, content, score in reviews:
        sent = nlp.analyze_sentiment(content)
        cur.execute(
            """
            INSERT INTO reviews
            (user_id, movie_id, content, rating, sentiment_label, sentiment_label_vi,
             sentiment_score, confidence, implied_rating, nlp_engine)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uid,
                mid,
                content,
                score,
                sent.label,
                sent.label_vi,
                sent.score,
                sent.confidence,
                sent.implied_rating,
                sent.engine,
            ),
        )

    conn.commit()
    print(f"[Database] Đã seed {len(MOVIES_DATA)} phim, {len(users)} users, {len(ratings)} ratings, {len(reviews)} reviews.")


def _row_to_movie(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "title_vi": row["title_vi"],
        "title_en": row["title_en"],
        "year": row["year"],
        "runtime": row["runtime"],
        "genres": json.loads(row["genres"]),
        "director": row["director"],
        "cast": json.loads(row["cast_list"]),
        "moods": json.loads(row["moods"]),
        "overview_vi": row["overview_vi"],
        "poster_url": row["poster_url"],
        "backdrop_url": row["backdrop_url"],
        "vote_average": row["vote_average"],
        "popularity": row["popularity"],
        "country": row["country"],
        "metascore": row["metascore"] if "metascore" in row.keys() else None,
        "rotten_tomatoes": row["rotten_tomatoes"] if "rotten_tomatoes" in row.keys() else None,
        "awards": (row["awards"] or "") if "awards" in row.keys() else "",
    }


def get_all_movies() -> List[dict]:
    conn = get_conn()
    rows = conn.execute("SELECT * FROM movies ORDER BY popularity DESC").fetchall()
    conn.close()
    return [_row_to_movie(r) for r in rows]


def get_movie_by_id(movie_id: int) -> Optional[dict]:
    conn = get_conn()
    row = conn.execute("SELECT * FROM movies WHERE id = ?", (movie_id,)).fetchone()
    conn.close()
    return _row_to_movie(row) if row else None


def get_all_ratings() -> List[Tuple[int, int, float]]:
    conn = get_conn()
    rows = conn.execute("SELECT user_id, movie_id, rating FROM ratings").fetchall()
    conn.close()
    return [(r["user_id"], r["movie_id"], float(r["rating"])) for r in rows]


def get_user_ratings(user_id: int) -> List[Tuple[int, float]]:
    conn = get_conn()
    rows = conn.execute("SELECT movie_id, rating FROM ratings WHERE user_id = ?", (user_id,)).fetchall()
    conn.close()
    return [(r["movie_id"], float(r["rating"])) for r in rows]


def get_user_reviews(user_id: int) -> List[dict]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT * FROM reviews WHERE user_id = ? ORDER BY created_at DESC", (user_id,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_movie_reviews(movie_id: int, limit: int = 20) -> List[dict]:
    conn = get_conn()
    rows = conn.execute(
        """
        SELECT r.*, u.display_name, u.username
        FROM reviews r
        JOIN users u ON u.id = r.user_id
        WHERE r.movie_id = ?
        ORDER BY r.created_at DESC
        LIMIT ?
        """,
        (movie_id, limit),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_demo_users() -> List[dict]:
    conn = get_conn()
    rows = conn.execute(
        """
        SELECT u.*, COUNT(r.movie_id) AS rating_count
        FROM users u
        LEFT JOIN ratings r ON r.user_id = u.id
        WHERE u.is_demo = 1
        GROUP BY u.id
        ORDER BY u.id ASC
        """
    ).fetchall()
    conn.close()
    out = []
    for r in rows:
        d = dict(r)
        d["preferred_genres"] = json.loads(d.get("preferred_genres") or "[]")
        out.append(d)
    return out


def get_user_by_id(user_id: int) -> Optional[dict]:
    conn = get_conn()
    row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
    conn.close()
    if not row:
        return None
    d = dict(row)
    d["preferred_genres"] = json.loads(d.get("preferred_genres") or "[]")
    return d


def upsert_rating(user_id: int, movie_id: int, rating: float):
    conn = get_conn()
    conn.execute(
        """
        INSERT INTO ratings (user_id, movie_id, rating, updated_at)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        ON CONFLICT(user_id, movie_id) DO UPDATE SET
            rating = excluded.rating,
            updated_at = CURRENT_TIMESTAMP
        """,
        (user_id, movie_id, rating),
    )
    conn.commit()
    conn.close()


def insert_review(
    user_id: int,
    movie_id: int,
    content: str,
    rating: Optional[float],
    sentiment: dict,
) -> dict:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO reviews
        (user_id, movie_id, content, rating, sentiment_label, sentiment_label_vi,
         sentiment_score, confidence, implied_rating, nlp_engine)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            movie_id,
            content,
            rating,
            sentiment["label"],
            sentiment["label_vi"],
            sentiment["score"],
            sentiment["confidence"],
            sentiment["implied_rating"],
            sentiment["engine"],
        ),
    )
    review_id = cur.lastrowid
    conn.commit()
    row = cur.execute(
        """
        SELECT r.*, u.display_name, u.username
        FROM reviews r JOIN users u ON u.id = r.user_id
        WHERE r.id = ?
        """,
        (review_id,),
    ).fetchone()
    conn.close()
    return dict(row)


def update_user_onboarding(user_id: int, preferred_genres: List[str], liked_movie_ids: List[int]):
    conn = get_conn()
    conn.execute(
        "UPDATE users SET preferred_genres = ? WHERE id = ?",
        (json.dumps(preferred_genres, ensure_ascii=False), user_id),
    )
    for mid in liked_movie_ids:
        conn.execute(
            """
            INSERT INTO ratings (user_id, movie_id, rating, updated_at)
            VALUES (?, ?, 4.5, CURRENT_TIMESTAMP)
            ON CONFLICT(user_id, movie_id) DO UPDATE SET rating = 4.5, updated_at = CURRENT_TIMESTAMP
            """,
            (user_id, mid),
        )
    conn.commit()
    conn.close()


def reset_user_profile(user_id: int):
    conn = get_conn()
    conn.execute("DELETE FROM ratings WHERE user_id = ?", (user_id,))
    conn.execute("DELETE FROM reviews WHERE user_id = ?", (user_id,))
    conn.execute("UPDATE users SET preferred_genres = '[]' WHERE id = ?", (user_id,))
    conn.commit()
    conn.close()
