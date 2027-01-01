"""
Tầng Cơ sở dữ liệu SQLite:
- users (kèm mật khẩu hash PBKDF2, trạng thái Cold-Start onboarding, sở thích & ràng buộc hôm nay)
- auth_sessions (token đăng nhập bền vững)
- movies (kèm điểm chuyên gia Metascore/Rotten Tomatoes/Awards + Doanh thu phòng vé revenue/budget/vote_count/trending)
- ratings, reviews (kèm phân tích cảm xúc tiếng Việt)
- dismissed_movies (phim người dùng bấm 'Không quan tâm / Ẩn khỏi đề xuất')
"""

from __future__ import annotations
import datetime
import hashlib
import hmac
import json
import secrets
import sqlite3
import time
from typing import Dict, List, Optional, Tuple

from app.config import DB_PATH, settings
from app.ml.vietnamese_nlp import VietnameseNLP
from data.seed_dataset import MOVIES_DATA, generate_synthetic_interactions, sample_critic_fields


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


PBKDF2_ITERATIONS = 600_000
_LEGACY_ITERATIONS = 100_000  # tài khoản tạo trước bản này: "salt$hash"


def hash_password(password: str) -> str:
    """PBKDF2-HMAC-SHA256, 600.000 vòng (mức OWASP Password Storage Cheat Sheet khuyến nghị)."""
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), PBKDF2_ITERATIONS)
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt}${dk.hex()}"


def needs_rehash(stored_hash: str) -> bool:
    return not (stored_hash or "").startswith(f"pbkdf2_sha256${PBKDF2_ITERATIONS}$")


def verify_password(password: str, stored_hash: str) -> bool:
    if not stored_hash or "$" not in stored_hash:
        return False
    parts = stored_hash.split("$")
    if len(parts) == 4 and parts[0] == "pbkdf2_sha256" and parts[1].isdigit():
        iterations, salt, expected = int(parts[1]), parts[2], parts[3]
    elif len(parts) == 2:
        iterations, (salt, expected) = _LEGACY_ITERATIONS, parts
    else:
        return False
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), iterations)
    return hmac.compare_digest(dk.hex(), expected)


def _today_str() -> str:
    return datetime.date.today().isoformat()


def init_db(force_reseed: bool = False):
    conn = get_conn()
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            display_name TEXT NOT NULL,
            password_hash TEXT DEFAULT '',
            cluster INTEGER DEFAULT -1,
            is_demo INTEGER DEFAULT 0,
            onboarding_status TEXT DEFAULT 'pending',
            preferred_genres TEXT DEFAULT '[]',
            preferred_moods TEXT DEFAULT '[]',
            excluded_genres TEXT DEFAULT '[]',
            excluded_until TEXT DEFAULT '',
            today_moods TEXT DEFAULT '[]',
            today_rule_text TEXT DEFAULT '',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS auth_sessions (
            token TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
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
            awards TEXT DEFAULT '',
            revenue INTEGER DEFAULT 0,
            budget INTEGER DEFAULT 0,
            vote_count INTEGER DEFAULT 0,
            trending_score REAL DEFAULT 0.0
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

        CREATE TABLE IF NOT EXISTS dismissed_movies (
            user_id INTEGER NOT NULL,
            movie_id INTEGER NOT NULL,
            reason TEXT DEFAULT '',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (user_id, movie_id)
        );

        CREATE TABLE IF NOT EXISTS user_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            movie_id INTEGER NOT NULL,
            event_type TEXT NOT NULL,
            weight REAL NOT NULL,
            dwell_seconds REAL DEFAULT 0.0,
            time_slot TEXT DEFAULT '',
            genres_json TEXT DEFAULT '[]',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS bandit_genre_stats (
            user_id INTEGER NOT NULL,
            genre TEXT NOT NULL,
            alpha REAL DEFAULT 1.0,
            beta REAL DEFAULT 1.0,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (user_id, genre)
        );

        CREATE TABLE IF NOT EXISTS model_versions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            version_tag TEXT NOT NULL,
            new_interactions INTEGER DEFAULT 0,
            ndcg_at_10 REAL DEFAULT 0.0,
            precision_at_10 REAL DEFAULT 0.0,
            rmse REAL DEFAULT 0.0,
            status TEXT NOT NULL,
            notes TEXT DEFAULT '',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS chat_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            prompt TEXT NOT NULL,
            response TEXT NOT NULL,
            target_type TEXT DEFAULT 'chat',
            movie_id INTEGER DEFAULT 0,
            rating_vote INTEGER NOT NULL,
            comment TEXT DEFAULT '',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS chat_histories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL UNIQUE,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS chat_turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            history_id INTEGER NOT NULL REFERENCES chat_histories (id) ON DELETE CASCADE,
            user_id INTEGER NOT NULL,
            prompt TEXT NOT NULL,
            response TEXT NOT NULL,
            movies_json TEXT NOT NULL DEFAULT '[]',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        -- Nhật ký quản trị. Không có khóa ngoại tới users: xóa tài khoản thì nhật ký vẫn còn
        CREATE TABLE IF NOT EXISTS admin_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            admin_id INTEGER NOT NULL,
            admin_name TEXT NOT NULL,
            action TEXT NOT NULL,
            target_id INTEGER,
            target_name TEXT NOT NULL DEFAULT '',
            reason TEXT NOT NULL DEFAULT '',
            ip TEXT NOT NULL DEFAULT '',
            result TEXT NOT NULL DEFAULT 'pending',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    conn.commit()

    # Migration an toàn cho CSDL hiện có (không mất 999 phim & 61.283 ratings)
    movie_cols = {row[1] for row in cur.execute("PRAGMA table_info(movies)").fetchall()}
    for col, col_def in [
        ("metascore", "INTEGER"),
        ("rotten_tomatoes", "INTEGER"),
        ("awards", "TEXT DEFAULT ''"),
        ("revenue", "INTEGER DEFAULT 0"),
        ("budget", "INTEGER DEFAULT 0"),
        ("vote_count", "INTEGER DEFAULT 0"),
        ("trending_score", "REAL DEFAULT 0.0"),
        ("hidden_at", "TEXT NOT NULL DEFAULT ''"),  # khác rỗng: quản trị viên đã ẩn phim
    ]:
        if col not in movie_cols:
            cur.execute(f"ALTER TABLE movies ADD COLUMN {col} {col_def}")

    # Phiên đăng nhập kiểu cũ lưu token thô và không hết hạn -> hủy, người dùng đăng nhập lại
    session_cols = {row[1] for row in cur.execute("PRAGMA table_info(auth_sessions)").fetchall()}
    if "expires_at" not in session_cols:
        cur.execute("DELETE FROM auth_sessions")
        cur.execute("ALTER TABLE auth_sessions ADD COLUMN expires_at INTEGER NOT NULL DEFAULT 0")

    user_cols = {row[1] for row in cur.execute("PRAGMA table_info(users)").fetchall()}
    for col, col_def in [
        ("password_hash", "TEXT DEFAULT ''"),
        ("onboarding_status", "TEXT DEFAULT 'pending'"),
        ("preferred_moods", "TEXT DEFAULT '[]'"),
        ("excluded_genres", "TEXT DEFAULT '[]'"),
        ("excluded_until", "TEXT DEFAULT ''"),
        ("today_moods", "TEXT DEFAULT '[]'"),
        ("today_rule_text", "TEXT DEFAULT ''"),
        ("role", "TEXT NOT NULL DEFAULT 'user'"),
        ("locked_at", "TEXT NOT NULL DEFAULT ''"),
        ("lock_reason", "TEXT NOT NULL DEFAULT ''"),
    ]:
        if col not in user_cols:
            cur.execute(f"ALTER TABLE users ADD COLUMN {col} {col_def}")

    # Đánh dấu các tài khoản đã có tương tác là completed onboarding, user mới (0 rating) là pending
    cur.execute(
        """
        UPDATE users
        SET onboarding_status = 'completed'
        WHERE onboarding_status = 'pending'
          AND id IN (SELECT DISTINCT user_id FROM ratings)
        """
    )
    conn.commit()

    count = cur.execute("SELECT COUNT(*) FROM movies").fetchone()[0]
    if count == 0 or force_reseed:
        if force_reseed:
            cur.executescript(
                "DELETE FROM dismissed_movies; DELETE FROM auth_sessions; DELETE FROM reviews; DELETE FROM ratings; DELETE FROM movies; DELETE FROM users;"
            )
        _seed_data(conn)
    conn.close()


def _seed_data(conn: sqlite3.Connection):
    cur = conn.cursor()
    nlp = VietnameseNLP()

    for m in MOVIES_DATA:
        sf = sample_critic_fields(m)
        cur.execute(
            """
            INSERT OR REPLACE INTO movies
            (id, title_vi, title_en, year, runtime, genres, director, cast_list, moods,
             overview_vi, poster_url, backdrop_url, vote_average, popularity, country,
             revenue, vote_count, trending_score, metascore, rotten_tomatoes, awards, budget)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                sf["revenue"],
                int(m.get("vote_count", 1500)),
                float(m.get("popularity", 80.0)),
                sf["metascore"],
                sf["rotten_tomatoes"],
                sf["awards"],
                sf["budget"],
            ),
        )

    users, ratings, reviews = generate_synthetic_interactions(seed=42, num_synthetic_users=220)

    for u in users:
        status = "pending" if u["id"] == 4 else "completed"
        cur.execute(
            """
            INSERT OR REPLACE INTO users (id, username, display_name, cluster, is_demo, onboarding_status)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (u["id"], u["username"], u["display_name"], u["cluster"], u["is_demo"], status),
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


def row_to_movie(row: sqlite3.Row) -> dict:
    keys = set(row.keys())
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
        "metascore": row["metascore"] if "metascore" in keys else None,
        "rotten_tomatoes": row["rotten_tomatoes"] if "rotten_tomatoes" in keys else None,
        "awards": (row["awards"] or "") if "awards" in keys else "",
        "revenue": int(row["revenue"] or 0) if "revenue" in keys else 0,
        "budget": int(row["budget"] or 0) if "budget" in keys else 0,
        "vote_count": int(row["vote_count"] or 0) if "vote_count" in keys else 0,
        "trending_score": float(row["trending_score"] or row["popularity"] or 0.0) if "trending_score" in keys else float(row["popularity"] or 0.0),
    }


def _row_to_user(row: sqlite3.Row, rating_count: Optional[int] = None) -> dict:
    d = dict(row)
    for private in ("password_hash", "locked_at", "lock_reason"):
        d.pop(private, None)
    d["preferred_genres"] = json.loads(d.get("preferred_genres") or "[]")
    d["preferred_moods"] = json.loads(d.get("preferred_moods") or "[]")
    d["today_moods"] = json.loads(d.get("today_moods") or "[]")

    # Tự động hết hạn ràng buộc nếu 'excluded_until' đã qua ngày hôm nay
    exc_until = (d.get("excluded_until") or "").strip()
    if exc_until and exc_until < _today_str():
        d["excluded_genres"] = []
        d["today_moods"] = []
        d["today_rule_text"] = ""
        d["excluded_until"] = ""
    else:
        d["excluded_genres"] = json.loads(d.get("excluded_genres") or "[]")

    if d.get("is_demo"):  # nhiều người dùng chung và hồ sơ hiện công khai: không đưa ra chữ người khác đã gõ
        d["today_rule_text"] = ""
    if rating_count is not None:
        d["rating_count"] = rating_count
    return d


_NOT_HIDDEN = "movie_id NOT IN (SELECT id FROM movies WHERE hidden_at <> '')"


def get_all_movies() -> List[dict]:
    """Phim đang hiện, không gồm phim quản trị viên đã ẩn."""
    conn = get_conn()
    rows = conn.execute("SELECT * FROM movies WHERE hidden_at = '' ORDER BY popularity DESC").fetchall()
    conn.close()
    return [row_to_movie(r) for r in rows]


def get_movie_by_id(movie_id: int) -> Optional[dict]:
    conn = get_conn()
    row = conn.execute("SELECT * FROM movies WHERE id = ? AND hidden_at = ''", (movie_id,)).fetchone()
    conn.close()
    return row_to_movie(row) if row else None


def get_all_ratings() -> List[Tuple[int, int, float]]:
    conn = get_conn()
    rows = conn.execute(f"SELECT user_id, movie_id, rating FROM ratings WHERE {_NOT_HIDDEN}").fetchall()
    conn.close()
    return [(r["user_id"], r["movie_id"], float(r["rating"])) for r in rows]


def get_all_ratings_time() -> Dict[Tuple[int, int], str]:
    """(user_id, movie_id) -> updated_at, dùng để chia train/test theo thời gian trong benchmark."""
    conn = get_conn()
    rows = conn.execute(f"SELECT user_id, movie_id, updated_at FROM ratings WHERE {_NOT_HIDDEN}").fetchall()
    conn.close()
    return {(r["user_id"], r["movie_id"]): str(r["updated_at"] or "") for r in rows}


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
        SELECT r.id, r.movie_id, r.content, r.rating, r.sentiment_label, r.sentiment_label_vi, r.sentiment_score,
               r.confidence, r.implied_rating, r.created_at, u.display_name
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
    return [_row_to_user(r, r["rating_count"]) for r in rows]


def get_user_by_id(user_id: int) -> Optional[dict]:
    conn = get_conn()
    row = conn.execute(
        """
        SELECT u.*, (SELECT COUNT(*) FROM ratings r WHERE r.user_id = u.id) AS rating_count
        FROM users u WHERE u.id = ?
        """,
        (user_id,),
    ).fetchone()
    conn.close()
    return _row_to_user(row, row["rating_count"]) if row else None


def get_user_by_username(username: str) -> Optional[sqlite3.Row]:
    conn = get_conn()
    row = conn.execute("SELECT * FROM users WHERE LOWER(username) = LOWER(?)", (username.strip(),)).fetchone()
    conn.close()
    return row


def create_user_account(username: str, password: str, display_name: str) -> dict:
    clean_u = username.strip().lower()
    clean_name = display_name.strip() or clean_u
    pw_hash = hash_password(password)
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO users (username, display_name, password_hash, cluster, is_demo, onboarding_status)
        VALUES (?, ?, ?, -1, 0, 'pending')
        """,
        (clean_u, clean_name, pw_hash),
    )
    uid = cur.lastrowid
    conn.commit()
    conn.close()
    return get_user_by_id(uid)


def update_password_hash(user_id: int, password: str):
    conn = get_conn()
    conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (hash_password(password), user_id))
    conn.commit()
    conn.close()


def _token_digest(token: str) -> str:
    """CSDL chỉ giữ SHA-256 của token: lộ file .db cũng không dùng được phiên của ai."""
    return hashlib.sha256(token.strip().encode("utf-8")).hexdigest()


def create_auth_session(user_id: int, lifetime_s: int = settings.SESSION_DAYS * 86400) -> str:
    token = secrets.token_urlsafe(32)
    now = int(time.time())
    conn = get_conn()
    conn.execute("DELETE FROM auth_sessions WHERE expires_at <= ?", (now,))
    conn.execute(
        "INSERT INTO auth_sessions (token, user_id, expires_at) VALUES (?, ?, ?)",
        (_token_digest(token), user_id, now + lifetime_s),
    )
    conn.commit()
    conn.close()
    return token


def get_user_by_token(token: str) -> Optional[dict]:
    if not token:
        return None
    conn = get_conn()
    row = conn.execute(
        "SELECT user_id FROM auth_sessions WHERE token = ? AND expires_at > ?", (_token_digest(token), int(time.time()))
    ).fetchone()
    conn.close()
    if not row:
        return None
    return get_user_by_id(row["user_id"])


def delete_auth_session(token: str):
    if not token:
        return
    conn = get_conn()
    conn.execute("DELETE FROM auth_sessions WHERE token = ?", (_token_digest(token),))
    conn.commit()
    conn.close()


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
    conn.execute(
        "UPDATE users SET onboarding_status = 'completed' WHERE id = ? AND onboarding_status = 'pending'",
        (user_id,),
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


def update_user_onboarding(
    user_id: int,
    preferred_genres: List[str],
    liked_movie_ids: List[int],
    preferred_moods: Optional[List[str]] = None,
    excluded_genres: Optional[List[str]] = None,
    skipped: bool = False,
):
    conn = get_conn()
    status = "skipped" if skipped else "completed"
    if skipped:
        conn.execute("UPDATE users SET onboarding_status = 'skipped' WHERE id = ?", (user_id,))
    else:
        conn.execute(
            """
            UPDATE users
            SET preferred_genres = ?,
                preferred_moods = ?,
                excluded_genres = ?,
                excluded_until = '',
                onboarding_status = ?
            WHERE id = ?
            """,
            (
                json.dumps(preferred_genres, ensure_ascii=False),
                json.dumps(preferred_moods or [], ensure_ascii=False),
                json.dumps(excluded_genres or [], ensure_ascii=False),
                status,
                user_id,
            ),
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


def update_user_constraints(
    user_id: int,
    excluded_genres: List[str],
    today_moods: List[str],
    only_today: bool = True,
    rule_text: str = "",
):
    conn = get_conn()
    exc_until = _today_str() if only_today else ""
    conn.execute(
        """
        UPDATE users
        SET excluded_genres = ?,
            today_moods = ?,
            excluded_until = ?,
            today_rule_text = ?
        WHERE id = ?
        """,
        (
            json.dumps(sorted(set(excluded_genres)), ensure_ascii=False),
            json.dumps(sorted(set(today_moods)), ensure_ascii=False),
            exc_until,
            rule_text.strip(),
            user_id,
        ),
    )
    conn.commit()
    conn.close()


def clear_user_constraints(user_id: int):
    conn = get_conn()
    conn.execute(
        """
        UPDATE users
        SET excluded_genres = '[]',
            today_moods = '[]',
            excluded_until = '',
            today_rule_text = ''
        WHERE id = ?
        """,
        (user_id,),
    )
    conn.execute("DELETE FROM dismissed_movies WHERE user_id = ?", (user_id,))
    conn.commit()
    conn.close()


def dismiss_movie_for_user(user_id: int, movie_id: int, reason: str = "Không quan tâm"):
    conn = get_conn()
    conn.execute(
        """
        INSERT OR REPLACE INTO dismissed_movies (user_id, movie_id, reason, created_at)
        VALUES (?, ?, ?, CURRENT_TIMESTAMP)
        """,
        (user_id, movie_id, reason),
    )
    conn.commit()
    conn.close()


def get_dismissed_movie_ids(user_id: int) -> List[int]:
    conn = get_conn()
    rows = conn.execute("SELECT movie_id FROM dismissed_movies WHERE user_id = ?", (user_id,)).fetchall()
    conn.close()
    return [r["movie_id"] for r in rows]


_USER_TABLES = ("ratings", "reviews", "dismissed_movies", "user_events", "bandit_genre_stats", "chat_feedback", "chat_turns", "chat_histories")


def export_user_data(user_id: int) -> dict:
    """Quyền xem/tải dữ liệu cá nhân: mọi thứ hệ thống đang giữ về người dùng, trừ hash mật khẩu và token."""
    conn = get_conn()
    data = {t: [dict(r) for r in conn.execute(f"SELECT * FROM {t} WHERE user_id = ?", (user_id,))] for t in _USER_TABLES}
    conn.close()
    return {"user": get_user_by_id(user_id), **data}


def delete_user_account(user_id: int):
    """Quyền xóa dữ liệu cá nhân: xóa tài khoản cùng toàn bộ dữ liệu gắn với nó."""
    conn = get_conn()
    for t in _USER_TABLES + ("auth_sessions",):
        conn.execute(f"DELETE FROM {t} WHERE user_id = ?", (user_id,))
    conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
    conn.commit()
    conn.close()


def reset_user_profile(user_id: int):
    conn = get_conn()
    conn.execute("DELETE FROM ratings WHERE user_id = ?", (user_id,))
    conn.execute("DELETE FROM reviews WHERE user_id = ?", (user_id,))
    conn.execute("DELETE FROM dismissed_movies WHERE user_id = ?", (user_id,))
    conn.execute("DELETE FROM user_events WHERE user_id = ?", (user_id,))
    conn.execute("DELETE FROM bandit_genre_stats WHERE user_id = ?", (user_id,))
    for t in ("chat_feedback", "chat_turns", "chat_histories"):
        conn.execute(f"DELETE FROM {t} WHERE user_id = ?", (user_id,))
    conn.execute(
        """
        UPDATE users
        SET preferred_genres = '[]',
            preferred_moods = '[]',
            excluded_genres = '[]',
            excluded_until = '',
            today_moods = '[]',
            today_rule_text = '',
            onboarding_status = 'pending'
        WHERE id = ?
        """,
        (user_id,),
    )
    conn.commit()
    conn.close()


# ==================== CONTINUAL LEARNING & MLOPS HELPERS ====================

def get_user_ratings_with_time(user_id: int) -> List[Tuple[int, float, str]]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT movie_id, rating, updated_at FROM ratings WHERE user_id = ? ORDER BY updated_at DESC",
        (user_id,),
    ).fetchall()
    conn.close()
    return [(r["movie_id"], float(r["rating"]), str(r["updated_at"] or "")) for r in rows]


def log_user_event(
    user_id: int,
    movie_id: int,
    event_type: str,
    weight: float,
    genres: List[str],
    time_slot: str,
    dwell_seconds: float = 0.0,
) -> dict:
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO user_events (user_id, movie_id, event_type, weight, dwell_seconds, time_slot, genres_json)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            user_id,
            movie_id,
            event_type,
            float(weight),
            float(dwell_seconds),
            time_slot,
            json.dumps(genres, ensure_ascii=False),
        ),
    )
    eid = cur.lastrowid
    conn.commit()
    row = cur.execute(
        """
        SELECT e.*, m.title_vi
        FROM user_events e
        LEFT JOIN movies m ON m.id = e.movie_id
        WHERE e.id = ?
        """,
        (eid,),
    ).fetchone()
    conn.close()
    d = dict(row)
    d["genres"] = json.loads(d.pop("genres_json", "[]") or "[]")
    return d


def get_user_events(user_id: int, limit: int = 80) -> List[dict]:
    conn = get_conn()
    rows = conn.execute(
        """
        SELECT e.*, m.title_vi
        FROM user_events e
        LEFT JOIN movies m ON m.id = e.movie_id
        WHERE e.user_id = ?
        ORDER BY e.id DESC
        LIMIT ?
        """,
        (user_id, limit),
    ).fetchall()
    conn.close()
    out = []
    for r in rows:
        d = dict(r)
        d["genres"] = json.loads(d.pop("genres_json", "[]") or "[]")
        out.append(d)
    return out


def get_all_user_events(limit: int = 25000) -> List[Tuple[int, int, str, float]]:
    """Lấy toàn bộ hành vi đa kênh (Web + Chat + Review) để huấn luyện Model 2 (Multi-Behavior LightGCN)."""
    conn = get_conn()
    rows = conn.execute(
        f"SELECT user_id, movie_id, event_type, weight FROM user_events WHERE movie_id > 0 AND {_NOT_HIDDEN} ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    conn.close()
    return [(int(r["user_id"]), int(r["movie_id"]), str(r["event_type"]), float(r["weight"])) for r in rows]


def update_bandit_genre_arm(user_id: int, genres: List[str], delta_alpha: float = 0.0, delta_beta: float = 0.0):
    if not genres or (delta_alpha == 0.0 and delta_beta == 0.0):
        return
    conn = get_conn()
    for g in genres:
        conn.execute(
            """
            INSERT INTO bandit_genre_stats (user_id, genre, alpha, beta, updated_at)
            VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(user_id, genre) DO UPDATE SET
                alpha = MAX(0.5, bandit_genre_stats.alpha + ?),
                beta = MAX(0.5, bandit_genre_stats.beta + ?),
                updated_at = CURRENT_TIMESTAMP
            """,
            (user_id, g, max(0.5, 1.0 + delta_alpha), max(0.5, 1.0 + delta_beta), delta_alpha, delta_beta),
        )
    conn.commit()
    conn.close()


def get_bandit_stats(user_id: int) -> Dict[str, Dict[str, float]]:
    conn = get_conn()
    rows = conn.execute(
        "SELECT genre, alpha, beta FROM bandit_genre_stats WHERE user_id = ?", (user_id,)
    ).fetchall()
    conn.close()
    return {r["genre"]: {"alpha": float(r["alpha"]), "beta": float(r["beta"])} for r in rows}


def insert_model_version(
    version_tag: str,
    new_interactions: int,
    ndcg_at_10: float,
    precision_at_10: float,
    rmse: float,
    status: str,
    notes: str = "",
) -> dict:
    conn = get_conn()
    cur = conn.cursor()
    if status == "champion":
        cur.execute("UPDATE model_versions SET status = 'archived' WHERE status = 'champion'")
    cur.execute(
        """
        INSERT INTO model_versions (version_tag, new_interactions, ndcg_at_10, precision_at_10, rmse, status, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (version_tag, new_interactions, ndcg_at_10, precision_at_10, rmse, status, notes),
    )
    vid = cur.lastrowid
    conn.commit()
    row = cur.execute("SELECT * FROM model_versions WHERE id = ?", (vid,)).fetchone()
    conn.close()
    return dict(row)


def get_model_versions(limit: int = 15) -> List[dict]:
    conn = get_conn()
    rows = conn.execute("SELECT * FROM model_versions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_latest_champion_version() -> Optional[dict]:
    conn = get_conn()
    row = conn.execute(
        "SELECT * FROM model_versions WHERE status = 'champion' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    conn.close()
    return dict(row) if row else None


# ===================== ĐỀ XUẤT 1 & 2: EPISODIC MEMORY, DPO FEEDBACK & INTELLIGENCE TIMELINE =====================

def insert_chat_feedback(
    user_id: int,
    prompt: str,
    response: str,
    rating_vote: int,
    target_type: str = "chat",
    movie_id: int = 0,
    comment: str = "",
) -> dict:
    vote = 1 if rating_vote >= 1 else -1
    conn = get_conn()
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO chat_feedback (user_id, prompt, response, target_type, movie_id, rating_vote, comment)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (user_id, prompt[:800], response[:1500], target_type, movie_id or 0, vote, comment[:300]),
    )
    fid = cur.lastrowid
    conn.commit()
    row = cur.execute("SELECT * FROM chat_feedback WHERE id = ?", (fid,)).fetchone()
    conn.close()
    return dict(row)


def get_user_positive_chat_memories(user_id: int, limit: int = 3) -> List[dict]:
    """Lấy các phản hồi được user bấm 👍 gần nhất làm Bộ nhớ Tương tác (Episodic Few-Shot Memory) cho Model 1."""
    conn = get_conn()
    rows = conn.execute(
        """
        SELECT prompt, response, target_type, created_at
        FROM chat_feedback
        WHERE user_id = ? AND rating_vote = 1
        ORDER BY id DESC
        LIMIT ?
        """,
        (user_id, limit),
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_chat_feedback_stats(user_id: Optional[int] = None) -> dict:
    conn = get_conn()
    if user_id is not None:
        rows = conn.execute(
            "SELECT * FROM chat_feedback WHERE user_id = ? ORDER BY id DESC LIMIT 300", (user_id,)
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM chat_feedback ORDER BY id DESC LIMIT 500").fetchall()
    all_rows = [dict(r) for r in rows]
    conn.close()

    pos = [r for r in all_rows if r["rating_vote"] == 1]
    neg = [r for r in all_rows if r["rating_vote"] == -1]
    total = len(all_rows)
    sat_pct = round((len(pos) / total) * 100.0, 1) if total > 0 else 100.0

    # Đếm cặp DPO sẵn sàng (có ít nhất 1 mẫu chosen 👍 và 1 mẫu rejected 👎)
    dpo_pairs = min(len(pos), len(neg))
    return {
        "total": total,
        "positive": len(pos),
        "negative": len(neg),
        "satisfaction_pct": sat_pct,
        "episodic_memories": len(pos),
        "dpo_pairs_ready": dpo_pairs,
        "recent": all_rows[:10],
    }


def export_dpo_feedback_jsonl(out_path) -> int:
    """Xuất các cặp (prompt, chosen 👍, rejected 👎) ra file JSONL phục vụ DPO Fine-tuning cho Model 1."""
    conn = get_conn()
    pos = [dict(r) for r in conn.execute("SELECT * FROM chat_feedback WHERE rating_vote = 1 ORDER BY id DESC").fetchall()]
    neg = [dict(r) for r in conn.execute("SELECT * FROM chat_feedback WHERE rating_vote = -1 ORDER BY id DESC").fetchall()]
    conn.close()
    if not pos or not neg:
        out_path.unlink(missing_ok=True)  # người dùng đã xóa dữ liệu thì file xuất cũ cũng phải mất
        return 0
    lines = []
    for i, p in enumerate(pos):
        rej = neg[i % len(neg)]
        lines.append(
            json.dumps(
                {
                    "prompt": p["prompt"],
                    "chosen": p["response"],
                    "rejected": rej["response"],
                    "target_type": p["target_type"],
                },
                ensure_ascii=False,
            )
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(lines)
