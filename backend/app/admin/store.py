"""Câu lệnh SQL của trang quản trị: tài khoản, phim, bình luận và nhật ký thao tác."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from typing import Iterator, List, Optional, Sequence, Tuple

from app.database import get_conn, row_to_movie
from app.textutils import normalize_vi, strip_accents

ADMIN = "admin"
PENDING, DONE, FAILED = "pending", "done", "failed"

# Cột quản trị viên được xem: không có mật khẩu, sở thích hay bộ lọc riêng của người dùng
_USER_COLUMNS = """id, username, display_name, role, is_demo, locked_at, lock_reason, created_at,
                   (COALESCE(password_hash, '') = '' AND is_demo = 0) AS is_sample,
                   (SELECT COUNT(*) FROM ratings WHERE ratings.user_id = users.id) AS rating_count"""
_USER_FILTERS = {
    "all": "1",
    "locked": "locked_at <> ''",
    "admin": f"role = '{ADMIN}'",
    "registered": "COALESCE(password_hash, '') <> ''",
}
# Điều kiện nằm ngay trong câu lệnh ghi, nên hai yêu cầu cùng lúc cũng không lách được
_MANAGEABLE = f"is_demo = 0 AND role <> '{ADMIN}'"
_JSON_FIELDS = ("genres", "cast", "moods")


def _searchable(text: str) -> str:
    return strip_accents(normalize_vi(text or ""))


@contextmanager
def _transaction() -> Iterator[sqlite3.Connection]:
    conn = get_conn()
    conn.create_function("searchable", 1, _searchable, deterministic=True)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _fetch_one(sql: str, params: Sequence = ()) -> Optional[dict]:
    with _transaction() as conn:
        row = conn.execute(sql, params).fetchone()
    return dict(row) if row else None


def _page(sql: str, params: Sequence, order: str, limit: int, offset: int) -> Tuple[List[dict], int]:
    with _transaction() as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM ({sql})", params).fetchone()[0]
        rows = conn.execute(f"SELECT * FROM ({sql}) ORDER BY {order} LIMIT ? OFFSET ?", (*params, limit, offset)).fetchall()
    return [dict(r) for r in rows], total


def _matches(q: str, *columns: str) -> Tuple[str, list]:
    """Điều kiện tìm không phân biệt hoa thường và dấu trên các cột đã cho."""
    words = _searchable(q)
    if not words:
        return "1", []
    return "(" + " OR ".join(f"instr(searchable({c}), ?) > 0" for c in columns) + ")", [words] * len(columns)


# ---------------------------------------------------------------- tài khoản
def find_users(q: str, show: str, limit: int, offset: int) -> Tuple[List[dict], int]:
    matches, params = _matches(q, "username", "display_name")
    return _page(f"SELECT {_USER_COLUMNS} FROM users WHERE {_USER_FILTERS[show]} AND {matches}", params, "is_sample, id DESC", limit, offset)


def get_user(user_id: int) -> Optional[dict]:
    return _fetch_one(f"SELECT {_USER_COLUMNS} FROM users WHERE id = ?", (user_id,))


def lock_user(user_id: int, reason: str) -> bool:
    """Khóa và đóng mọi phiên đang mở. False nếu là tài khoản không được phép khóa."""
    with _transaction() as conn:
        locked = conn.execute(f"UPDATE users SET locked_at = CURRENT_TIMESTAMP, lock_reason = ? WHERE id = ? AND {_MANAGEABLE}",
                              (reason, user_id)).rowcount > 0
        if locked:
            conn.execute("DELETE FROM auth_sessions WHERE user_id = ?", (user_id,))
    return locked


def unlock_user(user_id: int) -> None:
    with _transaction() as conn:
        conn.execute("UPDATE users SET locked_at = '', lock_reason = '' WHERE id = ?", (user_id,))


def set_role(username: str, role: str) -> Optional[dict]:
    """Đổi quyền thì đóng mọi phiên cũ, người đó phải đăng nhập lại. Tài khoản dùng chung, chưa có mật khẩu hoặc đang bị khóa thì không được."""
    with _transaction() as conn:
        changed = conn.execute("""UPDATE users SET role = ? WHERE LOWER(username) = LOWER(?) AND is_demo = 0
                                  AND COALESCE(password_hash, '') <> '' AND locked_at = ''""", (role, username.strip())).rowcount
        if not changed:
            return None
        user = dict(conn.execute("SELECT id, username FROM users WHERE LOWER(username) = LOWER(?)", (username.strip(),)).fetchone())
        conn.execute("DELETE FROM auth_sessions WHERE user_id = ?", (user["id"],))
    return user


def password_hash_of(user_id: int) -> str:
    return (_fetch_one("SELECT password_hash FROM users WHERE id = ?", (user_id,)) or {}).get("password_hash") or ""


# ---------------------------------------------------------------- phim
def _movie(row: dict) -> dict:
    return {**row_to_movie(row), "hidden_at": row["hidden_at"]}


def _movie_columns(fields: dict) -> dict:
    """`fields` là các trường đã khai báo trong AdminMovieRequest, không lấy tên cột từ yêu cầu."""
    return {("cast_list" if k == "cast" else k): json.dumps(v, ensure_ascii=False) if k in _JSON_FIELDS else v for k, v in fields.items()}


def find_movies(q: str, show: str, limit: int, offset: int) -> Tuple[List[dict], int]:
    shown = {"all": "1", "visible": "hidden_at = ''", "hidden": "hidden_at <> ''"}[show]
    matches, params = _matches(q, "title_vi", "title_en", "director")
    rows, total = _page(f"SELECT * FROM movies WHERE {shown} AND {matches}", params, "id DESC", limit, offset)
    return [_movie(r) for r in rows], total


def get_movie(movie_id: int) -> Optional[dict]:
    """Cả phim đang ẩn."""
    row = _fetch_one("SELECT * FROM movies WHERE id = ?", (movie_id,))
    return _movie(row) if row else None


def create_movie(fields: dict) -> dict:
    values = _movie_columns(fields)
    with _transaction() as conn:
        # Chọn mã và ghi trong cùng một câu lệnh, nên hai người thêm cùng lúc không trùng mã
        movie_rowid = conn.execute(f"""INSERT INTO movies (id, {', '.join(values)})
                                       SELECT COALESCE(MAX(id), 0) + 1, {', '.join('?' * len(values))} FROM movies""", list(values.values())).lastrowid
    return get_movie(movie_rowid)


def update_movie(movie_id: int, fields: dict) -> dict:
    values = _movie_columns(fields)
    with _transaction() as conn:
        conn.execute(f"UPDATE movies SET {', '.join(f'{k} = ?' for k in values)} WHERE id = ?", (*values.values(), movie_id))
    return get_movie(movie_id)


def set_movie_hidden(movie_id: int, hidden: bool) -> dict:
    """Ẩn chứ không xóa hẳn: mã phim không bao giờ bị dùng lại, nên đánh giá cũ không dính nhầm sang phim mới."""
    with _transaction() as conn:
        conn.execute(f"UPDATE movies SET hidden_at = {'CURRENT_TIMESTAMP' if hidden else repr('')} WHERE id = ?", (movie_id,))
    return get_movie(movie_id)


# ---------------------------------------------------------------- bình luận
_REVIEWS = """SELECT r.id, r.user_id, r.movie_id, u.display_name AS author_name, COALESCE(m.title_vi, 'phim không còn trong kho') AS movie_title,
                     r.content, r.rating, r.sentiment_label, r.sentiment_label_vi, r.created_at
              FROM reviews r JOIN users u ON u.id = r.user_id LEFT JOIN movies m ON m.id = r.movie_id"""


def find_reviews(q: str, sentiment: str, limit: int, offset: int) -> Tuple[List[dict], int]:
    where, params = _matches(q, "r.content", "u.display_name")
    if sentiment:
        where, params = f"{where} AND r.sentiment_label = ?", [*params, sentiment]
    return _page(f"{_REVIEWS} WHERE {where}", params, "created_at DESC, id DESC", limit, offset)


def get_review(review_id: int) -> Optional[dict]:
    return _fetch_one(f"{_REVIEWS} WHERE r.id = ?", (review_id,))


def delete_review(review: dict, with_rating: bool) -> None:
    with _transaction() as conn:
        conn.execute("DELETE FROM reviews WHERE id = ?", (review["id"],))
        if with_rating:
            conn.execute("DELETE FROM ratings WHERE user_id = ? AND movie_id = ?", (review["user_id"], review["movie_id"]))


# ---------------------------------------------------------------- số liệu tổng quan
def summary() -> dict:
    return {
        "movies": _fetch_one("SELECT COALESCE(SUM(hidden_at = ''), 0) AS visible, COALESCE(SUM(hidden_at <> ''), 0) AS hidden FROM movies"),
        "users": _fetch_one("""SELECT COALESCE(SUM(COALESCE(password_hash, '') <> ''), 0) AS registered,
                                      COALESCE(SUM(locked_at <> ''), 0) AS locked FROM users"""),
        "activity": _fetch_one("""SELECT COUNT(*) AS reviews, COALESCE(SUM(sentiment_label = 'NEG'), 0) AS negative_reviews,
                                         (SELECT COUNT(*) FROM ratings) AS ratings FROM reviews"""),
    }


# ---------------------------------------------------------------- nhật ký (chỉ thêm và chốt kết quả, không có đường sửa hay xóa)
def start_log(admin_id: int, admin_name: str, action: str, target_id: Optional[int], target_name: str, reason: str, ip: str) -> int:
    with _transaction() as conn:
        return conn.execute("""INSERT INTO admin_log (admin_id, admin_name, action, target_id, target_name, reason, ip)
                               VALUES (?, ?, ?, ?, ?, ?, ?)""", (admin_id, admin_name, action, target_id, target_name, reason, ip)).lastrowid


def finish_log(log_id: int, succeeded: bool, target_id: Optional[int] = None) -> None:
    with _transaction() as conn:
        conn.execute("UPDATE admin_log SET result = ?, target_id = COALESCE(?, target_id) WHERE id = ? AND result = ?",
                     (DONE if succeeded else FAILED, target_id, log_id, PENDING))


def read_log(limit: int, offset: int) -> Tuple[List[dict], int]:
    return _page("SELECT * FROM admin_log", (), "id DESC", limit, offset)
