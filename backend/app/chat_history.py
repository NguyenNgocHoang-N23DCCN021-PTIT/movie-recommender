"""Đoạn chat đã bấm 👍 để lưu, bản SQLite của cách chạy một khối. Quy tắc giống review-service và api-gateway."""

import json
from contextlib import contextmanager
from typing import List, Optional

from app.database import get_conn, get_movie_by_id
from app.security import redact_pii

KEEP_DAYS = 90  # tính từ lần chat cuối
MAX_TURNS = 200
MAX_RESPONSE = 4000
_CARD = ("id", "title_vi", "year", "genres", "poster_url", "vote_average")


@contextmanager
def _transaction():
    conn = get_conn()
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("DELETE FROM chat_histories WHERE updated_at < datetime('now', ?)", (f"-{KEEP_DAYS} days",))
        yield conn
        conn.commit()
    finally:
        conn.close()


def _add(conn, user_id: int, history_id: int, turns: List[dict]) -> dict:
    ids = []
    for t in turns:
        movies = json.dumps([{"id": m["id"], "match_percent": m["match_percent"]} for m in t["movies"]])
        ids.append(conn.execute(
            "INSERT INTO chat_turns (history_id, user_id, prompt, response, movies_json) VALUES (?, ?, ?, ?, ?)",
            (history_id, user_id, redact_pii(t["prompt"]), redact_pii(t["response"]), movies)).lastrowid)
    conn.execute("""DELETE FROM chat_turns WHERE history_id = ?
                    AND id NOT IN (SELECT id FROM chat_turns WHERE history_id = ? ORDER BY id DESC LIMIT ?)""",
                 (history_id, history_id, MAX_TURNS))
    conn.execute("UPDATE chat_histories SET updated_at = CURRENT_TIMESTAMP WHERE id = ?", (history_id,))
    return {"history_id": history_id, "turn_ids": ids}


def _history_id(conn, user_id: int) -> Optional[int]:
    row = conn.execute("SELECT id FROM chat_histories WHERE user_id = ?", (user_id,)).fetchone()
    return row["id"] if row else None


def _cards(movies_json: str) -> List[dict]:
    shown = [(get_movie_by_id(m["id"]), m["match_percent"]) for m in json.loads(movies_json)]
    return [{**{k: movie[k] for k in _CARD}, "match_percent": percent} for movie, percent in shown if movie]


def read(user_id: int) -> dict:
    with _transaction() as conn:
        history_id = _history_id(conn, user_id)
        rows = conn.execute("SELECT * FROM chat_turns WHERE user_id = ? ORDER BY id", (user_id,)).fetchall()
    return {"history_id": history_id, "turns": [
        {"id": r["id"], "prompt": r["prompt"], "response": r["response"], "movies": _cards(r["movies_json"])} for r in rows]}


def save(user_id: int, turns: List[dict]) -> dict:
    """Bắt đầu lưu. Đã có đoạn lưu từ trước thì nối thêm, không ghi đè."""
    with _transaction() as conn:
        conn.execute("INSERT OR IGNORE INTO chat_histories (user_id) VALUES (?)", (user_id,))
        return _add(conn, user_id, _history_id(conn, user_id), turns)


def keep_turn(user_id: int, history_id: int, prompt: str, res: dict) -> dict:
    """Nối lượt vừa chat vào đúng đoạn đang được đồng ý lưu. Đoạn đó đã bị xóa thì không lưu gì."""
    with _transaction() as conn:
        kept = {"history_id": None, "turn_ids": []}
        if _history_id(conn, user_id) == history_id:
            turn = {"prompt": prompt, "response": res["reply"][:MAX_RESPONSE], "movies": res["recommended_movies"]}
            kept = _add(conn, user_id, history_id, [turn])
    return {**res, "history_id": kept["history_id"], "turn_id": next(iter(kept["turn_ids"]), None), "history_saved": bool(kept["turn_ids"])}


def _delete_votes(conn, user_id: int, prompt: str, response: str) -> None:
    conn.execute("DELETE FROM chat_feedback WHERE user_id = ? AND target_type = 'chat' AND prompt = ? AND response = ?",
                 (user_id, prompt[:800], response[:1500]))


def delete_turn(user_id: int, turn_id: int) -> dict:
    with _transaction() as conn:
        turn = conn.execute("SELECT prompt, response FROM chat_turns WHERE id = ? AND user_id = ?", (turn_id, user_id)).fetchone()
        if turn:
            conn.execute("DELETE FROM chat_turns WHERE id = ?", (turn_id,))
            _delete_votes(conn, user_id, turn["prompt"], turn["response"])
        if not conn.execute("SELECT 1 FROM chat_turns WHERE user_id = ? LIMIT 1", (user_id,)).fetchone():
            conn.execute("DELETE FROM chat_histories WHERE user_id = ?", (user_id,))
        return {"history_id": _history_id(conn, user_id)}


def delete_vote(user_id: int, feedback_id: int) -> None:
    with _transaction() as conn:
        vote = conn.execute("SELECT prompt, response FROM chat_feedback WHERE id = ? AND user_id = ? AND target_type = 'chat'",
                            (feedback_id, user_id)).fetchone()
        if vote:
            _delete_votes(conn, user_id, vote["prompt"], vote["response"])


def delete_all(user_id: int) -> None:
    with _transaction() as conn:
        conn.execute("DELETE FROM chat_histories WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM chat_feedback WHERE user_id = ? AND target_type = 'chat'", (user_id,))
