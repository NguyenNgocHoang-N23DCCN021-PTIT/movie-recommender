"""Các việc của AI 1, kèm ghi lại từng bước cho trang quản trị. Đường của người dùng và câu thử của quản trị viên cùng đi qua đây."""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

from app.admin import activity
from app.admin.activity import EVERY_ADMIN, Readers
from app.ml import trace
from app.state import app_state

# Câu thử không kèm hồ sơ của ai
_NO_PROFILE = {"user_id": None, "user_name": "bạn", "user_ratings": [], "history": []}


def _recorded_scores(personal_scores: Callable[[List[str]], Dict[int, float]]) -> Callable[[List[str]], Dict[int, float]]:
    """Ghi lại lúc Model 1 hỏi điểm của Model 2."""
    def scores_for(wishes: List[str]) -> Dict[int, float]:
        with trace.step("taste") as step:
            scores = personal_scores(wishes)
            step["scored"] = len(scores)
        return scores
    return scores_for


async def answer_chat(message: str, readers: Readers, trial: bool = False, keep: bool = True, **profile) -> Tuple[dict, dict]:
    if profile.get("personal_scores"):
        profile["personal_scores"] = _recorded_scores(profile["personal_scores"])
    with activity.recorded("chat", message, readers, trial, keep) as entry:
        answer = await app_state.chatbot.reply(message=message, **(profile or _NO_PROFILE))
        entry["result"] = activity.chat_result(entry, answer)
    return entry, answer


def find_sentiment(text: str, trial: bool = False, keep: bool = True) -> Tuple[dict, dict]:
    """Bình luận phim vốn hiện công khai nên quản trị viên nào cũng đọc được."""
    with activity.recorded("sentiment", text, EVERY_ADMIN, trial, keep) as entry:
        with trace.step("sentiment"):
            found = app_state.engine.nlp.analyze_sentiment(text).to_dict()
        entry["result"] = {k: found[k] for k in ("label", "label_vi", "confidence", "engine", "matched_positive", "matched_negative")}
    return entry, found


def search(query: str, readers: Readers, **profile) -> dict:
    with activity.recorded("search", query, readers) as entry:
        with trace.step("rank") as step:
            found = app_state.engine.mood_semantic_search(query=query, **profile)
            step.update(films=len(found["items"]), left_out=found["filtered_out_by_negation"])
        entry["result"] = {"movies": activity.titles([item["movie"] for item in found["items"][:4]])}
    return found


def parse_constraint(rule_text: str, readers: Readers) -> dict:
    with activity.recorded("filter", rule_text, readers), trace.step("understand"):
        return app_state.engine.parse_constraint_rule(rule_text)


async def review_movie(movie: dict, **details) -> dict:
    with activity.recorded("review", movie["title_vi"], EVERY_ADMIN) as entry:
        review = await app_state.chatbot.generate_dual_movie_review(movie=movie, **details)
        entry["result"] = {"written_by_qwen": review["mode"].startswith("ollama")}
    return review
