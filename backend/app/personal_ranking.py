"""
Nơi Model 1 và Model 2 cùng chọn phim, dùng chung cho trang chủ, ô tìm theo tâm trạng và chatbot.

1. Model 1 đọc từ câu chat: thích gì, tâm trạng, đang làm gì (`Wishes`).
2. Model 2 chấm điểm mọi phim theo gu đã học cộng với điều vừa đọc được.
3. Bốc ngẫu nhiên trong nhóm điểm cao, điểm càng cao càng dễ được bốc. Mỗi câu hỏi ra phim là một lượt bốc mới.
4. Chatbot và trang chủ đọc cùng một lượt bốc, phim chatbot vừa đưa đứng đầu trang chủ.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass, field
from threading import Lock
from typing import Dict, FrozenSet, List, Sequence

from app.database import (
    get_bandit_stats,
    get_dismissed_movie_ids,
    get_user_events,
    get_user_ratings,
    get_user_ratings_with_time,
    get_user_reviews,
)
from app.state import app_state

POOL_SIZE = 20  # chỉ bốc trong 20 phim điểm cao nhất, kho hiện có 60 phim
ROW_SIZE = 10
SCORE_SOFTNESS = 0.35  # kém 0,35 điểm thì khả năng được bốc còn khoảng một phần ba; số nhỏ hơn thì sát gu hơn nhưng ít đổi phim
MAX_PER_DIRECTOR = 2
DISLIKED_RATING = 2.5
LOWEST_SCORE, NEUTRAL_SCORE, HIGHEST_SCORE = 1.0, 3.0, 5.0


@dataclass(frozen=True)
class Draw:
    """Một lượt bốc phim của một người dùng."""
    seed: int = field(default_factory=lambda: random.SystemRandom().getrandbits(48))
    first: Sequence[int] = ()  # phim chatbot vừa đưa, đứng đầu trang chủ
    rated_before: FrozenSet[int] = frozenset()  # phim đã chấm từ trước mà chatbot vẫn đưa theo yêu cầu


# Giữ trong bộ nhớ: khởi động lại thì bốc lượt mới, không mất dữ liệu nào của người dùng
_draws: Dict[int, Draw] = {}
_lock = Lock()


def current_draw(user_id: int) -> Draw:
    with _lock:
        return _draws.setdefault(user_id, Draw())


def show_on_home(user_id: int, draw: Draw, movie_ids: Sequence[int]) -> None:
    """Đưa lượt bốc chatbot vừa dùng lên trang chủ."""
    rated = {movie_id for movie_id, _ in get_user_ratings(user_id)}
    with _lock:
        _draws[user_id] = Draw(draw.seed, tuple(movie_ids), frozenset(rated & set(movie_ids)))


def _model2(user: dict, top_k: int, explore: bool, exclude_rated: bool = True) -> dict:
    user_id = user["id"]
    return app_state.engine.recommend_for_user(
        user_id=user_id,
        user_ratings=get_user_ratings(user_id),
        user_reviews=get_user_reviews(user_id),
        preferred_genres=user.get("preferred_genres", []),
        preferred_moods=user.get("preferred_moods", []),
        excluded_genres=user.get("excluded_genres", []),
        today_moods=user.get("today_moods", []),
        dismissed_movie_ids=get_dismissed_movie_ids(user_id),
        ratings_with_time=get_user_ratings_with_time(user_id),
        user_events=get_user_events(user_id, limit=60),
        bandit_stats=get_bandit_stats(user_id),
        enable_exploration=explore,
        top_k=top_k,
        exclude_rated=exclude_rated,
    )


def _shuffled_by_score(items: List[dict], seed: int) -> List[dict]:
    """Xáo trộn có trọng số (cách của Efraimidis và Spirakis). Số ngẫu nhiên gắn với từng phim nên điểm đổi chút ít thì thứ tự không đảo lộn."""
    def key(item: dict) -> float:
        luck = random.Random(f"{seed}:{item['movie']['id']}").random()
        return math.log(max(luck, 1e-12)) / math.exp(item["score"] / SCORE_SOFTNESS)
    return sorted(items, key=key, reverse=True)


def _drawn(user: dict, draw: Draw) -> List[dict]:
    """Mọi phim Model 2 chấm điểm được: trước hết là hàng vừa bốc, rồi tới phần còn lại."""
    rated = {movie_id for movie_id, _ in get_user_ratings(user["id"])} - draw.rated_before
    items = [item for item in _model2(user, len(app_state.engine.movies), explore=False, exclude_rated=False)["items"] if item["movie"]["id"] not in rated]
    by_id = {item["movie"]["id"]: item for item in items}
    row = [by_id[movie_id] for movie_id in draw.first if movie_id in by_id]
    directors = Counter(item["movie"]["director"] for item in row)
    pool = [item for item in items[:POOL_SIZE] if item not in row]
    picked = []
    for item in _shuffled_by_score(pool, draw.seed):
        if len(row) + len(picked) >= ROW_SIZE:
            break
        if directors[item["movie"]["director"]] < MAX_PER_DIRECTOR:
            directors[item["movie"]["director"]] += 1
            picked.append(item)
    row += picked
    shown = {item["movie"]["id"] for item in row}
    return row + [item for item in items if item["movie"]["id"] not in shown]


def home_row(user: dict, top_k: int) -> dict:
    """Danh sách của trang chủ. Hai phim khám phá gu mới của Model 2 vẫn đứng cuối hàng."""
    answer = _model2(user, top_k, explore=True)
    row = _drawn(user, current_draw(user["id"]))
    shown = {item["movie"]["id"] for item in row[:ROW_SIZE]}
    explored = [item for item in answer["items"] if item["is_exploration"] and item["movie"]["id"] not in shown]
    explored_ids = {item["movie"]["id"] for item in explored}
    row = [item for item in row if item["movie"]["id"] not in explored_ids]
    return {**answer, "items": row[:max(ROW_SIZE, top_k) - len(explored)] + explored}


def personal_scores(user: dict, draw: Draw, wishes: Sequence[str] = ()) -> Dict[int, float]:
    """Điểm 1 đến 5 để Model 1 xếp phim. `wishes` là tâm trạng, thể loại Model 1 vừa đọc được, Model 2 tính luôn vào điểm.
    Chưa biết gì về người dùng thì trả về rỗng. Phim bị chê nhận điểm thấp nhất, phim đã chấm khác giữ mức giữa."""
    ratings = get_user_ratings(user["id"])
    if not (ratings or wishes or user.get("preferred_genres") or user.get("preferred_moods") or user.get("today_moods") or get_user_events(user["id"], limit=1)):
        return {}
    asked_now = {**user, "today_moods": list(wishes) or user.get("today_moods", [])}
    ranked = [item["movie"]["id"] for item in _drawn(asked_now, Draw(draw.seed))]
    step = (HIGHEST_SCORE - LOWEST_SCORE) / max(1, len(ranked) - 1)
    scores = {movie_id: HIGHEST_SCORE - step * position for position, movie_id in enumerate(ranked)}
    scores.update({movie_id: LOWEST_SCORE if rating <= DISLIKED_RATING else NEUTRAL_SCORE for movie_id, rating in ratings})
    return scores
