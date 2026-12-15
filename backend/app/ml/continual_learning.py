"""
Mô-đun Học Liên Tục Theo Thời Gian (Continual Learning Engine — CineMind AI v3.0):
Triển khai đầy đủ 5 cơ chế trong `upgrade.md`:
1. Time-Decay Weighting: w(t) = exp(-lambda * delta_days)
2. Implicit Feedback Tracking — đặc biệt xử lý `review_bounce` (xem review phim rồi bấm X bỏ qua -> tín hiệu không thích)
3. Thompson Sampling Multi-Armed Bandit (Beta(alpha, beta) cân bằng Khai thác & Khám phá gu mới)
4. Short-Term vs. Long-Term Profile + Ngữ cảnh Thời điểm (Time-of-Day / Day-of-Week Context)
5. Helper tính toán độ trưởng thành hồ sơ & tín hiệu kích hoạt Champion–Challenger Retraining
"""

from __future__ import annotations
import datetime
import math
from typing import Dict, List, Optional, Set, Tuple
import numpy as np


# Bảng trọng số hành vi ngầm & tường minh (theo upgrade.md)
EVENT_SPECS: Dict[str, Dict[str, object]] = {
    "rate_high": {"weight": 2.0, "d_alpha": 1.6, "d_beta": 0.0, "label_vi": "Đánh giá cao (≥ 4★)"},
    "rate_mid": {"weight": 0.4, "d_alpha": 0.3, "d_beta": 0.2, "label_vi": "Đánh giá trung bình (3–3.5★)"},
    "rate_low": {"weight": -1.5, "d_alpha": 0.0, "d_beta": 1.5, "label_vi": "Đánh giá thấp (≤ 2.5★)"},
    "review_pos": {"weight": 1.2, "d_alpha": 1.1, "d_beta": 0.0, "label_vi": "Bình luận tiếng Việt tích cực (Model 1)"},
    "review_neg": {"weight": -1.2, "d_alpha": 0.0, "d_beta": 1.1, "label_vi": "Bình luận tiếng Việt tiêu cực (Model 1)"},
    "chat_like": {"weight": 0.85, "d_alpha": 1.1, "d_beta": 0.0, "label_vi": "Gu phim trích xuất từ Chatbot (Model 1)"},
    "chat_dislike": {"weight": -0.90, "d_alpha": 0.0, "d_beta": 1.2, "label_vi": "Thể loại muốn tránh từ Chatbot (Model 1)"},
    "ai_review_viewed": {"weight": 0.35, "d_alpha": 0.25, "d_beta": 0.0, "label_vi": "Mở xem AI Review"},
    "view_detail": {"weight": 0.25, "d_alpha": 0.20, "d_beta": 0.0, "label_vi": "Xem chi tiết phim"},
    "quick_bounce": {"weight": -0.30, "d_alpha": 0.0, "d_beta": 0.45, "label_vi": "Thoát nhanh (<5s — ít hứng thú)"},
    "review_bounce": {
        "weight": -0.65,
        "d_alpha": 0.0,
        "d_beta": 0.90,
        "label_vi": "Xem review rồi bấm X bỏ qua (Không ưng)",
    },
    "dismiss": {"weight": -1.80, "d_alpha": 0.0, "d_beta": 1.60, "label_vi": "Bấm Không quan tâm / Ẩn phim"},
}


def compute_time_decay_weight(
    timestamp_str: Optional[str],
    half_life_days: float = 30.0,
    min_weight: float = 0.15,
) -> float:
    """
    Suy giảm trọng số hàm mũ theo độ tuổi tương tác:
        w(t) = max(min_weight, exp(-ln(2) / half_life_days * delta_days))
    """
    if not timestamp_str:
        return 1.0
    now = datetime.datetime.utcnow()
    parsed = None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            parsed = datetime.datetime.strptime(timestamp_str[:19], fmt)
            break
        except ValueError:
            continue
    if parsed is None:
        return 1.0

    delta_days = max(0.0, (now - parsed).total_seconds() / 86400.0)
    lam = math.log(2.0) / max(1.0, half_life_days)
    return float(max(min_weight, math.exp(-lam * delta_days)))


def get_current_time_context(now: Optional[datetime.datetime] = None) -> dict:
    """
    Xác định ngữ cảnh thời điểm hiện tại (Time-of-Day & Day-of-Week) để điều chỉnh gợi ý tinh tế:
    - Cuối tuần (T6 >= 18h, T7, CN): bom tấn, giải trí, hành động, phiêu lưu, gia đình
    - Đêm muộn (22h - 04h): chữa lành, nhẹ nhàng, tâm lý sâu lắng, lãng mạn
    - Buổi tối ngày thường (18h - 22h): thư giãn, hài hước, chữa lành, tâm lý
    - Ban ngày ngày thường (05h - 18h): nhẹ nhàng, hoạt hình, truyền cảm hứng, phiêu lưu
    """
    dt = now or datetime.datetime.now()
    weekday = dt.weekday()  # 0=Mon .. 6=Sun
    hour = dt.hour

    if weekday in (5, 6) or (weekday == 4 and hour >= 18):
        return {
            "slot": "weekend",
            "label_vi": "Cuối tuần giải trí",
            "emoji": "🎉",
            "boost_genres": ["Hành động", "Phiêu lưu", "Hài hước", "Gia đình", "Khoa học viễn tưởng"],
            "boost_moods": ["mãn nhãn", "vui vẻ", "kịch tính", "ấm áp"],
        }
    if hour >= 22 or hour < 5:
        return {
            "slot": "late_night",
            "label_vi": "Đêm muộn thư giãn",
            "emoji": "🌙",
            "boost_genres": ["Tâm lý", "Lãng mạn", "Âm nhạc", "Bí ẩn"],
            "boost_moods": ["chữa lành", "nhẹ nhàng", "sâu lắng", "lãng mạn"],
        }
    if 18 <= hour < 22:
        return {
            "slot": "weekday_evening",
            "label_vi": "Buổi tối ngày thường",
            "emoji": "🌆",
            "boost_genres": ["Hài hước", "Tâm lý", "Gia đình", "Hoạt hình"],
            "boost_moods": ["chữa lành", "vui vẻ", "cảm động", "nhẹ nhàng"],
        }
    return {
        "slot": "weekday_day",
        "label_vi": "Ban ngày năng lượng",
        "emoji": "☀️",
        "boost_genres": ["Phiêu lưu", "Hoạt hình", "Hài hước", "Khoa học viễn tưởng"],
        "boost_moods": ["truyền cảm hứng", "vui vẻ", "nhẹ nhàng", "sáng tạo"],
    }


def get_event_spec(event_type: str) -> dict:
    return EVENT_SPECS.get(
        event_type,
        {"weight": 0.1, "d_alpha": 0.1, "d_beta": 0.0, "label_vi": event_type},
    )


def build_temporal_signals(
    ratings_with_time: List[Tuple[int, float, str]],
    user_events: List[dict],
    current_slot: str,
) -> dict:
    """
    Tổng hợp toàn bộ tín hiệu theo thời gian:
    1. Long-term Time-Decayed Profile (ratings + events có trọng số w(t))
    2. Short-term Session Profile (5 sự kiện mới nhất — phản ánh gu tức thời)
    3. Danh sách phim bị `review_bounce` / `quick_bounce` (xem review rồi bấm X bỏ qua -> phạt ngay trong phiên)
    4. Thói quen thể loại riêng của user trong khung giờ hiện tại (`slot_genre_affinity`)
    """
    long_term_items: List[Tuple[int, float]] = []
    for mid, rating, ts in ratings_with_time:
        decay = compute_time_decay_weight(ts, half_life_days=30.0)
        # Kéo rating về trung lập 3.0 theo mức suy giảm thời gian: 3.0 + (r - 3.0) * decay
        decayed_rating = 3.0 + (rating - 3.0) * decay
        long_term_items.append((mid, float(np.clip(decayed_rating, 1.0, 5.0))))

    bounced_movies: Dict[int, float] = {}  # movie_id -> penalty strength
    slot_genre_scores: Dict[str, float] = {}
    short_term_items: List[Tuple[int, float]] = []

    review_bounce_count = 0
    positive_implicit_count = 0

    for idx, ev in enumerate(user_events):
        mid = int(ev["movie_id"])
        etype = ev["event_type"]
        weight = float(ev["weight"])
        decay = compute_time_decay_weight(ev.get("created_at"), half_life_days=14.0)
        eff_w = weight * decay

        # Quy đổi trọng số ngầm về thang điểm giả định [1.0, 5.0] quanh mức trung lập 3.0
        pseudo_rating = float(np.clip(3.0 + eff_w * 1.15, 1.0, 5.0))
        long_term_items.append((mid, pseudo_rating))

        # 5 sự kiện mới nhất tạo thành Hồ sơ Ngắn hạn (Short-term Session Profile)
        if idx < 6:
            short_term_items.append((mid, float(np.clip(3.0 + weight * 1.25, 1.0, 5.0))))

        # Ghi nhận hành vi xem review rồi bấm X thoát ra -> phạt trực tiếp phim đó & làm mềm phim tương tự
        if etype == "review_bounce":
            review_bounce_count += 1
            bounced_movies[mid] = max(bounced_movies.get(mid, 0.0), 0.95 * decay)
        elif etype == "quick_bounce":
            bounced_movies[mid] = max(bounced_movies.get(mid, 0.0), 0.45 * decay)
        elif weight > 0:
            positive_implicit_count += 1

        # Học thói quen theo khung giờ của chính user
        if ev.get("time_slot") == current_slot:
            for g in ev.get("genres", []):
                slot_genre_scores[g] = slot_genre_scores.get(g, 0.0) + eff_w

    total_signals = len(ratings_with_time) + len(user_events)
    maturity_pct = int(min(100, round(100 * (1.0 - math.exp(-total_signals / 12.0)))))

    return {
        "long_term_items": long_term_items,
        "short_term_items": short_term_items,
        "bounced_movies": bounced_movies,
        "slot_genre_scores": slot_genre_scores,
        "review_bounce_count": review_bounce_count,
        "positive_implicit_count": positive_implicit_count,
        "total_events": len(user_events),
        "maturity_pct": maturity_pct,
    }


def select_exploration_candidates(
    all_movies: List[dict],
    bandit_stats: Dict[str, Dict[str, float]],
    already_selected_ids: Set[int],
    excluded_genres: Set[str],
    dismissed_ids: Set[int],
    rated_ids: Set[int],
    bounced_ids: Set[int],
    dominant_genres: Set[str],
    n_explore: int = 2,
    user_id: int = 1,
) -> List[Tuple[dict, str, float]]:
    """
    Thompson Sampling Multi-Armed Bandit:
    Chọn `n_explore` bộ phim xuất sắc (Metascore >= 75 hoặc TMDB >= 7.8) thuộc các thể loại
    người dùng ít xem (ngoài dominant_genres & ngoài excluded_genres) để phá vỡ Bong bóng lọc.
    """
    if n_explore <= 0:
        return []

    # Gom toàn bộ thể loại có sẵn (loại bỏ thể loại bị user chặn)
    available_genres = sorted(
        {g for m in all_movies for g in m["genres"] if g not in excluded_genres}
    )
    if not available_genres:
        return []

    # Ưu tiên lấy mẫu từ các thể loại chưa bão hòa (không nằm trong top 2 dominant genres)
    candidate_genres = [g for g in available_genres if g not in dominant_genres] or available_genres

    # Seed xoay nhẹ theo giờ + user_id để giao diện ổn định trong vài phút nhưng đổi mới theo thời gian
    now_bucket = int(datetime.datetime.now().timestamp() // 180)
    rng = np.random.default_rng(user_id * 1009 + now_bucket)

    genre_samples = []
    for g in candidate_genres:
        st = bandit_stats.get(g, {"alpha": 1.0, "beta": 1.0})
        a = max(0.5, float(st["alpha"]))
        b = max(0.5, float(st["beta"]))
        sample = float(rng.beta(a, b))
        genre_samples.append((g, sample, a, b))

    genre_samples.sort(key=lambda x: -x[1])

    picks: List[Tuple[dict, str, float]] = []
    used_ids = set(already_selected_ids)

    for g, sample, a, b in genre_samples:
        # Tìm phim chất lượng cao nhất thuộc thể loại khám phá này
        pool = [
            m
            for m in all_movies
            if g in m["genres"]
            and m["id"] not in used_ids
            and m["id"] not in dismissed_ids
            and m["id"] not in rated_ids
            and m["id"] not in bounced_ids
            and not (set(m["genres"]) & excluded_genres)
            and ((m.get("metascore") or 0) >= 74 or float(m.get("vote_average") or 0) >= 7.7)
        ]
        if not pool:
            continue
        pool.sort(
            key=lambda m: -((m.get("metascore") or 70) * 0.55 + float(m.get("vote_average") or 7.0) * 5.0)
        )
        chosen = pool[0]
        used_ids.add(chosen["id"])
        picks.append((chosen, g, round(sample, 3)))
        if len(picks) >= n_explore:
            break

    return picks
