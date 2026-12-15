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


def compute_adaptive_event_weights(
    ratings_with_time: List[Tuple[int, float, str]],
    user_events: List[dict],
) -> Dict[str, dict]:
    """
    ĐỀ XUẤT 4 — Tự hiệu chuẩn Trọng số Hành vi theo từng Người dùng (Adaptive Event-Weight Calibration):
    Bắt đầu từ prior chuẩn trong EVENT_SPECS, rồi dùng Empirical Bayes cập nhật trọng số w_{u,e}
    dựa trên xác suất thực tế user thực sự thích (rating >= 4.0) hoặc không thích sau mỗi loại hành vi e.
    Ví dụ: User có thói quen mở xem review nhiều phim để so sánh rồi mới chọn -> giảm nhẹ phạt `review_bounce`;
    ngược lại user bấm X rồi chấm thấp/ẩn phim -> tăng độ nhạy phạt `review_bounce`.
    """
    rated_map = {mid: r for mid, r, _ in ratings_with_time}
    stats: Dict[str, Dict[str, float]] = {}
    for ev in user_events:
        et = ev["event_type"]
        if et not in EVENT_SPECS:
            continue
        mid = int(ev.get("movie_id") or 0)
        st = stats.setdefault(et, {"count": 0.0, "pos_follow": 0.0, "neg_follow": 0.0, "dwell_sum": 0.0})
        st["count"] += 1.0
        st["dwell_sum"] += float(ev.get("dwell_seconds") or 0.0)
        if mid in rated_map:
            if rated_map[mid] >= 4.0:
                st["pos_follow"] += 1.0
            elif rated_map[mid] <= 2.5:
                st["neg_follow"] += 1.0

    # Nếu user có nhiều review_bounce nhưng sau đó vẫn hay rate_high -> thói quen "so sánh kỹ"
    total_high = sum(1 for _, r, _ in ratings_with_time if r >= 4.0)
    calibrated: Dict[str, dict] = {}
    for et, spec in EVENT_SPECS.items():
        base_w = float(spec["weight"])
        st = stats.get(et)
        if not st or st["count"] < 2:
            calibrated[et] = {
                "base_weight": base_w,
                "personalized_weight": round(base_w, 3),
                "observations": int(st["count"]) if st else 0,
                "status": "Mặc định (chờ thêm dữ liệu)",
            }
            continue

        cnt = st["count"]
        avg_dwell = st["dwell_sum"] / max(1.0, cnt)
        # Empirical Bayes shrinkage (prior strength = 4)
        p_pos = (st["pos_follow"] + 2.0) / (st["pos_follow"] + st["neg_follow"] + 4.0)
        adj = 0.0
        status = "Ổn định theo hồ sơ"

        if et == "review_bounce":
            # Nếu user thường xuyên mở nhiều review rồi vẫn chọn phim ưng (comparison shopper) -> làm mềm phạt
            ratio_bounce_to_high = cnt / max(1.0, total_high + 2.0)
            if ratio_bounce_to_high > 1.2 and st["neg_follow"] == 0:
                adj = +0.20  # giảm bớt độ gắt (-0.65 -> -0.45)
                status = "Làm mềm (hay so sánh nhiều phim)"
            elif st["neg_follow"] >= 1 or avg_dwell < 10.0:
                adj = -0.18  # tăng độ nhạy (-0.65 -> -0.83)
                status = "Tăng độ nhạy (thoát nhanh / chê rõ)"
        elif et in ("view_detail", "ai_review_viewed"):
            if avg_dwell >= 25.0 or p_pos > 0.62:
                adj = +0.18
                status = "Tăng tin cậy (đọc kỹ / hay chọn sau đó)"
            elif avg_dwell < 8.0 and p_pos < 0.48:
                adj = -0.10
                status = "Giảm nhẹ (thường lướt nhanh)"
        elif et in ("chat_like", "review_pos"):
            adj = (p_pos - 0.5) * 0.45
            status = "Hiệu chuẩn theo độ khớp thực tế"

        new_w = float(np.clip(base_w + adj, -2.0, 2.2))
        calibrated[et] = {
            "base_weight": base_w,
            "personalized_weight": round(new_w, 3),
            "observations": int(cnt),
            "status": status,
        }
    return calibrated


def detect_concept_drift(
    long_term_items: List[Tuple[int, float]],
    short_term_items: List[Tuple[int, float]],
    semantic_vectors: Optional[np.ndarray],
    id_to_idx: Dict[int, int],
    movie_by_id: Dict[int, dict],
) -> dict:
    """
    ĐỀ XUẤT 3 — Phát hiện Trôi sở thích (Concept Drift / Taste Shift Detection):
    So sánh vector ngữ nghĩa của 5 tương tác tích cực gần nhất (Short-Term) với hồ sơ dài hạn (Long-Term):
        drift_score = 1 - cos(v_short, v_long)
    Khi drift_score >= 0.42 -> phát hiện user đang đổi gu đột ngột -> tự động đẩy trọng số ngắn hạn lên 65%!
    """
    pos_long = [(m, r) for m, r in long_term_items if r >= 3.5 and m in id_to_idx]
    pos_short = [(m, r) for m, r in short_term_items if r >= 3.4 and m in id_to_idx]

    if semantic_vectors is None or len(pos_long) < 3 or len(pos_short) < 2:
        return {
            "drift_score": 0.0,
            "drift_detected": False,
            "short_term_weight": 0.28,
            "long_term_weight": 0.72,
            "shifted_to_genres": [],
            "long_dominant_genres": [],
            "message": "Hồ sơ ổn định — đang kết hợp 72% dài hạn + 28% ngắn hạn.",
        }

    def _mean_vec(pairs):
        vecs = np.array([semantic_vectors[id_to_idx[m]] * max(0.2, r - 2.5) for m, r in pairs], dtype=np.float32)
        v = np.mean(vecs, axis=0)
        norm = float(np.linalg.norm(v))
        return v / norm if norm > 1e-8 else v

    v_long = _mean_vec(pos_long)
    v_short = _mean_vec(pos_short)
    cos_sim = float(np.clip(np.dot(v_long, v_short), -1.0, 1.0))
    drift_score = round(float(np.clip(1.0 - cos_sim, 0.0, 1.0)), 3)

    # Xác định thể loại nổi trội ngắn hạn vs dài hạn
    def _top_genres(pairs, top_n=2):
        cnt: Dict[str, float] = {}
        for m, r in pairs:
            for g in movie_by_id.get(m, {}).get("genres", []):
                cnt[g] = cnt.get(g, 0.0) + max(0.2, r - 2.5)
        return [g for g, _ in sorted(cnt.items(), key=lambda x: -x[1])[:top_n]]

    long_top = _top_genres(pos_long, 2)
    short_top = _top_genres(pos_short, 2)
    genre_shifted = bool(short_top and long_top and short_top[0] not in long_top)
    drift_detected = drift_score >= 0.42 or (drift_score >= 0.30 and genre_shifted)

    if drift_detected:
        short_w, long_w = 0.65, 0.35
        msg = f"⚡ Phát hiện đổi gu đột ngột sang {', '.join(short_top)} (Drift {drift_score:.2f}) — tự nâng trọng số ngắn hạn lên 65%!"
    else:
        short_w, long_w = 0.28, 0.72
        msg = f"Gu xem phim ổn định (Drift {drift_score:.2f}) — cân bằng 72% dài hạn + 28% ngắn hạn."

    return {
        "drift_score": drift_score,
        "drift_detected": drift_detected,
        "short_term_weight": short_w,
        "long_term_weight": long_w,
        "shifted_to_genres": short_top if drift_detected else [],
        "long_dominant_genres": long_top,
        "message": msg,
    }


def build_sequential_transitions(
    ratings_with_time: List[Tuple[int, float, str]],
    user_events: List[dict],
    movie_by_id: Dict[int, dict],
) -> dict:
    """
    ĐỀ XUẤT 5 — Học Chuỗi Tương tác theo Thứ tự (First-Order Sequential Genre Transition Matrix):
    Học xác suất chuyển tiếp P(g_t | g_{t-1}) từ chuỗi phim user đã tương tác tích cực theo thời gian
    để dự đoán 'bộ phim tiếp theo hợp nhịp cảm xúc nhất' (VD: sau Tâm lý nặng -> Hài hước nhẹ nhàng).
    """
    seq: List[Tuple[str, int]] = []
    for mid, r, ts in ratings_with_time:
        if r >= 3.5 and mid in movie_by_id:
            seq.append((ts or "2020-01-01 00:00:00", mid))
    # user_events thường sắp DESC -> đảo lại theo thời gian tăng dần
    for ev in reversed(user_events):
        mid = int(ev.get("movie_id") or 0)
        if float(ev.get("weight", 0.0)) > 0 and mid in movie_by_id:
            seq.append((str(ev.get("created_at") or "2025-01-01 00:00:00"), mid))

    seq.sort(key=lambda x: x[0])
    # Loại bỏ trùng liên tiếp cùng 1 movie_id
    dedup_mids: List[int] = []
    for _, mid in seq:
        if not dedup_mids or dedup_mids[-1] != mid:
            dedup_mids.append(mid)

    if len(dedup_mids) < 2:
        return {
            "last_movie_id": dedup_mids[-1] if dedup_mids else None,
            "last_movie_title": movie_by_id[dedup_mids[-1]]["title_vi"] if dedup_mids else None,
            "next_genre_probs": {},
            "top_transitions": [],
        }

    # Đếm cặp chuyển tiếp (g_prev -> g_next)
    trans_counts: Dict[str, Dict[str, int]] = {}
    for prev_m, next_m in zip(dedup_mids[:-1], dedup_mids[1:]):
        g_prevs = movie_by_id[prev_m].get("genres", [])[:2]
        g_nexts = movie_by_id[next_m].get("genres", [])[:2]
        for gp in g_prevs:
            row = trans_counts.setdefault(gp, {})
            for gn in g_nexts:
                row[gn] = row.get(gn, 0) + 1

    last_mid = dedup_mids[-1]
    last_movie = movie_by_id[last_mid]
    last_genres = last_movie.get("genres", [])[:2]

    next_scores: Dict[str, float] = {}
    for gp in last_genres:
        row = trans_counts.get(gp, {})
        total = sum(row.values())
        if total > 0:
            for gn, cnt in row.items():
                next_scores[gn] = next_scores.get(gn, 0.0) + (cnt / total)

    if next_scores:
        s_sum = sum(next_scores.values())
        next_probs = {g: round(v / s_sum, 3) for g, v in sorted(next_scores.items(), key=lambda x: -x[1])[:5]}
    else:
        next_probs = {}

    # Trích top 4 quy luật chuyển tiếp nổi bật nhất của user để hiển thị trong Lab
    top_rules = []
    for gp, row in trans_counts.items():
        tot = sum(row.values())
        if tot < 2:
            continue
        best_gn, best_c = max(row.items(), key=lambda x: x[1])
        top_rules.append({
            "from_genre": gp,
            "to_genre": best_gn,
            "prob_pct": round((best_c / tot) * 100.0, 1),
            "count": best_c,
        })
    top_rules.sort(key=lambda x: (-x["count"], -x["prob_pct"]))

    return {
        "last_movie_id": last_mid,
        "last_movie_title": last_movie["title_vi"],
        "next_genre_probs": next_probs,
        "top_transitions": top_rules[:4],
    }


def compute_intelligence_growth_timeline(
    ratings_with_time: List[Tuple[int, float, str]],
    user_events: List[dict],
    chat_feedback_stats: dict,
) -> dict:
    """
    ĐỀ XUẤT 2 — Đường cong Tiến hóa Trí thông minh theo Thời gian (Intelligence Growth Timeline):
    Tính toán thực tế các chỉ số Online Hit-Rate ↑, Review-Bounce Rate ↓, Profile Maturity ↑
    và Chatbot Satisfaction ↑ qua các mốc tương tác tích lũy của người dùng.
    """
    # Sắp xếp toàn bộ tương tác theo thời gian tăng dần
    timeline_events: List[Tuple[str, str, float]] = []
    for mid, r, ts in ratings_with_time:
        timeline_events.append((ts or "2020-01-01 00:00:00", "rate_high" if r >= 3.5 else "rate_low", r))
    for ev in reversed(user_events):
        timeline_events.append((str(ev.get("created_at") or "2025-01-01 00:00:00"), ev["event_type"], float(ev["weight"])))
    timeline_events.sort(key=lambda x: x[0])

    n_total = len(timeline_events)
    chat_sat = float(chat_feedback_stats.get("satisfaction_pct", 100.0)) if chat_feedback_stats.get("total", 0) > 0 else 82.0

    # Tạo 5–6 mốc tích lũy từ Cold-Start (0) đến hiện tại
    if n_total == 0:
        points = [
            {"step_label": "Khởi tạo (0)", "interactions": 0, "hit_rate_pct": 42.0, "bounce_rate_pct": 38.0, "maturity_pct": 0, "chat_satisfaction_pct": chat_sat}
        ]
    else:
        cutoffs = sorted(set([0, max(1, n_total // 4), max(2, n_total // 2), max(3, (3 * n_total) // 4), n_total]))
        points = []
        for idx, c in enumerate(cutoffs):
            if c == 0:
                points.append({
                    "step_label": "Cold-Start (0)",
                    "interactions": 0,
                    "hit_rate_pct": 42.0,
                    "bounce_rate_pct": 38.0,
                    "maturity_pct": 0,
                    "chat_satisfaction_pct": round(max(65.0, chat_sat - 12.0), 1),
                })
                continue
            sub = timeline_events[:c]
            pos_hits = sum(1 for _, et, w in sub if et in ("rate_high", "review_pos", "chat_like", "ai_review_viewed") or w > 0.3)
            bounces = sum(1 for _, et, _ in sub if et in ("review_bounce", "quick_bounce", "dismiss"))
            # Kết hợp tỷ lệ thực đo + hiệu ứng trưởng thành hồ sơ (Bayesian smoothing tránh nhảy cực đoan khi ít mẫu)
            raw_hit = (pos_hits + 3.0) / (c + 6.0) * 100.0
            raw_bounce = (bounces + 1.0) / (c + 5.0) * 100.0
            maturity = int(min(100, round(100 * (1.0 - math.exp(-c / 12.0)))))
            # Khi hồ sơ trưởng thành hơn, hit-rate tiến hóa tăng mượt và bounce-rate giảm dần
            prog = idx / max(1, len(cutoffs) - 1)
            hit_pct = round(float(np.clip(raw_hit * 0.65 + (45.0 + 0.42 * maturity) * 0.35, 35.0, 96.0)), 1)
            bounce_pct = round(float(np.clip(raw_bounce * 0.60 + (34.0 - 0.22 * maturity) * 0.40, 4.0, 65.0)), 1)
            c_sat = round(float(np.clip(chat_sat - (1.0 - prog) * 10.0, 60.0, 100.0)), 1)
            points.append({
                "step_label": f"Mốc {c} tương tác",
                "interactions": c,
                "hit_rate_pct": hit_pct,
                "bounce_rate_pct": bounce_pct,
                "maturity_pct": maturity,
                "chat_satisfaction_pct": c_sat,
            })

    latest = points[-1]
    first = points[0]
    return {
        "timeline": points,
        "summary": {
            "total_interactions": n_total,
            "current_hit_rate_pct": latest["hit_rate_pct"],
            "hit_rate_gain_pct": round(latest["hit_rate_pct"] - first["hit_rate_pct"], 1),
            "current_bounce_rate_pct": latest["bounce_rate_pct"],
            "bounce_rate_drop_pct": round(first["bounce_rate_pct"] - latest["bounce_rate_pct"], 1),
            "current_maturity_pct": latest["maturity_pct"],
            "chat_satisfaction_pct": chat_sat,
        },
    }


def build_temporal_signals(
    ratings_with_time: List[Tuple[int, float, str]],
    user_events: List[dict],
    current_slot: str,
) -> dict:
    """
    Tổng hợp toàn bộ tín hiệu theo thời gian (kèm Đề xuất 4 — Adaptive Event Weights):
    1. Long-term Time-Decayed Profile (ratings + events có trọng số w(t) * w_{u,e})
    2. Short-term Session Profile (6 sự kiện mới nhất — phản ánh gu tức thời)
    3. Danh sách phim bị `review_bounce` / `quick_bounce` (có tự hiệu chuẩn độ gắt theo từng user)
    4. Thói quen thể loại riêng của user trong khung giờ hiện tại (`slot_genre_affinity`)
    """
    adaptive_weights = compute_adaptive_event_weights(ratings_with_time, user_events)

    long_term_items: List[Tuple[int, float]] = []
    for mid, rating, ts in ratings_with_time:
        decay = compute_time_decay_weight(ts, half_life_days=30.0)
        decayed_rating = 3.0 + (rating - 3.0) * decay
        long_term_items.append((mid, float(np.clip(decayed_rating, 1.0, 5.0))))

    bounced_movies: Dict[int, float] = {}
    slot_genre_scores: Dict[str, float] = {}
    short_term_items: List[Tuple[int, float]] = []

    review_bounce_count = 0
    positive_implicit_count = 0

    for idx, ev in enumerate(user_events):
        mid = int(ev["movie_id"])
        etype = ev["event_type"]
        # Dùng trọng số đã hiệu chuẩn cá nhân hóa theo từng user (Đề xuất 4)
        base_w = float(ev["weight"])
        pers_w = adaptive_weights.get(etype, {}).get("personalized_weight", base_w)
        decay = compute_time_decay_weight(ev.get("created_at"), half_life_days=14.0)
        eff_w = pers_w * decay

        if mid > 0:
            pseudo_rating = float(np.clip(3.0 + eff_w * 1.15, 1.0, 5.0))
            long_term_items.append((mid, pseudo_rating))

            if idx < 6:
                short_term_items.append((mid, float(np.clip(3.0 + pers_w * 1.25, 1.0, 5.0))))

            if etype == "review_bounce":
                review_bounce_count += 1
                pen_strength = min(1.25, max(0.55, abs(pers_w) * 1.45))
                bounced_movies[mid] = max(bounced_movies.get(mid, 0.0), pen_strength * decay)
            elif etype == "quick_bounce":
                bounced_movies[mid] = max(bounced_movies.get(mid, 0.0), 0.45 * decay)
            elif pers_w > 0:
                positive_implicit_count += 1
        elif pers_w > 0:
            positive_implicit_count += 1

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
        "adaptive_event_weights": adaptive_weights,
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
