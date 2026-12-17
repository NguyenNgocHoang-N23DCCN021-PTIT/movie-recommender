"""
Động cơ Gợi ý Lai Tinh Gọn — Kiến trúc 3 Khối × 1 Model Chủ Lực (CineMind AI v5.0):
- Khối 1 (RecSys): 1 mô hình đồ thị chủ lực **LightGCN (GNN · SIGIR 2020)** (tự nạp trọng số GPU `lightgcn_pytorch.pt`)
  kết hợp bộ mã hóa ngữ nghĩa tiếng Việt (**BAAI/bge-m3** / LSA fallback) cho Cold-Start & tìm kiếm tâm trạng,
  cùng Continual Learning v3.0 (Time-Decay, Review Bounce, Thompson Sampling Bandit, lọc phủ định).
- Khối 2 (Sentiment NLP): 1 mô hình chủ lực **PhoBERT-base-v2** (tự nạp `phobert_v2_uit_vsfc/` từ Colab, fallback ML CPU).
- Khối 3 (Local LLM Chatbot & Review): 1 mô hình chủ lực **Ollama Qwen2.5-3B** (hỗ trợ LoRA `cinemind-qwen` + RAG).
"""

from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from app.config import settings
from app.ml.collaborative import EASERecommender, LightGCNRecommender
from app.ml.continual_learning import (
    build_sequential_transitions,
    build_temporal_signals,
    detect_concept_drift,
    get_current_time_context,
    select_exploration_candidates,
)
from app.ml.embeddings import SemanticMovieIndex
from app.ml.learned_ranker import (
    LearnedReRanker,
    RankingContext,
    make_context_factory,
    percentile_scores,
    train_reranker_with_stacking,
)
from app.ml.query_understanding import QueryUnderstanding
from app.ml.vietnamese_nlp import VietnameseNLP


def format_revenue_short(revenue: int) -> str:
    if not revenue or revenue <= 0:
        return ""
    if revenue >= 1_000_000_000:
        return f"${revenue / 1_000_000_000:.2f}B"
    if revenue >= 1_000_000:
        return f"${revenue / 1_000_000:.0f}M"
    return f"${revenue:,}"


class HybridRecommenderEngine:
    def __init__(self, nlp: Optional[VietnameseNLP] = None):
        # Cho phép dùng lại Model 1 (NLP) đã nạp khi huấn luyện lại Model 2 ở luồng nền
        self.nlp = nlp or VietnameseNLP()
        self.semantic = SemanticMovieIndex()
        self.lightgcn = LightGCNRecommender(emb_dim=32, n_layers=3, lr=0.055, reg=1e-4, epochs=55, bpr_blend=0.52)

        self.movies: List[dict] = []
        self.movie_by_id: Dict[int, dict] = {}
        self.known_titles: List[Tuple[str, str]] = []
        self.is_fitted: bool = False

        # Learned Re-Ranker (LTR): học cách trộn LightGCN + Ngữ nghĩa + Chất lượng từ dữ liệu
        self.enable_reranker: bool = settings.ENABLE_LEARNED_RERANKER
        self.reranker: Optional[LearnedReRanker] = None
        self.reranker_ctx: Optional[RankingContext] = None
        self.reranker_info: Optional[dict] = None
        self.ease: Optional[EASERecommender] = None

    def fit(
        self,
        movies: List[dict],
        ratings: List[Tuple[int, int, float]],
        behavior_events: Optional[List[Tuple[int, int, str, float]]] = None,
        reuse_reranker: Optional[LearnedReRanker] = None,
        reuse_reranker_info: Optional[dict] = None,
    ):
        self.movies = movies
        self.movie_by_id = {m["id"]: m for m in movies}
        self.known_titles = [(m["title_vi"], m["title_en"]) for m in movies]

        movie_ids = [m["id"] for m in movies]
        self.semantic.fit(movies)
        self.lightgcn.fit(ratings, movie_ids, behavior_events=behavior_events)
        if self.enable_reranker and reuse_reranker is not None and reuse_reranker.is_fitted and ratings:
            # Cập nhật tăng dần nhanh (background retrain sau 1 rating/review mới):
            # fit lại LightGCN + EASE^R trên dữ liệu mới và tái sử dụng bộ trọng số GBDT đã học!
            self.ease = EASERecommender()
            self.ease.fit(ratings, movie_ids)
            self.reranker = reuse_reranker
            self.reranker_info = reuse_reranker_info
            self.rebuild_reranker_ctx(ratings)
        else:
            self._fit_reranker(ratings, behavior_events)
        self.is_fitted = True

    def rebuild_reranker_ctx(self, ratings: List[Tuple[int, int, float]]):
        """Khôi phục RankingContext (chứa closure) từ các mô hình nền đã fit / nạp cache."""
        if not self.reranker or not self.reranker.is_fitted or not ratings:
            self.reranker_ctx = None
            return
        from collections import defaultdict

        quality = {m["id"]: self._popularity_score(m) for m in self.movies}
        by_user: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
        for u, mid, r in ratings:
            by_user[u].append((mid, r))
        self.reranker_ctx = make_context_factory(
            self.movies,
            self.semantic,
            quality,
            lambda _r: self.lightgcn,
            ease_builder=(lambda _r: self.ease) if self.ease is not None else None,
        )(ratings, dict(by_user))

    def export_cache_state(self) -> dict:
        return {
            "lightgcn": self.lightgcn,
            "ease": self.ease,
            "reranker": self.reranker,
            "reranker_info": self.reranker_info,
        }

    def load_cache_state(self, movies: List[dict], ratings: List[Tuple[int, int, float]], state: dict):
        self.movies = movies
        self.movie_by_id = {m["id"]: m for m in movies}
        self.known_titles = [(m["title_vi"], m["title_en"]) for m in movies]
        self.semantic.fit(movies)
        self.lightgcn = state["lightgcn"]
        self.ease = state.get("ease")
        self.reranker = state.get("reranker")
        self.reranker_info = state.get("reranker_info")
        self.rebuild_reranker_ctx(ratings)
        self.is_fitted = True

    def _fit_reranker(
        self,
        ratings: List[Tuple[int, int, float]],
        behavior_events: Optional[List[Tuple[int, int, str, float]]] = None,
    ):
        """Huấn luyện LTR bằng stacking trên dữ liệu hiện có; lỗi bất kỳ -> quay về công thức viết tay."""
        self.reranker, self.reranker_ctx, self.reranker_info = None, None, None
        if not self.enable_reranker or not ratings:
            return
        try:
            from collections import defaultdict

            movie_ids = [m["id"] for m in self.movies]
            quality = {m["id"]: self._popularity_score(m) for m in self.movies}
            by_user: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
            for u, mid, r in ratings:
                by_user[u].append((mid, r))

            def _gcn_builder(tr_ratings):
                # Các fold nội bộ chỉ để sinh đặc trưng out-of-fold -> dùng 25 epoch cho nhanh gấp đôi
                gcn = LightGCNRecommender(emb_dim=32, n_layers=3, lr=0.055, reg=1e-4, epochs=25, bpr_blend=0.52)
                gcn.fit(tr_ratings, movie_ids, use_artifact=False, behavior_events=behavior_events)
                return gcn

            def _ease_builder(tr_ratings):
                ease = EASERecommender()
                ease.fit(tr_ratings, movie_ids)
                return ease

            factory = make_context_factory(self.movies, self.semantic, quality, _gcn_builder, ease_builder=_ease_builder)
            # Dùng kiến trúc 2 tầng đúng thiết kế (EASE ∪ LightGCN pool -> GBDT + Champion–Challenger nội bộ),
            # giảm ~7x số dòng đặc trưng khi train trên 999 phim / 61K ratings.
            ranker, info = train_reranker_with_stacking(
                self.movies, dict(by_user), factory, n_folds=2, compute_importance=False, use_pool=True
            )
            if not ranker.is_fitted:
                return
            # Ngữ cảnh phục vụ: mô hình nền = LightGCN chính + EASE^R đã fit trên toàn bộ dữ liệu
            self.ease = _ease_builder(ratings)
            self.reranker_ctx = make_context_factory(
                self.movies, self.semantic, quality, lambda _r: self.lightgcn, ease_builder=lambda _r: self.ease
            )(ratings, dict(by_user))
            self.reranker = ranker
            self.reranker_info = info
        except Exception as exc:  # pragma: no cover - an toàn khi phục vụ
            print(f"[LearnedReRanker] Bỏ qua do lỗi: {exc}")
            self.reranker, self.reranker_ctx, self.reranker_info = None, None, None

    def _popularity_score(self, movie: dict) -> float:
        """
        Kết hợp đa nguồn chất lượng về thang [1.0, 5.0]:
        - Điểm khán giả (TMDB vote_average + popularity)
        - Điểm giới phê bình chuyên gia (Metacritic Metascore & Rotten Tomatoes)
        - Quy mô doanh thu phòng vé (Log10 Box Office Revenue)
        """
        va = float(movie.get("vote_average", 7.5))
        pop = float(movie.get("popularity", 50.0))
        crowd_score = float(np.clip(2.0 + (va - 6.0) * 0.65 + min(0.5, pop / 200.0), 1.0, 5.0))

        critic_vals = []
        if movie.get("metascore") is not None:
            critic_vals.append(float(movie["metascore"]) / 20.0)
        if movie.get("rotten_tomatoes") is not None:
            critic_vals.append(float(movie["rotten_tomatoes"]) / 20.0)

        rev = int(movie.get("revenue") or 0)
        rev_score = float(np.clip((math.log10(max(1, rev)) - 6.0) * 1.15, 0.0, 5.0)) if rev > 1_000_000 else 0.0

        if critic_vals and rev_score > 0:
            critic_score = float(np.mean(critic_vals))
            return float(np.clip(0.45 * crowd_score + 0.40 * critic_score + 0.15 * rev_score, 1.0, 5.0))
        if critic_vals:
            critic_score = float(np.mean(critic_vals))
            return float(np.clip(0.55 * crowd_score + 0.45 * critic_score, 1.0, 5.0))
        return crowd_score

    def _compute_adaptive_weights(self, n_interactions: int) -> Dict[str, float]:
        if n_interactions == 0:
            return {"cf": 0.0, "content": 0.0, "quality": 1.0, "stage": "Cold-Start (Người dùng mới)"}
        cf_w = min(0.75, 0.18 + 0.024 * n_interactions)
        quality_w = max(0.06, 0.24 - 0.012 * n_interactions)
        content_w = round(1.0 - cf_w - quality_w, 3)
        stage = (
            "Warming-Up (Đang học sở thích)"
            if n_interactions < 8
            else "Personalized (Cá nhân hóa sâu)"
        )
        return {
            "cf": round(cf_w, 3),
            "content": content_w,
            "quality": round(quality_w, 3),
            "stage": stage,
        }

    def parse_constraint_rule(self, rule_text: str) -> dict:
        """Phân tích câu ràng buộc tiếng Việt của user cũ, VD: 'Không đề xuất phim kinh dị cho tôi hôm nay, muốn phim chữa lành'."""
        parsed = self.nlp.parse_query(rule_text, self.known_titles)
        low = rule_text.lower()
        only_today = any(k in low for k in ["hôm nay", "tối nay", "bây giờ", "hiện tại", "lúc này", "hom nay", "toi nay"])
        return {
            "rule_text": rule_text,
            "excluded_genres": parsed.excluded_genres,
            "today_moods": parsed.moods,
            "included_genres": parsed.included_genres,
            "only_today": only_today,
            "negation_clauses": parsed.negation_clauses,
        }

    def recommend_for_user(
        self,
        user_id: int,
        user_ratings: List[Tuple[int, float]],
        user_reviews: Optional[List[dict]] = None,
        preferred_genres: Optional[List[str]] = None,
        preferred_moods: Optional[List[str]] = None,
        excluded_genres: Optional[List[str]] = None,
        today_moods: Optional[List[str]] = None,
        dismissed_movie_ids: Optional[List[int]] = None,
        ratings_with_time: Optional[List[Tuple[int, float, str]]] = None,
        user_events: Optional[List[dict]] = None,
        bandit_stats: Optional[Dict[str, Dict[str, float]]] = None,
        enable_exploration: bool = True,
        top_k: int = 12,
        exclude_rated: bool = True,
    ) -> dict:
        """
        Gợi ý cá nhân hóa Adaptive Hybrid v3.0 (Continual Learning):
        - Time-Decay Weighting cho ratings & hành vi ngầm
        - Short-Term Session Profile (5 hành vi gần nhất) + Long-Term Profile
        - Phạt tức thời `review_bounce` (xem review rồi bấm X thoát ra không chọn)
        - Ngữ cảnh thời điểm (Time-of-Day / Day-of-Week Context)
        - Thompson Sampling Multi-Armed Bandit (~15% slot khám phá gu mới)
        - Luôn tuân thủ ràng buộc hôm nay & trả về >= 10 phim.
        """
        effective_top_k = max(10, top_k)

        rated_map = {mid: r for mid, r in user_ratings}
        dismissed_set = set(dismissed_movie_ids or [])
        excluded_genre_set = set(excluded_genres or [])
        preferred_genre_set = set(preferred_genres or [])
        active_mood_set = set(today_moods or []) | set(preferred_moods or [])
        today_mood_set = set(today_moods or [])

        # 1. Ngữ cảnh thời điểm + tổng hợp tín hiệu Time-Decay & Hành vi ngầm
        time_ctx = get_current_time_context()
        r_with_t = ratings_with_time if ratings_with_time is not None else [(m, r, "") for m, r in user_ratings]
        events = user_events or []
        temporal = build_temporal_signals(r_with_t, events, time_ctx["slot"])

        n_inter = len(user_ratings)
        weights = self._compute_adaptive_weights(n_inter + min(6, temporal["total_events"] // 2))

        # 2. Xây Long-Term Profile (Time-Decayed Ratings + Events + Vietnamese Reviews)
        long_profile: List[Tuple[int, float]] = list(temporal["long_term_items"])
        pos_review_genres: Dict[str, int] = {}
        if user_reviews:
            for rv in user_reviews:
                mid = rv["movie_id"]
                sent_score = float(rv.get("sentiment_score", 0.0))
                implied = float(rv.get("implied_rating", 3.0))
                if mid not in rated_map:
                    long_profile.append((mid, implied))
                else:
                    long_profile.append((mid, float(np.clip(rated_map[mid] + sent_score * 0.4, 1.0, 5.0))))
                if sent_score > 0.2 and mid in self.movie_by_id:
                    for g in self.movie_by_id[mid]["genres"]:
                        pos_review_genres[g] = pos_review_genres.get(g, 0) + 1

        content_long = self.semantic.content_scores_from_profile(long_profile)
        content_short = (
            self.semantic.content_scores_from_profile(temporal["short_term_items"])
            if temporal["short_term_items"]
            else {}
        )
        # Đề xuất 3: Tự phát hiện Trôi sở thích (Concept Drift) -> tự nâng trọng số ngắn hạn từ 28% lên 65%!
        drift_info = detect_concept_drift(
            long_term_items=long_profile,
            short_term_items=temporal["short_term_items"],
            semantic_vectors=self.semantic.semantic_vectors,
            id_to_idx=self.semantic.id_to_idx,
            movie_by_id=self.movie_by_id,
        )
        # Đề xuất 5: Học chuỗi tương tác theo thứ tự (Sequential Genre Transition Matrix)
        seq_info = build_sequential_transitions(
            ratings_with_time=r_with_t,
            user_events=events,
            movie_by_id=self.movie_by_id,
        )
        next_genre_probs: Dict[str, float] = seq_info.get("next_genre_probs", {})
        gcn_scores = self.lightgcn.predict_all(user_id)

        # Learned Re-Ranker: P(thích) -> thứ hạng phần trăm -> điểm nền [1.5, 4.8]
        ltr_scores: Dict[int, float] = {}
        if self.reranker is not None and self.reranker_ctx is not None and n_inter > 0:
            # Giai đoạn 1: ứng viên = top EASE^R ∪ top LightGCN; giai đoạn 2: GBDT chấm điểm
            pool = set(self.reranker_ctx.candidates(user_id))
            cand_ids = [mid for mid in self.movie_by_id if mid not in rated_map and (mid in pool or len(pool) < 10)]
            ltr_scores = {
                mid: 1.5 + 3.3 * pct
                for mid, pct in percentile_scores(self.reranker.score(self.reranker_ctx, user_id, cand_ids)).items()
            }

        # Tính mức giảm điểm lan tỏa cho các phim quá giống phim vừa bị `review_bounce`
        bounced_movies: Dict[int, float] = temporal["bounced_movies"]
        bounce_similar_penalty: Dict[int, float] = {}
        for b_mid, b_pen in bounced_movies.items():
            for sim_mid, sim_val in self.semantic.get_similar_movies(b_mid, top_k=15):
                if sim_val > 0.45:
                    bounce_similar_penalty[sim_mid] = max(
                        bounce_similar_penalty.get(sim_mid, 0.0), b_pen * sim_val * 0.35
                    )

        top_liked = sorted(
            [(mid, r) for mid, r in user_ratings if r >= 4.0 and mid in self.movie_by_id],
            key=lambda x: -x[1],
        )[:4]
        liked_genres_count: Dict[str, int] = {}
        for mid, _ in top_liked:
            for g in self.movie_by_id[mid]["genres"]:
                liked_genres_count[g] = liked_genres_count.get(g, 0) + 1
        dominant_genres = {
            g for g, _ in sorted(liked_genres_count.items(), key=lambda x: -x[1])[:2]
        }

        ctx_genres = set(time_ctx["boost_genres"])
        ctx_moods = set(time_ctx["boost_moods"])
        slot_genre_scores = temporal["slot_genre_scores"]
        b_stats = bandit_stats or {}

        candidates = []
        filtered_out_count = 0

        for m in self.movies:
            mid = m["id"]
            if mid in dismissed_set:
                filtered_out_count += 1
                continue
            if exclude_rated and mid in rated_map:
                continue

            m_genres = set(m["genres"])
            m_moods = set(m.get("moods", []))

            # Lọc cứng các thể loại user đã chặn hôm nay / lâu dài
            if excluded_genre_set and (m_genres & excluded_genre_set):
                filtered_out_count += 1
                continue

            q_score = self._popularity_score(m)
            c_long = content_long.get(mid, q_score)
            c_score = (
                drift_info["long_term_weight"] * c_long + drift_info["short_term_weight"] * content_short.get(mid, c_long)
                if content_short
                else c_long
            )

            # Đề xuất 5: Thưởng chuyển tiếp chuỗi hành vi P(g_t | g_{t-1})
            seq_bonus = 0.0
            matched_seq_genre = ""
            if next_genre_probs:
                best_p = 0.0
                for g in m["genres"]:
                    p = next_genre_probs.get(g, 0.0)
                    if p > best_p:
                        best_p = p
                        matched_seq_genre = g
                seq_bonus = min(0.28, best_p * 0.55)

            has_cf = mid in gcn_scores
            cf_score = gcn_scores[mid] if has_cf else c_score

            # Thưởng thể loại yêu thích (Onboarding)
            genre_bonus = min(0.95, len(m_genres & preferred_genre_set) * 0.40) if preferred_genre_set else 0.0

            # Thưởng tâm trạng hôm nay / khảo sát
            mood_bonus = 0.0
            if active_mood_set:
                # "Ưu tiên hôm nay" có thể là tâm trạng (chữa lành...) hoặc thể loại (Hài hước...) từ câu tự nhiên
                mood_bonus = min(0.90, len((m_moods | m_genres) & today_mood_set) * 0.45 + len(m_moods & active_mood_set) * 0.22)

            # Thưởng ngữ cảnh thời điểm (Time-of-Day / Day-of-Week + thói quen khung giờ của user)
            time_bonus = 0.0
            if m_genres & ctx_genres or m_moods & ctx_moods:
                time_bonus += 0.14
            user_slot_aff = sum(slot_genre_scores.get(g, 0.0) for g in m["genres"])
            if user_slot_aff != 0.0:
                time_bonus += float(np.clip(user_slot_aff * 0.08, -0.20, 0.22))

            # Thưởng từ review tiếng Việt tích cực
            sent_bonus = min(0.35, sum(0.12 for g in m["genres"] if g in pos_review_genres))

            # Phạt hành vi ngầm (xem review rồi bấm X thoát ra -> review_bounce)
            bounce_pen = bounced_movies.get(mid, 0.0) + bounce_similar_penalty.get(mid, 0.0)

            # Điều chỉnh nhẹ theo Bandit Beta mean nếu user đã có phản hồi trên thể loại
            bandit_adj = 0.0
            if b_stats:
                rates = [
                    b_stats[g]["alpha"] / (b_stats[g]["alpha"] + b_stats[g]["beta"])
                    for g in m["genres"]
                    if g in b_stats
                ]
                if rates:
                    bandit_adj = float(np.clip((float(np.mean(rates)) - 0.5) * 0.40, -0.22, 0.22))

            if n_inter == 0 and not content_short:
                final_score = q_score * 0.72 + genre_bonus * 1.1 + mood_bonus * 1.0 + time_bonus + seq_bonus - bounce_pen + bandit_adj
            else:
                if mid in ltr_scores:
                    base_score = ltr_scores[mid]
                else:
                    base_score = weights["cf"] * cf_score + weights["content"] * c_score + weights["quality"] * q_score
                final_score = (
                    base_score
                    + sent_bonus
                    + genre_bonus * 0.35
                    + mood_bonus * 0.65
                    + time_bonus
                    + seq_bonus
                    + bandit_adj
                    - bounce_pen
                )

            final_score = float(np.clip(final_score, 1.0, 5.0))
            match_pct = int(np.clip(round((final_score / 5.0) * 100), 58, 99))

            reasons = self._build_xai_reasons(
                movie=m,
                top_liked=top_liked,
                liked_genres_count=liked_genres_count,
                pos_review_genres=pos_review_genres,
                preferred_genre_set=preferred_genre_set,
                today_mood_set=today_mood_set,
                excluded_genre_set=excluded_genre_set,
                cf_score=cf_score,
                c_score=c_score,
                n_inter=n_inter,
                time_ctx=time_ctx if time_bonus >= 0.14 else None,
            )
            if seq_bonus >= 0.12 and matched_seq_genre and seq_info.get("last_movie_title"):
                last_short = seq_info["last_movie_title"].split("(")[0].strip()
                reasons.insert(0, f"🔁 Chuỗi hành vi: sau '{last_short}', bạn thường thích chuyển sang {matched_seq_genre}")
                reasons = reasons[:3]

            candidates.append({
                "movie": m,
                "score": round(final_score, 3),
                "match_percent": match_pct,
                "is_exploration": False,
                "exploration_genre": None,
                "xai_reasons": reasons,
                "score_breakdown": {
                    "lightgcn_gnn": round(cf_score, 2),
                    "semantic_bgem3_lsa": round(c_score, 2),
                    "context_sentiment": round(sent_bonus + mood_bonus + time_bonus - bounce_pen, 2),
                    "critic_boxoffice_prior": round(q_score, 2),
                },
            })

        candidates.sort(key=lambda x: -x["score"])

        # Dành ~15% slot (2 phim) cho Thompson Sampling Bandit Exploration (phá vỡ Bong bóng lọc)
        n_explore = 2 if (enable_exploration and effective_top_k >= 10) else 0
        exploit_target = effective_top_k - n_explore

        selected = []
        overflow = []
        director_counts: Dict[str, int] = {}
        for item in candidates:
            d = item["movie"]["director"]
            if director_counts.get(d, 0) >= 2 and len(candidates) > effective_top_k + 6:
                overflow.append(item)
                continue
            director_counts[d] = director_counts.get(d, 0) + 1
            selected.append(item)
            if len(selected) >= exploit_target:
                break

        # Chèn 2 phim Khám phá gu mới từ Thompson Sampling Bandit
        selected_ids = {x["movie"]["id"] for x in selected}
        explore_picks = []
        if n_explore > 0:
            explore_picks = select_exploration_candidates(
                all_movies=self.movies,
                bandit_stats=b_stats,
                already_selected_ids=selected_ids,
                excluded_genres=excluded_genre_set,
                dismissed_ids=dismissed_set,
                rated_ids=set(rated_map.keys()) if exclude_rated else set(),
                bounced_ids=set(bounced_movies.keys()),
                dominant_genres=dominant_genres,
                n_explore=n_explore,
                user_id=user_id,
            )
            for exp_movie, exp_genre, sample_val in explore_picks:
                q_s = self._popularity_score(exp_movie)
                meta_txt = f"Metascore {exp_movie['metascore']}/100" if exp_movie.get("metascore") else f"★ {exp_movie['vote_average']}/10"
                selected.append({
                    "movie": exp_movie,
                    "score": round(q_s, 3),
                    "match_percent": int(np.clip(round(74 + sample_val * 20), 72, 95)),
                    "is_exploration": True,
                    "exploration_genre": exp_genre,
                    "xai_reasons": [
                        f"✨ Khám phá gu mới (Bandit Exploration): thể loại {exp_genre} ({meta_txt})",
                        "Được chọn bởi Thompson Sampling giúp mở rộng trải nghiệm điện ảnh của bạn",
                    ],
                    "score_breakdown": {
                        "bandit_thompson_sample": sample_val,
                        "critic_boxoffice_prior": round(q_s, 2),
                        "exploration_slot": 1.0,
                        "temporal_semantic": round(content_long.get(exp_movie["id"], q_s), 2),
                    },
                })
                selected_ids.add(exp_movie["id"])

        # Bổ sung từ overflow/candidates để LUÔN đảm bảo >= effective_top_k (>= 10 phim)
        if len(selected) < effective_top_k:
            for item in overflow + candidates:
                if item["movie"]["id"] not in selected_ids:
                    selected.append(item)
                    selected_ids.add(item["movie"]["id"])
                    if len(selected) >= effective_top_k:
                        break

        return {
            "user_id": user_id,
            "profile_stage": weights["stage"],
            "adaptive_weights": weights,
            "ranking_engine": "Learned Re-Ranker (Gradient Boosting LTR)" if ltr_scores else "Hybrid Weighted Blend",
            "interaction_count": n_inter,
            "active_constraints": {
                "excluded_genres": sorted(excluded_genre_set),
                "today_moods": sorted(today_mood_set),
                "dismissed_count": len(dismissed_set),
                "filtered_out_movies": filtered_out_count,
            },
            "learning_telemetry": {
                "time_context": time_ctx,
                "profile_maturity_pct": temporal["maturity_pct"],
                "implicit_events_count": temporal["total_events"],
                "review_bounce_count": temporal["review_bounce_count"],
                "short_term_active": len(temporal["short_term_items"]) > 0,
                "exploration_slots": len(explore_picks),
                "time_decay_half_life_days": 30,
                "concept_drift": drift_info,
                "sequential_transition": seq_info,
                "adaptive_event_weights": temporal["adaptive_event_weights"],
            },
            "items": selected,
        }

    def _build_xai_reasons(
        self,
        movie: dict,
        top_liked: List[Tuple[int, float]],
        liked_genres_count: Dict[str, int],
        pos_review_genres: Dict[str, int],
        preferred_genre_set: set,
        today_mood_set: set,
        excluded_genre_set: set,
        cf_score: float,
        c_score: float,
        n_inter: int,
        time_ctx: Optional[dict] = None,
    ) -> List[str]:
        reasons = []
        m_genres = set(movie["genres"])
        m_moods = set(movie.get("moods", []))

        # 0. Lý do khớp tâm trạng hôm nay
        matched_today = sorted((m_moods | m_genres) & today_mood_set)
        if matched_today:
            reasons.append(f"Hợp tâm trạng hôm nay bạn chọn: {', '.join(matched_today[:2])}")

        # 0b. Lý do ngữ cảnh thời điểm
        if time_ctx and not matched_today and (m_moods & set(time_ctx["boost_moods"])):
            reasons.append(f"{time_ctx['emoji']} Phù hợp khung giờ {time_ctx['label_vi'].lower()}")

        # 1. Lý do tương đồng nội dung với phim user đã thích
        if top_liked and self.semantic.semantic_vectors is not None:
            m_idx = self.semantic.id_to_idx.get(movie["id"])
            best_sim, best_title = 0.0, ""
            if m_idx is not None:
                m_vec = self.semantic.semantic_vectors[m_idx]
                for liked_mid, _ in top_liked:
                    l_idx = self.semantic.id_to_idx.get(liked_mid)
                    if l_idx is not None:
                        sim = float(m_vec @ self.semantic.semantic_vectors[l_idx])
                        if sim > best_sim:
                            best_sim = sim
                            best_title = self.movie_by_id[liked_mid]["title_vi"].split("(")[0].strip()
            if best_sim > 0.25 and best_title:
                reasons.append(f"Tương đồng ngữ nghĩa với '{best_title}' mà bạn yêu thích")

        # 2. Lý do Collaborative Filtering (LightGCN Graph Neural Network)
        if n_inter >= 3 and cf_score >= 4.0:
            reasons.append("Mạng đồ thị LightGCN phát hiện người có gu điện ảnh giống bạn chấm rất cao")

        # 3. Lý do Sentiment từ bình luận tiếng Việt
        matched_sent_genres = [g for g in movie["genres"] if g in pos_review_genres]
        if matched_sent_genres:
            reasons.append(f"Phân tích cảm xúc bình luận cho thấy bạn rất thích thể loại {matched_sent_genres[0]}")

        # 4. Lý do điểm chuyên gia hoặc doanh thu phòng vé khủng
        meta = movie.get("metascore")
        rt = movie.get("rotten_tomatoes")
        rev = int(movie.get("revenue") or 0)
        if (meta and meta >= 78) or (rt and rt >= 85):
            parts = []
            if meta:
                parts.append(f"Metascore {meta}/100")
            if rt:
                parts.append(f"Rotten Tomatoes {rt}%")
            reasons.append(f"Giới phê bình đánh giá xuất sắc: {' · '.join(parts)}")
        elif rev >= 400_000_000:
            reasons.append(f"Bom tấn phòng vé toàn cầu ({format_revenue_short(rev)})")

        # 5. Lý do Onboarding / Thể loại yêu thích
        matched_pref = m_genres & preferred_genre_set
        if matched_pref and len(reasons) < 2:
            reasons.append(f"Khớp thể loại '{next(iter(matched_pref))}' bạn yêu thích")

        # 6. Fallback chất lượng
        if not reasons:
            reasons.append(
                f"Phim nổi bật thể loại {', '.join(movie['genres'][:2])} ({movie['vote_average']}★)"
            )
        return reasons[:3]

    def mood_semantic_search(
        self,
        query: str,
        user_id: Optional[int] = None,
        user_ratings: Optional[List[Tuple[int, float]]] = None,
        extra_excluded_genres: Optional[List[str]] = None,
        dismissed_movie_ids: Optional[List[int]] = None,
        top_k: int = 12,
    ) -> dict:
        effective_top_k = max(10, top_k)
        parsed: QueryUnderstanding = self.nlp.parse_query(query, self.known_titles)

        vec_hits = dict(self.semantic.search_by_text(query, top_k=len(self.movies)))

        ref_bonus: Dict[int, float] = {}
        if parsed.referenced_titles:
            for ref_title in parsed.referenced_titles:
                for m in self.movies:
                    if m["title_vi"] == ref_title:
                        for sim_mid, sim_val in self.semantic.get_similar_movies(m["id"], top_k=25):
                            ref_bonus[sim_mid] = max(ref_bonus.get(sim_mid, 0.0), sim_val)

        gcn_scores = self.lightgcn.predict_all(user_id) if user_id is not None else {}
        rated_ids = {mid for mid, _ in (user_ratings or [])}
        dismissed_set = set(dismissed_movie_ids or [])

        excluded_set = set(parsed.excluded_genres) | set(extra_excluded_genres or [])
        included_set = set(parsed.included_genres)
        mood_set = set(parsed.moods)
        country_set = set(parsed.countries)

        results = []
        filtered_out_count = 0

        for m in self.movies:
            mid = m["id"]
            if mid in dismissed_set:
                filtered_out_count += 1
                continue
            m_genres = set(m["genres"])
            m_moods = set(m.get("moods", []))

            if excluded_set and (m_genres & excluded_set):
                filtered_out_count += 1
                continue

            sem_sim = max(0.0, vec_hits.get(mid, 0.0))
            mood_overlap = len(m_moods & mood_set) / max(1, len(mood_set)) if mood_set else 0.0
            genre_overlap = len(m_genres & included_set) / max(1, len(included_set)) if included_set else 0.0
            country_match = 1.0 if (country_set and m.get("country") in country_set) else 0.0
            ref_sim = ref_bonus.get(mid, 0.0)
            personal = (gcn_scores.get(mid, 3.5) - 3.0) / 2.0

            score = (
                0.35 * sem_sim
                + 0.28 * mood_overlap
                + 0.24 * genre_overlap
                + 0.20 * country_match
                + 0.28 * ref_sim
                + 0.12 * max(0.0, personal)
                + 0.06 * (self._popularity_score(m) / 5.0)
            )

            if m["title_vi"] in parsed.referenced_titles:
                score *= 0.65

            reasons = []
            matched_moods = sorted(m_moods & mood_set)
            matched_genres = sorted(m_genres & included_set)
            if matched_moods:
                reasons.append(f"Khớp tâm trạng: {', '.join(matched_moods)}")
            if matched_genres:
                reasons.append(f"Đúng thể loại yêu cầu: {', '.join(matched_genres)}")
            if country_match > 0:
                reasons.append(f"Điện ảnh {m['country']} theo yêu cầu")
            if ref_sim > 0.35 and parsed.referenced_titles:
                reasons.append(f"Phong cách tương đồng với {parsed.referenced_titles[0].split('(')[0].strip()}")
            if excluded_set:
                reasons.append(f"Đã lọc bỏ {', '.join(sorted(excluded_set))} theo yêu cầu")
            if not reasons:
                reasons.append(f"Độ tương đồng ngữ nghĩa tiếng Việt cao ({int(sem_sim * 100)}%)")

            match_pct = int(np.clip(round(58 + score * 48), 58, 99))
            results.append({
                "movie": m,
                "score": round(float(score), 3),
                "match_percent": match_pct,
                "already_rated": mid in rated_ids,
                "xai_reasons": reasons[:3],
                "score_breakdown": {
                    "vietnamese_semantic": round(sem_sim, 2),
                    "mood_match": round(mood_overlap, 2),
                    "genre_match": round(genre_overlap, 2),
                    "personalization": round(max(0.0, personal), 2),
                },
            })

        results.sort(key=lambda x: -x["score"])
        return {
            "query": query,
            "nlp_analysis": parsed.to_dict(),
            "filtered_out_by_negation": filtered_out_count,
            "items": results[:effective_top_k],
        }
