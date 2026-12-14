"""
Động cơ Gợi ý Lai Thích Nghi có Ràng buộc (Constraint-Aware Adaptive Hybrid Engine) + Explainable AI (XAI):
- Kết hợp 5 tín hiệu:
  1. Vietnamese Semantic Content-Based (BGE-M3 / Multilingual-E5 / TF-IDF+LSA)
  2. Deep Collaborative Filtering (PyTorch/NumPy NeuMF + Mean-Centered SVD)
  3. Vietnamese Review Sentiment Boost (PhoBERT / Aspect-Based Vietnamese Sentiment)
  4. Critic + Crowd + Box Office Quality Prior (Metascore + Rotten Tomatoes + TMDB + Log-Revenue)
  5. Session & Daily Constraints (Hôm nay không đề xuất thể loại X, ưu tiên tâm trạng Y, ẩn phim đã bấm Không quan tâm)
- Luôn đảm bảo trả về tối thiểu >= 10 phim đề xuất (mặc định 12–15 phim).
"""

from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

from app.ml.collaborative import NCFRecommender, SVDRecommender
from app.ml.embeddings import SemanticMovieIndex
from app.ml.vietnamese_nlp import ParsedQuery, VietnameseNLP


def format_revenue_short(revenue: int) -> str:
    if not revenue or revenue <= 0:
        return ""
    if revenue >= 1_000_000_000:
        return f"${revenue / 1_000_000_000:.2f}B"
    if revenue >= 1_000_000:
        return f"${revenue / 1_000_000:.0f}M"
    return f"${revenue:,}"


class HybridRecommenderEngine:
    def __init__(self):
        self.nlp = VietnameseNLP()
        self.semantic = SemanticMovieIndex()
        self.svd = SVDRecommender(n_factors=16)
        self.ncf = NCFRecommender(emb_dim=16, hidden_dim=16, epochs=18)

        self.movies: List[dict] = []
        self.movie_by_id: Dict[int, dict] = {}
        self.known_titles: List[Tuple[str, str]] = []
        self.is_fitted: bool = False

    def fit(self, movies: List[dict], ratings: List[Tuple[int, int, float]]):
        self.movies = movies
        self.movie_by_id = {m["id"]: m for m in movies}
        self.known_titles = [(m["title_vi"], m["title_en"]) for m in movies]

        movie_ids = [m["id"] for m in movies]
        self.semantic.fit(movies)
        self.svd.fit(ratings, movie_ids)
        self.ncf.fit(ratings, movie_ids)
        self.is_fitted = True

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
        top_k: int = 12,
        exclude_rated: bool = True,
    ) -> dict:
        """Gợi ý cá nhân hóa Adaptive Hybrid có tuân thủ ràng buộc hôm nay & luôn trả về >= 10 phim."""
        # Đảm bảo tối thiểu 10 phim đề xuất theo yêu cầu hệ thống
        effective_top_k = max(10, top_k)

        rated_map = {mid: r for mid, r in user_ratings}
        dismissed_set = set(dismissed_movie_ids or [])
        excluded_genre_set = set(excluded_genres or [])
        preferred_genre_set = set(preferred_genres or [])
        active_mood_set = set(today_moods or []) | set(preferred_moods or [])
        today_mood_set = set(today_moods or [])

        n_inter = len(user_ratings)
        weights = self._compute_adaptive_weights(n_inter)

        effective_profile: List[Tuple[int, float]] = list(user_ratings)
        pos_review_genres: Dict[str, int] = {}
        if user_reviews:
            for rv in user_reviews:
                mid = rv["movie_id"]
                sent_score = float(rv.get("sentiment_score", 0.0))
                implied = float(rv.get("implied_rating", 3.0))
                if mid not in rated_map:
                    effective_profile.append((mid, implied))
                else:
                    effective_profile.append((mid, float(np.clip(rated_map[mid] + sent_score * 0.4, 1.0, 5.0))))
                if sent_score > 0.2 and mid in self.movie_by_id:
                    for g in self.movie_by_id[mid]["genres"]:
                        pos_review_genres[g] = pos_review_genres.get(g, 0) + 1

        content_scores = self.semantic.content_scores_from_profile(effective_profile)
        ncf_scores = self.ncf.predict_all(user_id)
        svd_scores = self.svd.predict_all(user_id)

        top_liked = sorted(
            [(mid, r) for mid, r in user_ratings if r >= 4.0 and mid in self.movie_by_id],
            key=lambda x: -x[1],
        )[:4]
        liked_genres_count: Dict[str, int] = {}
        for mid, _ in top_liked:
            for g in self.movie_by_id[mid]["genres"]:
                liked_genres_count[g] = liked_genres_count.get(g, 0) + 1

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

            # Lọc cứng các thể loại user đã chặn (VD: "Không đề xuất phim Kinh dị hôm nay")
            if excluded_genre_set and (m_genres & excluded_genre_set):
                filtered_out_count += 1
                continue

            q_score = self._popularity_score(m)
            c_score = content_scores.get(mid, q_score)
            has_cf = mid in ncf_scores or mid in svd_scores
            if has_cf:
                cf_score = 0.72 * svd_scores.get(mid, q_score) + 0.28 * ncf_scores.get(mid, q_score)
            else:
                cf_score = c_score

            # Thưởng thể loại yêu thích (từ Onboarding)
            genre_bonus = 0.0
            if preferred_genre_set:
                overlap = len(m_genres & preferred_genre_set)
                genre_bonus = min(0.95, overlap * 0.40)

            # Thưởng tâm trạng hôm nay / tâm trạng khảo sát
            mood_bonus = 0.0
            if active_mood_set:
                today_hits = len(m_moods & today_mood_set)
                base_hits = len(m_moods & active_mood_set)
                mood_bonus = min(0.90, today_hits * 0.45 + base_hits * 0.22)

            # Thưởng từ review tiếng Việt tích cực
            sent_bonus = 0.0
            for g in m["genres"]:
                if g in pos_review_genres:
                    sent_bonus += 0.12
            sent_bonus = min(0.35, sent_bonus)

            if n_inter == 0:
                final_score = q_score * 0.72 + genre_bonus * 1.1 + mood_bonus * 1.0
            else:
                final_score = (
                    weights["cf"] * cf_score
                    + weights["content"] * c_score
                    + weights["quality"] * q_score
                    + sent_bonus
                    + genre_bonus * 0.35
                    + mood_bonus * 0.65
                )

            final_score = float(np.clip(final_score, 1.0, 5.0))
            match_pct = int(np.clip(round((final_score / 5.0) * 100), 60, 99))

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
            )

            candidates.append({
                "movie": m,
                "score": round(final_score, 3),
                "match_percent": match_pct,
                "xai_reasons": reasons,
                "score_breakdown": {
                    "collaborative_ncf_svd": round(cf_score, 2),
                    "vietnamese_semantic": round(c_score, 2),
                    "mood_sentiment": round(sent_bonus + mood_bonus, 2),
                    "critic_boxoffice_prior": round(q_score, 2),
                },
            })

        candidates.sort(key=lambda x: -x["score"])

        # Đa dạng hóa nhẹ (tối đa 2 phim cùng đạo diễn trong top đầu) nhưng LUÔN đảm bảo >= effective_top_k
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
            if len(selected) >= effective_top_k:
                break

        if len(selected) < effective_top_k:
            for item in overflow:
                selected.append(item)
                if len(selected) >= effective_top_k:
                    break

        return {
            "user_id": user_id,
            "profile_stage": weights["stage"],
            "adaptive_weights": weights,
            "interaction_count": n_inter,
            "active_constraints": {
                "excluded_genres": sorted(excluded_genre_set),
                "today_moods": sorted(today_mood_set),
                "dismissed_count": len(dismissed_set),
                "filtered_out_movies": filtered_out_count,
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
    ) -> List[str]:
        reasons = []
        m_genres = set(movie["genres"])
        m_moods = set(movie.get("moods", []))

        # 0. Lý do khớp tâm trạng hôm nay
        matched_today = sorted(m_moods & today_mood_set)
        if matched_today:
            reasons.append(f"Hợp tâm trạng hôm nay bạn chọn: {', '.join(matched_today[:2])}")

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

        # 2. Lý do Collaborative Filtering
        if n_inter >= 3 and cf_score >= 4.0:
            reasons.append("Người dùng có gu điện ảnh giống bạn chấm điểm rất cao (NCF + SVD)")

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
        parsed: ParsedQuery = self.nlp.parse_query(query, self.known_titles)

        vec_hits = dict(self.semantic.search_by_text(query, top_k=len(self.movies)))

        ref_bonus: Dict[int, float] = {}
        if parsed.referenced_titles:
            for ref_title in parsed.referenced_titles:
                for m in self.movies:
                    if m["title_vi"] == ref_title:
                        for sim_mid, sim_val in self.semantic.get_similar_movies(m["id"], top_k=25):
                            ref_bonus[sim_mid] = max(ref_bonus.get(sim_mid, 0.0), sim_val)

        ncf_scores = self.ncf.predict_all(user_id) if user_id is not None else {}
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
            personal = (ncf_scores.get(mid, 3.5) - 3.0) / 2.0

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
