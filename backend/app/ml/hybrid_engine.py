"""
Động cơ Gợi ý Lai Thích Nghi (Adaptive Hybrid Recommendation Engine) + Explainable AI (XAI):
- Kết hợp 4 tín hiệu:
  1. Vietnamese Semantic Content-Based (BGE-M3 / TF-IDF+LSA)
  2. Deep Collaborative Filtering (NCF + SVD ensemble)
  3. Vietnamese Review Sentiment Boost (PhoBERT / NLP Sentiment từ bình luận của user)
  4. Popularity & Quality Prior (giải quyết Cold-Start)
- Trọng số thích nghi (Adaptive alpha) dựa trên số lượng tương tác của từng người dùng.
- Hỗ trợ Tìm kiếm Ngữ nghĩa + Tâm trạng + Xử lý Phủ định tiếng Việt (Mood/Intent Retrieval + Re-ranking).
- Sinh lời giải thích XAI bằng tiếng Việt tự nhiên + bảng phân rã điểm minh bạch.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import numpy as np

from app.ml.collaborative import NCFRecommender, SVDRecommender
from app.ml.embeddings import SemanticMovieIndex
from app.ml.vietnamese_nlp import ParsedQuery, VietnameseNLP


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
        Kết hợp điểm khán giả (TMDB vote_average + popularity) và điểm giới phê bình chuyên gia
        (Metacritic Metascore & Rotten Tomatoes nếu có) về thang [1.0, 5.0].
        """
        va = float(movie.get("vote_average", 7.5))
        pop = float(movie.get("popularity", 80.0))
        crowd_score = float(np.clip(2.0 + (va - 6.0) * 0.65 + (pop - 75.0) * 0.025, 1.0, 5.0))

        critic_vals = []
        if movie.get("metascore") is not None:
            critic_vals.append(float(movie["metascore"]) / 20.0)  # 0..100 -> 0..5
        if movie.get("rotten_tomatoes") is not None:
            critic_vals.append(float(movie["rotten_tomatoes"]) / 20.0)  # 0..100 -> 0..5

        if critic_vals:
            critic_score = float(np.mean(critic_vals))
            return float(np.clip(0.55 * crowd_score + 0.45 * critic_score, 1.0, 5.0))
        return crowd_score

    def _compute_adaptive_weights(self, n_interactions: int) -> Dict[str, float]:
        """
        Trọng số thích nghi theo mức độ trưởng thành của hồ sơ người dùng:
        - Cold-start (0 tương tác): Ưu tiên Popularity/Quality + Onboarding
        - Mới (1–5 tương tác): Content-Based chiếm ưu thế, CF bắt đầu tăng
        - Lâu năm (>= 12 tương tác): CF (NCF + SVD) 55%, Content 35%, Quality 10%
        """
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

    def recommend_for_user(
        self,
        user_id: int,
        user_ratings: List[Tuple[int, float]],
        user_reviews: Optional[List[dict]] = None,
        preferred_genres: Optional[List[str]] = None,
        top_k: int = 12,
        exclude_rated: bool = True,
    ) -> dict:
        """Gợi ý cá nhân hóa Adaptive Hybrid + XAI tiếng Việt."""
        rated_map = {mid: r for mid, r in user_ratings}
        n_inter = len(user_ratings)
        weights = self._compute_adaptive_weights(n_inter)

        # Kết hợp điểm rating tường minh + điểm cảm xúc ẩn từ bình luận tiếng Việt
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
                    # Điều chỉnh nhẹ tín hiệu bằng sắc thái review tiếng Việt
                    effective_profile.append((mid, float(np.clip(rated_map[mid] + sent_score * 0.4, 1.0, 5.0))))
                if sent_score > 0.2 and mid in self.movie_by_id:
                    for g in self.movie_by_id[mid]["genres"]:
                        pos_review_genres[g] = pos_review_genres.get(g, 0) + 1

        content_scores = self.semantic.content_scores_from_profile(effective_profile)
        ncf_scores = self.ncf.predict_all(user_id)
        svd_scores = self.svd.predict_all(user_id)

        # Tìm top phim user thích nhất để tạo XAI giải thích cụ thể
        top_liked = sorted(
            [(mid, r) for mid, r in user_ratings if r >= 4.0 and mid in self.movie_by_id],
            key=lambda x: -x[1],
        )[:4]
        liked_genres_count: Dict[str, int] = {}
        for mid, _ in top_liked:
            for g in self.movie_by_id[mid]["genres"]:
                liked_genres_count[g] = liked_genres_count.get(g, 0) + 1

        preferred_genre_set = set(preferred_genres or [])
        candidates = []

        for m in self.movies:
            mid = m["id"]
            if exclude_rated and mid in rated_map:
                continue

            q_score = self._popularity_score(m)
            c_score = content_scores.get(mid, q_score)
            has_cf = mid in ncf_scores or mid in svd_scores
            if has_cf:
                cf_score = 0.72 * svd_scores.get(mid, q_score) + 0.28 * ncf_scores.get(mid, q_score)
            else:
                cf_score = c_score

            # Nếu cold-start nhưng user có chọn thể loại yêu thích ở bước onboarding
            genre_bonus = 0.0
            if preferred_genre_set:
                overlap = len(set(m["genres"]) & preferred_genre_set)
                genre_bonus = min(0.85, overlap * 0.35)

            # Điểm cộng từ review tiếng Việt tích cực cùng thể loại
            sent_bonus = 0.0
            for g in m["genres"]:
                if g in pos_review_genres:
                    sent_bonus += 0.12
            sent_bonus = min(0.35, sent_bonus)

            if n_inter == 0:
                final_score = q_score * 0.75 + genre_bonus * 1.4
            else:
                final_score = (
                    weights["cf"] * cf_score
                    + weights["content"] * c_score
                    + weights["quality"] * q_score
                    + sent_bonus
                    + genre_bonus * 0.4
                )

            final_score = float(np.clip(final_score, 1.0, 5.0))
            match_pct = int(np.clip(round((final_score / 5.0) * 100), 58, 99))

            # Sinh giải thích XAI tiếng Việt
            reasons = self._build_xai_reasons(
                movie=m,
                top_liked=top_liked,
                liked_genres_count=liked_genres_count,
                pos_review_genres=pos_review_genres,
                preferred_genre_set=preferred_genre_set,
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
                    "sentiment_boost": round(sent_bonus, 2),
                    "quality_prior": round(q_score, 2),
                },
            })

        # Sắp xếp & đa dạng hóa nhẹ (tránh 4 phim liên tiếp cùng 1 đạo diễn)
        candidates.sort(key=lambda x: -x["score"])
        selected = []
        director_counts: Dict[str, int] = {}
        for item in candidates:
            d = item["movie"]["director"]
            if director_counts.get(d, 0) >= 2 and len(candidates) > top_k + 4:
                continue
            director_counts[d] = director_counts.get(d, 0) + 1
            selected.append(item)
            if len(selected) >= top_k:
                break

        return {
            "user_id": user_id,
            "profile_stage": weights["stage"],
            "adaptive_weights": weights,
            "interaction_count": n_inter,
            "items": selected,
        }

    def _build_xai_reasons(
        self,
        movie: dict,
        top_liked: List[Tuple[int, float]],
        liked_genres_count: Dict[str, int],
        pos_review_genres: Dict[str, int],
        preferred_genre_set: set,
        cf_score: float,
        c_score: float,
        n_inter: int,
    ) -> List[str]:
        reasons = []
        m_genres = set(movie["genres"])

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

        # 4. Lý do điểm giới phê bình chuyên gia (Metacritic / Rotten Tomatoes)
        meta = movie.get("metascore")
        rt = movie.get("rotten_tomatoes")
        if (meta and meta >= 75) or (rt and rt >= 80):
            parts = []
            if meta:
                parts.append(f"Metascore {meta}/100")
            if rt:
                parts.append(f"Rotten Tomatoes {rt}%")
            reasons.append(f"Giới phê bình đánh giá cao: {' · '.join(parts)}")

        # 5. Lý do Onboarding / Thể loại yêu thích
        matched_pref = m_genres & preferred_genre_set
        if matched_pref and not reasons:
            reasons.append(f"Khớp thể loại '{next(iter(matched_pref))}' bạn đã chọn lúc khởi tạo")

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
        top_k: int = 10,
    ) -> dict:
        """
        Tìm kiếm & Gợi ý theo Ngôn ngữ Tự nhiên / Tâm trạng tiếng Việt:
        1. Phân tích NLP tiếng Việt (Mood, Genre, Country, Negation Exclusion, Reference Movie)
        2. Truy xuất Dense Semantic Vector
        3. Lọc cứng các thể loại bị phủ định (VD: 'không kinh dị')
        4. Cá nhân hóa lại (Re-ranking) bằng hồ sơ Collaborative/Hybrid của user
        """
        parsed: ParsedQuery = self.nlp.parse_query(query, self.known_titles)

        # Lấy điểm ngữ nghĩa từ Vector Index
        vec_hits = dict(self.semantic.search_by_text(query, top_k=len(self.movies)))

        # Nếu có nhắc tới phim tham chiếu ("giống Inception") -> cộng thêm điểm tương đồng với phim đó
        ref_bonus: Dict[int, float] = {}
        if parsed.referenced_titles:
            for ref_title in parsed.referenced_titles:
                for m in self.movies:
                    if m["title_vi"] == ref_title:
                        for sim_mid, sim_val in self.semantic.get_similar_movies(m["id"], top_k=25):
                            ref_bonus[sim_mid] = max(ref_bonus.get(sim_mid, 0.0), sim_val)

        # Điểm cá nhân hóa nhẹ nếu có user_id
        ncf_scores = self.ncf.predict_all(user_id) if user_id is not None else {}
        rated_ids = {mid for mid, _ in (user_ratings or [])}

        excluded_set = set(parsed.excluded_genres)
        included_set = set(parsed.included_genres)
        mood_set = set(parsed.moods)
        country_set = set(parsed.countries)

        results = []
        filtered_out_count = 0

        for m in self.movies:
            mid = m["id"]
            m_genres = set(m["genres"])
            m_moods = set(m.get("moods", []))

            # Lọc cứng theo mệnh đề phủ định tiếng Việt!
            if excluded_set and (m_genres & excluded_set):
                filtered_out_count += 1
                continue

            sem_sim = max(0.0, vec_hits.get(mid, 0.0))
            mood_overlap = len(m_moods & mood_set) / max(1, len(mood_set)) if mood_set else 0.0
            genre_overlap = len(m_genres & included_set) / max(1, len(included_set)) if included_set else 0.0
            country_match = 1.0 if (country_set and m.get("country") in country_set) else 0.0
            ref_sim = ref_bonus.get(mid, 0.0)
            personal = (ncf_scores.get(mid, 3.5) - 3.0) / 2.0  # [-1, 1]

            # Tổng hợp điểm Retrieval + Re-ranking
            score = (
                0.36 * sem_sim
                + 0.28 * mood_overlap
                + 0.24 * genre_overlap
                + 0.22 * country_match
                + 0.28 * ref_sim
                + 0.12 * max(0.0, personal)
                + 0.05 * (m["vote_average"] / 10.0)
            )

            # Giảm nhẹ phim đã nhắc tên trực tiếp nếu user bảo "giống X"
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
                reasons.append(f"Đã lọc bỏ {', '.join(excluded_set)} theo yêu cầu")
            if not reasons:
                reasons.append(f"Độ tương đồng ngữ nghĩa tiếng Việt cao ({int(sem_sim * 100)}%)")

            match_pct = int(np.clip(round(55 + score * 52), 55, 99))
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
            "items": results[:top_k],
        }
