"""
Phần tìm phim của Model 1: hiểu câu hỏi rồi tìm theo nghĩa, thể loại, tâm trạng (tìm kiếm tâm trạng và RAG của chatbot).

Không dính tới Model 2.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from app.ml.embeddings import SemanticMovieIndex
from app.ml.plot_search import PlotSearch
from app.ml.quality import popularity_score
from app.ml.query_understanding import CHILD_UNSAFE_MOODS, QueryUnderstanding
from app.ml.vietnamese_nlp import VietnameseNLP


PERSONAL_WEIGHT = 0.30  # đủ để đổi thứ tự giữa các phim cùng đúng yêu cầu, không đủ để vượt thể loại, quốc gia đã nói rõ
PERSONAL_WEIGHT_WITH_MOOD = 0.12  # đã nói tâm trạng thì tâm trạng quyết định: fan hành động xin phim nhẹ nhàng không nhận phim hành động
NEUTRAL_PERSONAL_SCORE = 3.0


class MovieSearchEngine:
    _plot_search: Optional[PlotSearch] = None

    def __init__(self, nlp: Optional[VietnameseNLP] = None):
        self.nlp = nlp or VietnameseNLP()
        self.semantic = SemanticMovieIndex()
        self.movies: List[dict] = []
        self.movie_by_id: Dict[int, dict] = {}
        self.known_titles: List[Tuple[str, str]] = []

    def set_catalog(self, movies: List[dict]) -> None:
        self.movies = movies
        self.movie_by_id = {m["id"]: m for m in movies}
        self.known_titles = [(m["title_vi"], m["title_en"]) for m in movies]
        self.semantic.fit(movies)
        self._plot_search = PlotSearch(movies, self.semantic)  # tính sẵn lúc khởi động để câu hỏi đầu tiên không phải chờ

    @property
    def plot_search(self) -> PlotSearch:
        """Tạo lại khi danh sách phim đổi (thêm, sửa phim trong trang quản trị)."""
        if self._plot_search is None or self._plot_search.movies is not self.movies:
            self._plot_search = PlotSearch(self.movies, self.semantic)
        return self._plot_search

    def _personal_scores(self, user_id: Optional[int]) -> Dict[int, float]:
        """Bản một khối ghi đè hàm này để lấy điểm từ Model 2."""
        return {}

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

    def mood_semantic_search(
        self,
        query: str,
        user_id: Optional[int] = None,
        user_ratings: Optional[List[Tuple[int, float]]] = None,
        extra_excluded_genres: Optional[List[str]] = None,
        dismissed_movie_ids: Optional[List[int]] = None,
        top_k: int = 12,
        parsed: Optional[QueryUnderstanding] = None,
        personal_scores: Optional[Dict[int, float]] = None,
        only_ids: Optional[Set[int]] = None,
        by_taste: bool = False,
    ) -> dict:
        """Truy xuất phim cho tìm kiếm tâm trạng và RAG. `parsed` cho phép dùng lại kết quả hiểu câu (đã được Qwen tinh chỉnh),
        `only_ids` giới hạn trong những phim đúng điều kiện tra được trong kho (diễn viên, năm, thời lượng),
        `by_taste` bỏ qua câu chữ và chỉ xếp theo điểm cá nhân, khi người dùng xin phim theo gu của họ."""
        effective_top_k = max(10, top_k)
        if parsed is None:
            parsed = self.nlp.parse_query(query, self.known_titles)

        wanted = parsed.wanted_text() if parsed.negation_clauses else query
        vec_hits = dict(self.semantic.search_by_text(wanted, top_k=len(self.movies))) if wanted else {}
        # đưa điểm tương đồng về [0, 1] theo phim khớp nhất để cùng thang với các thành phần khác
        best_sim = max(vec_hits.values(), default=0.0)

        ref_bonus: Dict[int, float] = {}
        if parsed.referenced_titles:
            for ref_title in parsed.referenced_titles:
                for m in self.movies:
                    if m["title_vi"] == ref_title:
                        for sim_mid, sim_val in self.semantic.get_similar_movies(m["id"], top_k=25):
                            ref_bonus[sim_mid] = max(ref_bonus.get(sim_mid, 0.0), sim_val)

        # Điểm cá nhân do Model 2 tính; Model 1 chỉ nhận số, không biết Model 2 làm thế nào
        gcn_scores = personal_scores if personal_scores is not None else self._personal_scores(user_id)
        rated_ids = {mid for mid, _ in (user_ratings or [])}
        dismissed_set = set(dismissed_movie_ids or [])

        excluded_set = set(parsed.excluded_genres) | set(extra_excluded_genres or [])
        included_set = set(parsed.included_genres)
        mood_set = set(parsed.moods)
        country_set = set(parsed.countries)
        excluded_countries = set(parsed.excluded_countries)

        results = []
        filtered_out_count = 0

        for m in self.movies:
            mid = m["id"]
            if only_ids is not None and mid not in only_ids:
                continue
            if mid in dismissed_set:
                filtered_out_count += 1
                continue
            m_genres = set(m["genres"])
            m_moods = set(m.get("moods", []))

            # kho phim không có nhãn độ tuổi nên tìm phim cho trẻ nhỏ chỉ lấy phim gia đình, hoạt hình không buồn đau (tránh Mộ Đom Đóm)
            if parsed.for_child and (not m_genres & {"Gia đình", "Hoạt hình"} or m_moods & CHILD_UNSAFE_MOODS):
                filtered_out_count += 1
                continue
            if excluded_set and (m_genres & excluded_set):
                filtered_out_count += 1
                continue
            if excluded_countries and m.get("country") in excluded_countries:
                filtered_out_count += 1
                continue

            raw_sim = max(0.0, vec_hits.get(mid, 0.0))
            sem_sim = raw_sim / best_sim if best_sim > 0 else 0.0
            mood_overlap = len(m_moods & mood_set) / max(1, len(mood_set)) if mood_set else 0.0
            genre_overlap = len(m_genres & included_set) / max(1, len(included_set)) if included_set else 0.0
            country_match = 1.0 if (country_set and m.get("country") in country_set) else 0.0
            ref_sim = ref_bonus.get(mid, 0.0)
            personal = (gcn_scores.get(mid, NEUTRAL_PERSONAL_SCORE) - NEUTRAL_PERSONAL_SCORE) / 2.0
            if by_taste and mid in rated_ids:
                filtered_out_count += 1
                continue

            score = (
                0.35 * sem_sim
                + 0.28 * mood_overlap
                + 0.24 * genre_overlap
                + 0.20 * country_match
                + 0.28 * ref_sim
                + (PERSONAL_WEIGHT_WITH_MOOD if mood_set else PERSONAL_WEIGHT) * personal
                + 0.06 * (popularity_score(m) / 5.0)
            )

            if m["title_vi"] in parsed.referenced_titles:
                score *= 0.65
            if by_taste:
                score = (personal + 1.0) / 2.0 if gcn_scores else popularity_score(m) / 5.0
                if mood_set or included_set:
                    score = 0.5 * score + 0.5 * max(mood_overlap, genre_overlap)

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
            if personal >= 0.5:
                reasons.append("Hợp với gu phim của bạn")
            if not reasons:
                reasons.append("Nội dung gần với câu bạn hỏi" if raw_sim >= 0.05 and not by_taste else "Phim được nhiều người xem trong kho")

            match_pct = int(np.clip(round(58 + score * 48), 58, 99))
            results.append({
                "movie": m,
                "score": round(float(score), 3),
                # số ràng buộc nói rõ (quốc gia, thể loại) mà phim đáp ứng: xếp trước điểm mềm
                "constraints_met": (0.5 if parsed.for_child and "Hoạt hình" in m_genres else 0.0) + 1.1 * country_match + (genre_overlap if parsed.genre_is_request else 0.0),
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

        results.sort(key=lambda x: (-x["constraints_met"], -x["score"]))
        return {
            "query": query,
            "nlp_analysis": parsed.to_dict(),
            "filtered_out_by_negation": filtered_out_count,
            "items": results[:effective_top_k],
        }
