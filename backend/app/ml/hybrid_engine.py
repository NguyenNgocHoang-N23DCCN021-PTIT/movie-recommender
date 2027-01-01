"""
Ghép Model 1 (search_engine.py) và Model 2 (recommender.py) vào cùng một tiến trình.
"""

from __future__ import annotations

from typing import Dict, Optional

from app.ml.recommender import RecommenderEngine
from app.ml.search_engine import MovieSearchEngine
from app.ml.vietnamese_nlp import VietnameseNLP
from app.textutils import format_revenue_short  # noqa: F401 (routers/movies.py import từ đây)


class HybridRecommenderEngine(RecommenderEngine, MovieSearchEngine):
    def __init__(self, nlp: Optional[VietnameseNLP] = None):
        # Cho phép dùng lại Model 1 (NLP) đã nạp khi huấn luyện lại Model 2 ở luồng nền
        self.nlp = nlp or VietnameseNLP()
        RecommenderEngine.__init__(self)

    def _personal_scores(self, user_id: Optional[int]) -> Dict[int, float]:
        return self.lightgcn.predict_all(user_id) if user_id is not None else {}
