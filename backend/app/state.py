"""
Quản lý trạng thái mô hình ML/NLP toàn cục (AppState) dùng chung cho tất cả API routers.
"""

from __future__ import annotations
from typing import Optional

from app.database import get_all_movies, get_all_ratings, init_db
from app.ml.chatbot import MovieRAGChatbot
from app.ml.evaluator import run_benchmark
from app.ml.hybrid_engine import HybridRecommenderEngine


class AppState:
    def __init__(self):
        self.engine = HybridRecommenderEngine()
        self.chatbot = MovieRAGChatbot(self.engine)
        self.benchmark_cache: Optional[dict] = None

    def startup(self):
        init_db()
        self.retrain()

    def retrain(self):
        movies = get_all_movies()
        ratings = get_all_ratings()
        self.engine.fit(movies, ratings)

    def get_benchmark(self, force_refresh: bool = False) -> dict:
        if self.benchmark_cache is None or force_refresh:
            movies = get_all_movies()
            ratings = get_all_ratings()
            self.benchmark_cache = run_benchmark(movies, ratings, k=10)
        return self.benchmark_cache


app_state = AppState()
