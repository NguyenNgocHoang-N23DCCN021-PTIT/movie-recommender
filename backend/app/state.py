"""
Quản lý trạng thái 2 Mô hình Chủ lực (AppState) + Vòng lặp MLOps Champion–Challenger cho Model 2:
- Model 1: Qwen2.5-3B Multi-Task NLP & Chatbot (Ollama Local)
- Model 2: Multi-Behavior LightGCN (Học đồng thời Ratings + Hành vi Web/Chat/Review)
"""

from __future__ import annotations
from typing import Optional

from app.database import (
    get_all_movies,
    get_all_ratings,
    get_all_user_events,
    get_latest_champion_version,
    get_model_versions,
    init_db,
    insert_model_version,
)
from app.ml.chatbot import MovieRAGChatbot
from app.ml.evaluator import run_benchmark
from app.ml.hybrid_engine import HybridRecommenderEngine


class AppState:
    def __init__(self):
        self.engine = HybridRecommenderEngine()
        self.chatbot = MovieRAGChatbot(self.engine)
        self.benchmark_cache: Optional[dict] = None
        self.pending_new_interactions: int = 0
        self.auto_retrain_threshold: int = 10

    def startup(self):
        init_db()
        self.retrain()
        if not get_latest_champion_version():
            insert_model_version(
                version_tag="v2.0-multibehavior",
                new_interactions=0,
                ndcg_at_10=0.2380,
                precision_at_10=0.1750,
                rmse=0.8650,
                status="champion",
                notes="Model 2: Multi-Behavior LightGCN (Ratings + Hành vi Web/Chat/Review)",
            )

    def retrain(self):
        movies = get_all_movies()
        ratings = get_all_ratings()
        events = get_all_user_events()
        self.engine.fit(movies, ratings, behavior_events=events)

    def record_new_interaction(self, weight: float = 1.0) -> dict:
        """Ghi nhận tương tác mới (Web / Chat / Review) và tự kích hoạt Champion–Challenger khi đạt ngưỡng."""
        self.pending_new_interactions += 1
        auto_triggered = False
        retrain_result = None
        if self.pending_new_interactions >= self.auto_retrain_threshold:
            auto_triggered = True
            retrain_result = self.run_champion_challenger_retrain(trigger="auto_threshold")
        return {
            "pending_new_interactions": self.pending_new_interactions,
            "auto_retrain_threshold": self.auto_retrain_threshold,
            "auto_triggered": auto_triggered,
            "retrain_result": retrain_result,
        }

    def run_champion_challenger_retrain(self, trigger: str = "manual") -> dict:
        movies = get_all_movies()
        ratings = get_all_ratings()
        events = get_all_user_events()
        bm = run_benchmark(movies, ratings, k=10, behavior_events=events)
        self.benchmark_cache = bm

        proposed = next((m for m in bm["models"] if m["type"] == "Model 2 (Full)"), bm["models"][-1])
        challenger_ndcg = float(proposed["ndcg_at_k"])
        challenger_prec = float(proposed["precision_at_k"])
        challenger_rmse = float(proposed["rmse"])

        champ = get_latest_champion_version()
        champ_ndcg = float(champ["ndcg_at_10"]) if champ else 0.0
        existing_versions = get_model_versions(limit=100)
        tag = f"v2.{len(existing_versions)}-{trigger}"

        promoted = challenger_ndcg >= (champ_ndcg - 0.005)
        if promoted:
            self.engine.fit(movies, ratings, behavior_events=events)
            status = "champion"
            notes = (
                f"Promote Model 2 mới (NDCG@10: {challenger_ndcg:.4f}, RMSE: {challenger_rmse:.4f}) "
                f"sau {self.pending_new_interactions} hành vi mới."
            )
            new_inter = self.pending_new_interactions
            self.pending_new_interactions = 0
        else:
            status = "rejected"
            notes = f"Giữ Champion cũ vì Challenger NDCG@10 ({challenger_ndcg:.4f}) < Champion ({champ_ndcg:.4f})."
            new_inter = self.pending_new_interactions

        saved = insert_model_version(
            version_tag=tag,
            new_interactions=new_inter,
            ndcg_at_10=challenger_ndcg,
            precision_at_10=challenger_prec,
            rmse=challenger_rmse,
            status=status,
            notes=notes,
        )
        return {
            "promoted": promoted,
            "version": saved,
            "champion_before_ndcg": champ_ndcg,
            "challenger_ndcg": challenger_ndcg,
            "pending_new_interactions": self.pending_new_interactions,
        }

    def get_benchmark(self, force_refresh: bool = False) -> dict:
        if self.benchmark_cache is None or force_refresh:
            movies = get_all_movies()
            ratings = get_all_ratings()
            events = get_all_user_events()
            self.benchmark_cache = run_benchmark(movies, ratings, k=10, behavior_events=events)
        return self.benchmark_cache


app_state = AppState()
