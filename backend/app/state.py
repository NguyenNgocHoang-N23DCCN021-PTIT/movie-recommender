"""
Quản lý trạng thái mô hình ML/NLP toàn cục (AppState) + Vòng lặp MLOps Champion–Challenger Retraining.
"""

from __future__ import annotations
from typing import Optional

from app.database import (
    get_all_movies,
    get_all_ratings,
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
        # Khởi tạo bản ghi Champion v1.0 đầu tiên nếu bảng model_versions đang trống
        if not get_latest_champion_version():
            insert_model_version(
                version_tag="v1.0-initial",
                new_interactions=0,
                ndcg_at_10=0.1957,
                precision_at_10=0.1475,
                rmse=0.8809,
                status="champion",
                notes="Phiên bản khởi tạo Adaptive Hybrid (SVD + NeuMF + Vietnamese NLP + Critics/BoxOffice)",
            )

    def retrain(self):
        movies = get_all_movies()
        ratings = get_all_ratings()
        self.engine.fit(movies, ratings)

    def record_new_interaction(self, weight: float = 1.0) -> dict:
        """Ghi nhận tương tác mới và tự kích hoạt Champion–Challenger khi đạt ngưỡng."""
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
        """
        Vòng lặp Champion–Challenger MLOps:
        1. Chạy benchmark Challenger trên dữ liệu mới nhất.
        2. So sánh NDCG@10 với Champion hiện tại.
        3. Chỉ promote Challenger lên phục vụ khi chất lượng >= Champion - 0.002.
        """
        movies = get_all_movies()
        ratings = get_all_ratings()
        bm = run_benchmark(movies, ratings, k=10)
        self.benchmark_cache = bm

        hybrid_row = next((m for m in bm["models"] if m["type"] == "Proposed Hybrid"), bm["models"][-1])
        challenger_ndcg = float(hybrid_row["ndcg_at_k"])
        challenger_prec = float(hybrid_row["precision_at_k"])
        challenger_rmse = float(hybrid_row["rmse"])

        champ = get_latest_champion_version()
        champ_ndcg = float(champ["ndcg_at_10"]) if champ else 0.0
        existing_versions = get_model_versions(limit=100)
        next_minor = len(existing_versions)
        tag = f"v1.{next_minor}-{trigger}"

        promoted = challenger_ndcg >= (champ_ndcg - 0.002)
        if promoted:
            self.engine.fit(movies, ratings)
            status = "champion"
            notes = (
                f"Promote thành Champion mới (NDCG@10: {challenger_ndcg:.4f} vs cũ {champ_ndcg:.4f}, "
                f"RMSE: {challenger_rmse:.4f}) sau {self.pending_new_interactions} tương tác mới."
            )
            new_inter = self.pending_new_interactions
            self.pending_new_interactions = 0
        else:
            status = "rejected"
            notes = (
                f"Giữ Champion cũ vì Challenger NDCG@10 ({challenger_ndcg:.4f}) thấp hơn Champion ({champ_ndcg:.4f})."
            )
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
            self.benchmark_cache = run_benchmark(movies, ratings, k=10)
        return self.benchmark_cache


app_state = AppState()
