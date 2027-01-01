"""
Quản lý trạng thái 2 Mô hình Chủ lực (AppState) + Vòng lặp MLOps Champion–Challenger cho Model 2:
- Model 1: Hiểu câu hỏi v2 + Ý định v2 + Cảm xúc miền phim v2 (+ Qwen2.5-3B qua Ollama, có fallback)
- Model 2: EASE^R ∪ LightGCN sinh ứng viên -> GBDT Re-Ranker (tự chọn EASE nếu GBDT không thắng)

Thay đổi so với bản cũ (C3 phần 1 - Kiến trúc triển khai & ràng buộc độ trễ):
- Trước: mỗi lần /rate, /review gọi `retrain()` NGAY TRONG REQUEST (fit lại LightGCN + stacking GBDT)
  -> request chờ vài giây và nhiều request đồng thời cùng train.
- Nay: request chỉ ĐÁNH DẤU cần train lại; 1 luồng nền gom các thay đổi trong `RETRAIN_DEBOUNCE_SECONDS`,
  huấn luyện một engine MỚI rồi tráo (atomic swap) khi xong. Request luôn đọc engine đang phục vụ.
  Champion–Challenger tự động cũng chạy trong luồng nền.
"""

from __future__ import annotations

import threading
import time
import traceback
from contextlib import suppress
from typing import Optional

from app.config import ARTIFACTS_DIR, settings
from app.database import (
    get_all_movies,
    get_all_ratings,
    get_all_ratings_time,
    get_all_user_events,
    get_latest_champion_version,
    get_model_versions,
    init_db,
    insert_model_version,
)
from app.ml import llm_warmup
from app.ml.chatbot import MovieRAGChatbot
from app.ml.evaluator import run_benchmark
from app.ml.hybrid_engine import HybridRecommenderEngine


class AppState:
    def __init__(self):
        self.engine = HybridRecommenderEngine()
        self.chatbot = MovieRAGChatbot(self.engine)
        self.pending_new_interactions: int = 0
        self.auto_retrain_threshold: int = 10

        # Huấn luyện lại ở luồng nền
        self._job_lock = threading.Lock()
        self._train_lock = threading.Lock()
        self._wake = threading.Event()
        self._want_retrain = False
        self._want_champion: Optional[str] = None
        self._worker: Optional[threading.Thread] = None
        self.retrain_status: dict = {"running": False, "last_finished_at": None, "last_duration_s": None,
                                     "last_error": None, "model_version": 0}

    # ------------------------------------------------------------------ vòng đời
    @staticmethod
    def _data_signature(movies: list, ratings: list, events: list) -> tuple:
        r_sum = round(sum(r[2] for r in ratings), 2) if ratings else 0.0
        return ("v3.1-tuned", len(movies), len(ratings), r_sum, len(events), bool(settings.ENABLE_LEARNED_RERANKER))

    def _cache_path(self):
        return ARTIFACTS_DIR / ".model2_startup_cache.joblib"

    def _save_startup_cache(self, eng: HybridRecommenderEngine, sig: tuple):
        try:
            import joblib

            ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
            joblib.dump({"sig": sig, "state": eng.export_cache_state()}, self._cache_path(), compress=3)
        except Exception:
            pass

    def _try_load_startup_cache(self) -> Optional[HybridRecommenderEngine]:
        path = self._cache_path()
        if not path.exists():
            return None
        try:
            import joblib

            movies = get_all_movies()
            ratings = get_all_ratings()
            events = get_all_user_events()
            sig = self._data_signature(movies, ratings, events)
            payload = joblib.load(path)
            if payload.get("sig") != sig:
                return None
            eng = HybridRecommenderEngine(nlp=self.engine.nlp)
            eng.load_cache_state(movies, ratings, payload["state"])
            print(f"[CineMind AI] Đã nạp nhanh Model 2 từ cache khởi động ({len(movies)} phim, {len(ratings):,} ratings)")
            return eng
        except Exception:
            return None

    def startup(self):
        init_db()
        cached = self._try_load_startup_cache()
        if cached is not None:
            self._swap(cached)
        else:
            self.retrain()  # lần đầu: đồng bộ để có mô hình phục vụ ngay và lưu cache cho các lần bật sau
        if not get_latest_champion_version():
            insert_model_version(
                version_tag="v3.0-ease-gbdt",
                new_interactions=0,
                ndcg_at_10=0.2380,
                precision_at_10=0.1750,
                rmse=0.8650,
                status="champion",
                notes="Model 2 v3: EASE^R ∪ LightGCN -> GBDT Re-Ranker (chia dữ liệu theo thời gian)",
            )
        self._ensure_worker()
        llm_warmup.start()

    def _ensure_worker(self):
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._worker_loop, name="model2-retrain", daemon=True)
            self._worker.start()

    # ------------------------------------------------------------------ huấn luyện
    def _build_engine(self, full_stacking: bool = True) -> HybridRecommenderEngine:
        """Huấn luyện một engine mới (dùng lại Model 1 đã nạp) trên dữ liệu mới nhất."""
        movies = get_all_movies()
        ratings = get_all_ratings()
        events = get_all_user_events()
        new_engine = HybridRecommenderEngine(nlp=self.engine.nlp)
        reuse_r = None if full_stacking else self.engine.reranker
        reuse_info = None if full_stacking else self.engine.reranker_info
        new_engine.fit(
            movies,
            ratings,
            behavior_events=events,
            reuse_reranker=reuse_r,
            reuse_reranker_info=reuse_info,
        )
        self._save_startup_cache(new_engine, self._data_signature(movies, ratings, events))
        return new_engine

    def _swap(self, new_engine: HybridRecommenderEngine):
        # Gán tham chiếu là thao tác nguyên tử trong CPython: request đang chạy dùng engine cũ đến hết
        self.engine = new_engine
        self.chatbot.engine = new_engine
        self.retrain_status["model_version"] += 1

    def retrain(self):
        """Huấn luyện lại ĐỒNG BỘ (chỉ dùng lúc khởi động, script và test)."""
        with self._train_lock:
            self._swap(self._build_engine())

    def request_retrain(self, reason: str = "new_interaction") -> dict:
        """Gọi từ request: chỉ đánh dấu, trả về ngay (không chặn người dùng)."""
        with self._job_lock:
            self._want_retrain = True
        self._ensure_worker()
        self._wake.set()
        return {"scheduled": True, "reason": reason, "debounce_s": settings.RETRAIN_DEBOUNCE_SECONDS}

    def catalog_changed(self) -> None:
        """Quản trị viên vừa thêm, sửa, ẩn phim: bỏ cache khởi động (nó không biết phim nào đổi) và học lại ở luồng nền."""
        with suppress(OSError):  # Windows không cho xóa khi luồng nền đang ghi, khi đó lượt học lại sẽ ghi đè
            self._cache_path().unlink()
        self.request_retrain("catalog_changed")

    def _worker_loop(self):
        while True:
            self._wake.wait()
            time.sleep(max(0.0, settings.RETRAIN_DEBOUNCE_SECONDS))  # gom nhiều thay đổi liên tiếp
            with self._job_lock:
                do_retrain, self._want_retrain = self._want_retrain, False
                champion_trigger, self._want_champion = self._want_champion, None
                self._wake.clear()
            if not (do_retrain or champion_trigger):
                continue
            t0 = time.time()
            self.retrain_status.update(running=True, last_error=None)
            try:
                with self._train_lock:
                    if champion_trigger:
                        self._champion_challenger(trigger=champion_trigger)
                    else:
                        self._swap(self._build_engine(full_stacking=False))
            except Exception as exc:  # giữ engine cũ nếu train lỗi (C3: hạ cấp an toàn)
                self.retrain_status["last_error"] = f"{type(exc).__name__}: {exc}"
                traceback.print_exc()
            finally:
                self.retrain_status.update(running=False, last_finished_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                                           last_duration_s=round(time.time() - t0, 2))

    def record_new_interaction(self, weight: float = 1.0) -> dict:
        """Ghi nhận tương tác mới; đạt ngưỡng thì xếp lịch Champion–Challenger ở luồng nền."""
        self.pending_new_interactions += 1
        auto_triggered = False
        if self.pending_new_interactions >= self.auto_retrain_threshold:
            auto_triggered = True
            with self._job_lock:
                self._want_champion = "auto_threshold"
            self._ensure_worker()
            self._wake.set()
        return {
            "pending_new_interactions": self.pending_new_interactions,
            "auto_retrain_threshold": self.auto_retrain_threshold,
            "auto_triggered": auto_triggered,
            "retrain_result": {"scheduled": True} if auto_triggered else None,
            "retrain_status": dict(self.retrain_status),
        }

    def _champion_challenger(self, trigger: str) -> dict:
        movies = get_all_movies()
        ratings = get_all_ratings()
        events = get_all_user_events()
        bm = run_benchmark(movies, ratings, k=10, behavior_events=events, ratings_time=get_all_ratings_time())

        proposed = next((m for m in bm["models"] if m["type"] == "Model 2 (Full + LTR)"), None) or next(
            (m for m in bm["models"] if m["type"] == "Model 2 (Full)"), bm["models"][-1]
        )
        challenger_ndcg = float(proposed["ndcg_at_k"])
        challenger_prec = float(proposed["precision_at_k"])
        challenger_rmse = float(proposed["rmse"])

        champ = get_latest_champion_version()
        champ_ndcg = float(champ["ndcg_at_10"]) if champ else 0.0
        existing_versions = get_model_versions(limit=100)
        tag = f"v3.{len(existing_versions)}-{trigger}"

        promoted = challenger_ndcg >= (champ_ndcg - 0.005)
        if promoted:
            self._swap(self._build_engine())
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



app_state = AppState()
