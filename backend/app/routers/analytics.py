import json
from fastapi import APIRouter

from app.config import ARTIFACTS_DIR, settings
from app.database import (
    get_all_user_events,
    get_chat_feedback_stats,
    get_model_versions,
    get_user_events,
    get_user_ratings_with_time,
)
from app.ml.continual_learning import (
    build_sequential_transitions,
    build_temporal_signals,
    compute_intelligence_growth_timeline,
    detect_concept_drift,
    get_current_time_context,
)
from app.schemas import MoodSearchRequest, SentimentTestRequest
from app.state import app_state

router = APIRouter(prefix="/api/analytics", tags=["Phòng Lab 2 Mô hình"])


@router.get("/benchmark")
async def get_benchmark(refresh: bool = False):
    data = app_state.get_benchmark(force_refresh=refresh)
    ol_st = await app_state.chatbot.check_ollama_status()
    data["active_engines"] = {
        "model_1_nlp_chatbot": (
            f"Model 1 · Qwen2.5 Multi-Task ({settings.OLLAMA_MODEL} — Ollama Online)"
            if ol_st["online"]
            else f"Model 1 · Qwen2.5 Multi-Task ({settings.OLLAMA_MODEL} — Ollama Offline, đang dùng Fallback)"
        ),
        "model_2_recsys": app_state.engine.lightgcn.engine_name,
        "behavior_events_loaded": len(get_all_user_events()),
        "sync_mode": "Đồng bộ tức thời theo phiên (Model 1 Chatbot ⇄ Model 2 Web Homepage)",
    }
    return data


@router.get("/sentiment-benchmark")
def get_sentiment_benchmark():
    """Trả về kết quả đánh giá Cảm xúc Tiếng Việt trên tập chuẩn UIT-VSFC (Accuracy, Precision, Recall, F1, Confusion Matrix) cho Model 1."""
    # Ưu tiên báo cáo Model 1 Qwen2.5 QLoRA sau khi chạy Colab (nếu có)
    qwen_path = ARTIFACTS_DIR / "model1_qwen25_metrics.json"
    if qwen_path.exists():
        data = json.loads(qwen_path.read_text(encoding="utf-8"))
        data["available"] = True
        return data

    metrics_path = ARTIFACTS_DIR / "vi_sentiment_metrics.json"
    if not metrics_path.exists():
        return {"available": False, "message": "Chưa có báo cáo UIT-VSFC"}
    raw = json.loads(metrics_path.read_text(encoding="utf-8"))
    best = next((m for m in raw.get("models", []) if m["model"] == raw.get("selected_model")), raw["models"][-1])
    return {
        "available": True,
        "dataset": raw["dataset"],
        "selected_model": f"Model 1 · Qwen2.5-3B Multi-Task (UIT-VSFC Baseline Reference: {best['model']})",
        "models": [best],
    }


@router.get("/model-versions")
def list_model_versions():
    return {
        "versions": get_model_versions(limit=15),
        "pending_new_interactions": app_state.pending_new_interactions,
        "auto_retrain_threshold": app_state.auto_retrain_threshold,
    }


@router.post("/retrain-champion-challenger")
def trigger_champion_challenger():
    res = app_state.run_champion_challenger_retrain(trigger="manual")
    res["versions"] = get_model_versions(limit=15)
    return res


@router.post("/test-sentiment")
async def test_vietnamese_sentiment(payload: SentimentTestRequest):
    llm_res = await app_state.chatbot.classify_sentiment_with_llm(payload.text)
    if llm_res is not None:
        return llm_res
    return app_state.engine.nlp.analyze_sentiment(payload.text).to_dict()


@router.post("/test-nlp-parse")
def test_vietnamese_query_parse(payload: MoodSearchRequest):
    parsed = app_state.engine.nlp.parse_query(payload.query, app_state.engine.known_titles)
    return parsed.to_dict()


@router.get("/intelligence-growth")
def get_intelligence_growth(user_id: int = 1):
    """
    Tổng hợp dữ liệu sống cho cả 5 Đề xuất Tiến hóa Trí thông minh theo Thời gian:
    1. Episodic Memory & DPO Feedback Stats (Model 1 👍/👎)
    2. Đường cong Tiến hóa Trí thông minh (Online Hit-Rate ↑, Bounce-Rate ↓, Maturity ↑)
    3. Concept Drift / Taste Shift Detection (Phát hiện đổi gu đột ngột)
    4. Adaptive Event-Weight Calibration (Trọng số hành vi tự hiệu chuẩn theo từng user)
    5. Sequential Genre Transition Matrix (Chuỗi hành vi P(g_t | g_{t-1}))
    """
    ratings_t = get_user_ratings_with_time(user_id)
    events = get_user_events(user_id, limit=120)
    time_ctx = get_current_time_context()
    temporal = build_temporal_signals(ratings_t, events, time_ctx["slot"])

    drift = detect_concept_drift(
        long_term_items=temporal["long_term_items"],
        short_term_items=temporal["short_term_items"],
        semantic_vectors=app_state.engine.semantic.semantic_vectors,
        id_to_idx=app_state.engine.semantic.id_to_idx,
        movie_by_id=app_state.engine.movie_by_id,
    )
    seq = build_sequential_transitions(
        ratings_with_time=ratings_t,
        user_events=events,
        movie_by_id=app_state.engine.movie_by_id,
    )
    chat_fb = get_chat_feedback_stats(user_id)
    growth = compute_intelligence_growth_timeline(ratings_t, events, chat_fb)

    return {
        "user_id": user_id,
        "timeline": growth["timeline"],
        "summary": growth["summary"],
        "chat_feedback": chat_fb,
        "concept_drift": drift,
        "adaptive_event_weights": temporal["adaptive_event_weights"],
        "sequential_transition": seq,
    }
