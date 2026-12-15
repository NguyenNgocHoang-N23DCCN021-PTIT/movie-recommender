import json
from fastapi import APIRouter

from app.config import ARTIFACTS_DIR, settings
from app.database import get_all_user_events, get_model_versions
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
