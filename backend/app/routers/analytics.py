from fastapi import APIRouter

from app.config import settings
from app.database import get_model_versions
from app.schemas import MoodSearchRequest, SentimentTestRequest
from app.state import app_state

router = APIRouter(prefix="/api/analytics", tags=["ML & NLP Lab"])


@router.get("/benchmark")
def get_benchmark(refresh: bool = False):
    data = app_state.get_benchmark(force_refresh=refresh)
    data["active_engines"] = {
        "semantic_embedding": app_state.engine.semantic.engine_name,
        "sentiment_nlp": (
            settings.PHOBERT_SENTIMENT_MODEL
            if app_state.engine.nlp._phobert_loaded
            else "Vietnamese Aspect-Based Sentiment (Negation & Intensifier Aware)"
        ),
        "collaborative": f"Ensemble: {app_state.engine.ncf.engine_name} + Mean-Centered SVD",
        "llm_chatbot": (
            f"Gemini ({settings.GEMINI_MODEL})"
            if settings.GEMINI_API_KEY
            else (f"OpenAI ({settings.OPENAI_MODEL})" if settings.OPENAI_API_KEY else "Local RAG Grounded Mode (Sẵn sàng cắm Gemini/OpenAI Key)")
        ),
    }
    return data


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
def test_vietnamese_sentiment(payload: SentimentTestRequest):
    return app_state.engine.nlp.analyze_sentiment(payload.text).to_dict()


@router.post("/test-nlp-parse")
def test_vietnamese_query_parse(payload: MoodSearchRequest):
    parsed = app_state.engine.nlp.parse_query(payload.query, app_state.engine.known_titles)
    return parsed.to_dict()
