import os
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BACKEND_DIR / "data"
ARTIFACTS_DIR = BACKEND_DIR / "artifacts"
DB_PATH = DATA_DIR / "cinemind.db"

load_dotenv(ROOT_DIR / ".env")
load_dotenv(BACKEND_DIR / ".env")

ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)


class Settings:
    # Local LLM qua Ollama (bỏ hoàn toàn Gemini/Cloud API trả phí)
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip().rstrip("/")
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen2.5:3b").strip()

    TMDB_API_KEY: str = os.getenv("TMDB_API_KEY", "").strip()
    OMDB_API_KEY: str = os.getenv("OMDB_API_KEY", "").strip()

    USE_TRANSFORMERS: bool = os.getenv("USE_TRANSFORMERS", "false").lower() == "true"
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    # Learned Re-Ranker (Gradient Boosting LTR) thay cho trọng số trộn viết tay của Model 2
    ENABLE_LEARNED_RERANKER: bool = os.getenv("ENABLE_LEARNED_RERANKER", "true").lower() == "true"
    PHOBERT_SENTIMENT_MODEL: str = os.getenv("PHOBERT_SENTIMENT_MODEL", "vinai/phobert-base-v2")


settings = Settings()
