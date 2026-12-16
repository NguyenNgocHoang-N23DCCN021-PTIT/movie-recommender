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
    # Model 1: nhờ Qwen trả JSON khi bộ luật hiểu câu hỏi kém chắc chắn (có fallback, timeout ngắn)
    ENABLE_LLM_QUERY_PARSER: bool = os.getenv("ENABLE_LLM_QUERY_PARSER", "true").lower() == "true"
    LLM_QUERY_PARSER_TIMEOUT: float = float(os.getenv("LLM_QUERY_PARSER_TIMEOUT", "4.0"))
    # Model 2: huấn luyện lại chạy nền (không chặn request); số giây gom nhiều thay đổi thành 1 lần train
    RETRAIN_DEBOUNCE_SECONDS: float = float(os.getenv("RETRAIN_DEBOUNCE_SECONDS", "3.0"))
    # Bảo mật: chỉ tin user_id lấy từ token phiên (X-Auth-Token); bật để cho phép demo không đăng nhập
    ALLOW_ANONYMOUS_USER_ID: bool = os.getenv("ALLOW_ANONYMOUS_USER_ID", "false").lower() == "true"
    # Model 1: "v2" = cảm xúc miền phim (luật mệnh đề + ML thích nghi miền); "v1" = bản cũ UIT-VSFC
    SENTIMENT_ENGINE: str = os.getenv("SENTIMENT_ENGINE", "v2").strip().lower()
    PHOBERT_SENTIMENT_MODEL: str = os.getenv("PHOBERT_SENTIMENT_MODEL", "vinai/phobert-base-v2")


settings = Settings()
