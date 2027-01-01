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

    USE_TRANSFORMERS: bool = os.getenv("USE_TRANSFORMERS", "false").lower() == "true"
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    # Bộ cảm xúc Việt + Anh từ Colab, chỉ có tác dụng khi đã cài file mô hình
    SENTIMENT_TRANSFORMER: bool = os.getenv("SENTIMENT_TRANSFORMER", "true").lower() == "true"
    # Learned Re-Ranker (Gradient Boosting LTR) thay cho trọng số trộn viết tay của Model 2
    ENABLE_LEARNED_RERANKER: bool = os.getenv("ENABLE_LEARNED_RERANKER", "true").lower() == "true"
    # Model 1: nhờ Qwen trả JSON khi bộ luật hiểu câu hỏi kém chắc chắn (có fallback, timeout ngắn)
    ENABLE_LLM_QUERY_PARSER: bool = os.getenv("ENABLE_LLM_QUERY_PARSER", "true").lower() == "true"
    LLM_QUERY_PARSER_TIMEOUT: float = float(os.getenv("LLM_QUERY_PARSER_TIMEOUT", "8.0"))
    # Lời dẫn do Qwen viết: thử 43 câu thì 30 câu phải bỏ, 13 câu còn lại không thêm thông tin mà mỗi câu chờ thêm vài giây, nên mặc định tắt
    ENABLE_LLM_INTRO: bool = os.getenv("ENABLE_LLM_INTRO", "false").lower() == "true"
    # Ollama mặc định gỡ mô hình sau 5 phút, câu kế tiếp phải chờ nạp lại khoảng 30 giây
    OLLAMA_KEEP_ALIVE: str = os.getenv("OLLAMA_KEEP_ALIVE", "60m")
    # Model 2: huấn luyện lại chạy nền (không chặn request); số giây gom nhiều thay đổi thành 1 lần train
    RETRAIN_DEBOUNCE_SECONDS: float = float(os.getenv("RETRAIN_DEBOUNCE_SECONDS", "3.0"))
    # Bảo mật: chỉ tin user_id lấy từ token phiên (X-Auth-Token); bật để cho phép demo không đăng nhập
    SESSION_DAYS: int = int(os.getenv("SESSION_DAYS", "7"))
    ADMIN_SESSION_HOURS: int = int(os.getenv("ADMIN_SESSION_HOURS", "8"))  # quản trị viên phải đăng nhập lại mỗi ngày làm việc
    # Chỉ các địa chỉ web này được gọi API từ trình duyệt (cách nhau bằng dấu phẩy)
    CORS_ORIGINS: list = [o.strip() for o in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]
    # Ollama: chờ tối đa bao lâu, lỗi liên tiếp mấy lần thì tự ngắt, ngắt bao nhiêu giây rồi thử lại
    LLM_TIMEOUT: float = float(os.getenv("LLM_TIMEOUT", "60"))
    BREAKER_FAILURES: int = int(os.getenv("BREAKER_FAILURES", "3"))
    BREAKER_RESET_SECONDS: float = float(os.getenv("BREAKER_RESET_SECONDS", "5"))
    CHAT_LIMIT_PER_MINUTE: int = int(os.getenv("CHAT_LIMIT_PER_MINUTE", "20"))
    ALLOW_ANONYMOUS_USER_ID: bool = os.getenv("ALLOW_ANONYMOUS_USER_ID", "false").lower() == "true"


settings = Settings()
