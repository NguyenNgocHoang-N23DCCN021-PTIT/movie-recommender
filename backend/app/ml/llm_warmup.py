"""Nạp Qwen vào bộ nhớ ngay lúc khởi động, để câu trò chuyện đầu tiên không phải chờ (đo trên máy Windows: lần gọi đầu mất 57,4 giây).

Chạy ở luồng nền và chỉ để cho nhanh: Ollama tắt hoặc chưa tải mô hình thì bỏ qua, chatbot vẫn trả lời bằng câu soạn sẵn.
"""

from __future__ import annotations

import threading
import time

import httpx

from app.config import settings

ATTEMPTS, WAIT_SECONDS = 6, 10  # Ollama trong Docker có thể lên chậm hơn chatbot
LOAD_TIMEOUT = 180.0


def load_llm() -> bool:
    """Gọi /api/generate không kèm câu hỏi: Ollama chỉ nạp mô hình rồi trả lời ngay."""
    for attempt in range(ATTEMPTS):
        try:
            reply = httpx.post(f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/generate", timeout=httpx.Timeout(LOAD_TIMEOUT, connect=2.0),
                               json={"model": settings.OLLAMA_MODEL, "keep_alive": settings.OLLAMA_KEEP_ALIVE})
            if reply.status_code == 200:
                print(f"Đã nạp sẵn {settings.OLLAMA_MODEL}", flush=True)
                return True
        except httpx.HTTPError:
            pass
        if attempt < ATTEMPTS - 1:
            time.sleep(WAIT_SECONDS)
    print(f"Không nạp sẵn được {settings.OLLAMA_MODEL}, chatbot dùng câu soạn sẵn cho tới khi Ollama chạy", flush=True)
    return False


def start() -> None:
    threading.Thread(target=load_llm, name="llm-warmup", daemon=True).start()
