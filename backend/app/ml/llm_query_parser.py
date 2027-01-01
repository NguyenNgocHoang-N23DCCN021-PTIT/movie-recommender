"""
Model 1 · Hiểu câu hỏi bằng Qwen2.5 (Ollama) trả JSON theo schema — có fallback.

Chỉ được gọi khi bộ luật v2 kém chắc chắn (confidence < 0.8). Đầu ra của LLM được KIỂM TRA:
nhãn thể loại/quốc gia phải thuộc tập hợp lệ, nếu không bị bỏ. Lỗi mạng, timeout, JSON hỏng
-> trả nguyên kết quả luật (C3 phần 2: giảm mức thông minh khi thành phần thông minh lỗi).
Ollama tắt -> nhớ trạng thái 60 giây để không làm chậm các request sau.
"""

from __future__ import annotations

import json
import time
from typing import Optional

import httpx

from app.config import settings
from app.ml import trace
from app.ml.model_choice import chosen
from app.ml.query_understanding import COUNTRY_LEXICON, GENRES, QueryUnderstanding, merge_llm_result

_OFFLINE_UNTIL = 0.0

SCHEMA = {
    "type": "object",
    "properties": {
        "included_genres": {"type": "array", "items": {"type": "string", "enum": GENRES}},
        "excluded_genres": {"type": "array", "items": {"type": "string", "enum": GENRES}},
        "countries": {"type": "array", "items": {"type": "string", "enum": list(COUNTRY_LEXICON)}},
    },
    "required": ["included_genres", "excluded_genres", "countries"],
}

SYSTEM = (
    "Bạn là bộ phân tích câu hỏi tìm phim tiếng Việt. Chỉ trả về JSON đúng schema.\n"
    "- included_genres: thể loại người dùng MUỐN xem (chỉ khi được nói rõ hoặc suy ra chắc chắn).\n"
    "- excluded_genres: thể loại người dùng nói KHÔNG muốn (phủ định chỉ áp dụng cho cụm ngay sau nó).\n"
    "- countries: quốc gia sản xuất được nhắc tới.\n"
    "Câu hỏi đời thường không nói thể loại thì để mảng rỗng. 'tối mai' không phải 'ma'."
)


async def ask_labels(text: str, override_model: Optional[str] = None) -> Optional[dict]:
    """Nhãn thể loại và quốc gia Qwen đọc được từ câu; None khi Ollama tắt, quá giờ hoặc trả sai khuôn."""
    global _OFFLINE_UNTIL
    if chosen("qwen") == "off" or time.time() < _OFFLINE_UNTIL:
        return None
    model = (override_model or settings.OLLAMA_MODEL).strip() or settings.OLLAMA_MODEL
    body = {
        "model": model,
        "stream": False,
        "keep_alive": settings.OLLAMA_KEEP_ALIVE,
        "format": SCHEMA,
        "options": {"temperature": 0.0, "num_predict": 160},
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text[:600]}],
    }
    try:
        with trace.step("qwen", model=model, purpose="read_request"):
            async with httpx.AsyncClient(timeout=settings.LLM_QUERY_PARSER_TIMEOUT) as client:
                r = await client.post(f"{settings.OLLAMA_BASE_URL}/api/chat", json=body)
                r.raise_for_status()
                data = json.loads(r.json()["message"]["content"])
        return data if isinstance(data, dict) else None
    except (httpx.ConnectError, httpx.ConnectTimeout):
        _OFFLINE_UNTIL = time.time() + 60
        return None
    except Exception:
        return None


async def refine_with_llm(rule: QueryUnderstanding, override_model: Optional[str] = None) -> QueryUnderstanding:
    data = await ask_labels(rule.raw_query, override_model)
    return merge_llm_result(rule, data) if data else rule


async def guess_request(rule: QueryUnderstanding, override_model: Optional[str] = None) -> dict:
    """Câu mà bộ luật đọc không ra: Qwen đoán thể loại và nước. Chỉ dùng để hỏi lại 'ý bạn là ... phải không?'."""
    data = await ask_labels(rule.raw_query, override_model) or {}
    genres = [g for g in data.get("included_genres") or [] if g in GENRES]
    countries = [c for c in data.get("countries") or [] if c in COUNTRY_LEXICON]
    # đoán từ ba thể loại trở lên là đang liệt kê bừa, không phải hiểu câu
    return {"genres": genres, "countries": countries} if 0 < len(genres) + len(countries) and len(genres) <= 2 and len(countries) <= 1 else {}
