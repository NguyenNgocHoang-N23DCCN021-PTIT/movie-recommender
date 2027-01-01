"""Đổi mô hình đang phục vụ người dùng. Lựa chọn ghi ra đĩa nên khởi động lại vẫn giữ."""

from __future__ import annotations

import json
from typing import Dict

from app.config import DATA_DIR, settings
from app.ml import model_choice
from app.ml.chatbot import MovieRAGChatbot

CHOICE_FILE = DATA_DIR / "model_choice.json"
NOT_INSTALLED = "Máy này chưa cài mô hình này."


class NotRunnable(ValueError):
    """Mô hình không có hoặc không nạp được, kèm lý do cho quản trị viên."""


def restore() -> None:
    """Đọc lựa chọn lần trước. File hỏng hoặc có tên lạ thì dùng mặc định."""
    try:
        saved = json.loads(CHOICE_FILE.read_text(encoding="utf-8"))
        model_choice.serve({task: name for task, name in saved.items() if name in model_choice.RUNNABLE.get(task, ())})
    except FileNotFoundError:
        pass
    except (OSError, ValueError, AttributeError) as exc:
        print(f"Không đọc được lựa chọn mô hình đã lưu, dùng mặc định: {type(exc).__name__}", flush=True)


async def problems(chatbot: MovieRAGChatbot) -> Dict[str, Dict[str, str]]:
    """Việc -> mô hình -> lý do chưa chạy được. Mô hình không có tên ở đây là chạy được."""
    found: Dict[str, Dict[str, str]] = {task: {} for task in model_choice.RUNNABLE}
    if chatbot.engine.plot_search.movie_vectors is None:
        found["plot"]["bge_m3"] = NOT_INSTALLED
    if chatbot.engine.nlp._bilingual_ml is None:
        found["sentiment"]["xlmr"] = NOT_INSTALLED
    ollama = await chatbot.check_ollama_status()
    if not ollama["online"]:
        found["qwen"]["on"] = "Ollama chưa chạy."
    elif settings.OLLAMA_MODEL not in ollama["available_models"]:
        found["qwen"]["on"] = f"Máy này chưa tải {settings.OLLAMA_MODEL}."
    return found


async def choose(chatbot: MovieRAGChatbot, task: str, name: str) -> None:
    """Không chạy được thì báo lý do và giữ nguyên mô hình đang chạy."""
    if name not in model_choice.RUNNABLE.get(task, ()):
        raise NotRunnable("Mô hình này chỉ xem điểm, không chạy được.")
    if problem := (await problems(chatbot))[task].get(name):
        raise NotRunnable(f"{problem} Hệ thống giữ nguyên mô hình đang chạy.")
    _save({**model_choice.current(), task: name})


def reset() -> None:
    _save(model_choice.DEFAULTS)


def _save(choice: Dict[str, str]) -> None:
    """Ghi đĩa trước rồi mới đổi: ghi lỗi thì không có gì thay đổi."""
    unfinished = CHOICE_FILE.with_suffix(".tmp")
    unfinished.write_text(json.dumps(choice), encoding="utf-8")
    unfinished.replace(CHOICE_FILE)
    model_choice.serve(choice)
