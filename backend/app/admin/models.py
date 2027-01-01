"""Các mô hình bên trong AI 1: làm được gì, điểm bao nhiêu, cái nào đang chạy. Điểm lấy từ data/model_card.json, không tính lại ở đây."""

from __future__ import annotations

import json

from app.config import DATA_DIR
from app.ml import model_choice
from app.ml.chatbot import MovieRAGChatbot
from app.admin import serving

CARD = json.loads((DATA_DIR / "model_card.json").read_text(encoding="utf-8"))
FALLBACKS = {"plot": "tfidf", "sentiment": "tfidf", "qwen": "off"}  # mô hình thay thế khi cái được chọn không nạp được


async def describe(chatbot: MovieRAGChatbot) -> dict:
    problems, chosen = await serving.problems(chatbot), model_choice.current()
    tasks = []
    for task in CARD["tasks"]:
        problem = problems[task["id"]].get(chosen[task["id"]], "")
        running = FALLBACKS[task["id"]] if problem else chosen[task["id"]]
        choices = [{**choice, "running": choice["id"] == running, "is_default": choice["id"] == model_choice.DEFAULTS[task["id"]],
                    "problem": problems[task["id"]].get(choice["id"], "")} for choice in task["choices"]]
        tasks.append({**task, "choices": choices, "fallback_reason": problem})
    return {**CARD, "tasks": tasks, "is_default": chosen == model_choice.DEFAULTS}
