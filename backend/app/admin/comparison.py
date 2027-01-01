"""Chạy cùng một câu qua mọi mô hình của một việc, để đặt kết quả cạnh nhau. Không đổi mô hình đang phục vụ người dùng."""

from __future__ import annotations

import time
from typing import List

from app.admin import serving
from app.admin.activity import EVERY_ADMIN
from app.admin.ai1 import answer_chat, find_sentiment
from app.ml import model_choice, trace
from app.ml.chatbot import MovieRAGChatbot
from app.ml.plot_reader import read_plot


async def compare(chatbot: MovieRAGChatbot, task: str, text: str) -> List[dict]:
    problems = (await serving.problems(chatbot))[task]
    outcomes = []
    for name in model_choice.RUNNABLE[task]:
        if name in problems:
            outcomes.append({"id": name, "problem": problems[name], "ms": None, "result": None})
            continue
        with model_choice.using({task: name}):
            outcomes.append({"id": name, "problem": "", **await _run(chatbot, task, text)})
    return outcomes


async def _run(chatbot: MovieRAGChatbot, task: str, text: str) -> dict:
    if task == "understanding":
        return _classify(chatbot, text)
    if task == "sentiment":
        entry, _ = find_sentiment(text, trial=True, keep=False)
        return {"ms": entry["total_ms"], "result": entry["result"]}
    if task == "plot":
        return _search_plot(chatbot, text)
    entry, answer = await answer_chat(text, EVERY_ADMIN, trial=True, keep=False)
    return {"ms": entry["total_ms"], "result": {"reply": answer["reply"], "written_by_qwen": entry["result"]["written_by_qwen"]}}


def _classify(chatbot: MovieRAGChatbot, text: str) -> dict:
    classifier = chatbot._get_intent_classifier()
    classifier.model_for(model_choice.chosen("understanding"))  # train trước để không tính vào thời gian đọc câu
    started = time.perf_counter()
    probability = classifier.movie_probability(text)
    return {"ms": _since(started), "result": {"movie_probability": round(probability, 3)}}


def _search_plot(chatbot: MovieRAGChatbot, text: str) -> dict:
    parsed = chatbot.engine.nlp.parse_query(text, chatbot.engine.known_titles)
    plot = read_plot(text, parsed)  # bỏ phần mở đầu như 'phim về' giống lúc chatbot trả lời thật
    steps: List[dict] = []
    started = time.perf_counter()
    with trace.recording(steps):
        chatbot.engine.plot_search.find(plot.text if plot else text)
    return {"ms": _since(started), "result": {key: steps[0].get(key) for key in ("closest", "score", "needed", "matched")}}


def _since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
