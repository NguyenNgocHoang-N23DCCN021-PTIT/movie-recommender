"""Mô hình nào của AI 1 đang được dùng cho từng việc. Mặc định là bộ được chọn sau khi so điểm, xem docs/model1_upgrade.md.

`serve` đổi cho mọi yêu cầu sau đó. `using` chỉ áp dụng cho đoạn mã bên trong: để thử, để so sánh và để một yêu cầu đang chạy
không bị đổi mô hình giữa chừng.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Dict, Iterator, Optional

# việc -> các mô hình chạy được, mô hình đầu tiên là mặc định
RUNNABLE = {
    "understanding": ("combined", "logreg", "linear_svc", "random_forest", "naive_bayes", "knn"),
    "plot": ("bge_m3", "tfidf"),
    "sentiment": ("xlmr", "tfidf"),
    "qwen": ("on", "off"),
}
DEFAULTS: Dict[str, str] = {task: models[0] for task, models in RUNNABLE.items()}

_serving: Dict[str, str] = dict(DEFAULTS)
_pinned: ContextVar[Optional[Dict[str, str]]] = ContextVar("pinned_models", default=None)


def current() -> Dict[str, str]:
    return dict(_pinned.get() or _serving)


def chosen(task: str) -> str:
    return (_pinned.get() or _serving)[task]


def serve(choice: Dict[str, str]) -> None:
    global _serving
    _serving = {**DEFAULTS, **choice}  # thay cả bộ một lần nên không ai đọc thấy bộ đổi dở


@contextmanager
def using(choice: Dict[str, str]) -> Iterator[None]:
    token = _pinned.set({**current(), **choice})
    try:
        yield
    finally:
        _pinned.reset(token)
