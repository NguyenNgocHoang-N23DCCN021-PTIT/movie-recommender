"""Ghi lại AI 1 đã làm những bước nào cho một yêu cầu và mỗi bước mất bao lâu, để trang quản trị xem được.

Chỉ ghi khi có người mở `recording`. Không ai mở thì các lệnh ở đây không làm gì, nên bản chạy một khối và các script chấm điểm
không bị ảnh hưởng. Chỉ được ghi tên bước, con số và tên phim trong kho, không ghi câu người dùng gõ.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, List, Optional

_steps: ContextVar[Optional[List[dict]]] = ContextVar("trace_steps", default=None)
_open_step: ContextVar[Optional[dict]] = ContextVar("trace_open_step", default=None)


@contextmanager
def recording(steps: List[dict]) -> Iterator[None]:
    """Mọi bước chạy bên trong được thêm vào `steps` ngay khi bắt đầu, nên đọc được cả khi yêu cầu chưa xong."""
    token = _steps.set(steps)
    try:
        yield
    finally:
        _steps.reset(token)


@contextmanager
def step(name: str, **details) -> Iterator[dict]:
    """Một bước xử lý. `ms` là None khi đang chạy; bước nằm trong bước khác thì thời gian không bị tính hai lần."""
    entry = {"name": name, "ms": None, "failed": False, **details}
    steps = _steps.get()
    if steps is not None:
        steps.append(entry)
    outer = _open_step.get()
    current = {"entry": entry, "inner_ms": 0.0}
    token, started = _open_step.set(current), time.perf_counter()
    try:
        yield entry
    except Exception:
        entry["failed"] = True
        raise
    finally:
        _open_step.reset(token)
        elapsed = (time.perf_counter() - started) * 1000
        entry["ms"] = round(max(0.0, elapsed - current["inner_ms"]), 1)
        if outer is not None:
            outer["inner_ms"] += elapsed


def detail(**details) -> None:
    """Thêm chi tiết vào bước đang chạy, dùng ở hàm nằm sâu bên trong bước đó."""
    current = _open_step.get()
    if current is not None:
        current["entry"].update(details)


def add_to_last(name: str, **details) -> None:
    """Thêm chi tiết vào bước `name` đã chạy xong gần nhất, ví dụ lý do bỏ câu trả lời của Qwen."""
    for entry in reversed(_steps.get() or []):
        if entry["name"] == name:
            entry.update(details)
            return
