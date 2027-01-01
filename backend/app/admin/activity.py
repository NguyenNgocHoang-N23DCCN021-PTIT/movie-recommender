"""
Những câu AI 1 đang xử lý và vừa xử lý, cho trang "Model AI 1" của quản trị viên.

Câu người dùng gõ là dữ liệu riêng của họ, nên:
- chỉ giữ trong bộ nhớ, tối đa KEEP_PER_KIND yêu cầu mỗi loại và KEEP_SECONDS giây, khởi động lại là mất;
- câu của người đã đăng ký thì không giữ chữ nào, chỉ còn các bước xử lý (nhóm quyết định ngày 26/12/2026);
- chữ và câu trả lời chỉ giữ với khách, tài khoản dùng thử và câu quản trị viên gõ. Câu quản trị viên tự chat thì chỉ người đó thấy;
- che email, số điện thoại, số giấy tờ; câu có nhắc tới mật khẩu hay thông tin tài khoản thì không giữ chữ nào, trừ câu thử.
"""

from __future__ import annotations

import itertools
import threading
import time
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Dict, Iterator, List, Optional, Union

from app.admin.store import ADMIN
from app.ml import model_choice, trace
from app.security import asks_private_info, clean_untrusted, redact_pii

KINDS = ("chat", "search", "sentiment", "filter", "review")
KEEP_PER_KIND = 20
KEEP_SECONDS = 3600
MEMBER_TEXT = "(Câu của người dùng đã đăng ký nên không hiện)"
HIDDEN_TEXT = "(Câu có nhắc tới thông tin riêng tư nên không hiện)"
MODEL_OF_STEP = {"understand": "understanding", "plot_search": "plot", "sentiment": "sentiment", "qwen": "qwen"}
MAX_REPLY = 1500

# Ai được đọc chữ của một câu: mọi quản trị viên, không ai, hoặc đúng một quản trị viên (ghi bằng mã tài khoản)
EVERY_ADMIN, NOBODY = "every_admin", "nobody"
Readers = Union[str, int]

_lock = threading.Lock()
_ids = itertools.count(1)
_running: Dict[int, dict] = {}
_finished: Dict[str, deque] = {kind: deque(maxlen=KEEP_PER_KIND) for kind in KINDS}


def readers_of(user: Optional[dict], token: Optional[str]) -> Readers:
    """Có phiên mà không rõ của ai thì coi như người đã đăng ký."""
    if user is None:
        return NOBODY if token else EVERY_ADMIN
    if user["is_demo"]:
        return EVERY_ADMIN
    return user["id"] if user["role"] == ADMIN else NOBODY


@contextmanager
def recorded(kind: str, text: str, readers: Readers, trial: bool = False, keep: bool = True) -> Iterator[dict]:
    """Ghi một yêu cầu từ lúc bắt đầu tới lúc xong. Bên trong đặt `entry["result"]` để nói kết quả.
    `keep=False` cho lượt so sánh mô hình: không đưa vào danh sách. Mô hình được giữ cố định tới khi yêu cầu xong."""
    hidden_text = MEMBER_TEXT
    if readers != NOBODY and not trial and asks_private_info(text):
        readers, hidden_text = NOBODY, HIDDEN_TEXT
    entry = {"id": next(_ids), "kind": kind, "text": hidden_text if readers == NOBODY else redact_pii(clean_untrusted(text, 300)),
             "trial": trial, "failed": False, "result": None, "steps": [], "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
             "total_ms": None, "_readers": readers, "_started": time.monotonic()}
    if keep:
        with _lock:
            _running[entry["id"]] = entry
    try:
        with trace.recording(entry["steps"]), model_choice.using({}):
            yield entry
    except Exception:
        entry["failed"] = True
        raise
    finally:
        entry["total_ms"] = _elapsed_ms(entry)
        if keep:
            with _lock:
                del _running[entry["id"]]
                _finished[kind].appendleft(entry)


def _elapsed_ms(entry: dict) -> float:
    return round((time.monotonic() - entry["_started"]) * 1000, 1)


def _forget_old() -> None:
    oldest = time.monotonic() - KEEP_SECONDS
    for entries in _finished.values():
        while entries and entries[-1]["_started"] < oldest:
            entries.pop()


def view(entry: dict, admin_id: int) -> dict:
    """Phần của một yêu cầu mà quản trị viên này được xem."""
    steps = [dict(step) for step in list(entry["steps"])]
    shown = {**{k: v for k, v in entry.items() if not k.startswith("_")}, "steps": steps,
             "models": list(dict.fromkeys(MODEL_OF_STEP[s["name"]] for s in steps if s["name"] in MODEL_OF_STEP)),
             "total_ms": entry["total_ms"] if entry["total_ms"] is not None else _elapsed_ms(entry)}
    if entry["_readers"] not in (EVERY_ADMIN, NOBODY, admin_id):
        shown["text"] = MEMBER_TEXT
        shown["result"] = {k: v for k, v in (entry["result"] or {}).items() if k != "reply"} or None
    return shown


def snapshot(admin_id: int) -> dict:
    with _lock:
        _forget_old()
        running = list(_running.values())
        finished = [entry for entries in _finished.values() for entry in entries]
    newest_first = sorted(finished, key=lambda entry: -entry["_started"])
    return {"running": [view(e, admin_id) for e in running], "recent": [view(e, admin_id) for e in newest_first],
            "keep_minutes": KEEP_SECONDS // 60}


def chat_result(entry: dict, answer: dict) -> dict:
    """Phần của câu trả lời được phép giữ: đã hiểu gì, đưa phim nào, ai viết câu chữ. Câu trả lời có gọi tên người hỏi nên chỉ giữ khi chữ được hiện."""
    understood = answer.get("nlp_analysis") or {}
    kept = ("included_genres", "excluded_genres", "countries", "excluded_countries", "moods", "referenced_titles", "language")
    result = {"intent": answer["intent"], "understood": {k: understood[k] for k in kept if understood.get(k)},
              "movies": titles(answer.get("recommended_movies") or []), "written_by_qwen": answer.get("mode", "").startswith("ollama")}
    return result if entry["_readers"] == NOBODY else {**result, "reply": redact_pii(answer.get("reply", ""))[:MAX_REPLY]}


def titles(movies: List[dict]) -> List[str]:
    return [m["title_vi"] for m in movies]
