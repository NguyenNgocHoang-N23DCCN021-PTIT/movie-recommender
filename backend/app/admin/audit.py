"""
Nhật ký quản trị: ghi ý định TRƯỚC khi làm, chốt kết quả sau. Không ghi được nhật ký thì không cho làm, nên không có thao tác nào lọt sổ.
Trên web chỉ có đường đọc nhật ký.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional

from fastapi import HTTPException, Request

from app.admin import store
from app.security import client_ip


@dataclass
class Entry:
    id: int
    target_id: Optional[int]


@contextmanager
def recorded(request: Request, admin: dict, action: str, target_id: Optional[int], target_name: str, reason: str = "") -> Iterator[Entry]:
    entry = Entry(store.start_log(admin["id"], admin["username"], action, target_id, target_name, reason, client_ip(request)), target_id)
    try:
        yield entry
    except HTTPException:
        store.finish_log(entry.id, False, entry.target_id)
        raise
    # Lỗi khác thì không biết việc đã xong hay chưa: để nguyên "chưa rõ", không ghi bừa
    store.finish_log(entry.id, True, entry.target_id)
