"""
Chống lỗi dây chuyền: giới hạn thời gian chờ, tự ngắt (circuit breaker) và lỗi có câu thông báo dễ hiểu.

Tự ngắt hoạt động như cầu dao điện:
- ĐÓNG (bình thường): gọi service kia như thường.
- NGẮT: lỗi liên tiếp BREAKER_FAILURES lần thì ngừng gọi, dùng ngay phương án dự phòng.
- THỬ LẠI: sau BREAKER_RESET_SECONDS giây cho đúng một yêu cầu đi thử; thành công thì đóng lại.
"""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

import httpx

from app.config import settings


class ServiceUnavailable(Exception):
    """Một phần của hệ thống đang ngừng; service đổi thành HTTP 503 kèm câu thông báo này."""

    def __init__(self, message: str = "Phần này đang tạm nghỉ, bạn thử lại sau ít phút nhé.", service: str = ""):
        super().__init__(message)
        self.message = message
        self.service = service


class DatabaseUnavailable(ServiceUnavailable):
    def __init__(self):
        super().__init__("Kho dữ liệu của phần này đang tạm ngừng, bạn thử lại sau ít phút nhé.", "database")


class RemoteError(Exception):
    """Gọi service khác không thành công (chết, quá giờ, lỗi 5xx hoặc đang bị ngắt)."""


class RemoteRejected(RemoteError):
    """Service kia vẫn sống nhưng từ chối yêu cầu này (4xx), kèm lý do để chuyển cho người dùng."""

    def __init__(self, status: int, detail: Any):
        super().__init__(f"HTTP {status}")
        self.status = status
        self.detail = detail


class CircuitBreaker:
    def __init__(self, name: str, failures: Optional[int] = None, reset_s: Optional[float] = None):
        self.name = name
        self.max_failures = failures or settings.BREAKER_FAILURES
        self.reset_s = reset_s or settings.BREAKER_RESET_SECONDS
        self._lock = threading.Lock()
        self._fails = 0
        self._opened_at: Optional[float] = None
        self._probe_at: Optional[float] = None
        self.last_error = ""

    def allow(self) -> bool:
        with self._lock:
            if self._opened_at is None:
                return True
            now = time.monotonic()
            if now - self._opened_at < self.reset_s:
                return False
            # Hết giờ ngắt: chỉ một yêu cầu được đi thử. Yêu cầu thử bị hủy giữa chừng thì reset_s sau cho thử tiếp
            if self._probe_at is not None and now - self._probe_at < self.reset_s:
                return False
            self._probe_at = now
            return True

    def success(self) -> None:
        with self._lock:
            self._fails, self._opened_at, self._probe_at, self.last_error = 0, None, None, ""

    def failure(self, exc: BaseException | str = "") -> None:
        with self._lock:
            self._fails += 1
            self.last_error = (type(exc).__name__ if isinstance(exc, BaseException) else str(exc))[:120]
            if self._opened_at is not None or self._fails >= self.max_failures:
                self._opened_at, self._probe_at = time.monotonic(), None

    def snapshot(self) -> dict:
        with self._lock:
            if self._opened_at is None:
                state, retry = ("closed", 0.0)
            else:
                retry = max(0.0, self.reset_s - (time.monotonic() - self._opened_at))
                state = "open" if retry > 0 else "half_open"
            return {"name": self.name, "state": state, "retry_in_s": round(retry, 1),
                    "consecutive_failures": self._fails, "last_error": self.last_error}


class ServiceClient:
    """Gọi HTTP sang một service nội bộ, có hạn giờ và tự ngắt. Mọi lỗi đều thành RemoteError để nơi gọi dự phòng."""

    def __init__(self, name: str, base_url: str, timeout: float, key: str = "", transport: Any = None):
        self.breaker = CircuitBreaker(name)
        self.base_url = base_url
        self.timeout = timeout
        self._headers = {"X-Internal-Key": key}
        self._client = httpx.Client(base_url=base_url, headers=self._headers, transport=transport)
        self._pool = ThreadPoolExecutor(max_workers=24, thread_name_prefix=name)

    def _timeout(self, seconds: Optional[float]) -> httpx.Timeout:
        return httpx.Timeout(seconds or self.timeout, connect=2.0)

    def call(self, method: str, path: str, json: Any = None, timeout: Optional[float] = None, headers: Optional[dict] = None,
             params: Any = None) -> Any:
        if not self.breaker.allow():
            raise RemoteError(f"{self.breaker.name}: đang tự ngắt")
        try:
            r = self._client.request(method, path, json=json, params=params, headers=headers, timeout=self._timeout(timeout))
            # 403 ở đường nội bộ là sai khóa hoặc gọi đường không được phép: lỗi cấu hình, coi như service không dùng được
            rejected = 400 <= r.status_code < 500 and r.status_code != 403
            if r.status_code >= 400 and not rejected:
                raise RemoteError(f"HTTP {r.status_code}")
            data = r.json() if not rejected or "json" in r.headers.get("content-type", "") else {}
        except Exception as exc:
            self.breaker.failure(str(exc) if isinstance(exc, RemoteError) else exc)
            raise RemoteError(f"{self.breaker.name}: {type(exc).__name__}: {exc}") from exc
        self.breaker.success()
        if rejected:  # service vẫn sống, chỉ là từ chối dữ liệu này: không tính là lỗi của service
            raise RemoteRejected(r.status_code, data.get("detail") or "Yêu cầu không hợp lệ.")
        return data

    async def acall(self, method: str, path: str, json: Any = None, timeout: Optional[float] = None) -> Any:
        # Nhóm luồng riêng cho từng service: service này chậm chỉ làm đầy nhóm của nó, không chiếm chỗ của service khác
        return await asyncio.get_running_loop().run_in_executor(self._pool, self.call, method, path, json, timeout)
