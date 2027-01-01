"""
Xác thực user_id phía máy chủ (C3 phần 2 - Đạo đức & chống lạm dụng / đầu độc dữ liệu).

Bản cũ tin `user_id` do client gửi trong body -> ai cũng có thể chấm điểm, review, đổi hồ sơ
thay người khác và bơm dữ liệu làm lệch Model 2. Nay mọi thao tác GHI lấy user từ token phiên
(header X-Auth-Token). Client gửi user_id khác với token -> 403. Không có token -> 401, trừ khi bật
ALLOW_ANONYMOUS_USER_ID=true (chỉ dùng cho demo cục bộ).
"""

from typing import Optional

from fastapi import Header, HTTPException

from app.config import settings
from app.database import get_user_by_token


def resolve_user_id(claimed_user_id: Optional[int], x_auth_token: Optional[str]) -> int:
    if x_auth_token:
        user = get_user_by_token(x_auth_token)
        if not user:
            raise HTTPException(status_code=401, detail="Phiên đăng nhập không hợp lệ hoặc đã hết hạn.")
        if claimed_user_id is not None and int(claimed_user_id) != int(user["id"]):
            raise HTTPException(status_code=403, detail="Không được thao tác thay người dùng khác.")
        return int(user["id"])
    if settings.ALLOW_ANONYMOUS_USER_ID and claimed_user_id is not None:
        return int(claimed_user_id)
    raise HTTPException(status_code=401, detail="Cần đăng nhập để lưu đánh giá / hành vi.")


def optional_user_id(claimed_user_id: Optional[int], x_auth_token: Optional[str]) -> Optional[int]:
    """Cho thao tác ĐỌC/chat: trả user đã xác thực, hoặc None nếu khách (không ghi vào hồ sơ)."""
    try:
        return resolve_user_id(claimed_user_id, x_auth_token)
    except HTTPException as exc:
        if exc.status_code == 403:
            raise
        return None


def viewer_id(claimed_user_id: Optional[int], x_auth_token: Optional[str]) -> Optional[int]:
    """Trang công khai (chi tiết phim, review): không báo lỗi, nhưng chỉ trả dữ liệu riêng cho đúng chủ."""
    try:
        return resolve_user_id(claimed_user_id, x_auth_token)
    except HTTPException:
        return None


AuthToken = Header(default=None, alias="X-Auth-Token")


def require_admin(x_auth_token: Optional[str]) -> dict:
    """Đọc quyền thẳng từ kho ở từng yêu cầu, nên thu quyền hay khóa là có hiệu lực ngay."""
    user = get_user_by_token(x_auth_token) if x_auth_token else None
    if not user:
        raise HTTPException(status_code=401, detail="Bạn cần đăng nhập bằng tài khoản quản trị.")
    if user["role"] != "admin":
        print(f"Từ chối quyền quản trị: user_id={user['id']}", flush=True)
        raise HTTPException(status_code=403, detail="Tài khoản này không có quyền quản trị.")
    return user
