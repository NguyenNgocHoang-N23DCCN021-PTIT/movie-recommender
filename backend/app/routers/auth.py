import re
from typing import Optional
from fastapi import APIRouter, Header, HTTPException, Request

from app.auth import AuthToken, resolve_user_id
from app.config import ARTIFACTS_DIR, settings
from app.database import (
    create_auth_session,
    create_user_account,
    delete_auth_session,
    delete_user_account,
    export_dpo_feedback_jsonl,
    export_user_data,
    get_demo_users,
    get_user_by_id,
    get_user_by_token,
    get_user_by_username,
    hash_password,
    needs_rehash,
    update_password_hash,
    verify_password,
)
from app.schemas import DeleteAccountRequest, LoginRequest, RegisterRequest
from app.security import client_ip, limiter
from app.state import app_state

BAD_LOGIN = "Tên đăng nhập hoặc mật khẩu không đúng."
_DUMMY_HASH = hash_password("tai-khoan-khong-ton-tai")  # để thời gian phản hồi không lộ tài khoản có tồn tại hay không

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


@router.post("/register")
def register(payload: RegisterRequest, request: Request):
    limiter.check(f"register:{client_ip(request)}", limit=10, window_s=3600)
    username = payload.username.strip().lower()
    if not re.match(r"^[a-z0-9_.-]{3,32}$", username):
        raise HTTPException(
            status_code=400,
            detail="Tên đăng nhập chỉ gồm chữ thường, số và ký tự _ . - (3–32 ký tự).",
        )
    if get_user_by_username(username):
        raise HTTPException(status_code=409, detail="Tên đăng nhập đã tồn tại, vui lòng chọn tên khác.")

    user = create_user_account(username, payload.password, payload.display_name or username)
    token = create_auth_session(user["id"])
    return {
        "status": "ok",
        "token": token,
        "user": user,
        "needs_onboarding": True,
        "message": "Đăng ký thành công! Hãy trả lời vài câu hỏi ngắn để AI gợi ý đúng gu của bạn (hoặc bấm Bỏ qua).",
    }


@router.post("/login")
def login(payload: LoginRequest, request: Request):
    limiter.check(f"login-ip:{client_ip(request)}", limit=50, window_s=900)
    user_key = f"login-user:{payload.username.strip().lower()}"
    limiter.check(user_key, limit=5, window_s=300)
    row = get_user_by_username(payload.username)
    if not row:
        verify_password(payload.password, _DUMMY_HASH)
        raise HTTPException(status_code=401, detail=BAD_LOGIN)

    stored_hash = row["password_hash"] or ""
    # Tài khoản demo không cần mật khẩu phức tạp (hoặc mật khẩu mặc định '123456')
    if row["is_demo"] == 1 and not stored_hash:
        if payload.password not in {"123456", "demo", row["username"]}:
            raise HTTPException(status_code=401, detail="Mật khẩu tài khoản Demo mặc định là 123456.")
    else:
        if not verify_password(payload.password, stored_hash):
            raise HTTPException(status_code=401, detail=BAD_LOGIN)
        if needs_rehash(stored_hash):
            update_password_hash(row["id"], payload.password)

    if row["locked_at"]:  # chỉ báo sau khi mật khẩu đúng, để người lạ không dò được tài khoản nào đang bị khóa
        raise HTTPException(status_code=423, detail="Tài khoản này đã bị khóa. Hãy liên hệ quản trị viên.")
    limiter.reset(user_key)
    user = get_user_by_id(row["id"])
    token = create_auth_session(user["id"], settings.ADMIN_SESSION_HOURS * 3600) if user["role"] == "admin" else create_auth_session(user["id"])
    needs_onboarding = user.get("onboarding_status") == "pending" and user.get("rating_count", 0) == 0
    return {
        "status": "ok",
        "token": token,
        "user": user,
        "needs_onboarding": needs_onboarding,
    }


@router.post("/demo/{user_id}")
def demo_quick_login(user_id: int, request: Request):
    limiter.check(f"demo:{client_ip(request)}", limit=60, window_s=60)
    user = get_user_by_id(user_id)
    # CHỈ tài khoản demo: thiếu điều kiện này thì ai cũng chiếm được tài khoản thật bằng cách đổi id
    if not user or not user.get("is_demo"):
        raise HTTPException(status_code=404, detail="Không tìm thấy tài khoản demo.")
    token = create_auth_session(user["id"])
    needs_onboarding = user.get("onboarding_status") == "pending" and user.get("rating_count", 0) == 0
    return {
        "status": "ok",
        "token": token,
        "user": user,
        "needs_onboarding": needs_onboarding,
    }


@router.get("/me")
def get_me(x_auth_token: Optional[str] = Header(default=None)):
    if not x_auth_token:
        return {"authenticated": False, "user": None, "demo_users": get_demo_users()}
    user = get_user_by_token(x_auth_token)
    if not user:
        return {"authenticated": False, "user": None, "demo_users": get_demo_users()}
    needs_onboarding = user.get("onboarding_status") == "pending" and user.get("rating_count", 0) == 0
    return {
        "authenticated": True,
        "user": user,
        "needs_onboarding": needs_onboarding,
        "demo_users": get_demo_users(),
    }


@router.post("/logout")
def logout(x_auth_token: Optional[str] = Header(default=None)):
    if x_auth_token:
        delete_auth_session(x_auth_token)
    return {"status": "ok"}


@router.get("/me/export")
def export_my_data(x_auth_token: Optional[str] = AuthToken):
    """Người dùng tải về toàn bộ dữ liệu hệ thống đang giữ về mình."""
    user_id = resolve_user_id(None, x_auth_token)
    if get_user_by_id(user_id)["is_demo"]:
        raise HTTPException(status_code=403, detail="Tài khoản dùng thử có nhiều người dùng chung nên không tải dữ liệu về được.")
    return export_user_data(user_id)


@router.post("/me/delete")
def delete_my_account(payload: DeleteAccountRequest, x_auth_token: Optional[str] = AuthToken):
    """Xóa vĩnh viễn tài khoản và dữ liệu cá nhân; phải nhập lại mật khẩu."""
    user_id = resolve_user_id(None, x_auth_token)
    limiter.check(f"delete:{user_id}", limit=5, window_s=300)
    user = get_user_by_id(user_id)
    if user.get("is_demo"):
        raise HTTPException(status_code=403, detail="Không xóa được tài khoản demo dùng chung.")
    if not verify_password(payload.password, get_user_by_username(user["username"])["password_hash"]):
        raise HTTPException(status_code=401, detail="Mật khẩu không đúng.")
    delete_user_account(user_id)
    export_dpo_feedback_jsonl(ARTIFACTS_DIR / "dpo_feedback.jsonl")
    app_state.request_retrain()  # mô hình gợi ý cũng phải quên các lượt chấm vừa xóa
    return {"status": "ok", "message": "Đã xóa tài khoản và toàn bộ dữ liệu của bạn."}
