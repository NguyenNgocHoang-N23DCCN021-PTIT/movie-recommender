import re
from typing import Optional
from fastapi import APIRouter, Header, HTTPException

from app.database import (
    create_auth_session,
    create_user_account,
    delete_auth_session,
    get_demo_users,
    get_user_by_id,
    get_user_by_token,
    get_user_by_username,
    verify_password,
)
from app.schemas import LoginRequest, RegisterRequest

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


@router.post("/register")
def register(payload: RegisterRequest):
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
def login(payload: LoginRequest):
    row = get_user_by_username(payload.username)
    if not row:
        raise HTTPException(status_code=401, detail="Tên đăng nhập không tồn tại.")

    stored_hash = row["password_hash"] or ""
    # Tài khoản demo không cần mật khẩu phức tạp (hoặc mật khẩu mặc định '123456')
    if row["is_demo"] == 1 and not stored_hash:
        if payload.password not in {"123456", "demo", row["username"]}:
            raise HTTPException(status_code=401, detail="Mật khẩu tài khoản Demo mặc định là 123456.")
    else:
        if not verify_password(payload.password, stored_hash):
            raise HTTPException(status_code=401, detail="Mật khẩu không chính xác.")

    user = get_user_by_id(row["id"])
    token = create_auth_session(user["id"])
    needs_onboarding = user.get("onboarding_status") == "pending" and user.get("rating_count", 0) == 0
    return {
        "status": "ok",
        "token": token,
        "user": user,
        "needs_onboarding": needs_onboarding,
    }


@router.post("/demo/{user_id}")
def demo_quick_login(user_id: int):
    user = get_user_by_id(user_id)
    if not user:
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
