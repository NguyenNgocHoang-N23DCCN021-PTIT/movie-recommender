"""
/api/admin/*: trang quản trị. Mọi đường ở đây đều qua `admin_only`, khai báo một lần cho cả router nên thêm đường mới không thể quên.

Thao tác làm thay đổi dữ liệu đều đi qua `recorded` để có trong nhật ký.
"""

from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.admin import activity, ai1, comparison, models, serving, store
from app.admin.audit import recorded
from app.auth import AuthToken, require_admin
from app.config import ARTIFACTS_DIR, settings
from app.database import delete_user_account, export_dpo_feedback_jsonl, verify_password
from app.schemas import (
    AdminCompareRequest, AdminDeleteUserRequest, AdminMovieRequest, AdminReasonRequest, AdminServingRequest, AdminTrialRequest,
)
from app.security import limiter
from app.state import app_state

MOVIE_FIELD_NAMES = {
    "title_vi": "tên tiếng Việt", "title_en": "tên gốc", "year": "năm", "runtime": "thời lượng", "country": "quốc gia",
    "genres": "thể loại", "moods": "tâm trạng", "director": "đạo diễn", "cast": "diễn viên", "overview_vi": "nội dung",
    "poster_url": "ảnh bìa", "backdrop_url": "ảnh nền", "vote_average": "điểm", "popularity": "độ phổ biến",
    "metascore": "điểm Metacritic", "rotten_tomatoes": "điểm Rotten Tomatoes", "awards": "giải thưởng", "revenue": "doanh thu",
    "budget": "kinh phí",
}
PROTECTED = "Không khóa hay xóa được tài khoản dùng thử và tài khoản quản trị."


def admin_only(x_auth_token: Optional[str] = AuthToken) -> dict:
    admin = require_admin(x_auth_token)
    limiter.check(f"admin:{admin['id']}", limit=240, window_s=60)
    return admin


router = APIRouter(prefix="/api/admin", tags=["Admin"], dependencies=[Depends(admin_only)])
Admin = Depends(admin_only)
PageSize = Query(default=20, ge=1, le=100)
Offset = Query(default=0, ge=0, le=10_000_000)
Search = Query(default="", max_length=100)


def _found(item: Optional[dict], name: str) -> dict:
    if item is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy {name}.")
    return item


@router.get("/session")
def session(admin: dict = Admin):
    return {"id": admin["id"], "username": admin["username"], "display_name": admin["display_name"]}


@router.get("/overview")
def overview():
    return store.summary()


@router.get("/log")
def read_log(limit: int = PageSize, offset: int = Offset):
    entries, total = store.read_log(limit, offset)
    return {"entries": entries, "total": total}


# ---------------------------------------------------------------- AI 1
@router.get("/ai1/models")
async def ai1_models():
    return await models.describe(app_state.chatbot)


@router.get("/ai1/activity")
def ai1_activity(admin: dict = Admin):
    return activity.snapshot(admin["id"])


@router.put("/ai1/serving")
async def change_ai1_model(payload: AdminServingRequest, request: Request, admin: dict = Admin):
    """Đổi mô hình đang phục vụ mọi người dùng."""
    task = next(t for t in (await models.describe(app_state.chatbot))["tasks"] if t["id"] == payload.task)
    wanted = _found(next((c for c in task["choices"] if c["id"] == payload.choice), None), "mô hình này")
    before = next(c["name"] for c in task["choices"] if c["running"])
    with recorded(request, admin, "change_ai1_model", None, f"{task['name']}: {wanted['name']}", f"Trước đó: {before}"):
        try:
            await serving.choose(app_state.chatbot, payload.task, payload.choice)
        except serving.NotRunnable as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    return await models.describe(app_state.chatbot)


@router.post("/ai1/serving/reset")
async def reset_ai1_models(request: Request, admin: dict = Admin):
    with recorded(request, admin, "reset_ai1_models", None, "Mọi mô hình của AI 1"):
        serving.reset()
    return await models.describe(app_state.chatbot)


@router.post("/ai1/trial")
async def ai1_trial(payload: AdminTrialRequest, admin: dict = Admin):
    """Chạy thử một câu do quản trị viên gõ, đi đúng đường của người dùng thật nhưng không kèm hồ sơ của ai."""
    _limit_ai1_runs(admin)
    if payload.kind == "sentiment":
        entry, _ = ai1.find_sentiment(payload.text, trial=True)
    else:
        entry, _ = await ai1.answer_chat(payload.text, activity.EVERY_ADMIN, trial=True)
    return activity.view(entry, admin["id"])


@router.post("/ai1/compare")
async def ai1_compare(payload: AdminCompareRequest, admin: dict = Admin):
    _limit_ai1_runs(admin)
    return {"outcomes": await comparison.compare(app_state.chatbot, payload.task, payload.text)}


def _limit_ai1_runs(admin: dict) -> None:
    limiter.check(f"admin-trial:{admin['id']}", limit=settings.CHAT_LIMIT_PER_MINUTE, window_s=60)


# ---------------------------------------------------------------- phim
@router.get("/movies")
def find_movies(q: str = Search, show: Literal["all", "visible", "hidden"] = "all", limit: int = PageSize, offset: int = Offset):
    movies, total = store.find_movies(q, show, limit, offset)
    return {"movies": movies, "total": total}


@router.post("/movies")
def create_movie(payload: AdminMovieRequest, request: Request, admin: dict = Admin):
    with recorded(request, admin, "create_movie", None, payload.title_vi) as entry:
        saved = store.create_movie(payload.model_dump())
        entry.target_id = saved["id"]
    app_state.catalog_changed()
    return saved


@router.put("/movies/{movie_id}")
def update_movie(movie_id: int, payload: AdminMovieRequest, request: Request, admin: dict = Admin):
    before, after = _found(store.get_movie(movie_id), "bộ phim"), payload.model_dump()
    changed = [name for field, name in MOVIE_FIELD_NAMES.items() if before[field] != after[field]]
    if not changed:
        return before
    with recorded(request, admin, "update_movie", movie_id, before["title_vi"], f"Đổi {', '.join(changed)}"):
        saved = store.update_movie(movie_id, after)
    app_state.catalog_changed()
    return saved


@router.post("/movies/{movie_id}/{action}")
def set_movie_visibility(movie_id: int, action: Literal["hide", "show"], request: Request, admin: dict = Admin):
    title = _found(store.get_movie(movie_id), "bộ phim")["title_vi"]
    with recorded(request, admin, f"{action}_movie", movie_id, title):
        saved = store.set_movie_hidden(movie_id, action == "hide")
    app_state.catalog_changed()
    return saved


# ---------------------------------------------------------------- người dùng
@router.get("/users")
def find_users(q: str = Search, show: Literal["all", "locked", "admin", "registered"] = "all", limit: int = PageSize, offset: int = Offset):
    users, total = store.find_users(q, show, limit, offset)
    return {"users": users, "total": total}


@router.post("/users/{user_id}/lock")
def lock_user(user_id: int, payload: AdminReasonRequest, request: Request, admin: dict = Admin):
    target = _found(store.get_user(user_id), "người dùng")
    with recorded(request, admin, "lock_user", user_id, target["username"], payload.reason):
        _lock(user_id, payload.reason)
    return store.get_user(user_id)


@router.post("/users/{user_id}/unlock")
def unlock_user(user_id: int, request: Request, admin: dict = Admin):
    target = _found(store.get_user(user_id), "người dùng")
    with recorded(request, admin, "unlock_user", user_id, target["username"]):
        store.unlock_user(user_id)
    return store.get_user(user_id)


@router.post("/users/{user_id}/delete")
def delete_user(user_id: int, payload: AdminDeleteUserRequest, request: Request, admin: dict = Admin):
    """Không hoàn tác được nên quản trị viên phải nhập lại mật khẩu của mình. Khóa trước để người đó không ghi thêm gì trong lúc xóa."""
    limiter.check(f"admin-delete:{admin['id']}", limit=10, window_s=300)
    target = _found(store.get_user(user_id), "người dùng")
    with recorded(request, admin, "delete_user", user_id, target["username"], payload.reason):
        if not verify_password(payload.password, store.password_hash_of(admin["id"])):
            raise HTTPException(status_code=400, detail="Mật khẩu của bạn không đúng.")  # không trả 401: giao diện sẽ hiểu nhầm là hết phiên
        _lock(user_id, payload.reason)
        delete_user_account(user_id)
    export_dpo_feedback_jsonl(ARTIFACTS_DIR / "dpo_feedback.jsonl")
    app_state.request_retrain("user_deleted")  # mô hình gợi ý cũng phải quên các lượt chấm vừa xóa
    return {"status": "ok"}


def _lock(user_id: int, reason: str) -> None:
    if not store.lock_user(user_id, reason):
        raise HTTPException(status_code=409, detail=PROTECTED)


# ---------------------------------------------------------------- bình luận
@router.get("/reviews")
def find_reviews(q: str = Search, sentiment: Literal["", "POS", "NEU", "NEG"] = "", limit: int = PageSize, offset: int = Offset):
    reviews, total = store.find_reviews(q, sentiment, limit, offset)
    return {"reviews": reviews, "total": total}


@router.delete("/reviews/{review_id}")
def delete_review(review_id: int, payload: AdminReasonRequest, request: Request, with_rating: bool = False, admin: dict = Admin):
    target = _found(store.get_review(review_id), "bình luận này")
    name = f"{target['author_name']} · {target['movie_title']}"
    with recorded(request, admin, "delete_review_and_rating" if with_rating else "delete_review", review_id, name, payload.reason):
        store.delete_review(target, with_rating)
    if with_rating:
        app_state.request_retrain("rating_deleted")
    return {"status": "ok"}
