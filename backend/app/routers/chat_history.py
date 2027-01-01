"""/api/chat/history của cách chạy một khối, cùng đường và cùng quy tắc với api-gateway."""

from typing import Annotated, Optional

from fastapi import APIRouter, HTTPException, Path

from app import chat_history
from app.auth import AuthToken, resolve_user_id
from app.config import ARTIFACTS_DIR
from app.database import export_dpo_feedback_jsonl, get_user_by_id
from app.schemas import SaveChatRequest

router = APIRouter(prefix="/api/chat")
RowId = Annotated[int, Path(ge=1, lt=2**63)]


def _owner_id(token: Optional[str], claimed_id: int) -> int:
    user_id = resolve_user_id(claimed_id, token)
    if get_user_by_id(user_id)["is_demo"]:
        raise HTTPException(status_code=403, detail="Tài khoản dùng thử có nhiều người dùng chung nên không lưu đoạn chat.")
    return user_id


def _refresh_training_file() -> None:
    export_dpo_feedback_jsonl(ARTIFACTS_DIR / "dpo_feedback.jsonl")  # tệp huấn luyện cũng phải bỏ câu vừa xóa


@router.get("/history")
def read_history(user_id: int, x_auth_token: Optional[str] = AuthToken):
    return chat_history.read(_owner_id(x_auth_token, user_id))


@router.post("/history")
def save_history(payload: SaveChatRequest, x_auth_token: Optional[str] = AuthToken):
    return chat_history.save(_owner_id(x_auth_token, payload.user_id), [t.model_dump() for t in payload.turns])


@router.delete("/history")
def delete_history(user_id: int, x_auth_token: Optional[str] = AuthToken):
    chat_history.delete_all(_owner_id(x_auth_token, user_id))
    _refresh_training_file()
    return {"status": "ok"}


@router.delete("/history/turns/{turn_id}")
def delete_turn(turn_id: RowId, user_id: int, x_auth_token: Optional[str] = AuthToken):
    res = chat_history.delete_turn(_owner_id(x_auth_token, user_id), turn_id)
    _refresh_training_file()
    return res


@router.delete("/feedback/{feedback_id}")
def delete_feedback(feedback_id: RowId, user_id: int, x_auth_token: Optional[str] = AuthToken):
    chat_history.delete_vote(_owner_id(x_auth_token, user_id), feedback_id)
    _refresh_training_file()
    return {"status": "ok"}
