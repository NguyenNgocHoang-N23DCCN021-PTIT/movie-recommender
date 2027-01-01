"""Kiểm thử các sửa lỗi của bản nâng cấp 2 mô hình (chạy: cd backend && python -m pytest -q tests/test_model_upgrade.py)."""

import shutil
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ml.chatbot import MovieRAGChatbot  # noqa: E402
from app.ml.query_understanding import RuleQueryParser  # noqa: E402


@pytest.fixture(scope="module")
def parser():
    return RuleQueryParser()


# ------------------------------------------------------------------ Model 1: hiểu câu hỏi
@pytest.mark.parametrize(
    "q, inc, exc",
    [
        ("tối mai xem gì vui vui", set(), set()),                       # 'mai' không còn bị hiểu là 'ma'
        ("hai đứa mình muốn xem phim gì đó", set(), set()),             # 'hai' (số) không phải 'hài'
        ("không kinh dị, muốn xem hài", {"Hài hước"}, {"Kinh dị"}),     # phủ định dừng ở dấu phẩy
        ("không muốn xem kinh dị mà muốn xem hài", {"Hài hước"}, {"Kinh dị"}),
        ("có phim lãng mạn nào hay không", {"Lãng mạn"}, set()),        # 'không' cuối câu = câu hỏi
        ("phim hành động không quá bạo lực", {"Hành động"}, set()),     # 'không quá' = làm nhẹ
        ("phim kinh dị nhưng đừng có ma", {"Kinh dị"}, set()),
        ("phim hai huoc", {"Hài hước"}, set()),                          # không dấu
        ("phim rom-com", {"Lãng mạn", "Hài hước"}, set()),
    ],
)
def test_parser_v2(parser, q, inc, exc):
    r = parser.parse(q)
    assert set(r.included_genres) == inc
    assert set(r.excluded_genres) == exc


def test_country_negation(parser):
    r = parser.parse("không xem phim Hàn, thích phim Mỹ")
    assert r.countries == ["Mỹ"] and r.excluded_countries == ["Hàn Quốc"]
    # 'chủ nhật', 'sinh nhật' không được hiểu nhầm thành Nhật Bản
    assert "Nhật Bản" not in parser.parse("tối chủ nhật xem phim gì nhỉ").countries
    assert "Nhật Bản" not in parser.parse("sinh nhật đi xem phim với bạn").countries


def test_override_rule(parser):
    assert "Việt Nam" in parser.parse("phim do Trấn Thành đóng").countries


# ------------------------------------------------------------------ Model 1: ý định
@pytest.mark.parametrize(
    "msg, gold",
    [
        ("haha bạn vui tính ghê", "chitchat"),
        ("xin chào", "chitchat"),
        ("gợi ý phim đi", "clarify_movie"),
        ("phim của Tom Cruise", "recommend_movie"),
        ("phim ngắn dưới 90 phút", "recommend_movie"),
        ("phim không kinh dị", "recommend_movie"),
        ("hôm qua mua đôi giày chạy bộ đi êm chân ghê", "chitchat"),
        ("toi nay ranh khong biet mo phim gi len xem", "clarify_movie"),
    ],
)
def test_intent_v2(parser, msg, gold):
    assert MovieRAGChatbot._classify_intent(msg, parser.parse(msg).to_dict(), []) == gold


# ------------------------------------------------------------------ Model 1: cảm xúc
@pytest.fixture(scope="module")
def nlp():
    from app.ml.vietnamese_nlp import VietnameseNLP

    return VietnameseNLP()


@pytest.mark.parametrize(
    "text, gold",
    [
        ("Phim không hề dở như lời đồn.", "POS"),
        ("Không hay như mình nghĩ.", "NEG"),
        ("Hình ảnh đẹp nhưng kịch bản quá tệ.", "NEG"),
        ("Phim không tệ nhưng cũng không xuất sắc.", "NEU"),
        ("Phim dài khoảng 2 tiếng.", "NEU"),
        ("Phim đỉnh của chóp luôn", "POS"),
        ("Phim có thời lượng khoảng 1 giờ 50 phút, phù hợp khán giả từ 13 tuổi trở lên.", "NEU"),
        ("Phim lấy cảm hứng từ cuốn hồi ký xuất bản năm 2012 của một nhà báo.", "NEU"),
        ("Trailer cắt cảnh nào cũng đỉnh mà vô phim thật nhạt toẹt, đúng kiểu lừa tình.", "NEG"),
    ],
)
def test_sentiment_v2(nlp, text, gold):
    assert nlp.analyze_sentiment(text).label == gold


# ------------------------------------------------------------------ API: xác thực + retrain nền
@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from app.config import DB_PATH, settings

    backup = tmp_path_factory.mktemp("db") / "cinemind.db"
    if DB_PATH.exists():
        shutil.copy(DB_PATH, backup)
    settings.RETRAIN_DEBOUNCE_SECONDS = 0.2
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c
    if backup.exists():
        shutil.copy(backup, DB_PATH)


def test_rate_requires_session(client):
    assert client.post("/api/interactions/rate", json={"user_id": 2, "movie_id": 1, "rating": 0.5}).status_code == 401


def test_rate_cannot_impersonate(client):
    tok = client.post("/api/auth/demo/1").json()["token"]
    r = client.post("/api/interactions/rate", json={"user_id": 2, "movie_id": 1, "rating": 0.5}, headers={"X-Auth-Token": tok})
    assert r.status_code == 403


def test_rate_is_fast_and_retrains_in_background(client):
    from app.state import app_state

    tok = client.post("/api/auth/demo/1").json()["token"]
    v0 = app_state.retrain_status["model_version"]
    t = time.time()
    r = client.post("/api/interactions/rate", json={"user_id": 1, "movie_id": 2, "rating": 4.0}, headers={"X-Auth-Token": tok})
    assert r.status_code == 200
    assert time.time() - t < 1.0  # không còn train lại trong request
    for _ in range(120):
        if app_state.retrain_status["model_version"] > v0 and not app_state.retrain_status["running"]:
            break
        time.sleep(0.25)
    assert app_state.retrain_status["model_version"] > v0


def test_chat_trap_does_not_pollute_profile(client):
    tok = client.post("/api/auth/demo/1").json()["token"]
    r = client.post("/api/chat", json={"user_id": 1, "message": "tối mai xem gì vui vui", "history": []},
                    headers={"X-Auth-Token": tok}).json()
    assert "Kinh dị" not in r["nlp_analysis"]["included_genres"]
    assert "Kinh dị" not in r["synced_signals"]["excluded_genres"]
