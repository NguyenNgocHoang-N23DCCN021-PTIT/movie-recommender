"""Hai mô hình dùng chung sở thích: điều chatbot hiểu được tới trang chủ, và chatbot xếp phim theo gu mà trang chủ biết."""
import shutil
import uuid

import pytest
from fastapi.testclient import TestClient

from app import database
from app.ml.chatbot import _BY_MY_TASTE
from app.ml.situation import read_situation
from app.personal_ranking import POOL_SIZE, Draw, _drawn, _model2
from app.security import limiter
from app.state import app_state

TASTE = "gợi ý phim theo gu của mình"


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    original, copy = database.DB_PATH, tmp_path_factory.mktemp("taste") / "test.db"
    if original.exists():
        shutil.copy(original, copy)
    database.DB_PATH = copy
    from app.main import app
    with TestClient(app) as running:
        yield running
    database.DB_PATH = original


@pytest.fixture(autouse=True)
def no_rate_limit(monkeypatch):
    monkeypatch.setattr(limiter, "check", lambda *_, **__: None)
    monkeypatch.setattr(app_state, "request_retrain", lambda *_, **__: {})  # xếp hạng đọc hồ sơ trực tiếp, không cần chờ học lại


class Viewer:
    def __init__(self, client):
        name = f"taste_{uuid.uuid4().hex[:10]}"
        account = client.post("/api/auth/register", json={"username": name, "password": "Xk9!vbTq22z", "display_name": name}).json()
        self.client, self.id, self.headers = client, account["user"]["id"], {"X-Auth-Token": account["token"]}

    def ask(self, message):
        return self.client.post("/api/chat", json={"user_id": self.id, "message": message, "history": []}, headers=self.headers).json()

    def home(self, top_k=30):
        return [item["movie"] for item in self.client.get(f"/api/recommend/personalized/{self.id}?top_k={top_k}", headers=self.headers).json()["items"]]

    def send(self, path, **body):
        answer = self.client.post(f"/api/{path}", json={"user_id": self.id, **body}, headers=self.headers)
        assert answer.status_code == 200, answer.text
        return answer.json()

    def likes(self, genre, hates):
        movies = database.get_all_movies()
        for wanted, other, stars in ((genre, hates, 5), (hates, genre, 1)):
            for movie in [m for m in movies if wanted in m["genres"] and other not in m["genres"]][:5]:
                self.send("interactions/rate", movie_id=movie["id"], rating=stars)
        return self


def _ids(movies):
    return [m["id"] for m in movies]


def test_chat_taste_reaches_the_home_page(client):
    viewer = Viewer(client)
    answer = viewer.ask("hôm nay mình buồn, muốn xem phim hài hước, không thích phim kinh dị")
    assert answer["profile_updated"]
    after = viewer.home()
    assert not any("Kinh dị" in m["genres"] for m in after)
    assert sum("Hài hước" in m["genres"] for m in after[:10]) >= 4
    assert {e["event_type"] for e in database.get_user_events(viewer.id, limit=5)} == {"chat_like", "chat_dislike"}


def test_review_feeling_reaches_model_2(client):
    viewer = Viewer(client)
    movie = viewer.home()[0]
    viewer.send("interactions/review", movie_id=movie["id"], content="Phim dở tệ, kịch bản nhạt nhẽo, xem phí thời gian")
    assert database.get_user_events(viewer.id, limit=1)[0]["event_type"] == "review_neg"
    assert movie["id"] not in _ids(viewer.home())


def test_chatbot_follows_the_home_page(client):
    fan = Viewer(client).likes("Hành động", "Lãng mạn")
    for _ in range(4):  # mỗi lần hỏi là một lượt bốc khác
        films = _ids(fan.ask(TASTE)["recommended_movies"])
        assert films and films == _ids(fan.home())[:len(films)]
        assert not set(films) & {movie_id for movie_id, _ in database.get_user_ratings(fan.id)}


def test_draws_follow_taste(client):
    """Đếm trên 60 lượt bốc cố định: người mê hành động gặp phim hành động nhiều hơn người mê lãng mạn, và ngược lại."""
    def share(likes, hates, genre):
        user = database.get_user_by_id(Viewer(client).likes(likes, hates).id)
        return sum(genre in item["movie"]["genres"] for seed in range(60) for item in _drawn(user, Draw(seed))[:4])

    for genre in ("Hành động", "Lãng mạn"):
        assert share(genre, {"Hành động": "Lãng mạn", "Lãng mạn": "Hành động"}[genre], genre) > share({"Hành động": "Lãng mạn", "Lãng mạn": "Hành động"}[genre], genre, genre)


def test_dismissed_film_is_gone_from_both(client):
    viewer = Viewer(client).likes("Hành động", "Lãng mạn")
    film = viewer.ask(TASTE)["recommended_movies"][0]["id"]
    viewer.send("recommend/dismiss", movie_id=film)
    assert film not in _ids(viewer.ask(TASTE)["recommended_movies"]) and film not in _ids(viewer.home())


@pytest.mark.parametrize("message", ["hôm nay mình buồn, muốn xem phim nhẹ nhàng", "mình đang buồn, gợi ý phim đi"])
def test_asked_mood_beats_taste(client, message):
    """Siêu Lừa Gặp Siêu Lầy vừa là phim hành động vừa nhẹ nhàng nên vẫn hợp, vì vậy xét tâm trạng của phim chứ không xét thể loại."""
    fan = Viewer(client).likes("Hành động", "Lãng mạn")
    for _ in range(5):
        films = [database.get_movie_by_id(m["id"]) for m in fan.ask(message)["recommended_movies"]]
        assert films and all({"nhẹ nhàng", "chữa lành", "ấm áp", "truyền cảm hứng"} & set(m["moods"]) for m in films)
        assert not any("buồn" in m["moods"] for m in films)


def test_sad_films_are_still_found_when_asked_for(client):
    films = [database.get_movie_by_id(m["id"]) for m in Viewer(client).ask("gợi ý phim buồn")["recommended_movies"]]
    assert films and "buồn" in films[0]["moods"]


def test_home_row_changes_only_after_an_answer_with_films(client):
    viewer = Viewer(client).likes("Hành động", "Lãng mạn")
    row = _ids(viewer.home(12))
    assert row == _ids(viewer.home(12))  # tải lại trang không đổi
    for message in ("ai đạo diễn Inception", "mình đang sửa xe"):
        assert not viewer.ask(message)["home_updated"] and _ids(viewer.home(12)) == row
    rows = []
    for _ in range(4):
        answer = viewer.ask("gợi ý phim Mỹ")
        rows.append(_ids(viewer.home(12)))
        assert answer["home_updated"] and rows[-1][:4] == _ids(answer["recommended_movies"])
    assert len({tuple(r) for r in rows}) > 1


def test_draw_stays_among_high_scores(client):
    viewer = Viewer(client).likes("Hành động", "Lãng mạn")
    user = database.get_user_by_id(viewer.id)
    best = {item["movie"]["id"] for item in _model2(user, 60, explore=False)["items"][:POOL_SIZE]}
    rows = [[item["movie"]["id"] for item in _drawn(user, Draw(seed))[:10]] for seed in range(8)]
    assert all(set(row) <= best for row in rows) and len({tuple(row) for row in rows}) > 4


def test_situation_goes_through_both_models(client):
    viewer = Viewer(client).likes("Hành động", "Lãng mạn")
    answer = viewer.ask("mình đang ăn cơm với gia đình")
    films = answer["recommended_movies"]
    assert films and all({"gia đình", "ấm áp", "vui vẻ"} & set(database.get_movie_by_id(m["id"])["moods"]) for m in films)
    assert _ids(viewer.home())[:len(films)] == _ids(films)
    assert set(database.get_user_by_id(viewer.id)["today_moods"]) == {"gia đình", "ấm áp", "vui vẻ"}
    assert viewer.ask("có phim gì hay không")["recommended_movies"]  # đã kể rồi thì không hỏi lại


def test_latest_wish_replaces_the_earlier_one(client):
    viewer = Viewer(client)
    viewer.ask("mới thi xong mệt quá")
    viewer.ask("gợi ý phim hành động")
    assert database.get_user_by_id(viewer.id)["today_moods"] == ["Hành động"]


def test_guest_is_served_from_the_sentence_alone(client):
    answer = client.post("/api/chat", json={"message": "tối nay người yêu qua nhà mình", "history": []}).json()
    assert answer["recommended_movies"] and not answer["home_updated"] and "ranked" not in answer


@pytest.mark.parametrize("message, name", [
    ("mình đang ăn cơm với gia đình", "family"), ("mới thi xong mệt quá", "exam_done"), ("đang trông con nhỏ", "child"), ("mình mới chia tay", "breakup"),
    ("cuối tuần này bạn bè qua nhà chơi", "friends"), ("mình đang không ngủ được", "sleepless"), ("mình mới cãi nhau với sếp", "quarrel"),
    ("my girlfriend is coming over tonight", "couple"), ("just finished my exams, so tired", "exam_done"), ("it's raining and I'm home alone", "cosy"),
    ("mình đang sửa xe", None), ("mình không mệt", None), ("bạn có mệt không", None), ("gia đình mình ở Huế", None), ("chồng mình về muộn", None),
    ("hôm nay trời đẹp ghê", None), ("mình buồn ngủ quá", None), ("mình đang học lái xe", None),
])
def test_read_situation(message, name):
    found = read_situation(message)
    assert (found.name if found else None) == name


def test_unknown_taste_is_said_plainly(client):
    answer = client.post("/api/chat", json={"message": TASTE, "history": []}).json()
    assert "chưa biết gu của bạn" in answer["reply"] and answer["recommended_movies"]


@pytest.mark.parametrize("message, by_taste", [
    ("Thôi gợi ý luôn theo gu của mình đi", True), ("Surprise me", True), ("phim nào hợp với mình", True),
    ("gợi ý phim hài hước", False), ("phim về sở thích sưu tầm tem", False), ("phim theo chân thám tử", False),
])
def test_taste_wording(message, by_taste):
    assert bool(_BY_MY_TASTE.search(message)) is by_taste
