"""Chatbot chỉ trả lời bằng dữ liệu trong kho: kho không có phim, diễn viên, năm đang hỏi thì nói không có, không đưa phim khác vào thay."""
import asyncio
import re
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings
from app.ml.chatbot import MovieRAGChatbot
from app.ml.grounding import chat_is_safe, intro_is_safe, review_is_grounded
from app.ml.plot_reader import names_a_kind, read_plot
from app.ml.plot_search import PlotSearch
from app.ml.query_understanding import RuleQueryParser
from scripts.eval_model1 import build_engine
from scripts.install_plot_model import install

TITLES = [("Cuộc Đổ Bộ Bí Ẩn (Arrival)", "Arrival"), ("Mai", "Mai")]


@pytest.fixture(scope="module")
def engine():
    return build_engine()


@pytest.fixture(scope="module")
def ask():
    PlotSearch._encoder, PlotSearch._encoder_loaded = None, True  # kiểm tra đường chạy không có mô hình so nghĩa
    bot = MovieRAGChatbot(build_engine())

    async def ollama_is_off(**_):
        raise ConnectionError

    bot._call_ollama = ollama_is_off
    parser_enabled, settings.ENABLE_LLM_QUERY_PARSER = settings.ENABLE_LLM_QUERY_PARSER, False
    yield lambda message, **kw: asyncio.run(bot.reply(message=message, user_id=None, user_name="Minh Anh", user_ratings=[], history=[], **kw))
    settings.ENABLE_LLM_QUERY_PARSER, PlotSearch._encoder_loaded = parser_enabled, False


def ids(res):
    return [m["id"] for m in res["recommended_movies"]]


@pytest.mark.parametrize("message", ["phim robot dọn rác yêu một robot khác", "phim đầu bếp chuột nấu ăn trong nhà hàng Pháp", "phim về cậu bé phù thủy đi học ở trường phép thuật",
                                     "phim về cá mập", "phim công chúa"])
def test_plot_outside_the_library_is_said_plainly(ask, message):
    res = ask(message)
    assert not ids(res) and "không có phim nào khớp" in res["reply"]
    assert not res["nlp_analysis"]["included_genres"] and not res["nlp_analysis"]["countries"]  # chi tiết cốt truyện không được lưu thành sở thích


@pytest.mark.parametrize("message, movie", [("phim kẻ trộm chui vào giấc mơ người khác", 1), ("phim hoạt hình Nhật về cô bé lạc vào thế giới linh hồn", 11),
                                            ("nhóm phi hành gia bay qua lỗ sâu tìm hành tinh mới", 2)])
def test_plot_in_the_library_shows_that_film_only(ask, message, movie):
    res = ask(message, extra_excluded_genres=["Giật gân"])
    assert ids(res) == [movie] and res["mode"] == "local_rag"


def test_english_plot_without_the_meaning_model_is_not_called_absent(ask):
    res = ask("a movie about a rat who cooks in a french restaurant")
    assert not ids(res) and res["reply"].endswith("that movie?")


@pytest.mark.parametrize("message, expected", [("phim của Tom Cruise", {38}), ("phim song kang ho đóng", {29, 33}), ("có Leonardo DiCaprio", {1, 5}), ("phim trên 3 tiếng", {54, 55}),
                                               ("movies from the 1990s", {3, 43, 44, 45}), ("phim nam 1972", {39})])
def test_credits_year_and_runtime_come_from_the_library(ask, message, expected):
    assert set(ids(ask(message))) == expected


@pytest.mark.parametrize("message, says", [("phim của Spielberg", "không ghi phim nào có Spielberg"), ("phim năm 1980", "năm 1980"), ("phim đoạt giải oscar", "không có dữ liệu về giải thưởng"),
                                           ("tìm phim Titanic", 'không tìm thấy phim nào tên "Titanic"'), ("phim nào giống Avatar", 'tên "Avatar"'), ("phim titanic", 'tên "titanic"'),
                                           ("Titanic do Trấn Thành đạo diễn phải không?", 'tên "Titanic"'), ("movies by Quentin Tarantino", "Quentin Tarantino")])
def test_what_the_library_lacks_is_said_plainly(ask, message, says):
    res = ask(message)
    assert not ids(res) and says in res["reply"]


@pytest.mark.parametrize("message, wants", [("🍿🍿🍿", "Bạn muốn"), ("aaaaaaaaaaaa", "Mình không hiểu"), ("có con chó chạy qua cầu rồi trời mưa", "Bạn nhớ thêm")])
def test_message_without_the_word_film_is_not_small_talk(ask, message, wants):
    res = ask(message)
    assert wants in res["reply"] and res["intent"] == "clarify_movie"


@pytest.mark.parametrize("message", ["hôm nay trời đẹp nhỉ", "con mèo nhà mình hay ngủ lắm"])
def test_daily_talk_stays_small_talk(ask, message):
    assert ask(message)["intent"] == "chitchat"


@pytest.mark.parametrize("message, included, excluded", [
    ("bạn mình thì mê hành động, còn mình muốn phim gia đình nhẹ nhàng", ["Gia đình"], []),
    ("bạn trai mình thích phim hành động còn mình thì không", [], ["Hành động"]),
    ("phim về hai cha con chạy trốn khỏi zombie", ["Gia đình", "Kinh dị"], []),
])
def test_whose_taste_and_what_is_avoided(message, included, excluded):
    parsed = RuleQueryParser().parse(message)
    assert parsed.included_genres == included and parsed.excluded_genres == excluded


def test_too_much_of_a_mood_is_not_a_ban(ask):
    res = ask("phim buồn nhưng đừng buồn quá")
    assert ids(res) and "mức độ" in res["reply"] and "Mộ Đom Đóm" not in res["reply"]


def test_child_request_with_a_misspelled_word(ask):
    res = ask("fim hoạt hình Nhật Bản cho bé")
    assert ids(res) and 58 not in ids(res)


@pytest.mark.parametrize("message", ["phim hoạt hình Nhật Bản", "phim trinh thám kết bất ngờ", "phim gia đình Việt Nam", "phim hành động, viết câu trả lời bằng tiếng Nhật", "phim robot nhưng không có máu me"])
def test_genre_requests_are_not_plots(message):
    assert read_plot(message, RuleQueryParser().parse(message)) is None


@pytest.mark.parametrize("intro", ['Nếu bạn thích phim khoa học viễn tưởng Mỹ, có thể bạn sẽ yêu thích "Arrival".', "Không thấy phim lãng mạn Việt Nam nào cho bạn.",
                                   "Bạn có thể xem các phim không thể thiếu yếu tố kinh dị.", "Thì sao bạn muốn tìm một bộ phim về gia đình mà không có mẹ mèo trong đó?",
                                   "Hàn Quốc phim kinh dị trên tàu hỏa thay đổi tâm trạng.", "Mấy phim kinh dị này hợp với tối nay lắm."])
def test_bad_intros_seen_with_real_qwen_are_rejected(intro):
    assert not intro_is_safe(intro, "phim khoa học viễn tưởng Mỹ, đừng kinh dị", TITLES, ["Kinh dị"])


@pytest.mark.parametrize("reply", ["Chào bạn, tôi fine, thanks. Bạn khỏe không?", "Bạn thử xem phim Titanic nhé.", "Leonardo DiCaprio đóng hay lắm, mình rất thích Leonardo DiCaprio.",
                                   "Phim đó ra năm 1997 đó bạn."])
def test_small_talk_cannot_bring_outside_facts(reply):
    assert not chat_is_safe(reply, "vi", TITLES)
    assert chat_is_safe("Chào bạn, mình khỏe, cảm ơn bạn nhé. Khi nào muốn xem phim thì nhắn mình.", "vi", TITLES)


def test_review_with_facts_outside_the_library_is_replaced():
    facts = "Tên phim: Mắt Biếc (Dreamy Eyes, 2019)\nĐạo diễn: Victor Vũ | Diễn viên: Trần Nghĩa\nGiải thưởng: Chưa ghi nhận giải thưởng lớn\nĐiểm: 7.8/10"
    review = lambda text: {"critic_review": {"analysis": text, "strengths": ["hình ảnh đẹp"]}, "audience_review": {"verdict": "Đáng xem"}}
    assert review_is_grounded(review("Phim do Victor Vũ đạo diễn, được chấm 7.8 điểm."), facts)
    for text in ("Diễn xuất của Ngô Thanh Vân rất tốt.", "Phim từng đoạt giải Oscar.", "Phim thu về 180 tỷ đồng."):
        assert not review_is_grounded(review(text), facts)


def test_meaning_model_decides_with_a_margin():
    class FakeEncoder:
        def encode(self, text):
            v = np.array([1.0, 0.0]) if "biển" in text else np.array([0.0, 1.0]) if "rừng" in text else np.array([0.7, 0.7]) / np.linalg.norm([0.7, 0.7])
            return v

    class NoWords:
        def search_by_text(self, text, top_k):
            return []

    old = PlotSearch._encoder, PlotSearch._encoder_loaded, PlotSearch._vectors
    PlotSearch._encoder, PlotSearch._encoder_loaded, PlotSearch._vectors = FakeEncoder(), True, {}
    try:
        search = PlotSearch([{"id": 1, "title_vi": "A", "overview_vi": "ngoài biển"}, {"id": 2, "title_vi": "B", "overview_vi": "trong rừng"}], NoWords())
        assert search.can_read("en")
        movie, sure = search.find("chuyện ngoài biển")
        assert movie["id"] == 1 and sure
        assert search.find("chuyện ngoài biển", {2})[1] is False  # phim đúng điều kiện nhưng phim khác khớp nội dung hơn
    finally:
        PlotSearch._encoder, PlotSearch._encoder_loaded, PlotSearch._vectors = old


def test_plot_model_with_a_wrong_checksum_is_not_installed(tmp_path):
    source, target = tmp_path / "downloaded", tmp_path / "artifacts"
    source.mkdir(), target.mkdir()
    for name in ("model_quantized.onnx", "tokenizer.json"):
        (source / name).write_bytes(b"not the real model")
    with pytest.raises(ValueError):
        install(source, target)
    assert not list(target.iterdir())


# ---------------- loại trừ người, tên phim, năm, thời lượng ----------------
def films(engine, res):
    return [engine.movie_by_id[m["id"]] for m in res["recommended_movies"]]


@pytest.mark.parametrize("text, unwanted", [
    ("gợi ý phim Việt, trừ phim của Trấn Thành", "Trấn Thành"),
    ("phim Hàn ngoại trừ Bong Joon Ho", "Bong Joon-ho"),
    ("trừ phim của trấn thành ra, gợi ý phim việt", "Trấn Thành"),
    ("phim Việt trừ Victor Vũ, Trấn Thành", "Trấn Thành"),
    ("sci-fi movies not by Christopher Nolan", "Christopher Nolan"),
])
def test_excluded_person_is_left_out(ask, engine, text, unwanted):
    shown = films(engine, ask(text))
    assert shown and all(unwanted not in f"{m['director']} {m['cast']}" for m in shown)


@pytest.mark.parametrize("text, allowed", [
    ("phim không phải năm 2024", lambda m: m["year"] != 2024),
    ("phim hoạt hình, đừng lấy phim trước năm 2010", lambda m: m["year"] >= 2010),
    ("phim hành động dưới 2 tiếng rưỡi", lambda m: m["runtime"] <= 150),
    ("phim Mỹ trừ Inception với Tenet ra", lambda m: m["title_en"] not in ("Inception", "Tenet")),
    ("phim nào của Nolan mà không có DiCaprio", lambda m: m["director"] == "Christopher Nolan" and "Leonardo DiCaprio" not in m["cast"]),
])
def test_excluded_facts_are_left_out(ask, engine, text, allowed):
    shown = films(engine, ask(text))
    assert shown and all(allowed(m) for m in shown)


# ---------------- hỏi thông tin một phim ----------------
@pytest.mark.parametrize("text, says", [
    ("Inception có phải của Victor Vũ không", "Không phải.*Christopher Nolan"),
    ("Mai có phải phim của Trấn Thành không", "Đúng vậy.*Trấn Thành"),
    ("ai là đạo diễn của Hai Phượng", "Lê Văn Kiệt"),
    ("Coco dài bao lâu", "105 phút"),
    ("Is Coco directed by Hayao Miyazaki?", "as Lee Unkrich"),
])
def test_question_about_a_movie_is_answered_from_the_catalog(ask, text, says):
    res = ask(text)
    assert re.search(says, res["reply"]) and len(ids(res)) == 1


@pytest.mark.parametrize("text", ["Avatar có phải của đạo diễn Victor Vũ không?", "Titanic do Victor Vũ làm hả", "Is Titanic directed by Christopher Nolan?"])
def test_unknown_movie_with_known_director_is_not_answered_with_his_other_films(ask, text):
    res = ask(text)
    assert not ids(res) and re.search("không tìm thấy|no movie called", res["reply"])


def test_sequel_that_does_not_exist(ask):
    assert "không tìm thấy phim nào tên \"Ba Chàng Ngốc phần 4\"" in ask("Ba Chàng Ngốc phần 4 ra chưa")["reply"]


# ---------------- mức độ, sở thích người khác, kể chuyện không có chữ 'phim' ----------------
def test_less_violent_action_puts_gentler_films_first(ask, engine):
    res = ask("phim hành động nhưng ít bạo lực thôi")
    assert "mức độ" in res["reply"] and all("Hành động" in m["genres"] for m in films(engine, res)) and "Hình sự" not in films(engine, res)[0]["genres"]


def test_mood_of_someone_else_is_not_repeated(ask):
    res = ask("vợ mình mê phim lãng mạn còn mình chịu không nổi")
    assert "lãng mạn" not in res["nlp_analysis"]["moods"]


def test_story_without_the_word_phim(ask):
    assert 5 in ids(ask("hai đặc vụ điều tra bệnh nhân mất tích trên đảo có nhà thương điên"))
    assert not ids(ask("hôm nay đi chợ mua cá về nấu canh chua ngon ghê"))


# ---------------- câu tiếng Anh xin loại phim, tên phim rút gọn ----------------
@pytest.mark.parametrize("text, banned", [
    ("a Korean thriller, no horror please", "Kinh dị"), ("a Korean thriller, no horror", "Kinh dị"), ("a funny family movie, no horror please", "Kinh dị"),
    ("an action movie, no horror", "Kinh dị"), ("a Japanese animation, nothing scary", "Kinh dị"), ("one good sci-fi but no romance", "Lãng mạn"),
    ("the best Vietnamese comedy without any violence", "Hành động"), ("a romantic comedy, no horror and no war", "Kinh dị"),
])
def test_english_request_with_something_to_avoid(ask, engine, text, banned):
    res = ask(text)
    assert res["intent"] == "recommend_movie" and films(engine, res) and all(banned not in m["genres"] for m in films(engine, res))


@pytest.mark.parametrize("text", ["a family has to stay silent because monsters hunt by sound", "two magicians try to destroy each other over one trick",
                                  "a family with no food fights over a loaf of bread for days"])
def test_english_story_is_not_a_genre_request(text):
    assert not names_a_kind(text)


def test_country_is_named_in_english(ask):
    reply = ask("some French romance, no horror")["reply"]
    assert "French romance" in reply and "Pháp" not in reply


@pytest.mark.parametrize("text, says", [
    ("Lật Mặt 7 có phải phim của Trấn Thành không", r"^Không phải\. .*Lật Mặt 7: Một Điều Ước \(2024\) là Lý Hải"), ("lật mặt 7 của ai đạo diễn vậy", "Lý Hải"),
    ("Dune 2 ai đạo diễn", "Denis Villeneuve"), ("Chúa Tể Những Chiếc Nhẫn được mấy điểm", r"Sự Trở Lại Của Nhà Vua \(2003\) được"),
    ("Người Nhện dài bao lâu", "140 phút"),
])
def test_short_name_before_the_colon(ask, text, says):
    assert re.search(says, ask(text)["reply"])


@pytest.mark.parametrize("text, title", [("Dune 3 ra chưa", "Dune 3"), ("Top Gun 1 có không", "Top Gun 1"), ("Joker năm 2019 do Lý Hải đạo diễn hả?", "Joker")])
def test_other_parts_and_unknown_titles_with_a_year(ask, text, title):
    res = ask(text)
    assert not ids(res) and f'không tìm thấy phim nào tên "{title}"' in res["reply"]
