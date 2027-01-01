"""Câu hỏi nối tiếp: 'đạo diễn phim đó là ai', 'nó dài bao lâu', 'what year is it from' sau khi chatbot vừa nói về một phim.

Chỉ đọc lịch sử của cuộc chat đang mở do web gửi kèm. Từ lịch sử chỉ lấy ra phim có trong kho (chatbot luôn viết tên kèm năm)
hoặc tên phim vừa báo là không có; mọi chữ khác trong lịch sử không được dùng.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from app.ml.language import detect_language
from app.ml.movie_info import asked_fields, answer_question, name_replaced, names_a_film
from app.ml.query_understanding import tidy_input

LOOK_BACK = 6  # số tin nhắn gần nhất được xét khi tìm 'phim đó'; tìm danh sách để đếm thứ tự thì xét cả lịch sử được gửi
_ORDER = {"đầu": 0, "đầu tiên": 0, "thứ nhất": 0, "số 1": 0, "first": 0, "thứ hai": 1, "thứ 2": 1, "số 2": 1, "second": 1,
          "thứ ba": 2, "thứ 3": 2, "số 3": 2, "third": 2, "cuối": -1, "cuối cùng": -1, "last": -1}
_ORDINAL = re.compile(r"(?<!\w)(?:(?:bộ )?(?:phim|bộ|cái) (?P<vi>đầu tiên|đầu|thứ nhất|thứ hai|thứ ba|thứ [23]|số [123]|cuối cùng|cuối)|the (?P<en>first|second|third|last) (?:one|movie|film))(?!\w)", re.IGNORECASE)
# 'the movie Gladiator', 'phim trên con tàu' không phải là phim vừa nhắc
_THE_MOVIE = r"the (?:movie|film)(?=\s*(?:[?.!,]|$)|\s+(?:is|was|has|have|any|good|worth|come|came|released|about\W*$))"
_ABOVE = r"trên(?=\s*(?:[?.!,]|$)|\s+(?:ai|do|của|là|có|dài|năm|chiếu|mấy|bao|được|nói)(?!\w))"
_STRONG = re.compile(rf"(?<!\w)(?:(?:bộ )?(?:phim|bộ) (?:đó|này|ấy|kia|đấy|{_ABOVE}|vừa rồi|lúc nãy|hồi nãy|vừa nói)|(?:that|this) (?:movie|film|one)|{_THE_MOVIE})(?!\w)", re.IGNORECASE)
_WEAK = re.compile(r"(?<!\w)(?:nó|it)(?!\w)", re.IGNORECASE)
_SIMILAR = r"(?:giống(?: như)?|tương tự(?: như)?|kiểu(?: như)?|similar to|like)"
_LIKE_THAT = re.compile(rf"(?<!\w)(?P<how>{_SIMILAR}) (?:(?:bộ )?(?:phim|bộ) (?:đó|này|ấy|kia|đấy|trên|vừa rồi)|vậy|thế|nó|(?:that|this)(?: (?:movie|film|one))?|it)(?!\w)", re.IGNORECASE)
_SIMILAR_ALONE = re.compile(r"^(?:(?:có|còn|cho|gợi ý|tìm|kiếm|thêm|mình|tôi|em|vài|mấy|một) )*phim (?:nào )?tương tự(?: (?:không|đi|nha|nhé|với|nữa))*[ ?.!]*$|^(?:(?:suggest|recommend|show|find|any|me) )*(?:something|movies?|films?|one) similar[ ?.!]*$|^similar (?:movies|films|ones)[ ?.!]*$", re.IGNORECASE)
_AGREES = re.compile(r"^(?:có|ok|oke|okay|ừ|ờ|được|đồng ý|yes|yeah|yep|sure)(?: (?:có|đi|nha|nhé|bạn|please|chứ|ạ|luôn|gợi ý))*[ .!]*$", re.IGNORECASE)
_OFFERED_SIMILAR = ("Bạn muốn mình gợi ý phim tương tự không?", "Want me to suggest something similar?")
_WHAT_ABOUT = re.compile(r"^(?:(?:(?:thế|vậy) )?(?:còn|what about|how about|and) )?#(?: (?:thì (?:sao|thế nào)|sao|thế nào))?[ ?.!]*$", re.IGNORECASE)
_CLAIM = re.compile(r"(?:không|chưa|đúng|phải|right|correct)\s*(?:vậy|nhỉ|ạ|ta|bạn)?\s*[?.!]*\s*$|\?\s*$", re.IGNORECASE)
_SAYS_WHAT_IT_IS = re.compile(r"# (?:có phải |không phải )?(?:là|của)(?!\w)|^(?:is|was) #", re.IGNORECASE)
_NOT_FOUND = re.compile(r"(?:phim nào tên|no movie called|a movie called) \"([^\"\n]{1,60})\"")
# Bỏ phần đang hỏi đi mà chỉ còn những chữ này thì câu không nói thêm chuyện gì khác, đủ chắc là hỏi về phim vừa nhắc
_FILLERS = set("# phim bộ lâu là thì vậy thế nhỉ ạ à ta bạn ơi còn có không cho mình hỏi biết ai gì nào của do được ra mắt chiếu hả nha nhé với và mà năm vào bởi kho trong tổng cộng khoảng "
               "is was are the a an of in by from it its and so then please do you know tell me movie film did does come out to s for be watch really".split())


@dataclass
class FollowUp:
    films: List[dict] = field(default_factory=list)  # phim được hỏi tới
    question: str = ""  # câu hỏi đã thay chữ chỉ phim bằng '#', chỉ có khi hỏi thông tin về phim
    message: str = ""  # câu đã viết lại kèm tên phim, để đi tiếp đường tìm phim bình thường
    missing: str = ""  # đang hỏi về phim vừa báo là không có
    unclear: bool = False  # có chữ 'phim đó' nhưng không biết là phim nào trong `films`


def names_a_position(message: str) -> bool:
    """'the last one', 'the second movie': tiếng Anh, không phải tiếng Việt gõ thiếu dấu."""
    hit = _ORDINAL.search(message)
    return bool(hit and hit["en"])


def _mentioned_films(text: str, movies: List[dict]) -> List[dict]:
    """Phim chatbot đã nêu, theo thứ tự xuất hiện. Phải có năm đi kèm nên chữ 'Mai' trong phần tóm tắt không bị tính."""
    found = []
    for m in movies:
        spots = [hit.start() for name in {m["title_vi"], m.get("title_en") or m["title_vi"]}
                 for hit in [re.search(rf"(?<!\w){re.escape(name)} \({m['year']}\)", text)] if hit]
        if spots:
            found.append((min(spots), m))
    return [m for _, m in sorted(found, key=lambda pair: pair[0])]


def _title_for(movie: dict) -> str:
    return movie.get("title_en") or movie["title_vi"]


def _only_asks(question: str) -> bool:
    rest = asked_fields(question.lower(), remove=True)
    return all(word in _FILLERS for word in re.findall(r"#|\w+", rest))


def _same_question(history: List[Dict[str, str]], movies: List[dict]) -> str:
    """'phim đầu tiên ai đóng' rồi 'còn phim cuối cùng thì sao': vẫn đang hỏi diễn viên."""
    asked = next((" ".join(tidy_input(turn["content"]).split()) for turn in reversed(history) if turn["role"] == "user"), "")
    question = name_replaced(asked, movies)
    for pattern in (_ORDINAL, _STRONG, _WEAK):
        question = question if "#" in question else pattern.sub("#", question, count=1)
    return question if "#" in question and asked_fields(question.lower()) and _only_asks(question) else ""


def read_follow_up(message: str, history: List[Dict[str, str]], movies: List[dict]) -> Optional[FollowUp]:
    """None khi câu đứng riêng đã đủ nghĩa hoặc không hỏi về phim vừa nhắc."""
    text = " ".join(tidy_input(message).split())
    if names_a_film(text, movies):
        return None
    films, missing, last_answer = [], "", ""
    for back, turn in enumerate(reversed(history[-LOOK_BACK:])):
        if turn["role"] != "assistant":
            continue
        said = turn["content"]
        last_answer = last_answer or said
        films, absent = _mentioned_films(said, movies), _NOT_FOUND.search(said)
        missing = absent[1] if absent and not films else ""
        if films or missing:
            break
    ordinal = _ORDINAL.search(text)
    if ordinal:  # hỏi xong phim đầu tiên rồi hỏi 'còn phim cuối cùng thì sao': đếm trong danh sách, không đếm trong câu trả lời về một phim
        lists = (_mentioned_films(turn["content"], movies) for turn in reversed(history) if turn["role"] == "assistant")
        films = next((found for found in lists if len(found) > 1), films)
    just_now = last_answer and (_mentioned_films(last_answer, movies) == films)

    if ordinal and films:
        place = _ORDER[(ordinal["vi"] or ordinal["en"]).lower()]
        if place >= len(films):
            return FollowUp(films, unclear=True)
        films = [films[place]]
    one = films[0] if len(films) == 1 else None

    agreed = _AGREES.match(text) and last_answer.rstrip().endswith(_OFFERED_SIMILAR)
    if one and just_now and (agreed or _SIMILAR_ALONE.match(text)):
        return FollowUp(films, message=f"suggest movies like {_title_for(one)}" if last_answer.rstrip().endswith(_OFFERED_SIMILAR[1]) or detect_language(text) == "en" and not agreed
                        else f"gợi ý phim giống {_title_for(one)}")
    like_that = _LIKE_THAT.search(text)
    if like_that:
        if one:
            return FollowUp(films, message=f"{text[:like_that.start()]}{like_that['how']} {_title_for(one)}{text[like_that.end():]}")
        return FollowUp(films, unclear=True) if films else None

    strong = ordinal or _STRONG.search(text)
    pointer = strong or _WEAK.search(text)
    question = f"{text[:pointer.start()]}#{text[pointer.end():]}" if pointer else f"# {text}"
    if strong and _WHAT_ABOUT.match(question):
        question = _same_question(history, movies) or "# thì sao"
    probe = films[:1] or movies[:1]  # chưa biết phim nào thì thử với một phim bất kỳ, chỉ để biết câu có đang hỏi thông tin không
    asks = bool(probe and answer_question(probe, question, movies, en=False))
    if asks and not strong and asked_fields(question.lower()):
        asks = _only_asks(question) and bool(pointer or just_now and films)
    elif asks and not pointer:
        asks = False
    if asks:
        if missing:
            return FollowUp(missing=missing)
        if one:
            return FollowUp(films, question=question)
        return FollowUp(films, question=question, unclear=True) if strong or films else None
    if one and pointer and _CLAIM.search(text) and (strong or _SAYS_WHAT_IT_IS.search(question)):  # 'phim đó là phim kinh dị đúng không'
        return FollowUp(films, message=f"{text[:pointer.start()]}{_title_for(one)}{text[pointer.end():]}")
    return None
