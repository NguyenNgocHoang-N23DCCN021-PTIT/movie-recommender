"""Hỏi một phim có trong kho hay không: 'Avengers Endgame có trong kho không', 'web này có Coco chưa', 'is Avatar in your library?'.

Tách tên phim bằng khung câu hỏi rồi so với tên trong kho. Kho có thì trả về đúng phim đó, không có thì nói không có, không đưa phim khác.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import List

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from app.ml.catalog_facts import fold_name, movie_names
from app.ml.language import ENGLISH_WORDS
from app.ml.movie_info import asked_fields, names_a_film
from app.ml.query_understanding import RuleQueryParser, strip_accents, tidy_input

_PLACE = (r"(?:kho|web(?:site)?|trang(?: web)?|app|ứng dụng|hệ thống|thư viện|cinemind)(?: phim)?(?: (?:này|mình|của (?:bạn|mình|web|cinemind)|bạn))?"
          r"|đây|bên (?:bạn|mình|này|đó)")
_IN_PLACE = rf"(?:(?:ở |trong |trên |tại )?(?:{_PLACE}))"
_END = r"(?: (?:không|ko|hông|hong|hem|chưa|k))(?: (?:vậy|nhỉ|ạ|ta|bạn|bạn ơi|thế|hả|nha|nhé|ad|admin|shop|z))*[ ?.!]*$"
_OPENING = r"^(?:(?:cho (?:mình |em |tôi )?hỏi|bạn ơi|ê|ủa|alo|hello|chào bạn|hi)[ ,]*)*(?:là )?"
_CALLED = r"(?P<film>(?:bộ )?(?:phim|movie|film) (?:tên |tên là )?|bộ )?"
# (khung câu, câu có nói rõ 'trong kho', 'trên web' hay không)
_FRAMES_VI = (
    (rf"{_OPENING}{_CALLED}(?P<title>.+?) (?:có|còn)(?: sẵn)? {_IN_PLACE}{_END}", True),
    (rf"{_OPENING}{_IN_PLACE},? (?:có|còn)(?: sẵn)? {_CALLED}(?P<title>.+?){_END}", True),
    (rf"{_OPENING}(?:có|còn)(?: sẵn)? {_CALLED}(?P<title>.+?) {_IN_PLACE}{_END}", True),
    (rf"{_OPENING}(?:có )?(?:xem|coi) (?:được )?{_CALLED}(?P<title>.+?) {_IN_PLACE}(?: được)?{_END}", True),
    (rf"{_OPENING}(?:bạn |mình )?(?:có|còn) {_CALLED}(?P<title>.+?){_END}", False),
    (rf"{_OPENING}{_CALLED}(?P<title>.+?) có{_END}", False),
)
_CALLED_EN = r"(?P<film>(?:the |a )?(?:movie|film) (?:called |named )?)?"
_PLACE_EN = r"(?:here|(?:in|on|from) (?:your|the|this|here)(?: \w+)?|available(?: (?:here|(?:in|on) (?:your|the|this) \w+))?)"
_FRAMES_EN = (
    (rf"^(?:hi|hey|hello)?[ ,]*(?:is|are) {_CALLED_EN}(?P<title>.+?) (?:available )?{_PLACE_EN}[ ?.!]*$", True),
    (rf"^(?:hi|hey|hello)?[ ,]*(?:can|could) (?:i|we) (?:watch|see|find|stream) {_CALLED_EN}(?P<title>.+?) {_PLACE_EN}[ ?.!]*$", True),
    (rf"^(?:hi|hey|hello)?[ ,]*(?:do|does) (?:you(?: guys)?|(?:this|the|your) (?:site|web|website|app|library)|cinemind) (?:have|got|carry) {_CALLED_EN}(?P<title>.+?) {_PLACE_EN}[ ?.!]*$", True),
    (rf"^(?:hi|hey|hello)?[ ,]*(?:do|does) (?:you(?: guys)?|cinemind) (?:have|got|carry) {_CALLED_EN}(?P<title>.+?)[ ?.!]*$", False),
    (rf"^(?:hi|hey|hello)?[ ,]*(?:do|does) (?:this|the|your) (?:site|web|website|app|library) (?:have|got|carry) {_CALLED_EN}(?P<title>.+?)[ ?.!]*$", True),
)
# Chữ cho thấy phần tách ra là yêu cầu chung ('phim nào hay', 'phim của Nolan') chứ không phải tên phim
_NOT_IN_TITLES = set("nào gì hay mới nhiều ít mấy bao nhiêu của cho về giống kiểu tương tự khác thêm đang được bạn mình tôi ai cũ hot "
                     "any some good new more other anything something many movies films like for with by about from which what".split())
_NOT_IN_TITLES_PLAIN = {strip_accents(w) for w in _NOT_IN_TITLES} - {"ai", "hot"}
CLOSE_ENOUGH = 0.85  # 'interstelar' và 'interstellar': gõ sai một hai chữ vẫn nhận ra


@dataclass
class Availability:
    title: str  # tên người dùng hỏi, chép nguyên văn
    movies: List[dict] = field(default_factory=list)  # rỗng: kho không có
    exact: bool = True  # False: không có tên đúng y vậy, `movies` là phim tên gần giống


def ask_availability(message: str, movies: List[dict], parser: RuleQueryParser) -> Availability | None:
    """None khi câu không hỏi một phim cụ thể có trong kho không."""
    text = " ".join(tidy_input(message).replace("“", '"').replace("”", '"').split())
    for pattern, placed in (*_FRAMES_VI, *_FRAMES_EN):
        hit = re.match(pattern, text, re.IGNORECASE)
        if hit:
            title = hit["title"].strip(" \"'.,?!")
            answer = _look_up(title, movies, bool(hit["film"]) or placed)
            if answer or _is_a_title(title, movies, parser, bool(hit["film"]), placed):
                return answer or Availability(title)
    return None


_BARE = re.compile(r"^(?:(?:cho (?:mình|tôi|em|tớ|tui) )?(?:xem|coi|tìm|mở|bật) |(?:watch|find|play) )?(?P<film>(?:the )?(?:bộ )?(?:phim|movie|film) |bộ )?(?P<title>.+?)(?: (?:đi|nha|nhé|với|ạ|please))*$", re.IGNORECASE)


# Thể loại người dùng hay hỏi mà kho không gắn nhãn: (tên tiếng Việt, tên tiếng Anh, cách gọi)
_UNLISTED_KINDS = (
    ("cao bồi miền Tây", "western", r"(?:cao bồi|viễn tây)|westerns?(?= (?:movies?|films?)|\W*$| (?:with|about|from|please|for))|cowboy (?:movies?|films?|flicks?)"),
    ("tài liệu", "documentary", r"phim tài liệu|phóng sự|documentar(?:y|ies)|^tài liệu về"),
    ("thể thao", "sports", r"phim (?:về )?(?:thể thao|bóng đá)|sports? (?:movies?|films?)"),
    ("câm", "silent", r"phim câm|silent (?:movies?|films?)"),
)


def ask_for_an_unlisted_kind(message: str, movies: List[dict]) -> tuple:
    """(tên Việt, tên Anh) của thể loại đang được xin mà không phim nào trong kho mang nhãn đó, hoặc ()."""
    low = " ".join(tidy_input(message).lower().split())
    if len(low.split()) > 8:  # câu dài là đang tả nội dung, để phần so nội dung lo
        return ()
    labels = {g.lower() for m in movies for g in m["genres"]}
    for vi, en, called in _UNLISTED_KINDS:
        hit = re.search(rf"(?<!\w)(?:{called})(?!\w)", low)
        if hit and vi not in labels and not re.search(r"(?<!\w)(?:không|đừng|trừ|chán|ghét|no|not|except|hate)(?!\w)", low[:hit.start()]):
            return vi, en
    return ()


def ask_about_a_name(message: str, movies: List[dict], parser: RuleQueryParser) -> Availability | None:
    """'Joker của đạo diễn nào', 'who directed Avatar': hỏi đạo diễn, diễn viên của một cái tên không khớp tên phim nào.
    Trùng một phần tên phim ('Totoro') thì trả phim đó để chatbot hỏi có phải không."""
    text = " ".join(tidy_input(message).strip(" ?.!").split())
    if not {"director", "cast", "country"} & set(asked_fields(text.lower())) or names_a_film(text, movies):
        return None
    name = " ".join(re.sub(r"(?<!\w)(?:phim|bộ|của|do|là|vậy|thế|nhỉ|movie|film|the movie|in|of)(?!\w)", " ", _without_the_question(text)).split())
    capitals = [w for w in name.split() if w[:1].isupper() or w[:1].isdigit()]
    if not capitals or len(capitals) < len(name.split()) or len(capitals) > 6 or not _is_a_title(name, movies, parser, True, True):
        return None
    part = _distinct([m for m in movies for n in movie_names(m) if f" {fold_name(name)} " in f" {fold_name(n)} "])
    if not part and not {"director", "cast"} & set(asked_fields(text.lower())):  # 'Ronaldo của nước nào' không phải hỏi phim
        return None
    return _look_up(name, movies, True) or Availability(name, part, exact=not part)


def _without_the_question(text: str) -> str:
    left = asked_fields(text.lower(), remove=True).split()
    kept = []
    for word in text.split():  # giữ lại chữ hoa của câu gốc
        if left and word.lower() == left[0]:
            kept.append(word)
            left.pop(0)
    return " ".join(kept)


def _is_foreign_word(word: str) -> bool:
    """Từ hai cụm nguyên âm trở lên thì không thể là một âm tiết tiếng Việt."""
    return bool(re.fullmatch(r"[A-Za-z]{5,}", word)) and len(re.findall(r"[aeiouy]+", word.lower())) > 1


def only_a_title(message: str, movies: List[dict]) -> List[dict]:
    """Phim được gọi tên khi cả câu chỉ có tên phim: 'Inception', 'phim Mai', 'xem Lật Mặt 7 đi'."""
    hit = _BARE.match(" ".join(tidy_input(message).strip(" \"'“”.,?!").split()))
    if not hit:
        return []
    asked = fold_name(hit["title"])
    # 'mai' viết thường đứng một mình là 'ngày mai'; 'oppenheimer' nhiều âm tiết nên không trùng từ tiếng Việt nào
    certain = bool(hit["film"]) or hit["title"][:1].isupper() or _is_foreign_word(hit["title"])
    return _distinct([m for m in movies for name in movie_names(m) if fold_name(name) == asked and (certain or " " in asked or name != m["title_vi"])])


_EVERYDAY_WORDS = ENGLISH_WORDS | ENGLISH_STOP_WORDS | set(
    "okay okie perfect lovely really goodbye sorry welcome random whatever maybe yes alright nice cool super exactly absolutely netflix youtube facebook tiktok "
    "google chatgpt openai claude cinemind hollywood bollywood halloween christmas valentine noel python english vietnam viet admin system test testing".split())
_SMALL_WORDS_IN_TITLES = {"of", "the", "and", "in", "to", "a", "an", "on", "for", "with", "at"}


def unknown_bare_title(message: str, movies: List[dict], parser: RuleQueryParser) -> str:
    """Cả câu chỉ là một tên trông như tên phim mà kho không có: 'Avatar', 'The Lion King', 'Nhà Bà Nữ'. Không chắc thì trả ''."""
    title = tidy_input(message).strip(" \"'“”.,?!")
    words = title.split()
    if not words or len(words) > 6 or not re.fullmatch(r"[\w\s:'’&.-]+", title) or _look_up(title, movies, True):
        return ""
    said = parser.parse(title)
    people = " ".join(fold_name(p) for m in movies for p in [m.get("director") or "", *(m.get("cast") or [])]).split()
    laughing = re.fullmatch(r"(\w{2})\1+\w?", title.lower())  # 'hahaha', 'hihi'
    if laughing or said.mentioned or said.moods or set(fold_name(title).split()) <= {*people, *_EVERYDAY_WORDS}:
        return ""
    if len(words) == 1:
        return title if _is_foreign_word(title) else ""
    named = all(w[:1].isupper() or w[:1].isdigit() or w in _SMALL_WORDS_IN_TITLES for w in words) and words[0][:1].isupper() and not title.isupper()
    # hai chữ tiếng Việt viết hoa thường là tên người hay lời cảm thán
    return title if named and (len(words) > 2 or title.isascii()) else ""


def _look_up(title: str, movies: List[dict], surely_a_film: bool) -> Availability | None:
    asked = fold_name(title)
    if not asked:
        return None
    names = [(fold_name(n), m) for m in movies for n in movie_names(m)]
    # tên một chữ viết thường ('có mai không') dễ là chữ thường nên cần có chữ 'phim' hoặc 'trong kho'
    if len(asked.split()) > 1 or surely_a_film or title[:1].isupper():
        same = _distinct([m for n, m in names if n in (asked, asked.removeprefix("the "))])
        if same:
            return Availability(title, same)
    if len(asked) < 5 or not (surely_a_film or title[:1].isupper()):
        return None
    numbers = re.findall(r"\d+", asked)
    near = [m for n, m in names if n.startswith(asked + " ") and len(asked.split()) > 1
            or numbers == re.findall(r"\d+", n) and SequenceMatcher(None, asked, n).ratio() >= CLOSE_ENOUGH]
    return Availability(title, _distinct(near), exact=False) if near else None


def _is_a_title(title: str, movies: List[dict], parser: RuleQueryParser, called_a_film: bool, placed: bool) -> bool:
    words = title.split()
    plain = {strip_accents(w.lower()) for w in words}
    if not words or len(words) > 8 or title.islower() and words[-1] in {"movie", "movies", "film", "films", "phim"} or {w.lower() for w in words} & _NOT_IN_TITLES:
        return False
    people = {fold_name(p) for m in movies for p in [*re.split(r",\s*", m.get("director") or ""), *(m.get("cast") or [])]}
    if any(fold_name(title) == p or fold_name(title) in p.split() for p in people):
        return False
    said = parser.parse(title)
    capitals = [w for w in words if w[:1].isupper() or w[:1].isdigit()]
    if len(words) > 1 and words[0][:1].isupper() and len(capitals) * 2 >= len(words):  # 'The Lion King', 'Avengers: Endgame'
        return (called_a_film or placed) and not (said.countries or said.included_genres and len(words) < 3)
    if said.countries or said.included_genres or said.moods or plain & _NOT_IN_TITLES_PLAIN:
        return False
    if words[0][:1].isupper():
        return called_a_film or placed
    # viết thường: chỉ chắc khi có 'trong kho' và có chữ không thể là một âm tiết tiếng Việt ('titanic', 'avengers endgame')
    return placed and any(len(re.findall(r"[aeiouy]+", w)) > 1 and len(w) > 4 for w in plain)


def _distinct(movies: List[dict]) -> List[dict]:
    return list({m["id"]: m for m in movies}.values())
