"""Trả lời câu hỏi thông tin về một phim có trong kho: ai đạo diễn, ai đóng, năm, thời lượng, nước, điểm, nội dung.

'Interstellar có phải của Victor Vũ không' là câu hỏi đúng sai về phim đó, không phải yêu cầu tìm phim của Victor Vũ.
Mọi câu trả lời chép từ kho phim, không qua Qwen.
"""

from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Tuple

from app.ml.catalog_facts import NAME, fold_name, movie_names
from app.ml.query_understanding import RuleQueryParser, has_diacritics, strip_accents

_ASKS = {  # thông tin được hỏi -> cách hỏi, tên phim đã thay bằng '#'
    "director": re.compile(r"(?<!\w)(?:ai (?:là |làm )?(?:người )?(?:đạo diễn|làm phim|làm ra)|(?:do|của) ai(?! đóng)|đạo diễn (?:của )?(?:phim |bộ )*#?\s*(?:là )?(?:ai|nào|gì|tên)|who (?:directed|made)|(?:directed|made) by who(?:m)?|who(?:'s| is| was) the director|director of)(?!\w)"),
    "cast": re.compile(r"(?<!\w)(?:ai đóng|do ai đóng|diễn viên (?:nào|gì|chính|của|(?:# )?(?:là |gồm )?(?:những )?ai)|(?:có|gồm) (?:những )?(?:ai|diễn viên)|who (?:stars?|plays?|acts?|is in|was in)|(?:the )?cast of)(?!\w)"),
    "year": re.compile(r"(?<!\w)(?:năm (?:nào|mấy|bao nhiêu)|(?:ra|chiếu) (?:mắt )?(?:khi nào|hồi nào|bao giờ)|what year|when (?:was|did|is))(?!\w)"),
    "runtime": re.compile(r"(?<!\w)(?:dài (?:bao|mấy)|bao nhiêu phút|mấy (?:tiếng|phút)|bao lâu|how long|runtime)(?!\w)"),
    "country": re.compile(r"(?<!\w)(?:(?:của )?nước nào|quốc gia nào|(?:which|what) country)(?!\w)"),
    "rating": re.compile(r"(?<!\w)(?:(?:mấy|bao nhiêu) điểm|điểm (?:số|đánh giá|bao nhiêu|mấy)|rating|rated|score)(?!\w)"),
    "plot": re.compile(r"(?<!\w)(?:(?:nói|kể)(?: về)? (?:cái |chuyện )?gì|nội dung|tóm tắt|cốt truyện|(?:what|whats)(?:'s| is)? .*about|plot of|storyline)(?!\w)"),
    "opinion": re.compile(r"(?<!\w)(?:hay (?:không|ko|hông|k)|(?:có )?đáng xem|xem được không|review|đánh giá|nhận xét|# (?:thì )?(?:thế nào|ra sao|sao)|(?:any )?good|worth (?:it|watching|seeing)|think (?:of|about)|(?:kể|nói|cho biết) thêm|tell me (?:more )?about|more about)(?!\w)"),
}
_ASKS_PLAIN = {key: re.compile(strip_accents(pattern.pattern)) for key, pattern in _ASKS.items()}  # câu gõ không dấu
_YES_NO = re.compile(r"(?:^\s*(?:is|was|are|did|does|do|has)\s|(?:không|khong|ko|chưa|đúng|phải|right|correct)\s*(?:vậy|nhỉ|ạ|ta|bạn)?\s*[?.!]*\s*$|(?<!\w)có phải(?!\w)|\?\s*$)", re.IGNORECASE)
_YEAR_CLAIM = re.compile(r"(?<!\w)(?:ra mắt|ra đời|chiếu|sản xuất|phát hành|ra|came out|come out|released|from|made)(?: rạp)?(?: vào| in)?(?: năm)? ((?:19|20)\d\d)(?!\w)")
_ACTING = re.compile(r"(?<!\w)(?:đóng|diễn viên|thủ vai|vai|stars?|starring|starred|acts?|acted|play(?:s|ed)?|in #)(?!\w)", re.IGNORECASE)
_MAKING = re.compile(r"(?<!\w)(?:của|do|đạo diễn|làm|by|directed|direct|made|make)(?!\w)", re.IGNORECASE)
_KIND_CLAIM = re.compile(r"(?:# (?:có phải )?(?:là|thuộc|của)|^\s*(?:is|was) #)\s+(.+)", re.IGNORECASE)
_PARSER = RuleQueryParser()
_NOT_NAMES = {"is", "was", "are", "did", "does", "do", "has", "phim", "co", "ai", "bo", "movie", "film", "the", "who", "cho", "vay", "dao dien", "dien vien", "theo", "hoi"}


def _titled(message: str, movies: List[dict]) -> Tuple[List[dict], str]:
    """(các phim mang tên được nhắc, câu đã thay tên phim bằng '#'). Tên một chữ phải viết đúng hoa thường."""
    best: Optional[re.Match] = None
    typed_plain, low = not has_diacritics(message), message.lower()
    for m in movies:
        for name in movie_names(m):
            if typed_plain and len(name.split()) > 1:  # 'lat mat 7 cua ai'
                name = strip_accents(name)
            if name.lower() not in low:  # đa số phim dừng ở đây, khỏi dựng regex cho từng tên
                continue
            hit = re.search(rf"(?<!\w){re.escape(name)}(?!\w)", message, 0 if len(name.split()) == 1 else re.IGNORECASE)
            if hit and (best is None or len(hit[0]) > len(best[0])):
                best = hit
    if not best:
        return [], message
    same = [m for m in movies if any(best[0].lower() in (n.lower(), strip_accents(n).lower()) for n in movie_names(m))]
    return same, message[:best.start()] + "#" + message[best.end():]


def _is_that_kind(films: List[dict], rest: str) -> bool:
    """'# là phim hoạt hình Mỹ đúng không': mọi thể loại, nước được nêu đều đúng. Nêu sai thì `fact_check` đính chính."""
    claim = _KIND_CLAIM.search(rest)
    if not claim or re.search(r"(?<!\w)(?:không phải|not|isn't)(?!\w)", rest, re.IGNORECASE):
        return False
    said = _PARSER.parse(claim[1])
    named = {*said.included_genres, *said.countries}
    return bool(named) and all(named <= {*m["genres"], m["country"]} for m in films)


def _asked_person(rest: str, movies: List[dict]) -> str:
    folded = f" {fold_name(rest)} "
    known = {n for m in movies for n in _people(m) if len(fold_name(n).split()) > 1 and f" {fold_name(n)} " in folded}
    if known:
        return max(known, key=len)
    spans = [re.sub(r"^(?:Is|Was|Did|Does|Phim|Có|Đạo diễn|Diễn viên)\s+", "", s) for s in re.findall(NAME, rest)]
    return max((s for s in spans if fold_name(s) not in _NOT_NAMES), key=len, default="")


def _directors(m: dict) -> List[str]:
    return [d for d in re.split(r",\s*", m.get("director") or "") if d]


def _people(m: dict) -> List[str]:
    return [*_directors(m), *(m.get("cast") or [])]


def answer_about_movie(message: str, movies: List[dict], en: bool) -> Tuple[List[dict], str]:
    """(phim được hỏi, câu trả lời) hoặc ([], '') khi câu không hỏi thông tin của một phim trong kho."""
    films, rest = _titled(message, movies)
    if not films:
        return [], ""
    answer = answer_question(films, rest, movies, en, plain=not has_diacritics(message))
    return (films, answer) if answer else ([], "")


def names_a_film(message: str, movies: List[dict]) -> bool:
    return bool(_titled(message, movies)[0])


def name_replaced(message: str, movies: List[dict]) -> str:
    """Câu đã thay tên phim bằng '#', hoặc nguyên câu khi không nêu phim nào."""
    return _titled(message, movies)[1]


def asked_fields(low: str, remove: bool = False):
    """Những thông tin câu này hỏi tới. `remove`: trả câu đã bỏ các phần hỏi đó."""
    if remove:
        for pattern in _ASKS.values():
            low = pattern.sub(" ", low)
        return low
    return [key for key, pattern in _ASKS.items() if pattern.search(low)]


def answer_question(films: List[dict], rest: str, movies: List[dict], en: bool, plain: bool = False) -> str:
    """Câu trả lời về `films`, hoặc '' khi `rest` (câu hỏi đã thay tên phim bằng '#') không hỏi thông tin nào."""
    low = " ".join(rest.lower().split())
    asked = [key for key, pattern in (_ASKS_PLAIN if plain else _ASKS).items() if pattern.search(low)]
    if len(asked) > 1 and "opinion" in asked:  # 'phim đó mấy điểm, có hay không': đã trả lời đúng ý được hỏi rõ hơn
        asked.remove("opinion")
    if asked:
        return " ".join(_FIELDS[key](m, en) for m in films for key in asked)
    claimed = _YEAR_CLAIM.search(low) if _YES_NO.search(rest) else None  # 'Inception came out in 1995, right?'
    if claimed:
        right = any(str(m["year"]) == claimed[1] for m in films)
        opening = ("Yes. " if right else "No. ") if en else ("Đúng vậy. " if right else "Không phải. ")
        return opening + " ".join(_FIELDS["year"](m, en) for m in films)
    if _YES_NO.search(rest) and _is_that_kind(films, rest):
        return " ".join(f"Yes. Our library lists {_title(m, en)} that way." if en else
                        f"Đúng vậy. {_title(m, en)} là phim {', '.join(g.lower() for g in m['genres'])} của {m['country']}." for m in films)
    person = _asked_person(rest, movies) if _YES_NO.search(rest) else ""
    if not person or not (_ACTING.search(rest) or _MAKING.search(rest)):
        return ""
    key = "cast" if _ACTING.search(rest) and not re.search(r"đạo diễn|direct", low) else "director"
    listed = [m for m in films if any(set(fold_name(person).split()) <= set(fold_name(n).split()) for n in (_directors(m) if key == "director" else m.get("cast") or []))]
    facts = " ".join(_FIELDS[key](m, en) for m in listed or films)
    if listed:
        return ("Yes. " if en else "Đúng vậy. ") + facts
    if key == "cast":  # kho chỉ ghi vài vai chính nên không khẳng định người đó không tham gia
        return facts + (f" {person} isn't listed there." if en else f" Trong danh sách này không có {person}.")
    return ("No. " if en else "Không phải. ") + facts


def _title(m: dict, en: bool) -> str:
    return f"{(m.get('title_en') or m['title_vi']) if en else m['title_vi']} ({m['year']})"


def _hours(minutes: int, en: bool) -> str:
    return f"{minutes} minutes" if en else f"{minutes} phút"


def introduce(m: dict, en: bool) -> str:
    """Giới thiệu ngắn một phim: thể loại, nước, điểm và nội dung, chép từ kho. Khen chê là việc của người xem nên chỉ nói điểm."""
    if en:
        return f"{_title(m, en)} is in our library: rated {m['vote_average']}/10, directed by {m['director']}. {m.get('overview_en') or m['overview_vi']}"
    genres = ", ".join(g.lower() for g in m["genres"])
    return f"{_title(m, en)} là phim {genres} của {m['country']}, được {m['vote_average']}/10 điểm trong kho phim. {m['overview_vi']}"


_FIELDS: Dict[str, Callable[[dict, bool], str]] = {
    "director": lambda m, en: f"Our library lists the director of {_title(m, en)} as {m['director']}." if en else f"Theo kho phim, đạo diễn của {_title(m, en)} là {m['director']}.",
    "cast": lambda m, en: f"Our library lists the main cast of {_title(m, en)} as {', '.join(m['cast'])}." if en else f"Theo kho phim, diễn viên chính của {_title(m, en)} là {', '.join(m['cast'])}.",
    "year": lambda m, en: f"{_title(m, en)} came out in {m['year']}." if en else f"{_title(m, en)} ra mắt năm {m['year']}.",
    "runtime": lambda m, en: f"{_title(m, en)} runs {_hours(m['runtime'], en)}." if en else f"{_title(m, en)} dài {_hours(m['runtime'], en)}.",
    "country": lambda m, en: f"Our library lists {_title(m, en)} under this country: {m['country']}." if en else f"{_title(m, en)} là phim của {m['country']}.",
    "rating": lambda m, en: f"{_title(m, en)} is rated {m['vote_average']}/10 in our library." if en else f"{_title(m, en)} được {m['vote_average']}/10 điểm trong kho phim.",
    "opinion": introduce,
    "plot": lambda m, en: f"{_title(m, en)}: {m.get('overview_en') or m['overview_vi']}" if en else f"{_title(m, en)}: {m['overview_vi']}",
}
