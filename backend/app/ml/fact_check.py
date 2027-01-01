"""Phát hiện tiền đề sai về phim có trong kho: 'Mai là phim kinh dị Mỹ đúng không', 'vì Parasite là phim Nhật nên...'.

Qwen2.5-3B hay gật đầu theo người dùng, nên việc đối chiếu làm bằng dữ liệu phim chứ không nhờ mô hình.
"""

from __future__ import annotations

import re
from typing import List, Tuple

from app.ml.catalog_facts import movie_names, short_names
from app.ml.plot_reader import words_beyond_lexicon
from app.ml.query_understanding import GENRES, QueryUnderstanding, RuleQueryParser, strip_accents, tokenize

_UPPER = "A-Z" + "".join(c for c in map(chr, range(0xC0, 0x1EFA)) if c.isupper())  # À-Ỹ trong regex lẫn cả chữ thường
_CLAIM = r"\s+(?:là|la|is|was)\s+(?:một |mot |bộ |bo |a |an |the )*(?P<claim>[^,.;!?]*?)(?=\s+(?:đúng|dung|phải|phai|nên|nen|thì|thi|right|so)\b|[,.;!?]|$)"
_QUESTION_EN = r"\s+(?:a |an )(?P<claim>[^,.;!?]*)"
_OF_COUNTRY = r"\s+(?:của|cua|from)\s+(?P<claim>(?:[^\s,.;!?]+\s*){1,2})"
_DIRECTED_BY = r"\s+(?:là |is |was )?(?:do|directed by|của đạo diễn)\s+(?P<who>(?:[" + _UPPER + r"][\w.'-]*\s*){1,4})"
_DIRECTED = r"(?P<who>(?:[" + _UPPER + r"][\w.'-]*\s+){1,4})(?:đạo diễn|directed)\s+(?:bộ |phim |the |movie )*"


def _fold(text: str) -> str:
    return " ".join(tokenize(strip_accents(text)))


def check_premises(message: str, parsed: QueryUnderstanding, movies: List[dict], parser: RuleQueryParser) -> Tuple[List[str], QueryUnderstanding]:
    """Trả (câu đính chính, kết quả hiểu câu đã bỏ thể loại và quốc gia đến từ tiền đề sai)."""
    en = parsed.language == "en"
    notes: List[str] = []
    low = message.lower()
    for m in movies:
        for name in movie_names(m):
            if name.lower() not in low:  # mọi mẫu bên dưới đều chứa tên phim, bỏ qua sớm để khỏi dựng regex cho cả kho
                continue
            # tên một âm tiết ('Mai') chỉ xét khi viết đúng hoa thường
            flags = 0 if len(name.split()) == 1 else re.IGNORECASE
            hit = re.search(rf"(?<!\w){re.escape(name)}{_CLAIM}", message, flags)
            hit = hit or re.search(rf"\b(?:[Ii]s|[Ww]as)\s+{re.escape(name)}{_QUESTION_EN}", message)
            origin = None if hit else re.search(rf"(?<!\w){re.escape(name)}{_OF_COUNTRY}", message, flags)
            hit = hit or origin
            if hit:
                if origin and any(_fold(origin["claim"]) in _fold(p) for o in movies for p in [o.get("director") or "", *(o.get("cast") or [])]):
                    continue  # 'The Dark Knight của Lý Hải': hỏi về người làm phim, không phải nước
                said = parser.parse("phim " + hit["claim"] if not en else hit["claim"])
                same_name = [o for o in movies if name in movie_names(o)]  # Bố Già Việt Nam và The Godfather
                bad_g = [] if origin else [g for g in said.included_genres if not any(g in o["genres"] for o in same_name)]
                bad_c = [c for c in said.countries if not any(c == o["country"] for o in same_name)]
                if bad_g or bad_c:
                    parsed.included_genres = [g for g in parsed.included_genres if g not in bad_g]
                    parsed.countries = [c for c in parsed.countries if c not in bad_c]
                    # 'Coco là phim kinh dị phải không, mình sợ ma lắm': điều muốn tránh ở phần còn lại vẫn tính
                    rest = parser.parse(message.replace(hit[0], " "))
                    parsed.excluded_genres = sorted(set(parsed.excluded_genres) | set(rest.excluded_genres))
                    parsed.genre_is_request = parsed.genre_is_request and bool(parsed.included_genres)
                    if m["title_vi"] not in parsed.referenced_titles:
                        parsed.referenced_titles.append(m["title_vi"])
                    notes.append(
                        f"Just to clarify: {m['title_en']} ({m['year']}) is not that kind of film in our library."
                        if en else
                        f"{m['title_vi']} ({m['year']}) là phim {', '.join(g.lower() for g in m['genres'] if g in GENRES)} của {m['country']}, "
                        f"không phải phim {' '.join([g.lower() for g in bad_g] + bad_c)}."
                    )
                    break
            hit = re.search(_DIRECTED + re.escape(name) + r"(?!\w)", message)
            by = None if hit else re.search(rf"(?<!\w){re.escape(name)}{_DIRECTED_BY}(?P<verb>đạo diễn)?", message)
            if by and (by["verb"] or "do " not in by[0]):  # 'do X đóng' không phải tiền đề về đạo diễn
                hit = by
            # hai phim trùng tên (Bố Già Việt và The Godfather): chỉ đính chính khi không phim nào khớp đạo diễn
            if hit and not any(_fold(hit["who"]) in _fold(o["director"]) for o in movies if name in movie_names(o)):
                who = " và ".join(f"{o['director']} ({o['year']})" for o in movies if name in movie_names(o))
                notes.append(f"Our library lists the director of {name} as {who}." if en else f"Theo kho phim, đạo diễn của {name} là {who}.")
                break
            # diễn viên: kho chỉ ghi vài vai chính nên chỉ nói kho ghi gì, không khẳng định người kia không tham gia
            hit = re.search(_STARS + re.escape(name) + r"(?!\w)", message)
            if hit and m.get("cast") and not any(_fold(hit["who"]) in _fold(" ".join(o.get("cast") or [])) for o in movies if name in movie_names(o)):
                cast = ", ".join(m["cast"][:3])
                notes.append(f"Our library lists the main cast of {name} as {cast}." if en else f"Theo kho phim, diễn viên chính của {name} là {cast}.")
                break
    return list(dict.fromkeys(notes))[:2], parsed


def names_catalog_movie(message: str, movies: List[dict]) -> bool:
    """Câu có tên một phim trong kho, viết đúng hoa thường và từ hai âm tiết trở lên."""
    return any(len(n.split()) > 1 and n in message and re.search(rf"(?<!\w){re.escape(n)}(?!\w)", message) for m in movies for n in movie_names(m))


_STARS = r"(?P<who>(?:[" + _UPPER + r"][\w.'-]*\s+){2,4})(?:đóng(?: vai)?(?: chính| phụ)?(?: trong)?|stars? in|starred in|is in)\s+(?:bộ |phim |the |movie )*"

_CAPS = rf"[{_UPPER}0-9][\wÀ-ỹ'’:-]*"
_ASKED = re.compile(rf"(?:[Pp]him|[Mm]ovie|[Ff]ilm|called|named|tên|seen|watched)\s+(?:called |named |tên |là )?((?:{_CAPS}\s+){{1,7}}{_CAPS})")
_ASKED_ONE_WORD = re.compile(rf"(?:[Pp]him|[Mm]ovie|[Ff]ilm|called|named|giống|like)\s+([{_UPPER}][\w'’-]{{3,}})(?=\s*(?:$|[?.,!]|có|hay|không|đi|với|vậy|nha|nhé|kể|nói|về|chiếu|ra |của |do |là |dài |mấy |năm |is|and|please))")
_SUBJECT = re.compile(rf"({_CAPS}(?:\s+{_CAPS}){{0,6}})\s+(?:(?:là|la)\s+(?:một |bộ )*phim|(?:do|của đạo diễn)\s+.*(?:đạo diễn|đóng|làm|quay|sản xuất)|(?:was |is )?directed by|is an? [\w ]*(?:movie|film))")
_NOT_TITLES = {"netflix", "hollywood", "bollywood", "noel", "giang", "halloween", "christmas", "valentine", "youtube", "imax", "viet", "oscar", "cannes", "chau", "cinemind", "phim"}
_QUOTED = re.compile(r"[\"“«]([^\"”»\n]{2,60})[\"”»]")


_MADE_BY = re.compile(rf"(?:(?:[Pp]him|[Cc]ó phải|[Ii]s|[Ww]as)\s+)*(?P<title>{_CAPS}(?:\s+{_CAPS}){{0,6}})(?:\s+(?:năm )?\(?(?:19|20)\d\d\)?)?,?\s+(?:(?:có )?phải (?:là )?(?:phim |bộ phim )?(?:của|do)|là (?:phim )?(?:của|do)|do(?= .*(?:đạo diễn|làm|quay))|(?:directed|made|filmed) by|a .*(?:movie|film) by)(?!\w)")


def _is_known(title: str, names: set, people: str) -> bool:
    """Tên phim, tên người có trong kho, tên nước, thể loại hoặc chữ thường viết hoa đầu câu."""
    t, parsed = _fold(title), RuleQueryParser().parse(title)
    return t in names | _NOT_TITLES | _OPENERS or t in people or bool(parsed.countries or parsed.included_genres)


_OPENERS = {"minh", "toi", "ban", "day", "do", "no", "ai", "ong", "ba", "anh", "chi", "it", "this", "that", "phim nay", "phim do", "bo phim nay"}


def missing_title(message: str, movies: List[dict]) -> str:
    """Tên phim viết hoa hoặc trong ngoặc kép mà kho không có. Trả '' khi không chắc đó là tên phim."""
    names = {_fold(n) for m in movies for n in movie_names(m)}
    people = " | ".join(_fold(" ".join([m.get("director") or ""] + list(m.get("cast") or []))) for m in movies)
    series = {n for m in movies for n in short_names(m)}  # 'Top Gun 1' không phải 'Top Gun: Maverick'
    # phần tiếp theo không có thật: 'Inside Out 9'
    for n in (n for m in movies for n in movie_names(m) if len(n) >= 4 and n.lower() in message.lower()):
        sequel = re.search(rf"(?<!\w){re.escape(n)}\s+(?:(?:phần|tập|part|season|chapter)\s+)?(?:\d{{1,2}}|II|III|IV)(?![\w:])(?!\s+(?:lần|giờ|tiếng|phút|người|điểm|times?|hours?))",
                           message, re.IGNORECASE if len(n.split()) > 1 else 0)
        first = re.search(r"\s(?:1|I)$", sequel.group()) and n not in series if sequel else None  # 'John Wick phần 1' là chính phim đó
        if sequel and _fold(sequel.group()) not in names and not first:
            return sequel.group()
    for raw in _ASKED.findall(message) + _QUOTED.findall(message):
        t = _fold(raw)
        parser_hit = RuleQueryParser().parse(raw)
        if len(t.split()) < 2 or t in names or t in people or (parser_hit.countries or parser_hit.included_genres) and len(words_beyond_lexicon(raw)) < 3:
            continue
        if not raw.isupper():
            return re.sub(r"\s+", " ", raw).strip(" ?:.")[:60]
    # 'Avatar có phải của Victor Vũ không', 'Is Titanic directed by ...'
    maker = _MADE_BY.match(message.strip())
    if maker and not _is_known(maker["title"], names, people):
        return maker["title"].strip()
    # 'Titanic do Trấn Thành đạo diễn phải không', 'Avatar là phim nước nào': hỏi về phim mà không viết chữ 'phim' trước tên
    subject = _SUBJECT.match(re.sub(r"^(?:Is|Was|Có phải|Phim)\s+", "", message.strip()))
    if subject and _fold(subject[1]) not in names and _fold(subject[1]) not in people:
        return subject[1].strip()
    # tên một chữ: 'phim Titanic', 'phim Avatar có không'
    single = _ASKED_ONE_WORD.search(message)
    if single and _fold(single[1]) not in names | _NOT_TITLES and _fold(single[1]) not in people.split():
        hit = RuleQueryParser().parse(single[1])
        if not (hit.countries or hit.included_genres or hit.moods):
            return single[1]
    return ""
