"""Điều kiện tra được thẳng trong kho phim: diễn viên, đạo diễn, năm, thời lượng, điểm, giải thưởng.

Lọc bằng dữ liệu của kho chứ không so độ giống, nên hỏi 'phim của Tom Cruise' mà kho không có thì trả lời là không có.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Set, Tuple

from app.ml.query_understanding import RuleQueryParser, strip_accents, tokenize

_UPPER = "A-Z" + "".join(c for c in map(chr, range(0xC0, 0x1EFA)) if c.isupper())
NAME = rf"[{_UPPER}][\w.'’-]*(?:\s+[{_UPPER}][\w.'’-]*){{0,3}}"
# chỉ những chữ dẫn chắc chắn tới tên người; 'có' và 'with' phải đi với tên từ hai từ trở lên
_CREDIT = re.compile(rf"(?:(?:[Cc]ủa|[Dd]o|[Bb]y|[Ss]tarring)(?:\s+(?:đạo diễn|diễn viên))?|[Đđ]ạo diễn|[Dd]iễn viên|[Dd]irector|[Aa]ctor|[Aa]ctress)\s+({NAME})"
                     rf"|(?:[Cc]ó|[Ww]ith|[Vv]ới)\s+({NAME.replace('{0,3}', '{1,3}')})")
_ROLE_WORDS = {"actor", "actress", "director"}
_NUMBER = r"(\d+(?:[.,]\d+)?)"
_UNIT = r"\s*(phút|phut|tiếng|tieng|giờ|gio|minutes?|mins?|hours?|h)(?:\s*(rưỡi|ruoi|and a half|\d{1,2})(?:\s*(?:phút|phut|p))?)?(?!\w)"
_HOUR_WORDS = {"một": "1", "hai": "2", "ba": "3", "bốn": "4", "one": "1", "two": "2", "three": "3", "four": "4"}
_WRITTEN_HOURS = re.compile(rf"(?<!\w)({'|'.join(_HOUR_WORDS)}) (tiếng|giờ|hours?)(?!\w)")
_SHORTER = re.compile(rf"(?<!\w)(?:dưới|duoi|ngắn hơn|(?:không|đừng) (?:dài )?(?:quá|hơn)|tối đa|under|less than|shorter than|at most)\s*{_NUMBER}{_UNIT}")
_LONGER = re.compile(rf"(?<!\w)(?:trên|tren|dài hơn|hơn|ít nhất|over|more than|longer than|at least)\s*{_NUMBER}{_UNIT}")
_ABOUT_LONG = re.compile(rf"(?<!\w)(?:khoảng|tầm|cỡ|around|about)\s*{_NUMBER}{_UNIT}")
_RATED = re.compile(rf"(?<!\w)(?:trên|tren|từ|hơn|ít nhất|over|above|at least)\s*{_NUMBER}\s*(?:điểm|diem|points?|/\s*10|imdb)")
_YEAR = r"((?:19|20)\d\d)(?!\w)"
_YEAR_BEFORE = re.compile(rf"(?<!\w)(?:trước|truoc|before)\s+(?:năm |nam )?{_YEAR}")
_YEAR_AFTER = re.compile(rf"(?<!\w)(?:sau|từ|after|since)\s+(?:năm |nam )?{_YEAR}(\s+(?:trở lên|tro len|đến nay))?")
_YEAR_IS = re.compile(rf"(?<!\w)(?:năm|nam|in|from|released in|phim)\s+{_YEAR}")
_DECADE = re.compile(r"(?<!\w)(?:thập niên|thập kỷ|những năm|(?:the )?(?=(?:19|20)?\d0s))\s*(?:(19|20)?(\d0))s?(?!\w)")
# chữ phủ định đứng trước điều kiện trong cùng một vế: 'trừ phim của Trấn Thành', 'đừng lấy phim trước năm 2015'
_EXCEPT = re.compile(r"(?<!\w)(?:(?:loại |ngoại )?trừ|ngoài|không|ko|đừng|chẳng|bỏ|khỏi|tránh|ghét|ngán|except|without|not|no|other than|anything but|besides|avoid|hate|don'?t)(?!\w)"
                     r"(?:(?!\b(?:mà|nhưng|chỉ|thích|muốn (?!xem|coi)|but|only|just|want)\b)[^.;:!?,]|(?<=#),|,(?= ?(?:và|and|hay|or)))*$", re.IGNORECASE)
_LEFT_OUT = re.compile(r"(?<!\w)(?:(?:loại |ngoại )?trừ|ngoài|không|ko|đừng|chẳng|bỏ|khỏi|tránh|ghét|ngán|except|without|not|no|other than|anything but|besides|avoid|hate|don'?t|tru|ngoai|khong|dung|bo)"
                       r"(?!\w)[^.;:!?,#]*#(?:\s*(?:,|và|với|hay|and|or|&)?\s*#)*(?:\s+(?:ra|đóng|nha|nhé|out))*(?!\w)", re.IGNORECASE)
_EXCEPT_PLAIN = re.compile(r"(?<!\w)(?:tru|ngoai|khong|dung|bo)(?: (?!nhung|ma |chi )\w+){0,8} ?$")
# 'phim Miyazaki', 'Nolan movies', 'không có DiCaprio': chỉ nhận khi đúng là người có trong kho
_FILM_BY = re.compile(rf"(?:[Pp]him|[Mm]ovies?|[Ff]ilms?|[Tt]rừ|[Ee]xcept|[Cc]ó|[Vv]ới|[Ww]ith|[Ww]ithout)\s+({NAME})|({NAME})(?=\s+(?:movies?|films?)(?!\w))")
_EXCEPT_TITLE = re.compile(r"(?<!\w)(?:trừ|ngoài|tru|ngoai|(?:đừng|không) (?:gợi ý|đưa|lấy)|except(?: for)?|other than|besides|anything but)\s+(?:lại |ra )?(?:phim |bộ |the movie |#\s*(?:,|và|với|hay|and|or|&)?\s*)*$", re.IGNORECASE)
_AWARD = re.compile(r"(?<!\w)(oscars?|cannes|quả cầu vàng|golden globes?|giải thưởng|(?:đoạt|đạt|thắng|được) giải|award[- ]?(?:winning)?|awards?)(?!\w)")


@dataclass
class CatalogFacts:
    labels: List[str] = field(default_factory=list)  # điều kiện đã dùng, viết ra cho người dùng thấy
    people: List[str] = field(default_factory=list)  # diễn viên, đạo diễn có trong kho
    unknown_people: List[str] = field(default_factory=list)
    left_out: List[str] = field(default_factory=list)  # điều kiện người dùng muốn bỏ: 'trừ phim của Trấn Thành'
    no_award_data: bool = False
    titles_left_out: List[str] = field(default_factory=list)  # tên tiếng Việt của phim bị trừ ra
    wanted: Optional[Set[int]] = None
    unwanted: Set[int] = field(default_factory=set)
    everything: Set[int] = field(default_factory=set)
    rest: str = ""  # phần câu còn lại sau khi bỏ các điều kiện

    @property
    def ids(self) -> Optional[Set[int]]:
        """Phim hợp mọi điều kiện, None khi câu không nêu điều kiện nào."""
        if self.wanted is None and not self.left_out:
            return None
        return (self.everything if self.wanted is None else self.wanted) - self.unwanted

    def keep_only_left_out(self) -> None:
        """'phim giống Interstellar của Nolan': tên người chỉ nói rõ thêm về phim mẫu, không phải điều kiện lọc."""
        self.labels, self.wanted, self.unknown_people = [], None, []

    @property
    def found(self) -> bool:
        return self.ids is not None or self.no_award_data or bool(self.unknown_people)

    @property
    def nothing_found(self) -> bool:
        return self.ids is not None and not self.ids


def fold_name(text: str) -> str:
    return " ".join(re.findall(r"\w+", strip_accents(text.lower())))


def find_facts(message: str, movies: List[dict], en: bool) -> CatalogFacts:
    facts = CatalogFacts(rest=message, everything={m["id"] for m in movies})
    _titles(facts, movies)
    _people(facts, message, movies, en)
    facts.rest = _LEFT_OUT.sub(" ", facts.rest)
    low = _WRITTEN_HOURS.sub(lambda m: f"{_HOUR_WORDS[m[1]]} {m[2]}", " ".join(facts.rest.lower().split()))  # 'dưới hai tiếng'
    for pattern, make in (
        (_SHORTER, lambda m: _runtime(m, "dưới", "under", lambda have, want: have <= want, en)),
        (_LONGER, lambda m: _runtime(m, "trên", "over", lambda have, want: have >= want, en)),
        (_ABOUT_LONG, lambda m: _runtime(m, "khoảng", "around", lambda have, want: abs(have - want) <= 15, en)),
        (_RATED, lambda m: (f"rated {m[1]} or higher" if en else f"từ {m[1]} điểm trở lên", lambda x: x["vote_average"] >= float(m[1].replace(",", ".")))),
        (_YEAR_BEFORE, lambda m: (f"released before {m[1]}" if en else f"trước năm {m[1]}", lambda x: x["year"] < int(m[1]))),
        (_YEAR_AFTER, lambda m: (f"released since {m[1]}" if en else f"từ năm {m[1]}", lambda x: x["year"] >= int(m[1]))),
        (_DECADE, lambda m: _decade(m, en)),
        (_YEAR_IS, lambda m: (f"released in {m[1]}" if en else f"năm {m[1]}", lambda x: x["year"] == int(m[1]))),
    ):
        hit = pattern.search(low)
        if hit:
            label, keeps = make(hit)
            wanted = {m["id"] for m in movies if keeps(m)}
            start = _cue_start(low[:hit.start()])
            if start is None:
                _narrow(facts, label, wanted)
                low = low.replace(hit[0], " ")
            else:
                _leave_out(facts, label, wanted)
                low = low[:start] + " " + low[hit.end():]
    award = _AWARD.search(low)
    if award:
        winners = {m["id"] for m in movies if re.search(r"won|đoạt|thắng", known_awards(m), re.IGNORECASE)
                   and (not award[1].startswith("oscar") or "oscar" in known_awards(m).lower())}
        if any(known_awards(m) for m in movies):
            _narrow(facts, "award-winning" if en else "đoạt giải", winners)
        else:
            facts.no_award_data = True
        low = low.replace(award[0], " ")
    if facts.found:
        facts.rest = " ".join(low.split())
    return facts


def _cue_start(before: str) -> Optional[int]:
    """Vị trí chữ phủ định đang có hiệu lực ở cuối đoạn `before`, hoặc None."""
    hit = _EXCEPT.search(before) or (_EXCEPT_PLAIN.search(before.lower()) if strip_accents(before) == before else None)
    return hit.start() if hit else None


def _leave_out(facts: CatalogFacts, label: str, ids: Set[int]) -> None:
    facts.left_out.append(label)
    facts.unwanted |= ids


def _titles(facts: CatalogFacts, movies: List[dict]) -> None:
    """'phim của Nolan trừ Inception'."""
    for m in movies:
        for name in movie_names(m):
            hit = re.search(rf"(?<!\w){re.escape(name)}(?!\w)", facts.rest, 0 if len(name.split()) == 1 else re.IGNORECASE)
            cue = _EXCEPT_TITLE.search(facts.rest[:hit.start()]) if hit else None
            if cue:
                _leave_out(facts, name, {o["id"] for o in movies if name in movie_names(o)})
                facts.titles_left_out.append(m["title_vi"])
                facts.rest = facts.rest[:hit.start()] + "#" + facts.rest[hit.end():]
                break


def _narrow(facts: CatalogFacts, label: str, ids: Set[int]) -> None:
    facts.labels.append(label)
    facts.wanted = ids if facts.wanted is None else facts.wanted & ids


def _runtime(m: re.Match, vi: str, en_word: str, compare: Callable[[float, float], bool], en: bool) -> Tuple[str, Callable[[dict], bool]]:
    minutes = float(m[1].replace(",", ".")) * (60 if re.match(r"t|g|h", m[2]) else 1) + (int(m[3]) if (m[3] or "").isdigit() else 30 if m[3] else 0)
    return (f"{en_word} {minutes:g} minutes" if en else f"{vi} {minutes:g} phút"), lambda x: compare(x["runtime"], minutes)


def _decade(m: re.Match, en: bool) -> Tuple[str, Callable[[dict], bool]]:
    start = int((m[1] or ("19" if int(m[2]) >= 30 else "20")) + m[2])
    return (f"from the {start}s" if en else f"thập niên {start}"), lambda x: start <= x["year"] < start + 10


def known_awards(movie: dict) -> str:
    """Giải thưởng thật của phim. Kho mẫu ghi 'Won 1 Oscar (dữ liệu mẫu)' theo công thức nên coi như chưa có dữ liệu."""
    awards = str(movie.get("awards") or "")
    return "" if "dữ liệu mẫu" in awards else awards


def movie_names(movie: dict) -> List[str]:
    """Mọi cách gọi tên một phim: tên Việt, tên Anh, có hay không có dấu hai chấm, 'Part Two' hay 'part 2'."""
    vi = movie["title_vi"]
    names = {vi.split("(")[0].strip(), movie.get("title_en") or ""} | set(re.findall(r"\(([^)]+)\)", vi))
    names |= {n.replace(":", "") for n in names if ":" in n} | short_names(movie)
    names |= {re.sub(r"(?i)\b(part|phần) (?:two|hai)\b", r"\1 2", n) for n in names}
    names |= {re.sub(r"(?i):? (?:part|phần) 2$", " 2", n) for n in names}  # 'Dune 2'
    return [n for n in names if n]


def short_names(movie: dict) -> set:
    """Phần đứng trước dấu hai chấm: 'Lật Mặt 7', 'Xứ Cát', 'Top Gun'. Câu trả lời luôn ghi đủ tên phim nên không nhầm với phần khác."""
    return {n.split(":")[0].strip() for n in (movie["title_vi"].split("(")[0], movie.get("title_en") or "") if ":" in n}


def _credits(movie: dict) -> List[str]:
    return [*re.split(r",\s*", movie.get("director") or ""), *(movie.get("cast") or [])]


def _people(facts: CatalogFacts, message: str, movies: List[dict], en: bool) -> None:
    folded = f" {fold_name(message)} "
    people = {}
    for m in movies:
        for name in _credits(m):
            if len(fold_name(name).split()) > 1:
                people.setdefault(name, set()).add(m["id"])
    in_order = sorted((folded.find(f" {fold_name(n)} "), n) for n in people if f" {fold_name(n)} " in folded)
    for name, ids in ((n, people[n]) for _, n in in_order):  # tên đầy đủ thì viết thường, viết không dấu cũng nhận ra
        _apply_person(facts, name, ids, _span(facts.rest, name), en)
    for hit in [*_CREDIT.finditer(facts.rest), *_FILM_BY.finditer(facts.rest)]:
        raw = next(g for g in hit.groups() if g).strip(" .")
        asked = fold_name(raw)
        if not asked or asked in _ROLE_WORDS or hit[0] not in facts.rest or _is_not_a_person(raw, movies):
            continue
        matched = {n: ids for n, ids in people.items() if set(asked.split()) <= set(fold_name(n).split())}  # 'phim của Nolan'
        surely_a_person = hit.re is _CREDIT
        if matched and (surely_a_person or len(asked) > 3):
            start = facts.rest.index(hit[0])
            _apply_person(facts, " / ".join(matched), set().union(*matched.values()), (start, start + len(hit[0])), en)
        elif surely_a_person:
            start = facts.rest.index(hit[0])
            cue = _cue_start(facts.rest[:start])
            if cue is None:
                facts.unknown_people.append(raw)
            # 'trừ phim của <người kho không có>': không có gì để bỏ, chỉ gỡ vế đó ra khỏi câu
            facts.rest = facts.rest[:start if cue is None else cue] + " " + facts.rest[start + len(hit[0]):]


def _apply_person(facts: CatalogFacts, label: str, ids: Set[int], span: Optional[Tuple[int, int]], en: bool) -> None:
    facts.people.append(label)
    cue = _cue_start(facts.rest[:span[0]]) if span else None
    if cue is None:
        _narrow(facts, label, ids)
    else:
        _leave_out(facts, f"with {label}" if en else f"có {label}", ids)
    if span:  # giữ lại chữ 'trừ' cho người thứ hai: 'trừ phim của Nolan với Villeneuve'
        facts.rest = facts.rest[:span[0]] + (" " if cue is None else " #") + facts.rest[span[1]:]


def _span(text: str, name: str) -> Optional[Tuple[int, int]]:
    """Vị trí tên người (viết hoa thường, có dấu hay không đều được) kể cả chữ dẫn và chữ 'đóng' đi kèm."""
    pattern = r"\W+".join(re.escape(w) for w in fold_name(name).split())
    plain = strip_accents(text)
    hit = re.search(rf"(?:(?:cua|do|co|voi|boi|by|with|starring|dien vien|dao dien|directed)\s+)*{pattern}(?:\s+(?:dong|dien|dao dien)(?:\s+chinh)?)?(?!\w)", plain, re.IGNORECASE)
    return hit.span() if hit and len(plain) == len(text) else None


def _is_not_a_person(raw: str, movies: List[dict]) -> bool:
    """'phim của Hàn Quốc', 'phim của Marvel', 'phim của Netflix', tên phim: không phải tên người."""
    parsed = RuleQueryParser().parse(raw)
    words = fold_name(raw)
    titles = {fold_name(t) for m in movies for t in (m["title_vi"].split("(")[0], m.get("title_en") or "")}
    return bool(parsed.countries or parsed.included_genres or parsed.moods) or words in titles or words in _BRANDS or bool(re.fullmatch(r"(?:chau|asia|europe).*", words))


_BRANDS = {"netflix", "hbo", "youtube", "cinemind", "chau a", "chau au", "ai", "minh", "toi"}
