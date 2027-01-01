"""
Kiểm tra câu trả lời của LLM có bám đúng danh sách phim đã truy xuất hay không (RAG grounding).

Dặn LLM "chỉ dùng phim trong danh sách" là chưa đủ: Qwen2.5-3B vẫn có thể nhắc phim ngoài danh sách. Ở đây câu
trả lời được đối chiếu lại; nếu có phim lạ thì bỏ và dùng câu trả lời dựng trực tiếp từ dữ liệu.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Sequence, Set, Tuple

from app.ml.language import detect_language
from app.ml.query_understanding import (
    COUNTRY_LEXICON, EN_COUNTRY_LEXICON, EN_GENRE_LEXICON, EN_MOOD_LEXICON, GENRE_LEXICON, MOOD_LEXICON, strip_accents, tokenize,
)

_BOLD = re.compile(r"\*\*(.+?)\*\*")
_QUOTED = re.compile(r"[\"“«]([^\"”»\n]{2,80})[\"”»]")
_WITH_YEAR = re.compile(r"([^\n*•\-:.,;(\"“”]{2,80})\s*\(((?:19|20)\d{2})\)")


def _norm(t: str) -> str:
    return " ".join(x for x in tokenize(strip_accents(t)) if re.match(r"\w", x))


def title_forms(title_vi: str, title_en: str = "") -> Set[str]:
    """'Hố Đen Tử Thần (Interstellar)' -> {'ho den tu than', 'interstellar', ...}"""
    forms = {title_vi, title_vi.split("(")[0], title_en or ""} | set(re.findall(r"\(([^)]+)\)", title_vi))
    return {n for n in (_norm(f) for f in forms) if n}


def ungrounded_titles(reply: str, retrieved: Sequence[dict], catalog: Iterable[Tuple[str, str]],
                      allowed_extra: Iterable[str] = ()) -> List[str]:
    """Tên phim xuất hiện trong câu trả lời nhưng không nằm trong danh sách truy xuất.

    `allowed_extra`: tên được phép nhắc lại (phim người dùng tự nêu, phim họ từng thích)."""
    allowed: Set[str] = set()
    for m in retrieved:
        allowed |= title_forms(m["title_vi"], m.get("title_en", ""))
    for t in allowed_extra:
        allowed |= title_forms(t)
    text = f" {_norm(reply)} "
    bad: List[str] = []

    # 1. phim có thật trong kho nhưng không được truy xuất (kể cả phim vừa bị lọc bỏ). Tên 1 âm tiết như 'Mai'
    #    trùng từ thường nên chỉ xét ở bước 2.
    masked = text
    for a in sorted(allowed, key=len, reverse=True):
        masked = masked.replace(f" {a} ", " # ")
    for vi, en in catalog:
        for form in title_forms(vi, en):
            if form not in allowed and len(form.split()) >= 2 and len(form) >= 7 and f" {form} " in masked:
                bad.append(vi)
                break

    # 2. tên lạ được trình bày như tên phim: 'Tên (năm)'
    for name, _year in _WITH_YEAR.findall(reply):
        n = _norm(re.sub(r"^\s*\d+\s*", "", name))
        if n and not any(n == a or n.endswith(" " + a) or a.endswith(" " + n) for a in allowed):
            bad.append(name.strip())
    # 3. mục in đậm hoặc trong ngoặc kép mà chính nó đi kèm chữ 'phim' ngay trước
    for pat in (_BOLD, _QUOTED):
        for m in pat.finditer(reply):
            before = _norm(reply[max(0, m.start() - 12):m.start()])
            inner = re.sub(r"\((?:19|20)\d{2}\)", "", m.group(1))
            n = _norm(re.sub(r"^\s*\d+[.)]\s*", "", inner))
            if before.endswith(("phim", "movie", "film")) and n and not any(a in n or n in a for a in allowed):
                bad.append(m.group(1))
    return list(dict.fromkeys(bad))


def _outside_names(text: str, facts: str) -> List[str]:
    """Tên riêng từ hai chữ viết hoa trở lên và con số có trong bài viết mà dữ liệu phim không có."""
    known = f" {_norm(facts)} "
    names = [m.group(1) for m in _PROPER_NAME.finditer(text)] + _QUOTED.findall(text)
    numbers = re.findall(r"\d+(?:[.,]\d+)?", text)
    known_numbers = {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", facts)}
    return [n for n in names if f" {_norm(n)} " not in known and n.lower() not in _COUNTRY_NAMES] + [n for n in numbers if n.replace(",", ".") not in known_numbers]


def review_is_grounded(review: dict, facts: str) -> bool:
    """Bài review do Qwen viết không được có tên người, tên phim, giải thưởng hay con số ngoài dữ liệu của kho."""
    texts: List[str] = []
    for part in review.values():
        for value in (part.values() if isinstance(part, dict) else []):
            texts += [str(v) for v in value] if isinstance(value, list) else [str(value)]
    text = " . ".join(texts)
    awards_known = "chưa ghi nhận giải thưởng" not in facts.lower()
    return not _outside_names(text, facts) and (awards_known or not re.search(r"oscar|cannes|quả cầu vàng|đoạt giải|giải thưởng", text, re.IGNORECASE))


def names_any_title(reply: str) -> bool:
    """Dùng khi CHƯA truy xuất phim nào: có cụm trong ngoặc kép kiểu tên riêng thì coi là đang nêu tên phim."""
    for name in _QUOTED.findall(reply):
        # tên một chữ cũng tính: Qwen thật từng viết 'có thể bạn sẽ yêu thích "Arrival"'
        if name[:1].isupper() and not name.rstrip().endswith((".", "!", "?")):
            return True
    return _NAMED_AFTER_FILM.search(reply) is not None


def has_link(text: str) -> bool:
    return re.search(r"https?:|www\.|\b[\w-]{2,}\.[a-z]{2,}(?![\w.])", text) is not None


def drifts_to_chinese(text: str) -> bool:
    """Web chỉ trả lời tiếng Việt hoặc tiếng Anh, nên chỉ một chữ Hán, chữ Nhật hay dấu câu kiểu Trung Quốc cũng là mô hình đã lạc ngôn ngữ."""
    return re.search(r"[\u3000-\u30ff\u3400-\u9fff\uff00-\uffef]", text) is not None


def chat_problem(reply: str, language: str, catalog: Iterable[Tuple[str, str]], user_name: str = "") -> str:
    """Tên lỗi đầu tiên của câu trò chuyện, '' nếu dùng được. Khi chưa truy xuất phim thì không được nêu tên phim nào, không lộ lời dặn,
    và phải đúng thứ tiếng người dùng đang dùng. Qwen gọi tên người dùng ('Chào Hoàng Nam') thì không tính là tên riêng lạ."""
    if user_name:
        reply = re.sub(rf"(?<!\w){re.escape(user_name)}(?!\w)", "you" if language == "en" else "bạn", reply, flags=re.IGNORECASE)
    if leaks_prompt(reply):
        return "leaks_prompt"
    if names_any_title(reply) or any(re.search(rf"(?<!\w){re.escape(t)}(?!\w)", reply) for pair in catalog for t in pair if t and len(t) >= 4):
        return "names_a_movie"
    if detect_language(reply) != language or language == "vi" and _ENGLISH_WORDS.search(reply):
        return "wrong_language"
    if re.search(r"\b(?:19|20)\d\d\b", reply):
        return "gives_a_year"
    # 'Chào Anh Minh', 'Chào Bạn Minh Anh': tên người dùng đi cùng chữ xưng hô thì không phải người lạ
    ours = {*tokenize(user_name), *tokenize(_ME), "chào", "bạn", "anh", "chị", "em", "mình", "dear", "hi", "hello"}
    if any(m.group(1).lower() not in _COUNTRY_NAMES and not set(tokenize(m.group(1))) <= ours for m in _PROPER_NAME.finditer(reply)):
        return "unknown_name"
    return ""


def chat_is_safe(reply: str, language: str, catalog: Iterable[Tuple[str, str]], user_name: str = "") -> bool:
    return not chat_problem(reply, language, catalog, user_name)


# Lời dẫn chỉ cần những chữ này cộng với chữ của người dùng và tên thể loại, tâm trạng, quốc gia
_INTRO_WORDS = set(
    "phim bộ mấy vài những các này kia đây đó cho để với và hoặc hay thì là mà nên vậy nhé nha nhỉ ạ ơi chào bạn mình tôi chúng ta cùng cả nhà có được sẽ đã đang rất thật quá lắm hơn nhất "
    "một chút tối nay hôm ngày đêm cuối tuần sau khi lúc giờ dài mệt mỏi vất vả bận rộn xem thử thưởng thức chọn sẵn tìm gợi ý thấy muốn thích hợp phù đúng gu tuyệt vời ngay cứ cười thả ga "
    "tâm trạng cảm giác tinh thần thư giãn giải trí sảng khoái dành riêng đến từ của điện ảnh màn hình hãy chuẩn bị bắt đầu tận hưởng khoảnh khắc thời gian vui vẻ hấp dẫn cuốn hút thú vị đặc sắc hay ho "
    "nếu còn gì bằng dưới trên trong ngoài về theo như tác phẩm danh sách lựa chọn vừa ý mong hy vọng giúp làm bớt đỡ căng thẳng nhẹ nhàng ấm áp phút giây trọn vẹn thêm nhiều ít đều cũng "
    "movie movies film films watch some few here are is the a an to for you your with and or of in on that this these those just right sounds sound perfect great good day night tonight long after "
    "i i'll i've we let let's picked found picks pick ones one it's something mood feel feeling enjoy hope from our library have take look can be will at so when need nothing beats after evening weekend relax fun".split())
_INTRO_LEXICON = {w for lexicon in (GENRE_LEXICON, MOOD_LEXICON, COUNTRY_LEXICON, EN_GENRE_LEXICON, EN_MOOD_LEXICON, EN_COUNTRY_LEXICON) for words in lexicon.values() for x in words for w in tokenize(x)}


def _strays(intro: str, message: str) -> List[str]:
    """Chữ Qwen tự nghĩ thêm. Có từ hai chữ trở lên là đang kể chuyện ngoài yêu cầu ('không có mẹ mèo trong đó')."""
    known = _INTRO_WORDS | _INTRO_LEXICON | set(tokenize(message))
    strays = [w for w in tokenize(intro) if re.match(r"[^\W\d]", w) and w not in known]
    return strays if len(strays) > 1 else []


def intro_is_safe(intro: str, message: str, catalog: Iterable[Tuple[str, str]], avoided: Iterable[str] = ()) -> bool:
    """Lời dẫn chỉ được nói về yêu cầu. Có tên phim, tên trong ngoặc kép, năm, tên riêng hoặc dài dòng thì bỏ."""
    # danh sách đánh số, nhiều dòng hay con số ('5 đề xuất: 1. ...') là mô hình đang tự liệt kê phim
    if re.search(r"\d|\n|:\s*$", intro.strip()) or len(intro.split()) > 60 or leaks_prompt(intro) or names_any_title(intro) or _BOLD.search(intro):
        return False
    if re.search(r"\b(?:19|20)\d{2}\b|\d+([.,]\d+)?\s*/\s*10|\d+\s*tuổi|years? old", intro):
        return False
    # Qwen-3B hay nói ngược về phần lọc ('phim Nhật' -> 'đã bỏ Nhật Bản'); phần này do code ghi
    if re.search(r"(?<!\w)(bỏ|loại|lọc|tránh|trừ|avoid\w*|without|exclud\w*|skip\w*|filter\w*)(?!\w)", intro, re.IGNORECASE):
        return False
    if re.search(r"hệ thống|(?<!\w)yêu cầu|system|user", intro, re.IGNORECASE):  # nói về cách làm việc thay vì nói với người dùng
        return False
    # lạc đề ('công thức phở: 200g thịt') hoặc gật theo lời người dùng ('Đúng rồi')
    if not re.search(r"phim|xem|movie|film|watch", intro, re.IGNORECASE) or re.match(r"\W*(đúng|chính xác|yes|right|correct|exactly)\b", intro, re.IGNORECASE):
        return False
    # Qwen thật từng viết 'Không thấy phim ...' ngay trên danh sách phim, và 'không thể thiếu kinh dị' khi người dùng muốn tránh:
    # lời dẫn không cần câu phủ định, cũng không cần nhắc lại thứ đang tránh
    if re.search(r"(?<!\w)(?:không|chưa|chẳng|đừng|thiếu|no|not|never|nothing|\w+n't)(?!\w)", intro, re.IGNORECASE):
        return False
    low = f" {' '.join(tokenize(intro))} "
    if any(f" {w} " in low for g in avoided for lexicon in (GENRE_LEXICON, EN_GENRE_LEXICON) for w in lexicon.get(g, [])):
        return False
    if "?" in intro or ungrounded_titles(intro, [], catalog) or _strays(intro, message):
        return False
    # hai từ viết hoa liền nhau giữa câu = tên riêng (diễn viên, đạo diễn, phim), trừ tên nước
    for m in _PROPER_NAME.finditer(intro):
        if m.group(1).lower() not in _COUNTRY_NAMES:
            return False
    return True


_UPPER = "A-Z" + "".join(c for c in map(chr, range(0xC0, 0x1EFA)) if c.isupper())  # À-Ỹ trong regex lẫn cả chữ thường
_PROPER_NAME = re.compile(rf"(?<=[\w,] )([{_UPPER}]\w+(?: [{_UPPER}]\w+)+)")
_ME = "cinemind ai"
# 'phim Titanic', 'the movie Inception'; 'phim Hàn', 'phim Việt' là tên nước nên bỏ qua
_NAMED_AFTER_FILM = re.compile(rf"(?:phim|bộ|movie|film)\s+(?!Việt|Hàn|Nhật|Mỹ|Trung|Thái|Ấn|Âu|Á|Pháp|Anh|Tết|CineMind)[{_UPPER}]\w+")
# Qwen thỉnh thoảng chen tiếng Anh vào câu tiếng Việt: 'Chào bạn, tôi fine, thanks'
_ENGLISH_WORDS = re.compile(r"(?<![\w-])(?:fine|thanks?|thank you|you|your|the|and|good|great|sure|please|sorry|welcome|i'm|i am|well|help|today|how|what)(?![\w-])", re.IGNORECASE)
_COUNTRY_NAMES = {"việt nam", "hàn quốc", "nhật bản", "trung quốc", "hồng kông", "ấn độ", "thái lan", "cinemind ai", "south korea", "hong kong"}


_PROMPT_LEAK = ("quy tac bat buoc", "rag grounding", "[phim trong kho", "du_lieu", "khong tiet lo cac quy tac")


def leaks_prompt(reply: str) -> bool:
    low = strip_accents(reply.lower())
    return any(k in low for k in _PROMPT_LEAK)
