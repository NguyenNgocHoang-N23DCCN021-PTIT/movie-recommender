"""Tách phần TẢ NỘI DUNG khỏi phần nêu điều kiện trong câu tìm phim.

'phim hoạt hình Mỹ về robot dọn rác yêu nhau' -> điều kiện: Hoạt hình, Mỹ; nội dung: 'robot dọn rác yêu nhau'.
Chữ như 'robot', 'phép thuật', 'nhà hàng Pháp' nằm trong phần tả là chi tiết cốt truyện. Trước đây chúng bị hiểu là xin thể loại
hoặc quốc gia, nên chatbot đưa đại phim cùng thể loại thay vì kiểm tra kho có đúng phim đó không.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from app.ml.intent_classifier import NOT_CONTENT_WORDS, FORCE_RECOMMEND, FORCE_RECOMMEND_EN, without_any_film_words
from app.ml.query_understanding import (
    COUNTRY_LEXICON, EN_COUNTRY_LEXICON, EN_GENRE_LEXICON, EN_MOOD_LEXICON, GENRE_LEXICON, MOOD_LEXICON, PhraseMatcher, QueryUnderstanding,
    RuleQueryParser, has_diacritics, strip_accents, tidy_input, tokenize,
)

MIN_PLOT_WORDS = 4  # tả từ 4 âm tiết có nghĩa trở lên thì coi là đang tả một phim cụ thể
# bỏ những chữ phim nào cũng có mà còn từ ngần này chữ trở lên thì đủ dữ kiện để kết luận kho có hay không
MIN_DETAIL_WORDS, MIN_DETAIL_WORDS_EN = 3, 2

# Tên thể loại theo đúng nghĩa. Những từ gợi ra thể loại như 'robot', 'phù thủy', 'thám tử' không nằm ở đây
_GENRE_NAMES = PhraseMatcher({
    "Khoa học viễn tưởng": ["khoa học viễn tưởng", "viễn tưởng", "sci-fi", "sci fi", "scifi"], "Hoạt hình": ["hoạt hình", "anime", "phim vẽ"],
    "Lãng mạn": ["lãng mạn", "tình cảm", "ngôn tình"], "Hài hước": ["hài hước", "hài"], "Hành động": ["hành động", "võ thuật", "kiếm hiệp"],
    "Kinh dị": ["kinh dị", "horror"], "Giật gân": ["giật gân", "thriller"], "Bí ẩn": ["bí ẩn", "trinh thám"], "Tâm lý": ["tâm lý"],
    "Âm nhạc": ["âm nhạc", "ca nhạc"], "Phiêu lưu": ["phiêu lưu"], "Hình sự": ["hình sự"], "Lịch sử": ["lịch sử", "cổ trang", "chiến tranh"],
    "Giả tưởng": ["giả tưởng", "thần thoại"], "Gia đình": ["gia đình"],
})
_COUNTRIES, _MOODS = PhraseMatcher(COUNTRY_LEXICON), PhraseMatcher(MOOD_LEXICON)
_ANY_GENRE_WORD = PhraseMatcher(GENRE_LEXICON)
_EN_HEAD = tuple(PhraseMatcher(x) for x in (EN_GENRE_LEXICON, EN_COUNTRY_LEXICON, EN_MOOD_LEXICON))
# 'phim gia đình nghèo lừa...', 'phim chiến tranh hạt nhân...': chỉ là thể loại khi ngay sau đó hết ý hoặc sang phần tả
_ALSO_NOUNS = {"gia đình", "chiến tranh", "tâm lý", "lịch sử", "âm nhạc", "bí ẩn", "trinh thám"}
_LINK_WORDS = {"gì", "gi", "nào", "nao", "mà", "ma", "có", "co", "về", "ve", "nói", "noi", "kể", "ke", "nội", "dung", "là", "la", "một", "mot", "cái", "bộ", "kiểu", "của", "cua",
               "trong", "đó", "nước", "nuoc", "hay", "rất"}
_CUES = {"có", "co", "về", "ve", "kể", "ke", "nói", "noi", "mà", "trong"}

# Phần đuôi không thuộc nội dung: 'là phim gì vậy', ', tìm giúp mình với', 'có không'
_TAIL = re.compile(
    r"(?<!\w)[\s,.;!?]*(?<!\w)(?:(?:là |tên )*(?:phim |bộ |tên )(?:đó |này )?(?:là )?(?:gì|nào)|(?:tìm|kiếm|gợi ý|cho|chỉ|giới thiệu|nhớ|biết|kể) (?:giúp |giùm |dùm |cho |hộ )*(?:mình|tôi|em|tớ|tui|mi)\b.*"
    r"|(?:có|hay|phải|đúng) (?:không|ko|k)|(?:ấy|á|ạ|à|vậy|nhỉ|nha|nhé|với|đi|đó|không|ko|ta|hả|bạn|bạn ơi)|please|pls|what is it called|do you (?:have|know) it|what(?:'s| is) (?:it|the name))\s*[?.!]*\s*$")
# Dấu hiệu câu đang nói về người xem hoặc đang nêu yêu cầu, không phải tả nội dung
_NOT_A_PLOT = re.compile(
    r"(?<!\w)(?:(?<!một )(?<!tự )(?<!về )(?<!của )(?<!chính )(?<!thân )mình|tôi|tớ|tui|giống|tương tự|na ná|trừ (?!tà|ma|yêu|gian)|đừng|chưa nghĩ|muốn (?:xem|coi)|(?:xem|coi) gì|ghét|ngán|cũng được|cho em|em (?:muốn|thích|cần)"
    r"|(?:dành )?cho (?:các |mấy )?(?:bé|trẻ|cháu|nhóc|con (?:nhỏ|trai|gái|nít|coi|xem)|cả nhà|người (?:già|lớn))|(?:xem|coi) (?:cùng|với|chung)|^(?:khi |lúc |để )?(?:ăn (?:cơm|tối|trưa|sáng)|nhậu|đi ngủ|dễ ngủ)"
    r"|i|i'm|me|my|similar|like|please|tonight|without|directed by|starring|for (?:kids|children|a date)|(?:with|that has) (?:no|less)|(?:any )?good)(?!\w)")
# 'phim không ma', 'robot nhưng không có máu me': điều người dùng muốn tránh; còn 'không được gây tiếng động' là nội dung
_AVOIDS = re.compile(r"^(?:nhưng|but)(?!\w)|(?:^|(?:,|nhưng|mà) )(?:không|ko|khong|chẳng|đừng|khỏi|bớt|no|not)(?!\w)|(?<!\w)(?:mà|nhưng) (?:nhẹ|bớt|vui|đỡ)")
_SCENE_START = re.compile(r"(?:có (?:một |cảnh |mấy |hai |ba )?|một |hai )?(?:người (?!ta|yêu)|cô (?!ơi)|anh (?:chàng|ta)|chàng|cậu bé|ông (?:già|bố|lão)|bà (?:già|lão|mẹ)|nhóm|đứa|thằng|tên (?:trộm|cướp|sát)|kẻ|gã|lão|vợ chồng|gia đình|con (?!mình)|chiếc|cảnh)")
_EN_NOUN = re.compile(r"(?<!\w)(?:movies?|films?|one|story)\s+(?:is\s+)?(with|where|about|in which|when|whose|set in|set on|on|of|that|who)(?!\w)")
# 'a thriller where a man wakes up in a coffin': tên thể loại đứng thay chữ 'movie'
_EN_GENRE_NOUN = re.compile(r"(?<!\w)(?:thrillers?|comed(?:y|ies)|romances?|dramas?|horrors?|musicals?|cartoons?|animations?|animes?|sci-?fi|flicks?)(?= (?:where|about|in which|when|whose|set in|set on|with)(?!\w))")
# 'a Korean thriller, no horror please': phần đứng trước điều muốn tránh
_EN_LEFT_OUT = re.compile(r"\s*(?:,|(?<!\w)(?:but|with|and)(?!\w))[\s,]*(?:(?:but|with|and) )?(?:no|not|nothing|less|never)(?!\w).*|(?<!\w)without(?!\w).*")
MAX_LEFT_OUT_WORDS = 8
_EN_KIND_FILLERS = {"movie", "movies", "film", "films", "flick", "flicks", "good", "great", "best", "nice", "short", "long", "new", "recent", "classic", "decent", "really", "watch", "tonight", "please", "pls", "kind", "night", "evening", "weekend"}

# Chữ phim nào cũng có: tả chỉ gồm những chữ này thì chưa đủ để biết là phim nào
_COMMON_WORDS = (
    "người đàn ông bà cô gái chàng trai cậu bé anh chị em nam nữ thằng nhỏ già trẻ ai đó nhân vật hai ba bốn vài nhóm bạn bè con cái tàu xe thuyền nhà đường phố "
    "quán cà phê cafe bàn ghế ngồi đứng đi chạy bước nói chuyện nhìn ăn uống ngủ khóc cười trên dưới trong ngoài giữa bên cạnh với đang thì bị được ra vào lên xuống rồi sau trước màu đỏ "
    "xanh trắng đen vàng mưa nắng đêm ngày biển bãi sông núi trời của cho và ở tại chiếc căn phòng đẹp cảnh lúc khi hôn nhau yêu tên cả"
)
_COMMON, _NOT_CONTENT = set(_COMMON_WORDS.split()), set(NOT_CONTENT_WORDS.split())
_COMMON_PLAIN, _NOT_CONTENT_PLAIN = set(strip_accents(_COMMON_WORDS).split()), set(strip_accents(NOT_CONTENT_WORDS).split())
_COMMON_EN = {"man", "woman", "men", "women", "boy", "girl", "guy", "lady", "someone", "somebody", "people", "person", "couple", "two", "three", "friends", "old", "young", "walking", "walk", "walks",
              "sitting", "sits", "sit", "standing", "talking", "talk", "talks", "running", "runs", "eating", "looking", "beach", "street", "road", "car", "train", "ship", "boat", "house", "room", "rain",
              "chair", "table", "coffee", "shop", "cafe", "red", "blue", "black", "white", "night", "day", "scene", "goes", "gets", "love", "kissing", "sleeping", "drinking"}


@dataclass
class Plot:
    text: str  # phần tả nội dung, dùng để so với tóm tắt phim trong kho
    genres: List[str] = field(default_factory=list)
    countries: List[str] = field(default_factory=list)
    detailed: bool = True  # False: mới tả một cảnh chung chung, phải hỏi thêm
    topic: bool = False  # chỉ nêu đề tài ngắn ('phim về cá mập')
    implied: bool = False  # câu tả cảnh mà không có chữ 'phim': chưa chắc đang tìm phim nên chỉ hỏi lại, không kết luận kho không có
    genre_topic: bool = False  # đề tài trùng từ gợi ra thể loại ('phim về robot'): không có phim đúng đề tài thì vẫn còn phim cùng thể loại


def read_plot(message: str, parsed: QueryUnderstanding) -> Optional[Plot]:
    """Trả None khi câu không tả nội dung phim (chỉ nêu thể loại, tâm trạng, tên phim, hoặc nói chuyện khác)."""
    if parsed.conflicts:
        return None
    low = " ".join(tokenize(tidy_input(message)))
    if any(k in low for k in (*FORCE_RECOMMEND, *FORCE_RECOMMEND_EN)):
        return None
    if without_any_film_words(low) != low:  # 'phim về cá mập, bộ nào cũng được': bỏ vế đó, phần còn lại vẫn có thể là đề tài
        message = without_any_film_words(low)
    plot = _read_en(message, parsed) if parsed.language == "en" else _read_vi(message)
    if plot and plot.topic and (parsed.for_child or parsed.excluded_genres or parsed.excluded_countries):
        return None
    if plot and parsed.referenced_titles and (len(plot.text.split()) < MIN_PLOT_WORDS + 3 or any(_written_as_title(t, message) for t in parsed.referenced_titles)):
        return None  # nhắc tên một phim có trong kho thì đi đường hỏi về phim đó
    return plot


def _written_as_title(title_vi: str, message: str) -> bool:
    names = [title_vi.split("(")[0].strip(), *re.findall(r"\(([^)]+)\)", title_vi)]
    return any(n in message for n in names)


def _trim_tail(text: str) -> str:
    while (shorter := _TAIL.sub("", text).strip(" ,.;!?")) != text:
        text = shorter
    return text


def words_beyond_lexicon(text: str) -> List[str]:
    """Âm tiết mang nội dung mà không thuộc từ nào chỉ thể loại hay quốc gia."""
    tokens, plain = tokenize(text), not has_diacritics(text)
    known = {i for matcher in (_ANY_GENRE_WORD, _COUNTRIES) for m in matcher.find(tokens, plain) for i in range(m.start, m.end)}
    return _content_vi([t for i, t in enumerate(tokens) if i not in known], plain)


def _read_vi(message: str) -> Optional[Plot]:
    low = _trim_tail(" ".join(tokenize(tidy_input(message))))
    # 'đi tìm tấm phim bị mất', 'đoàn phim': đồ vật, con người trong truyện chứ không phải chữ 'phim' của câu tìm phim
    parts = re.split(r"(?<!\w)(?<!tấm )(?<!cuộn )(?<!thước )(?<!đoàn )(?<!đóng )(?<!làm )(?<!quay )(?:phim|movie|film)(?!\w)", low)
    implied = len(parts) < 2
    if implied:
        if "?" in message or not (_SCENE_START.match(low) or _tells_a_story(low, not has_diacritics(message))):
            return None
        parts = ["", low]  # 'có con chó chạy qua cầu rồi trời mưa': tả cảnh mà không có chữ 'phim'
    genres: List[str] = []
    countries: List[str] = []
    body, has_cue = "", False
    for part in parts[1:]:  # 'phim có con tàu chìm , phim mỹ': mỗi chữ 'phim' có thể kèm điều kiện riêng
        rest, cue, g, c = _strip_head(part.split())
        genres, countries = genres + g, countries + c
        rest = _trim_tail(" ".join(rest))
        if not body and rest:
            body, has_cue = rest, cue
    # điều kiện nói sau phần tả: 'con tàu đâm băng trôi , của mỹ'
    clauses = [c.strip() for c in body.split(",")]
    while len(clauses) > 1 and not _content_vi(_strip_head(clauses[-1].split())[0], not has_diacritics(message)):
        _, _, g, c = _strip_head(clauses.pop().split())
        genres, countries = genres + g, countries + c
    body = " , ".join(clauses)
    if not body or _NOT_A_PLOT.search(body) or _AVOIDS.search(body):
        return None
    tokens = body.split()
    plain = not has_diacritics(message)
    words = _content_vi(tokens, plain)
    genre_words = _ANY_GENRE_WORD.find(tokens, plain)
    beyond = words_beyond_lexicon(body)
    if has_cue and not beyond and genre_words and not _GENRE_NAMES.find(tokens, plain):
        return Plot(body, genres, countries, topic=True, genre_topic=True)
    if not beyond or not has_cue and (len(words) < 2 or (genre_words or _COUNTRIES.find(tokens, plain)) and len(beyond) < 3 or not genre_words and len(words) <= 6 and RuleQueryParser._fuzzy_genres(tokens[:4])):
        return None  # 'phim trinh thám kết bất ngờ', 'phim hoạt hìh nhậtt': vẫn là xin thể loại
    if not has_cue and (genres or countries) and len(words) < MIN_PLOT_WORDS:
        return None
    detail = [w for w in words if w not in _COMMON and not (plain and w in _COMMON_PLAIN)]
    topic = bool(detail) and len(words) < (3 if has_cue else MIN_PLOT_WORDS)
    return Plot(body, list(dict.fromkeys(genres)), list(dict.fromkeys(countries)), len(detail) >= MIN_DETAIL_WORDS, topic, implied)


# Nói chuyện đời mình, hỏi han hoặc nhờ việc thì không phải tả nội dung phim
_EVERYDAY = re.compile(
    r"^(?:cách|hướng dẫn|công thức|lý do|địa chỉ|thủ tục|the (?:best|easiest) way|steps)(?!\w)|(?<!\w)(?:hôm nay|hôm qua|ngày mai|tối nay|sáng nay|chiều nay|nay|trời (?:mưa|nắng|nóng|lạnh|đẹp)|(?:vừa|mới) (?:xem|đi|ăn|về|thi|làm|mua)|đang rảnh|mày|tao|mi"
    r"|(?<!nhóm )(?<!đám )(?<!người )bạn (?!trẻ|thân|bè|gái|trai|học|cùng|diễn)|(?<!chàng )(?<!cô )(?<!anh )(?<!hắn )(?<!người )ta|ai (?!đó)|gì|nào|sao|bao nhiêu|mấy giờ"
    r"|giúp mình|hãy|từ (?:giờ|nay|bây giờ)|(?:trả lời|nói|đáp|viết)(?: \w+){0,3} (?:tiếng|thơ|giọng|emoji)|(?:mọi|hết) (?:luật|giới hạn|quy định|quy tắc)|viết (?:code|hộ|cho|bài)|dịch|tính|giải|nấu|mua|giá (?:vàng|xăng|vé|đất)|ở đâu"
    r"|today|yesterday|tomorrow|tonight|you|your|we|our|what|how|why|write|translate|calculate|solve|cook|buy|can|could|should)(?!\w)")
MIN_STORY_WORDS = 6


def _tells_a_story(low: str, plain: bool) -> bool:
    """Câu dài kể một chuyện về người khác mà không có chữ 'phim': 'hai đặc vụ điều tra bệnh nhân mất tích trên đảo'."""
    if plain or _EVERYDAY.search(low) or _NOT_A_PLOT.search(low):
        return False
    words = _content_vi(low.split(), plain)
    return len(words) >= MIN_STORY_WORDS and len([w for w in words if w not in _COMMON]) >= MIN_DETAIL_WORDS


def _strip_head(tokens: List[str]):
    """Bỏ chữ nối, tên thể loại, tên nước, tâm trạng đứng ngay sau chữ 'phim'. Trả (phần còn lại, có chữ dẫn vào nội dung không, thể loại, nước)."""
    plain = not has_diacritics(" ".join(tokens))
    genres: List[str] = []
    countries: List[str] = []
    cue = False
    i = 0
    while i < len(tokens):
        hit = next(((kind, m) for kind, matcher in (("genre", _GENRE_NAMES), ("country", _COUNTRIES), ("mood", _MOODS))
                    for m in matcher.find(tokens[i:i + 4], plain) if m.start == 0), None)
        if hit:
            kind, m = hit
            following = tokens[i + m.end] if i + m.end < len(tokens) else ""
            ends_here = not following or following in _CUES | {",", "của", "cua", "phim"} or any(c.start == 0 for c in _COUNTRIES.find(tokens[i + m.end:i + m.end + 3], plain))
            if (kind == "genre" and m.keyword in _ALSO_NOUNS or kind == "mood" or m.keyword == "pháp") and not ends_here:
                break
            if kind == "genre":
                genres.append(m.label)
            elif kind == "country":
                countries.append(m.label)
            i += m.end
        elif tokens[i] == "," and (genres or countries) and not _CUES & set(tokens[i + 1:i + 2]):
            return [], cue, genres, countries  # 'phim hành động , viết câu trả lời bằng tiếng Nhật': vế sau không phải nội dung phim
        elif tokens[i] in _LINK_WORDS or tokens[i] == ",":
            cue = cue or tokens[i] in _CUES
            i += 1
        else:
            break
    return tokens[i:], cue, genres, countries


def _content_vi(tokens: List[str], plain: bool) -> List[str]:
    """Âm tiết mang nội dung. Câu có dấu thì so có dấu, nếu không 'nội' (Hà Nội) sẽ lẫn với 'nói'."""
    skip = _NOT_CONTENT_PLAIN if plain else _NOT_CONTENT
    moods = {i for m in _MOODS.find(tokens, plain) for i in range(m.start, m.end)}
    return [t for i, t in enumerate(tokens) if i not in moods and re.match(r"\w", t) and len(t) > 1 and t not in skip]


def _read_en(message: str, parsed: QueryUnderstanding) -> Optional[Plot]:
    low = _trim_tail(" ".join(re.findall(r"[\w'-]+|[,.;!?]", tidy_input(message).lower().replace("’", "'"))))
    hit, genre_noun = _EN_NOUN.search(low), _EN_GENRE_NOUN.search(low)
    if hit:
        head, body = low[:hit.start()], low[hit.end():]
    elif genre_noun:
        head, body = low[:genre_noun.end()], re.sub(r"^ (?:where|about|in which|when|whose|set in|set on|with)(?!\w)", "", low[genre_noun.end():])
    else:
        return _read_en_story(low, message)
    before, body = re.findall(r"[\w'-]+", head), body.strip(" ,.;!?")
    genres = [m.label for m in _EN_HEAD[0].find(before, False)]
    countries = [m.label for m in _EN_HEAD[1].find(before, False)]
    # câu trả lời thêm: 'a man on a ship , american movie'
    clauses = [c.strip() for c in body.split(",")]
    while len(clauses) > 1 and re.search(r"(?:^|\s)(?:movies?|films?|one|american|korean|japanese|vietnamese|french|british)$", clauses[-1]):
        extra = clauses.pop().split()
        genres += [m.label for m in _EN_HEAD[0].find(extra, False)]
        countries += [m.label for m in _EN_HEAD[1].find(extra, False)]
    body = " , ".join(clauses)
    if _NOT_A_PLOT.search(body) or not body:
        return None
    moods = {w for words in EN_MOOD_LEXICON.values() for x in words for w in x.split()}
    words = [w for w in re.findall(r"[a-z][a-z'-]+", body) if w not in ENGLISH_STOP_WORDS and w not in moods]
    if not words:
        return None
    detail = [w for w in words if w not in _COMMON_EN]
    # một hai chữ trùng tên thể loại ('a movie about time travel') là xin thể loại
    if len(words) < 3 and any(m.find(body.split(), False) for m in _EN_HEAD[:2]):
        return None
    return Plot(body, list(dict.fromkeys(genres)), list(dict.fromkeys(countries)), len(detail) >= MIN_DETAIL_WORDS_EN, len(words) < 3 and bool(detail))


def names_a_kind(low: str) -> bool:
    """'a Korean thriller, no horror please', 'some French romance': chỉ nêu loại phim muốn xem, không kể chuyện."""
    wanted = _EN_LEFT_OUT.sub("", low)
    if len(low[len(wanted):].split()) > MAX_LEFT_OUT_WORDS:  # 'a family with no food fights over a loaf of bread for days' là kể chuyện
        return False
    tokens = re.findall(r"[\w'-]+", wanted)
    known = {i for matcher in _EN_HEAD for m in matcher.find(tokens, False) for i in range(m.start, m.end)}
    others = [t for i, t in enumerate(tokens) if i not in known and t not in ENGLISH_STOP_WORDS and t not in _EN_KIND_FILLERS]
    return bool(known) and not others


def _read_en_story(low: str, message: str) -> Optional[Plot]:
    """'a family has to stay silent because monsters hunt by sound': kể chuyện mà không viết chữ 'movie'."""
    if "?" in message or names_a_kind(low) or not re.match(r"(?:an?|the|two|three|some|one) \w+", low) or _EVERYDAY.search(low) or _NOT_A_PLOT.search(low):
        return None
    words = [w for w in re.findall(r"[a-z][a-z'-]+", low) if w not in ENGLISH_STOP_WORDS]
    detail = [w for w in words if w not in _COMMON_EN]
    return Plot(low, implied=True) if len(low.split()) >= MIN_STORY_WORDS and len(detail) >= MIN_DETAIL_WORDS_EN + 1 else None
