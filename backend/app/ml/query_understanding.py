"""
Model 1 · Bộ hiểu câu hỏi tiếng Việt v2 (Query Understanding).

Sửa 3 lỗi cấu trúc đã đo trong bộ kiểm thử 100 ca (sai 51%):
1. Khớp chuỗi con: 'tối mai' bị hiểu thành 'ma' (Kinh dị), 'hai đứa' thành 'hài'.
   -> Tách từ theo âm tiết và khớp cụm từ trên ranh giới âm tiết (longest-match-first, mỗi âm tiết
      chỉ thuộc về 1 cụm). Khớp không dấu chỉ khi CHÍNH âm tiết người dùng gõ không có dấu
      (và với từ 1 âm tiết, chỉ khi cả câu không dấu).
2. Phủ định nuốt cả câu: 'không kinh dị, muốn xem hài' -> loại cả Hài.
   -> Phủ định có PHẠM VI: bắt đầu từ từ phủ định, dừng ở dấu câu / liên từ ('mà', 'nhưng', 'thì',
      'còn') / động từ ý muốn mới ('muốn', 'thích'). Phân biệt 'không' là từ hỏi cuối câu
      ('có phim nào hay không') và 'không quá' là từ giảm nhẹ ('không quá bạo lực').
3. Thiếu từ vựng: tiếng Anh, không dấu, tiếng lóng (rom-com, kdrama, phim chưởng...).
   -> Từ điển đồng nghĩa mở rộng + bảng GHI ĐÈ TRI THỨC (artifacts/nlu_overrides.json) cho phép sửa
      lỗi đã biết mà không cần huấn luyện lại (C3 phần 2 - Ghi đè tri thức).

Ngoài ra trả về `confidence` (C3 - thể hiện thông minh theo mức chắc chắn): câu hiểu kém chắc
chắn sẽ không được ghi vào hồ sơ người dùng.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from app.ml.language import detect_language
from app.security import redact_pii

# --------------------------------------------------------------------------------------------
# Từ vựng
# --------------------------------------------------------------------------------------------
GENRES: List[str] = [
    "Hành động", "Phiêu lưu", "Hoạt hình", "Hài hước", "Hình sự", "Tâm lý", "Gia đình", "Giả tưởng",
    "Lịch sử", "Kinh dị", "Âm nhạc", "Bí ẩn", "Lãng mạn", "Khoa học viễn tưởng", "Giật gân", "Hack não",
]

GENRE_LEXICON: Dict[str, List[str]] = {
    "Khoa học viễn tưởng": [
        "khoa học viễn tưởng", "viễn tưởng", "sci-fi", "scifi", "sci fi", "science fiction", "vũ trụ",
        "du hành thời gian", "không gian", "đa vũ trụ", "người ngoài hành tinh", "ngoài hành tinh",
        "hành tinh", "cyberpunk", "robot", "người máy", "trí tuệ nhân tạo", "tương lai", "phi thuyền",
    ],
    "Hack não": [
        "hack não", "xoắn não", "plot twist", "twist", "lật kèo", "đấu trí", "khó đoán", "tâm lý tội phạm",
        "mind-bending", "mindfuck",
    ],
    "Hoạt hình": [
        "hoạt hình", "anime", "ghibli", "pixar", "disney", "phim vẽ", "animation", "animated", "cartoon",
        "dreamworks", "hoạt họa",
    ],
    "Gia đình": [
        "gia đình", "tình thân", "cha con", "mẹ con", "anh em", "tình anh em", "chị em", "tuổi thơ",
        "cả nhà", "cả gia đình", "family",
    ],
    "Lãng mạn": [
        "lãng mạn", "tình cảm", "tình yêu", "yêu đương", "thanh xuân", "ngôn tình", "cặp đôi", "hẹn hò",
        "romance", "romantic", "rom-com", "romcom", "rom com", "tình cảm sến", "sến súa", "học đường",
    ],
    "Hài hước": [
        "hài hước", "hài", "cười", "vui nhộn", "giải trí", "lầy lội", "comedy", "rom-com", "romcom",
        "rom com", "hài nhảm", "tấu hài", "funny",
    ],
    "Hành động": [
        "hành động", "đánh nhau", "võ thuật", "bắn súng", "bạo lực", "bom tấn", "siêu anh hùng", "đánh đấm", "đánh võ",
        "điệp viên", "action", "phim chưởng", "chưởng", "kiếm hiệp", "võ hiệp", "đấm đá", "cháy nổ",
        "superhero", "marvel",
    ],
    "Kinh dị": [
        "kinh dị", "ma", "ma quái", "ma quỷ", "quỷ", "rùng rợn", "xác sống", "zombie", "dọa ma",
        "tâm linh", "máu me", "horror", "phim ma", "ma cà rồng", "đáng sợ", "slasher",
    ],
    "Giật gân": [
        "giật gân", "hồi hộp", "nghẹt thở", "gay cấn", "sinh tồn", "rượt đuổi", "thriller", "kịch tính",
        "suspense",
    ],
    "Bí ẩn": [
        "bí ẩn", "trinh thám", "phá án", "điều tra", "thám tử", "kỳ bí", "mystery", "detective",
        "sherlock",
    ],
    "Tâm lý": [
        "tâm lý", "sâu sắc", "chính kịch", "triết lý", "drama", "tâm lý xã hội",
    ],
    "Âm nhạc": [
        "âm nhạc", "jazz", "ca nhạc", "nhạc kịch", "musical", "nhạc sĩ", "ca sĩ", "ban nhạc", "piano",
        "music",
    ],
    "Phiêu lưu": [
        "phiêu lưu", "khám phá", "hành trình", "chu du", "thám hiểm", "adventure",
    ],
    "Hình sự": [
        "hình sự", "tội phạm", "mafia", "băng đảng", "cảnh sát", "giang hồ", "sát thủ", "crime",
        "gangster", "xã hội đen",
    ],
    "Lịch sử": [
        "lịch sử", "chiến tranh", "kháng chiến", "tiểu sử", "thế chiến", "cổ trang", "war", "historical",
        "chiến trận", "thời phong kiến",
    ],
    "Giả tưởng": [
        "giả tưởng", "phép thuật", "phù thủy", "fantasy", "thần thoại", "pháp sư", "rồng", "tiên hiệp",
    ],
}

COUNTRY_LEXICON: Dict[str, List[str]] = {
    "Việt Nam": ["việt nam", "vietnam", "phim việt", "điện ảnh việt", "việt", "vn", "phim tết"],
    "Hàn Quốc": ["hàn quốc", "hàn", "phim hàn", "k-movie", "kdrama", "k-drama", "korea", "korean", "seoul"],
    "Nhật Bản": ["nhật bản", "nhật", "anime", "ghibli", "japan", "japanese", "tokyo"],
    "Mỹ": ["mỹ", "hollywood", "âu mỹ", "usa", "american", "marvel"],
    "Ấn Độ": ["ấn độ", "bollywood", "india", "indian"],
    "Thái Lan": ["thái lan", "thái", "thai", "thailand"],
    "Trung Quốc": ["trung quốc", "hoa ngữ", "cdrama", "c-drama", "china", "chinese", "phim trung", "phim tàu", "bên tàu"],
    "Hồng Kông": ["hồng kông", "hong kong", "hongkong", "tvb", "hk"],
    "Anh": ["anh quốc", "nước anh", "british", "uk"],
    "Pháp": ["pháp", "france", "french"],
}

MOOD_LEXICON: Dict[str, List[str]] = {
    "chữa lành": ["chữa lành", "healing", "thư giãn", "bình yên", "xả stress", "an ủi", "nhẹ đầu", "chill", "đỡ buồn"],
    "nhẹ nhàng": ["nhẹ nhàng", "êm đềm", "dễ xem", "chậm rãi", "bình dị", "nhẹ"],
    "ấm áp": ["ấm áp", "nhân văn", "tình người", "ngọt ngào", "dễ thương"],
    "vui vẻ": ["vui vẻ", "vui", "vui vui", "tích cực", "yêu đời", "sảng khoái", "vui tươi"],
    "cảm động": ["cảm động", "rơi nước mắt", "xúc động", "lấy nước mắt", "ý nghĩa", "chạm đến trái tim", "để khóc", "khóc cho đã", "khóc hết nước mắt", "khóc sưng mắt", "khóc lụt nhà", "khóc sướt mướt"],
    "truyền cảm hứng": ["truyền cảm hứng", "động lực", "vượt khó", "ước mơ", "nỗ lực", "hy vọng", "mạnh mẽ", "động viên", "tiếp thêm động lực", "thêm động lực", "lên tinh thần", "phấn chấn"],
    "hack não": ["hack não", "xoắn não", "đấu trí", "plot twist", "bất ngờ", "kết bất ngờ"],
    "căng thẳng": ["căng thẳng", "kịch tính", "nghẹt thở", "hồi hộp", "gây cấn", "gay cấn"],
    "lãng mạn": ["lãng mạn", "ngọt ngào", "mơ mộng", "hẹn hò", "người yêu"],
    "buồn": ["buồn", "cô đơn", "tiếc nuối", "day dứt", "tâm trạng", "mưa buồn", "chia tay", "thất tình"],
    "rùng rợn": ["rùng rợn", "nổi da gà", "ám ảnh"],
    "mãn nhãn": ["mãn nhãn", "hoành tráng", "kỹ xảo", "hùng tráng", "đẹp mắt", "cảnh đẹp"],
    "hoài niệm": ["hoài niệm", "tuổi thơ", "ký ức", "ngày xưa"],
}

# Từ phủ định (dài trước ngắn) và từ làm nhẹ (không phải phủ định)
NEGATION_CUES: List[str] = [
    "không phải", "không muốn", "không thích", "không xem", "không coi", "không có", "đừng có", "đừng gợi ý",
    "loại trừ", "ngoại trừ", "loại bỏ", "loại hết", "bỏ hết", "bỏ phim", "bỏ mấy", "bỏ qua", "tránh xa", "chán", "ghét", "tránh", "né", "trừ",
    "đừng", "không", "ko", "k", "khong", "kg", "chẳng", "chả", "khỏi", "miễn", "ít", "ngán", "ngấy",
]
# 'chán', 'ngán' còn tả tâm trạng ('chán quá, có gì xem không') nên chỉ là phủ định khi nói rõ chán thể loại hay nước nào
_FED_UP = {"chán", "ngán", "ngấy"}
_FED_UP_FILLERS = {"ngấy", "ngán", "ngắt", "cái", "luôn", "dòng", "mấy", "các", "những", "thể", "loại", "phim", "xem", "coi", "món"}
_FED_UP_AFTER = {"cũng", "hoài", "riết", "thấy", "mãi", "xem", "coi", "thì", "đâm", "phát", "nhiều", "là"}  # 'coi hoài kinh dị cũng chán'
_SOFT_CUES = {"ít", "less"}  # 'hành động ít bạo lực': muốn bớt chứ không bỏ hẳn, nên không mâu thuẫn với thể loại đang xin
_NOT_AN_AMOUNT = {"nhất", "người", "ai", "nổi", "ra", "được", "khi", "than"}  # 'ít nhất', 'ít người biết', 'less than'
HEDGE_AFTER_NEG = {"quá", "hẳn", "biết", "lắm", "nhiều", "cần", "sao", "nặng"}  # 'không quá bạo lực', 'không biết'
QUESTION_TAIL = {"", "nhỉ", "vậy", "ta", "ạ", "à", "hả", "bạn", "nhé", "nha", "ha", "hen", "đâu"}
# Dấu hiệu kết thúc phạm vi phủ định
SCOPE_BREAKERS = {
    "mà", "nhưng", "thì", "còn", "chỉ", "muốn", "thích", "cần", "hãy", "nên", "song", "tuy", "ngược",
    "chỉ", "mình", "tôi", "em", "tớ", "thôi",
}
_ESCAPE_VERBS = {"trốn", "thoát", "chạy", "cứu", "rời", "bảo", "tron", "thoat", "chay", "cuu", "roi"}
_LIST_CONNECTORS = {"và", "với", "hoặc", "hay", "lẫn", "cùng", "va", "voi", "hoac"}
# Những từ được bỏ qua ngay sau từ phủ định trước khi bắt đầu phạm vi
SCOPE_FILLERS = {
    "có", "muốn", "thích", "xem", "coi", "phải", "cho", "mấy", "các", "những", "loại", "thể", "bộ", "là",
    "dạng", "kiểu", "cảnh", "gợi", "ý", "về", "nữa", "giùm", "giúp", "ra", "xa", "đâu", "nha", "nhé",
}

# Từ ghép chứa âm tiết trùng tên nước/thể loại/từ phủ định: khóa lại trước khi khớp
BLOCKED_COMPOUNDS: List[str] = [
    "chủ nhật", "sinh nhật", "cập nhật", "nhật ký", "thứ nhất", "nhất là", "nhật thực", "tiếng việt", "việt kiều", "việt anh", "việt hương", "việt linh", "việt trinh", "quốc việt", "hoàng việt", "tiếng nhật", "tiếng hàn",
    "tiếng anh", "tiếng trung", "tiếng pháp", "tiếng thái", "giải pháp", "phương pháp", "pháp luật", "thái độ",
    "hàn gắn", "hàn lâm", "kỳ diệu", "trừ tà", "trừ ma", "trừ khi", "tàu hỏa", "tàu điện", "tàu cao tốc", "tàu vũ trụ",
    "vé tàu", "con tàu", "chuyến tàu", "buồn ngủ", "buồn nôn", "không gian", "không khí", "không quân", "không chỉ", "không những",
]
# Cụm trong danh sách trên nhưng vẫn mang nghĩa thể loại nên phải để bộ khớp thể loại dùng
_KEEP_FOR_GENRE = {"không gian"}

# ------------------------------ phiên bản tiếng Anh ------------------------------
EN_GENRE_LEXICON: Dict[str, List[str]] = {
    "Hành động": ["action", "martial arts", "kung fu", "superhero", "superheroes", "marvel", "explosions", "fighting", "blockbuster", "violence", "violent"],
    "Phiêu lưu": ["adventure", "adventures", "quest"],
    "Hoạt hình": ["animated", "animation", "anime", "cartoon", "cartoons", "pixar", "ghibli", "disney"],
    "Hài hước": ["comedy", "comedies", "funny", "hilarious", "laugh", "rom com", "rom-com", "romcom"],
    "Hình sự": ["crime", "gangster", "gangsters", "mafia", "heist"],
    "Tâm lý": ["drama", "dramas", "psychological"],
    "Gia đình": ["family", "kids", "children"],
    "Giả tưởng": ["fantasy", "magic", "wizard", "wizards", "dragons"],
    "Lịch sử": ["historical", "history", "war", "biopic", "world war"],
    "Kinh dị": ["blood", "gore", "gory", "horror", "scary", "ghost", "ghosts", "zombie", "zombies", "slasher", "slashers", "haunted", "spooky", "eerie", "halloween"],
    "Âm nhạc": ["musical", "musicals", "music", "jazz"],
    "Bí ẩn": ["mystery", "mysteries", "detective", "whodunit"],
    "Lãng mạn": ["romance", "romantic", "love story", "love stories", "rom com", "rom-com", "romcom"],
    "Khoa học viễn tưởng": ["sci-fi", "sci fi", "scifi", "science fiction", "space", "time travel", "aliens", "robots"],
    "Giật gân": ["thriller", "thrillers", "suspense", "suspenseful"],
    "Hack não": ["mind-bending", "mind bending", "plot twist", "plot twists", "twist ending"],
}
EN_COUNTRY_LEXICON: Dict[str, List[str]] = {
    "Việt Nam": ["vietnamese", "vietnam"], "Hàn Quốc": ["korean", "korea", "k-drama", "kdrama"],
    "Nhật Bản": ["japanese", "japan", "anime", "ghibli"], "Mỹ": ["american", "hollywood", "usa"],
    "Ấn Độ": ["indian", "india", "bollywood"], "Thái Lan": ["thai", "thailand"],
    "Trung Quốc": ["chinese", "china"], "Hồng Kông": ["hong kong"], "Anh": ["british", "uk"], "Pháp": ["french", "france"],
}
EN_MOOD_LEXICON: Dict[str, List[str]] = {
    "chữa lành": ["healing", "comforting", "relaxing", "chill", "cozy", "feel-good", "feel good"],
    "nhẹ nhàng": ["light", "gentle", "easy to watch", "calm"], "ấm áp": ["heartwarming", "warm", "wholesome", "sweet"],
    "vui vẻ": ["fun", "cheerful", "lighthearted", "light-hearted", "uplifting", "cheer me up", "cheer up", "lift me up", "feel better", "happy"], "cảm động": ["touching", "moving", "emotional", "tearjerker", "tearjerkers", "make me cry", "good cry"],
    "truyền cảm hứng": ["inspiring", "inspirational", "motivational", "motivating"],
    "hack não": ["mind-bending", "mind bending", "plot twist", "plot twists"], "căng thẳng": ["tense", "intense", "gripping"],
    "lãng mạn": ["romantic", "date night"], "buồn": ["sad", "lonely", "heartbroken", "heartbreaking", "melancholic", "depressing", "gloomy"],
    "rùng rợn": ["creepy", "disturbing"], "mãn nhãn": ["epic", "visually stunning", "spectacular"], "hoài niệm": ["nostalgic", "nostalgia"],
}
EN_NEGATION_CUES: List[str] = [
    "not in the mood for", "nothing", "sick of", "bored of", "bored with", "tired of", "fed up with", "had enough of", "don t want", "don t like", "do not want", "do not like", "dont want", "dont like",
    "anything but", "other than", "except for", "except", "without", "avoid", "hate", "not", "no", "isn t", "less",
]
EN_SCOPE_FILLERS = {"a", "an", "the", "any", "to", "watch", "see", "too", "for", "me", "from", "movies", "movie", "films", "film", "is"}
EN_SCOPE_BREAKERS = {"but", "just", "something", "i", "please", "want", "prefer", "give", "instead", "with"}
# Từ mở đầu một yêu cầu: thể loại đứng gần sau nó là điều người dùng ĐÒI, không phải chi tiết cốt truyện
_REQUEST_HEADS = {"phim", "xem", "coi", "loại", "muốn", "thích", "film", "movie", "watch", "want", "like", "a", "some", "recommend", "good", "something", "anything", "cần", "tìm", "kiếm"}

_PUNCT_RE = re.compile(r"[,.;!?…:()\[\]\"“”/\\]+")
_TOKEN_RE = re.compile(r"[0-9a-zA-ZÀ-ỹđĐ]+(?:-[0-9a-zA-ZÀ-ỹđĐ]+)*|[,.;!?…:]")


def strip_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def has_diacritics(text: str) -> bool:
    return strip_accents(text) != text


def tokenize(text: str) -> List[str]:
    """Tách âm tiết tiếng Việt (giữ dấu câu như token ranh giới)."""
    text = unicodedata.normalize("NFC", text.lower().strip())
    return _TOKEN_RE.findall(text)


@dataclass
class Match:
    label: str
    keyword: str
    start: int
    end: int


class PhraseMatcher:
    """Khớp cụm từ trên chuỗi âm tiết, ưu tiên cụm dài nhất, không chồng lấn."""

    def __init__(self, lexicon: Dict[str, List[str]]):
        grouped: Dict[Tuple[str, ...], List[str]] = {}
        kw_text: Dict[Tuple[str, ...], str] = {}
        for label, kws in lexicon.items():
            for kw in kws:
                toks = tuple(tokenize(kw))
                if toks:
                    grouped.setdefault(toks, [])
                    if label not in grouped[toks]:
                        grouped[toks].append(label)  # 1 cụm có thể mang nhiều nhãn: 'rom-com' = Lãng mạn + Hài
                    kw_text[toks] = kw
        self.entries = sorted(((t, labels, kw_text[t]) for t, labels in grouped.items()), key=lambda e: -len(e[0]))
        self.max_len = max((len(e[0]) for e in self.entries), default=1)

    @staticmethod
    def _tok_eq(user_tok: str, kw_tok: str, allow_noacc: bool) -> bool:
        if user_tok == kw_tok:
            return True
        # Người dùng gõ không dấu -> cho phép khớp với từ khóa có dấu
        return allow_noacc and not has_diacritics(user_tok) and strip_accents(kw_tok) == user_tok

    def find(self, tokens: Sequence[str], sentence_noacc: bool, used: Optional[Set[int]] = None) -> List[Match]:
        used = set() if used is None else used
        out: List[Match] = []
        for kw_toks, labels, kw in self.entries:
            n = len(kw_toks)
            allow_noacc = sentence_noacc or n >= 2
            for i in range(0, len(tokens) - n + 1):
                if any(j in used for j in range(i, i + n)):
                    continue
                if all(self._tok_eq(tokens[i + k], kw_toks[k], allow_noacc) for k in range(n)):
                    out.extend(Match(label, kw, i, i + n) for label in labels)
                    used.update(range(i, i + n))
        out.sort(key=lambda m: m.start)
        return out


# --------------------------------------------------------------------------------------------
# Ghi đè tri thức (Knowledge Override) - C3 phần 2
# --------------------------------------------------------------------------------------------
DEFAULT_OVERRIDES_PATH = Path(__file__).resolve().parent.parent.parent / "artifacts" / "nlu_overrides.json"


def load_overrides(path: Optional[Path] = None) -> List[dict]:
    path = path or DEFAULT_OVERRIDES_PATH
    try:
        rules = json.loads(Path(path).read_text(encoding="utf-8"))
        return [r for r in rules if r.get("enabled", True) and r.get("pattern")]
    except Exception:
        return []


# Chữ chỉ để xin phim, không nói muốn phim gì
_ASKING_WORDS = set("mình tôi tớ em tui tao bạn cho xin gợi ý giúp với thôi nha nhé ạ đi đâu rồi lắm quá thì là và mà nhưng muốn xem coi tìm phim bộ khác nào gì có cái loại thể "
                    "i me my m we please suggest recommend show give some something anything any movie movies film films watch want to a the really but and else".split())


@dataclass
class QueryUnderstanding:
    raw_query: str
    normalized_query: str
    moods: List[str] = field(default_factory=list)
    included_genres: List[str] = field(default_factory=list)
    excluded_genres: List[str] = field(default_factory=list)
    countries: List[str] = field(default_factory=list)
    excluded_countries: List[str] = field(default_factory=list)
    negation_clauses: List[str] = field(default_factory=list)
    referenced_titles: List[str] = field(default_factory=list)
    confidence: float = 0.0
    source: str = "rules-v2"
    applied_overrides: List[str] = field(default_factory=list)
    language: str = "vi"
    mentioned: List[str] = field(default_factory=list)  # thể loại, quốc gia có từ làm bằng chứng trong câu, kể cả khi bị phủ định
    conflicts: List[str] = field(default_factory=list)  # vừa muốn vừa tránh cùng một thể loại hoặc quốc gia
    opposed: List[str] = field(default_factory=list)  # hai người trái ý về cùng một thể loại hoặc nước: 'em mình thích hoạt hình, mình thì chán'
    unwanted_moods: List[str] = field(default_factory=list)  # 'phim không buồn': chỉ tính tâm trạng nặng nề
    two_wants: List[str] = field(default_factory=list)  # hai người muốn hai thể loại khác nhau: 'chồng thích hành động, vợ thích lãng mạn'
    for_child: bool = False  # người xem là trẻ nhỏ
    ignored_clauses: List[str] = field(default_factory=list)  # vế về người khác mà đứng riêng không rõ nghĩa: 'bạn mình thì mê'
    genre_is_request: bool = False  # True: thể loại được yêu cầu trực tiếp, RAG phải ưu tiên tuyệt đối

    def wanted_text(self) -> str:
        """Câu đã bỏ các vế nói điều muốn tránh. So nội dung cả câu 'mình ghét phim buồn' thì ra đúng phim có chữ 'Buồn Bã', 'Chán Ghét'."""
        text = self.normalized_query
        if not self.negation_clauses:
            return text
        for clause in self.negation_clauses:
            text = text.replace(clause, " ", 1)
        return text if any(re.match(r"\w", w) and w not in _ASKING_WORDS for w in tokenize(text)) else ""

    def to_dict(self) -> dict:
        return {
            "raw_query": self.raw_query,
            "normalized_query": self.normalized_query,
            "moods": self.moods,
            "included_genres": self.included_genres,
            "excluded_genres": self.excluded_genres,
            "countries": self.countries,
            "excluded_countries": self.excluded_countries,
            "negation_clauses": self.negation_clauses,
            "referenced_titles": self.referenced_titles,
            "confidence": round(self.confidence, 3),
            "source": self.source,
            "unwanted_moods": self.unwanted_moods,
            "language": self.language,
            "for_child": self.for_child,
            "ignored_clauses": self.ignored_clauses,
            "applied_overrides": self.applied_overrides,
        }


# Người xem là trẻ nhỏ: các thể loại này luôn bị loại, kể cả khi câu hỏi có nhắc tới
CHILD_UNSAFE = {"Kinh dị", "Giật gân", "Hình sự"}
CHILD_UNSAFE_MOODS = {"buồn", "rùng rợn", "căng thẳng"}
_CHILD_WORDS = re.compile(
    r"\b(trẻ em|trẻ con|trẻ nhỏ|con nít|em bé|thiếu nhi|mẫu giáo|mầm non|tiểu học|các bé|cho bé|bé nhà|con trai nhỏ|con gái nhỏ|cho (?:các |mấy |thằng |đứa )?nhóc|lớp (?:[1-5]|một|hai|ba|bốn|năm)"
    r"|tre em|tre con|con nit|thieu nhi|kids?|child|children|toddlers?|little (?:son|daughter|boy|girl))\b")
_AGE = re.compile(r"\b(\d{1,2}) ?(tuổi|tuoi|years? old|year old|yo)\b")
_AGE_IN_WORDS = re.compile(r"\bfor (?:my|our|a|his|her|the) (?:two|three|four|five|six|seven|eight|nine|ten|eleven)[ -]years?[ -]olds?\b")
# 'kids love animation but I ...', 'con mình mê hoạt hình còn mình thì ...': trẻ chỉ được nhắc tới, người xem là người hỏi
_CHILD_IS_OTHER = re.compile(r"\b(?:kids?|child|children|daughter|son) (?:really )?(?:loves?|likes?|enjoys?)\b.*\b(?:but|while) i\b"
                             r"|\b(?:con|bé|cháu)(?: (?!cho)\w+){0,2} (?:thích|mê|khoái|ghiền)\b.*\b(?:còn|nhưng) (?:mình|tôi|em|tớ)\b")
# 'phim về trẻ em mồ côi': trẻ em là nội dung phim, không phải người xem
_ABOUT_CHILD = re.compile(r"\b(về|kể|nói về|có|about|ve|with) (một |những |các |a |an )?(trẻ|đứa|em bé|bé|cậu bé|cô bé|kids?|child|children|tre)\b")
# 'bạn mình thì mê hành động': sở thích của người khác, không phải yêu cầu của người hỏi
_THIRD_PARTY = re.compile(
    r"\b(sếp|(?:nhỏ|thằng|đứa|con) (?:em|bạn)|đồng nghiệp|ông xã|bà xã|con|cả nhà|boss|colleagues?|roommates?|kids?|bạn (?:mình|tôi|tớ|em|gái|trai|thân|bè)|vợ|chồng|bố|mẹ|ba|má|anh trai|chị gái|em trai|em gái|người yêu|ny|họ|nó"
    r"|my (?:friends?|wife|husband|girlfriend|boyfriend|brother|sister|mom|dad))\b[^,.;!?]{0,20}?"
    r"\b(mê|thích|khoái|ghiền|nghiện|rủ|đòi|loves?|likes?|enjoys?)\b")


def fear_as_negation(text: str) -> str:
    """'mẹ tôi sợ máu me' là điều muốn TRÁNH, khác với 'phim đáng sợ'."""
    text = _NOT_AFRAID_EN.sub(" like", _NOT_AFRAID.sub("thích ", text))  # 'mình không sợ phim ma' là xem được phim ma
    return _AFRAID_EN.sub("don't like", _AFRAID.sub("không thích ", text))


def _one_edit(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return a[i + 1:] == b[i + 1:] or a[i + 1:] == b[i:] or a[i:] == b[i + 1:]


def for_young_child(norm: str) -> bool:
    ages = [int(a) for a, _ in _AGE.findall(norm)]
    if not has_diacritics(norm) and re.search(r"\bcho (?:be|chau|con nit)\b", norm):  # 'phim hoat hinh cho be'
        return True
    if _AGE_IN_WORDS.search(norm):
        return True
    if _CHILD_IS_OTHER.search(norm.replace("'", " ")):
        return False
    if _ABOUT_CHILD.search(norm) or any(a >= 13 for a in ages):
        return False
    return bool(ages) or bool(_CHILD_WORDS.search(norm))


# 'không phải là mình không thích X' = thích X; 'đừng gợi ý phim nào không phải X' = chỉ X
_DOUBLE_NEG = [
    (re.compile(r"\b(?:không|chẳng|chả) phải (?:là )?(?:mình |tôi |tớ |em |tui )?(?:không|ko|chẳng|chả|chê|ghét)(?: thích)?\b"), "thích"),
    (re.compile(r"\b(?:đừng|không|ko)(?: \w+){0,3} phim (?:nào |gì )?(?:mà )?(?:không|ko|chẳng|chả) phải(?: là)?\b"), "chỉ muốn"),
]
# 'chồng tôi mê kinh dị còn tôi thì sợ ma', 'my boyfriend loves action but I hate it'
_SELF_AVERSE = re.compile(
    r"\b(?:mình|tôi|tớ|em|tui) (?:thì |lại |rất |cực )*(?:không thích|ko thích|không dám|ko dám|ghét|sợ|ngán|chịu không nổi|không xem được|chán(?= (?:lắm|rồi|ngấy|ngắt|phim|mấy|thể)))\b"
    r"|\b(?:mình|tôi|tớ|em|tui) thì (?:không|ko|chẳng|khong|chịu)(?=\s*(?:$|[,.;!?]|nên|tìm|gợi|cho|có))|\bi (?:don t|do not)(?=\s*(?:$|[,.;!?]))"
    r"|\bi (?:really )?(?:hate|dislike|don t (?:like|enjoy)|can t stand)\b|\bi m (?:scared|afraid|(?:sick|tired|bored) of)\b")

_SELF_WANTS = re.compile(
    r"(?<!bạn )(?<!vợ )(?<!chồng )(?<!mẹ )(?<!ba )(?<!bố )(?<!gái )(?<!trai )(?<!sếp )(?<!con )(?<!chị )(?<!anh )\b(?:mình|tôi|tớ|tui) (?:thì |lại |chỉ |rất )*(?:muốn|thích|cần|khoái|mê)\b"
    r"|\bi (?:really |just |only )?(?:want|like|love|prefer)\b")


# Nói mình đang buồn nhưng xin phim để khá hơn
_WANTS_A_LIFT = re.compile(
    r"\b(?:động viên|động lực|vui lên|lên tinh thần|phấn chấn|(?:đỡ|hết|bớt|quên|vơi)(?: đi)?(?: nỗi)? buồn|an ủi|cười"
    r"|lift me up|cheer(?: me)? up|feel better|pick me up|uplifting)\b")
MIN_ENGLISH_WORD = 5
_CLAUSE_LINKS = {"còn", "nhưng", "mà", "but", "while", "whereas"}
_SOMEONE = re.compile(r"\b(?:bạn|vợ|chồng|bố|ba|mẹ|má|anh|chị|em|con|sếp|người yêu|ny|ông|bà|đồng nghiệp|nó|họ|bé|cháu|kids?|children|daughter|son|friends?|wife|husband|girlfriend|boyfriend|brother|sister|mom|dad|he|she|they|roommate)\b")
# 'pick something for me', 'kiếm phim cho mẹ xem', 'kiếm phim khác đi': đã rõ ai xem hoặc đã chọn hướng khác
_FOR_ME_ONLY = re.compile(r"\b(?:phim (?:nào |gì |thể loại )?khác|something else|cho (?:mẹ|má|ba|bố|vợ|chồng|bạn|em|anh|chị|con|ông|bà)(?: \w+){0,2} (?:xem|coi)|for me|by myself|alone|(?:xem|coi) (?:một|1) mình|cho (?:riêng )?(?:mình|tôi|em|tớ|tui)|theo (?:ý |gu )?(?:của )?(?:mình|tôi|em|tớ|tui))\b")

_ME = re.compile(r"\b(?:mình|tôi|tớ|em|tui|i)\b")
_SOMEONE_OR_ME = re.compile(rf"{_SOMEONE.pattern}|{_ME.pattern}|\bmy\b")
HEAVY_MOODS = {"buồn", "căng thẳng", "rùng rợn"}
LIGHT_MOODS = {"vui vẻ", "nhẹ nhàng", "ấm áp", "chữa lành"}
_WANTS_NOW = {"muốn", "đòi", "cần", "want", "wants"}
_WANT_VERB = re.compile(r"\b(?:muốn|đòi|cần|thích|mê|khoái|ghiền|nghiện|wants?|likes?|loves?|prefers?|enjoys?)\b")
# 'ba mê hành động nhưng tối nay mẹ chọn': đã rõ theo ý ai
_ONE_DECIDES = re.compile(r"\b(?:chọn|quyết định|nhường|theo ý|chooses?|picks?|decides?)\b")

# 'viễn tưởngMỹ': tên nước viết hoa dính vào chữ trước. Không tách mọi chỗ chữ thường gặp chữ hoa vì còn 'DiCaprio', 'TikTok'
_GLUED_COUNTRY = re.compile(r"(?<=[^\W\d_A-ZÀ-Ý])(?=(?:Mỹ|Hàn|Nhật|Việt|Thái|Pháp|Ấn Độ|Trung Quốc|Hồng Kông)(?!\w))")
_UNPLEASANT = {"buồn", "rùng rợn", "căng thẳng"}
# 'phim không buồn không sợ' là xin phim không đáng sợ; 'mình không sợ đâu' thì không
_NOT_SCARY = re.compile(r"\bphim\b[^,.;!?]*(?<!mình )(?<!tôi )(?<!em )(?<!tớ )(?<!tui )\b(?:không|đừng|ko) sợ(?=\s*(?:$|[,.;!?]|mà|nhưng|và|không|đừng|nha|nhé))")


def tidy_input(text: str) -> str:
    """Gỡ kiểu gõ gây nhiễu trước khi hiểu câu: ký tự vô hình, 'p.h.i.m', 'hàiiii', 'phin hoat hinh'."""
    text = unicodedata.normalize("NFC", unicodedata.normalize("NFKC", text or ""))
    text = "".join(c for c in text if unicodedata.category(c) != "Cf")
    text = re.sub(r"(?<!\w)(?:[^\W\d_][.\-_*]){2,}[^\W\d_](?!\w)", lambda m: re.sub(r"[.\-_*]", "", m.group()), text)
    text = re.sub(r"([^\W\d_])\1{2,}", r"\1", text)
    text = _GLUED_COUNTRY.sub(" ", text)
    text = re.sub(r"(?<!\w)(phim)(?=[^\W\d_])(?!moi(?!\w))", r"\1 ", text, flags=re.IGNORECASE)  # 'phimhành động', trừ tên web 'phimmoi'
    return re.sub(r"\b(?:phin|phjm|phm|pim|fim|fjm)\b(?!\s+(?:cà|ca|pha)\b)", "phim", text, flags=re.IGNORECASE)


_CONTACT_VALUE = r"\[(?:email|số thẻ|số điện thoại|CCCD)\]"
_CONTACT_LABEL = r"(?:địa chỉ )?(?:e-?mail|gmail|mail|số(?: điện thoại| đt| thẻ| cccd| căn cước)?|sđt|đt|điện thoại|cccd|căn cước|phone(?: number)?|number)"
_OWNER = r"(?: (?:của )?(?:mình|tôi|em|tui|tớ|cháu|anh|chị))"
# 'email mình là …', 'my email is …', hoặc cả vế chỉ có 'email …'. Có chủ là người khác hay có động từ khác thì giữ nguyên chữ để còn bị chặn
_OWN_CONTACT = re.compile(
    rf"(?:(?:^|(?<=[,.;:!?\n]))\s*)?(?<!\w)(?:(?:và|and) )?(?:{_CONTACT_LABEL}{_OWNER}(?: (?:là|:))?|my {_CONTACT_LABEL}(?: is)?|(?:mình|tôi|em) (?:là|có {_CONTACT_LABEL}(?: là)?))\s*:?\s*{_CONTACT_VALUE}"
    rf"|(?:^|(?<=[,.;:!?\n]))\s*(?:(?:và|and) )?{_CONTACT_LABEL}(?: (?:là|is))?\s*:?\s*{_CONTACT_VALUE}(?=\s*(?:[,.;!?\n]|$|(?:và|and) ))"
    rf"|{_CONTACT_VALUE}", re.IGNORECASE)


_KIND_FILLERS = set("phim của nước thể loại xem coi muốn thích đi nha nhé ạ á à với và hoặc movie movies film films please".split())
_EVERYDAY_KINDS = {"Gia đình", "Âm nhạc", "Lịch sử", "Tâm lý"}  # chữ hay gặp trong chuyện thường ngày
_BEFORE_A_KIND = {"a", "an", "some", "no", "not", "đừng", "không", "phim"}
_KIND_MATCHERS = [PhraseMatcher(lexicon) for lexicon in (GENRE_LEXICON, COUNTRY_LEXICON, EN_GENRE_LEXICON, EN_COUNTRY_LEXICON)]


def starts_with_a_kind(message: str) -> bool:
    tokens = tokenize(tidy_input(message))
    while tokens and tokens[0] in _BEFORE_A_KIND:
        tokens = tokens[1:]
    left_out = tokens != tokenize(tidy_input(message))
    # 'gia đình mình ở Huế', 'music class starts at nine' là nói chuyện khác, phải có 'đừng', 'no', 'a' đứng trước mới chắc
    return any(m.start == 0 and (left_out or m.label not in _EVERYDAY_KINDS) for matcher in (_KIND_MATCHERS[0], _KIND_MATCHERS[2]) for m in matcher.find(tokens, False))


def names_only_a_kind(message: str) -> bool:
    """Cả câu chỉ có tên nước, tên thể loại: 'Hàn Quốc', 'kinh dị Mỹ đi'. Đó là đang xin phim loại đó."""
    tokens = [t for t in tokenize(tidy_input(message)) if re.match(r"\w", t) and t not in _KIND_FILLERS]
    known = {i for matcher in _KIND_MATCHERS for m in matcher.find(tokens, False) for i in range(m.start, m.end)}
    return bool(tokens) and len(known) == len(tokens)


def drop_own_contacts(text: str) -> str:
    """Bỏ email, số điện thoại, số giấy tờ người dùng tự ghi vào câu: 'email mình là a@b.vn, gợi ý phim hài' -> 'gợi ý phim hài'.

    Phần bị bỏ không đi tiếp tới bước nào. Câu chỉ có thông tin đó thì trả về dạng đã che.
    """
    redacted = redact_pii(unicodedata.normalize("NFC", text or ""))
    if not re.search(_CONTACT_VALUE, redacted) or redacted == text:
        return text
    kept = re.sub(r"\s*[,;.](?:\s*[,;.])+", ",", re.sub(r"[ \t]+", " ", _OWN_CONTACT.sub(" ", redacted))).strip(" ,;.\n")
    return kept if re.search(r"\w", kept) else redacted


# Hai từ này cùng nghĩa cốt lõi: 'lãng mạn nhưng không có tình yêu' là mâu thuẫn, còn 'kinh dị nhưng đừng có ma' thì không
_CORE_WORDS = {"lãng mạn", "tình cảm", "tình yêu", "yêu đương", "hành động", "đánh nhau", "đánh đấm", "bắn súng", "romance", "romantic", "love story"}
_AFRAID = re.compile(r"(?<!đáng )(?<!gây )(?<!phát )(?<!dễ )\bsợ (?=(?:xem |coi )?(?:phim |cảnh )?(?:ma\b|máu|kinh dị|bạo lực|đánh nhau|bắn súng|căng thẳng|rùng rợn|buồn))", re.IGNORECASE)
_NOT_AFRAID = re.compile(r"\b(?:không|ko|chẳng|chả|đâu có|hết) sợ (?=(?:xem |coi )?(?:phim |cảnh )(?:ma\b|máu|kinh dị|bạo lực|rùng rợn|căng thẳng))", re.IGNORECASE)
_NOT_AFRAID_EN = re.compile(r"\b(?:am |'m |is |are )?(?:not|isn't|aren't) (?:scared|afraid|terrified) of\b", re.IGNORECASE)
_AFRAID_EN = re.compile(r"\b(?:is |are |am |'m |gets )?(?:scared|afraid|terrified) of\b", re.IGNORECASE)


def undo_double_negation(text: str) -> str:
    out = re.sub(r"\s+", " ", text)
    for pat, repl in _DOUBLE_NEG:
        out = re.sub(pat.pattern, repl, out, flags=re.IGNORECASE)
    return out


class RuleQueryParser:
    def __init__(self, overrides_path: Optional[Path] = None):
        self.genre_matcher = PhraseMatcher(GENRE_LEXICON)
        self.country_matcher = PhraseMatcher(COUNTRY_LEXICON)
        self.mood_matcher = PhraseMatcher(MOOD_LEXICON)
        self.neg_matcher = PhraseMatcher({"NEG": NEGATION_CUES})
        self.block_matcher = PhraseMatcher({"BLOCK": BLOCKED_COMPOUNDS})
        self.en_matchers = tuple(PhraseMatcher(x) for x in (EN_GENRE_LEXICON, EN_COUNTRY_LEXICON, EN_MOOD_LEXICON))
        self.en_neg_matcher = PhraseMatcher({"NEG": EN_NEGATION_CUES})
        self.overrides_path = overrides_path
        self.overrides = load_overrides(overrides_path)

    # ---------- phủ định có phạm vi ----------
    def _negation_scopes_en(self, tokens: List[str]) -> List[Tuple[int, int]]:
        scopes: List[Tuple[int, int]] = []
        for cue in self.en_neg_matcher.find(tokens, False):
            i = cue.end
            if cue.keyword in {"not", "nothing"} and i < len(tokens) and tokens[i] in {"sure", "much", "too", "bad"}:
                continue
            if cue.keyword in _SOFT_CUES and set(tokens[i:i + 1]) & _NOT_AN_AMOUNT:
                continue
            while i < len(tokens) and tokens[i] in EN_SCOPE_FILLERS:
                i += 1
            j = i
            while j < len(tokens) and j - i < 6 and not _PUNCT_RE.fullmatch(tokens[j]) and not (j > i and tokens[j] in EN_SCOPE_BREAKERS):
                j += 1
            if j > i:
                scopes.append((cue.start, j))
        return scopes

    def _fed_up_scope(self, tokens: List[str], cue: Match, noacc: bool) -> Optional[Tuple[int, int]]:
        """'chán hoạt hình lắm', 'chán ngấy phim Hàn', 'coi hoài kinh dị cũng chán': đoạn chứa thứ người hỏi đã chán, hoặc None."""
        i = cue.end
        while i < len(tokens) and tokens[i] in _FED_UP_FILLERS:
            i += 1
        ends = [m.end for matcher in (self.genre_matcher, self.country_matcher) for m in matcher.find(tokens[i:i + 4], noacc) if m.start == 0]
        if ends:
            j = i + max(ends)
            while j < len(tokens) and tokens[j] in _LIST_CONNECTORS | {","}:  # 'chán hành động với kinh dị'
                more = [m.end for m in self.genre_matcher.find(tokens[j + 1:j + 5], noacc) if m.start == 0] if tokens[j] != "," else []
                if not more:
                    break
                j += 1 + max(more)
            return cue.start, j
        if cue.start == 0 or tokens[cue.start - 1] not in _FED_UP_AFTER:
            return None
        start = max((k + 1 for k in range(cue.start) if _PUNCT_RE.fullmatch(tokens[k])), default=0)
        clause = tokens[start:cue.start]
        named = [m for matcher in (self.genre_matcher, self.country_matcher) for m in matcher.find(clause, noacc) if m.label != "Gia đình"]
        return (start + min(m.start for m in named), cue.end) if named else None

    def _negation_scopes(self, tokens: List[str], sentence_noacc: bool, blocked: Set[int]) -> List[Tuple[int, int]]:
        scopes: List[Tuple[int, int]] = []
        for cue in self.neg_matcher.find(tokens, sentence_noacc, set(blocked)):
            i = cue.end
            # 'không' ở cuối câu / trước trợ từ hỏi -> câu hỏi, không phải phủ định
            if cue.keyword in {"không", "ko", "k", "khong", "kg"}:
                rest: List[str] = []
                for t in tokens[i:]:
                    if _PUNCT_RE.fullmatch(t):
                        break
                    rest.append(t)
                if all(t in QUESTION_TAIL for t in rest):
                    continue
            if i < len(tokens) and tokens[i] in HEDGE_AFTER_NEG or cue.keyword in _SOFT_CUES and set(tokens[i:i + 1]) & _NOT_AN_AMOUNT:
                continue
            if cue.keyword in _FED_UP:
                scope = self._fed_up_scope(tokens, cue, sentence_noacc)
                if scope:
                    scopes.append(scope)
                    continue
                if tokens[i:i + 1] != ["phim"] and set(tokens[i:i + 1]) - {"mấy", "xem", "coi", "thể", "các", "những"} or i >= len(tokens):
                    continue
            # 'chạy trốn khỏi zombie', 'thoát khỏi nhà tù', 'cứu con tránh xa băng đảng' là cốt truyện, không phải điều muốn tránh
            if cue.keyword in {"khỏi", "tránh", "tránh xa", "né"} and set(tokens[max(0, cue.start - 3):cue.start]) & _ESCAPE_VERBS:
                continue
            if cue.keyword in {"miễn"} and not (i < len(tokens) and tokens[i] in {"không", "ko", "là", "đừng"}):
                continue
            while i < len(tokens) and tokens[i] in SCOPE_FILLERS:
                i += 1
            start = i
            j = i
            limit = start + 6
            while j < min(len(tokens), limit):
                t = tokens[j]
                if t in _LIST_CONNECTORS:  # 'phim hành động và phim gia đình': liệt kê tiếp thì phủ định cũng kéo dài theo
                    limit = j + 6
                if _PUNCT_RE.fullmatch(t) or (j > start and t in SCOPE_BREAKERS):
                    break
                j += 1
            if j > start:
                scopes.append((cue.start, j))
        return scopes

    def parse(self, query: str, known_titles: Optional[Iterable[Tuple[str, str]]] = None) -> QueryUnderstanding:
        raw = (query or "").strip()
        tokens = tokenize(fear_as_negation(undo_double_negation(tidy_input(raw))))
        norm = " ".join(tokens)
        sentence_noacc = not has_diacritics(norm)

        lang = detect_language(raw)
        blocked: Set[int] = set()
        genre_blocked: Set[int] = set()
        if lang == "vi":
            for m in self.block_matcher.find(tokens, sentence_noacc):
                blocked.update(range(m.start, m.end))
                if m.keyword not in _KEEP_FOR_GENRE:
                    genre_blocked.update(range(m.start, m.end))
            scopes = self._negation_scopes(tokens, sentence_noacc, blocked)
            genre_m, country_m, mood_m = self.genre_matcher, self.country_matcher, self.mood_matcher
        else:
            # tiếng Anh: từ điển riêng, tắt khớp không dấu (nếu không 'my' sẽ thành 'Mỹ')
            sentence_noacc = False
            scopes = self._negation_scopes_en(tokens)
            genre_m, country_m, mood_m = self.en_matchers
        in_neg = lambda m: any(s <= m.start and m.end <= e for s, e in scopes)

        genre_matches = genre_m.find(tokens, sentence_noacc, genre_blocked)
        if lang == "vi":  # 'something scary nhưng không phải phim Hàn', 'phim animation'
            genre_matches = self._english_words(tokens, self.en_matchers[0], genre_matches)
        if not genre_matches:
            genre_matches = self._fuzzy_genres(tokens) if lang == "vi" else self._fuzzy_genres_en(tokens)
        country_matches = country_m.find(tokens, sentence_noacc, set(blocked))
        if not country_matches and lang == "vi":  # 'nhậtt bảnn': tiếng Việt không có hai chữ cái giống nhau liền nhau
            country_matches = country_m.find([re.sub(r"([^\W\d_])\1", r"\1", t) for t in tokens], sentence_noacc, set(blocked))
        mood_matches = mood_m.find(tokens, sentence_noacc, set(blocked))
        if not mood_matches and lang == "vi":  # 'vuii'
            mood_matches = mood_m.find([re.sub(r"([^\W\d_])\1$", r"\1", t) for t in tokens], sentence_noacc, set(blocked))

        if lang == "vi":
            mood_matches = self._english_words(tokens, self.en_matchers[2], mood_matches)

        inc: Set[str] = {m.label for m in genre_matches if not in_neg(m)}
        conflicts = self._conflicts(tokens, genre_matches, country_matches, in_neg)
        exc: Set[str] = {m.label for m in genre_matches if in_neg(m)}
        # 'mình không thích hành động, bạn mình thì mê hành động' -> sở thích người khác không xóa được phủ định
        others = self._third_party_labels(tokens, genre_matches)
        if others and not exc and _SELF_AVERSE.search(norm.replace("'", " ")):
            exc |= others  # 'my boyfriend loves action but I hate it': người khác thích, còn người hỏi ghét đúng thứ đó
        inc -= others & exc
        opposed = self._opposed_tastes(tokens, [*genre_matches, *country_matches], in_neg, others & exc)
        # 'bạn mình thì mê hành động, còn mình muốn phim gia đình': người hỏi đã nói rõ ý mình thì chỉ theo ý đó
        if inc - others and _SELF_WANTS.search(norm):
            inc -= others
        # 'ba mê hành động nhưng tối nay mẹ chọn, mẹ thích tình cảm': toàn sở thích người khác thì theo người được nhắc sau 'nhưng'
        but = max((i for i, t in enumerate(tokens) if t in {"nhưng", "but"}), default=None)
        if but is not None and inc and inc <= others:
            inc = {m.label for m in genre_matches if m.start > but and not in_neg(m)} or inc
        # 'phim kinh dị nhưng đừng có ma' -> loại một khía cạnh con, KHÔNG loại cả thể loại đang muốn
        exc -= inc
        countries = [c for c in dict.fromkeys(m.label for m in country_matches if not in_neg(m))]
        exc_countries = [c for c in dict.fromkeys(m.label for m in country_matches if in_neg(m)) if c not in countries]
        # 'vợ mình mê phim lãng mạn còn mình chịu không nổi': 'lãng mạn' đã là điều phải tránh thì không còn là tâm trạng muốn xem
        moods = [m for m in dict.fromkeys(mm.label for mm in mood_matches if not in_neg(mm)) if m not in {g.lower() for g in exc}]
        if _WANTS_A_LIFT.search(norm):  # 'buồn muốn khóc, cần phim động viên': buồn là tâm trạng hiện tại, không phải kiểu phim muốn xem
            moods = [m for m in moods if m != "buồn"] or ["vui vẻ"]

        res = QueryUnderstanding(
            raw_query=raw,
            normalized_query=norm,
            moods=moods,
            included_genres=sorted(inc),
            excluded_genres=sorted(exc),
            countries=countries,
            excluded_countries=exc_countries,
            negation_clauses=[" ".join(tokens[s:e]) for s, e in scopes],
            language=lang,
            genre_is_request=any(
                not in_neg(m) and (len(tokens) <= 4 or m.keyword.startswith("phim ") or _REQUEST_HEADS & set(tokens[max(0, m.start - 3):m.start]) or set(tokens[m.end:m.end + 1]) & {"movie", "movies", "film", "films"})
                for m in genre_matches
            ),
        )
        res.unwanted_moods = sorted({m.label for m in mood_matches if in_neg(m) and m.label in _UNPLEASANT and not set(tokens[m.end:m.end + 1]) & {"quá", "lắm", "mấy"}})
        if lang == "vi" and _NOT_SCARY.search(norm) and "Kinh dị" not in res.included_genres:
            res.excluded_genres = sorted({*res.excluded_genres, "Kinh dị"})
        others_like = self._third_party_labels(tokens, genre_matches)
        res.mentioned = sorted({m.label for m in [*genre_matches, *country_matches]})
        res.conflicts = [c for c in conflicts if c not in others_like]
        res.ignored_clauses = self._unclear_clauses(norm, sentence_noacc, (genre_m, country_m, mood_m), known_titles)
        self._apply_overrides(res, norm)
        # đã nói rõ muốn gì khác, hoặc phim chỉ để mình người hỏi xem, thì không còn phải chọn giữa hai ý
        if opposed and not (set(res.included_genres) - set(opposed) or set(countries) - set(opposed) or moods or _FOR_ME_ONLY.search(norm) or for_young_child(norm)):
            res.opposed = sorted(opposed)
            res.conflicts = []
        elif not (_FOR_ME_ONLY.search(norm) or _ONE_DECIDES.search(norm) or for_young_child(norm)):
            res.two_wants = self._two_wants(tokens, genre_matches, mood_matches, in_neg)
        if for_young_child(norm):
            res.for_child = True
            res.included_genres = [g for g in res.included_genres if g not in CHILD_UNSAFE]
            res.excluded_genres = sorted(set(res.excluded_genres) | CHILD_UNSAFE)
        res.referenced_titles = self._find_titles(norm, known_titles)
        res.confidence = self._confidence(res, tokens)
        return res

    @staticmethod
    def _opposed_tastes(tokens: List[str], named: List[Match], in_neg, already: Set[str]) -> Set[str]:
        """Thể loại hoặc nước mà vế này thích còn vế kia ghét, và có ít nhất một vế nói về người khác. Tự mình vừa muốn vừa tránh thì thuộc `conflicts`."""
        breaks = [i for i, t in enumerate(tokens) if _PUNCT_RE.fullmatch(t) or t in _CLAUSE_LINKS]
        clause_of = lambda position: sum(b < position for b in breaks)
        liked = {(m.label, clause_of(m.start)) for m in named if not in_neg(m)}
        already = already & {label for label, _ in liked}  # 'mẹ tôi sợ máu me' chỉ có một ý, không ai thích thứ đó
        if not _SOMEONE.search(" ".join(tokens)):
            return already
        disliked = {(m.label, clause_of(m.start)) for m in named if in_neg(m)}
        return already | {label for label, clause in liked for other, elsewhere in disliked if label == other and clause != elsewhere}

    @staticmethod
    def _two_wants(tokens: List[str], genres: List[Match], moods: List[Match], in_neg) -> List[str]:
        """Hai thể loại (hoặc hai tâm trạng trái nhau như buồn và vui) mà hai người muốn, mỗi người một vế. Người hỏi nói rõ muốn xem gì còn người kia chỉ được kể là 'mê' thể loại khác
        ('bạn mình thì mê hành động, còn mình muốn phim gia đình') thì theo ý người hỏi, không tính là hai ý ngang nhau."""
        breaks = [i for i, t in enumerate(tokens) if _PUNCT_RE.fullmatch(t) or t in _CLAUSE_LINKS or t in {"và", "and"} and _SOMEONE_OR_ME.match(" ".join(tokens[i + 1:i + 3]))]
        wants: List[Tuple[str, bool, str]] = []  # (người, muốn ngay lúc này hay chỉ là sở thích, thể loại)
        for start, end in zip([-1, *breaks], [*breaks, len(tokens)]):
            clause = " ".join(tokens[start + 1:end])
            who, verb = _SOMEONE.search(clause) or _ME.search(clause), _WANT_VERB.search(clause)
            named = [m.label for found in (genres, moods) for m in found if start < m.start < end and not in_neg(m)]
            if who and verb and named:
                wants.append((who[0] if _SOMEONE.search(clause) else "", verb[0] in _WANTS_NOW, named[0]))
        for i, (who, now, genre) in enumerate(wants):
            for other, other_now, other_genre in wants[i + 1:]:
                if who == other or genre == other_genre:
                    continue
                if {genre, other_genre} <= MOOD_LEXICON.keys() and not ({genre, other_genre} & LIGHT_MOODS and {genre, other_genre} & HEAVY_MOODS):
                    continue  # 'cảm động' với 'buồn', 'nhẹ nhàng' với 'ấm áp' không trái nhau, một phim đáp ứng được cả hai
                asker_decides = "" in (who, other) and (now if who == "" else other_now) and not (other_now if who == "" else now)
                return [] if asker_decides else [genre, other_genre]
        return []

    @staticmethod
    def _english_words(tokens: List[str], matcher: PhraseMatcher, found: List[Match]) -> List[Match]:
        """Thêm từ tiếng Anh xen trong câu tiếng Việt. Từ ngắn dễ trùng âm tiết tiếng Việt gõ không dấu nên bỏ qua."""
        used = {i for m in found for i in range(m.start, m.end)}
        return sorted([*found, *(m for m in matcher.find(tokens, False, used) if len(m.keyword) >= MIN_ENGLISH_WORD)], key=lambda m: m.start)

    @staticmethod
    def _conflicts(tokens: List[str], genres, countries, in_neg) -> List[str]:
        """Cùng một TỪ thể loại hoặc cùng một nước vừa được yêu cầu vừa bị phủ định. 'kinh dị nhưng đừng có ma' không tính."""
        out: List[str] = []
        softened = {"lắm", "quá", "mấy", "nhiều", "too", "very"}
        for m in genres:
            if in_neg(m) and not set(tokens[m.end:m.end + 1]) & softened and not set(tokens[max(0, m.start - 1):m.start]) & _SOFT_CUES and any(
                o.label == m.label and not in_neg(o) and (o.keyword.removeprefix("phim ") == m.keyword.removeprefix("phim ") or {o.keyword, m.keyword} <= _CORE_WORDS) for o in genres
            ):
                out.append(m.label)
        for m in countries:
            if in_neg(m) and any(o.label == m.label and not in_neg(o) for o in countries):
                out.append(m.label)
        return list(dict.fromkeys(out))

    @staticmethod
    def _fuzzy_genres(tokens: List[str]) -> List[Match]:
        """Sai chính tả một chữ cái ('hành đôg', 'kih dị'): chỉ so tên thể loại đủ dài, chỉ dùng khi khớp chính xác không ra gì."""
        out: List[Match] = []
        plain = [strip_accents(t) for t in tokens]
        for genre in GENRE_LEXICON:
            name = strip_accents(genre.lower())
            n = len(name.split())
            if n < 2:
                continue
            for i in range(len(tokens) - n + 1):
                cand = " ".join(plain[i:i + n])
                if len(cand) >= 6 and cand[0] == name[0] and _one_edit(cand, name):
                    out.append(Match(genre, name, i, i + n))
        if out:
            return out
        # sai cả ở cụm đồng nghĩa ('tình cãm', 'tinh camr'); cụm ngắn dễ trùng từ thường ('chả còn' và 'cha con') nên bỏ qua
        for genre, words in GENRE_LEXICON.items():
            for w in (strip_accents(x) for x in words if " " in x and len(x) >= 8):
                n = len(w.split())
                out += [Match(genre, w, i, i + n) for i in range(len(plain) - n + 1)
                        if len(" ".join(plain[i:i + n])) >= 8 and plain[i][:1] == w[0] and _one_edit(" ".join(plain[i:i + n]), w)]
        return out

    @staticmethod
    def _fuzzy_genres_en(tokens: List[str]) -> List[Match]:
        """'romatic comdy': sai một chữ cái trong từ thể loại tiếng Anh đủ dài."""
        return [Match(genre, w, i, i + 1) for i, t in enumerate(tokens) for genre, words in EN_GENRE_LEXICON.items()
                for w in words if len(w) >= 6 and " " not in w and t[:1] == w[0] and _one_edit(t, w)]

    @staticmethod
    def _third_party_labels(tokens: List[str], genre_matches) -> Set[str]:
        """Thể loại mà MỌI lần được nhắc theo hướng muốn xem đều nằm trong mệnh đề nói về người khác."""
        out: Set[str] = set()
        start = 0
        for end in [i for i, t in enumerate(tokens) if _PUNCT_RE.fullmatch(t)] + [len(tokens)]:
            if _THIRD_PARTY.search(" ".join(tokens[start:end])):
                out |= {m.label for m in genre_matches if start <= m.start < end}
            start = end + 1
        return out

    def _unclear_clauses(self, norm: str, sentence_noacc: bool, matchers, known_titles) -> List[str]:
        """Vế nói về người khác mà tách riêng ra không có thể loại, nước, tâm trạng, tên phim, độ tuổi hay phủ định nào.
        Vế ngắn làm đổi nghĩa ('nhưng đừng đáng sợ', 'trừ phim Mỹ') không nói về người khác nên không bao giờ bị bỏ."""
        out: List[str] = []
        for part in re.split(r"[,.;!?]|\b(?:nhưng|còn|but)\b", norm):
            hit = _THIRD_PARTY.search(part)
            if not hit:
                continue
            clause = part[hit.start():].strip()
            words = clause.split()
            if not (re.search(r"\b(không|ko|đừng|cũng|not|too|don|doesn)\b", clause) or for_young_child(clause) or self._find_titles(clause, known_titles)
                    or any(m.find(words, sentence_noacc) for m in matchers)):
                out.append(clause)
        return out

    def _apply_overrides(self, res: QueryUnderstanding, norm: str):
        for rule in self.overrides:
            try:
                if not re.search(rule["pattern"], norm, flags=re.IGNORECASE):
                    continue
            except re.error:
                continue
            res.applied_overrides.append(rule.get("id", rule["pattern"]))
            inc = set(res.included_genres) | set(rule.get("add_include", []))
            inc -= set(rule.get("remove_include", []))
            exc = (set(res.excluded_genres) | set(rule.get("add_exclude", []))) - set(rule.get("remove_exclude", []))
            res.included_genres = sorted(inc - exc)
            res.excluded_genres = sorted(exc)
            for c in rule.get("add_country", []):
                if c not in res.countries:
                    res.countries.append(c)

    @staticmethod
    def _find_titles(norm: str, known_titles) -> List[str]:
        out: List[str] = []
        if not known_titles:
            return out
        norm_na = strip_accents(norm)
        for t_vi, t_en in known_titles:
            for t in (t_en or "", (t_vi or "").split("(")[0]):
                t = " ".join(tokenize(t))
                if len(t) >= 4 and re.search(rf"(?<!\w){re.escape(strip_accents(t))}(?!\w)", norm_na):
                    out.append(t_vi)
                    break
        return out[:3]

    @staticmethod
    def _confidence(res: QueryUnderstanding, tokens: List[str]) -> float:
        """Độ tin cậy heuristic: có tín hiệu cụ thể -> cao; chỉ có tâm trạng -> vừa; không gì -> thấp."""
        strong = len(res.included_genres) + len(res.excluded_genres) + len(res.countries) + len(res.referenced_titles)
        if strong:
            conf = 0.75 + 0.08 * min(strong, 3)
        elif res.moods:
            conf = 0.55
        else:
            conf = 0.30
        if res.applied_overrides:
            conf = max(conf, 0.9)
        return min(conf, 0.98)


def merge_llm_result(rule: QueryUnderstanding, llm: dict) -> QueryUnderstanding:
    """Gộp kết quả JSON của Qwen (đã kiểm tra hợp lệ) với kết quả luật.
    Chính sách: LLM được tin khi luật kém chắc chắn; luật ghi đè tri thức luôn thắng."""
    valid_g = set(GENRES)
    valid_c = set(COUNTRY_LEXICON) | {"Anh", "Pháp"}
    inc = [g for g in llm.get("included_genres", []) if g in valid_g]
    exc = [g for g in llm.get("excluded_genres", []) if g in valid_g and g not in inc]
    ctry = [c for c in llm.get("countries", []) if c in valid_c]
    # Qwen-3B hay tự thêm thể loại, quốc gia không hề có trong câu ('phim đồ chơi biết nói' -> Hài, Hành động, Tâm lý):
    # nó chỉ được quyết định chiều muốn hay tránh của những thứ người dùng thật sự nhắc tới
    seen = set(rule.mentioned)
    inc, exc, ctry = ([x for x in labels if x in seen] for labels in (inc, exc, ctry))
    inc += [g for g in rule.included_genres if g not in inc + exc]
    exc += [g for g in rule.excluded_genres if g not in inc + exc]
    ctry += [c for c in rule.countries if c not in ctry and c not in rule.excluded_countries]
    if rule.confidence >= 0.8:
        # Luật đã chắc chắn: LLM chỉ được bổ sung thứ luật bỏ sót, không được xóa
        inc = sorted(set(rule.included_genres) | (set(inc) - set(rule.excluded_genres)))
        exc = sorted(set(rule.excluded_genres) | (set(exc) - set(inc)))
        ctry = list(dict.fromkeys(rule.countries + ctry))
    if rule.for_child:  # an toàn cho trẻ nhỏ không được để LLM gỡ bỏ
        inc, exc = [g for g in inc if g not in CHILD_UNSAFE], sorted(set(exc) | CHILD_UNSAFE)
    rule.included_genres, rule.excluded_genres, rule.countries = sorted(set(inc)), sorted(set(exc)), ctry
    rule.source = "qwen-json+rules"
    rule.confidence = max(rule.confidence, 0.8)
    return rule
