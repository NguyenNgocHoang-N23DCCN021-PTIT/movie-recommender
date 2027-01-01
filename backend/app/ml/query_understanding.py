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
        "hành động", "đánh nhau", "võ thuật", "bắn súng", "bạo lực", "bom tấn", "siêu anh hùng",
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
    "Việt Nam": ["việt nam", "phim việt", "điện ảnh việt", "vn", "phim tết"],
    "Hàn Quốc": ["hàn quốc", "hàn", "phim hàn", "k-movie", "kdrama", "k-drama", "korea", "korean", "seoul"],
    "Nhật Bản": ["nhật bản", "nhật", "anime", "ghibli", "japan", "japanese", "tokyo"],
    "Mỹ": ["mỹ", "hollywood", "âu mỹ", "usa", "american", "marvel"],
    "Ấn Độ": ["ấn độ", "bollywood", "india", "indian"],
    "Thái Lan": ["thái lan", "thái", "thai", "thailand"],
    "Trung Quốc": ["trung quốc", "hoa ngữ", "cdrama", "c-drama", "china", "chinese", "phim trung", "tàu"],
    "Hồng Kông": ["hồng kông", "hong kong", "hongkong", "tvb", "hk"],
    "Anh": ["anh quốc", "nước anh", "british", "uk"],
    "Pháp": ["pháp", "france", "french"],
}

MOOD_LEXICON: Dict[str, List[str]] = {
    "chữa lành": ["chữa lành", "healing", "thư giãn", "bình yên", "xả stress", "an ủi", "nhẹ đầu", "chill", "đỡ buồn"],
    "nhẹ nhàng": ["nhẹ nhàng", "êm đềm", "dễ xem", "chậm rãi", "bình dị", "nhẹ"],
    "ấm áp": ["ấm áp", "nhân văn", "tình người", "ngọt ngào", "dễ thương"],
    "vui vẻ": ["vui vẻ", "vui", "vui vui", "tích cực", "yêu đời", "sảng khoái", "vui tươi"],
    "cảm động": ["cảm động", "rơi nước mắt", "xúc động", "lấy nước mắt", "ý nghĩa", "chạm đến trái tim"],
    "truyền cảm hứng": ["truyền cảm hứng", "động lực", "vượt khó", "ước mơ", "nỗ lực", "hy vọng", "mạnh mẽ"],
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
    "loại trừ", "ngoại trừ", "loại bỏ", "bỏ qua", "tránh xa", "chán", "ghét", "tránh", "né", "trừ",
    "đừng", "không", "ko", "k", "khong", "kg", "chẳng", "chả", "khỏi", "miễn",
]
HEDGE_AFTER_NEG = {"quá", "hẳn", "biết", "lắm", "nhiều", "cần", "sao", "nặng"}  # 'không quá bạo lực', 'không biết'
QUESTION_TAIL = {"", "nhỉ", "vậy", "ta", "ạ", "à", "hả", "bạn", "nhé", "nha", "ha", "hen", "đâu"}
# Dấu hiệu kết thúc phạm vi phủ định
SCOPE_BREAKERS = {
    "mà", "nhưng", "thì", "còn", "chỉ", "muốn", "thích", "cần", "hãy", "nên", "song", "tuy", "ngược",
    "chỉ", "mình", "tôi", "em", "tớ", "thôi",
}
# Những từ được bỏ qua ngay sau từ phủ định trước khi bắt đầu phạm vi
SCOPE_FILLERS = {
    "có", "muốn", "thích", "xem", "coi", "phải", "cho", "mấy", "các", "những", "loại", "thể", "bộ", "là",
    "dạng", "kiểu", "cảnh", "gợi", "ý", "về", "nữa", "giùm", "giúp", "ra", "xa", "đâu", "nha", "nhé",
}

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
            "applied_overrides": self.applied_overrides,
        }


class RuleQueryParser:
    def __init__(self, overrides_path: Optional[Path] = None):
        self.genre_matcher = PhraseMatcher(GENRE_LEXICON)
        self.country_matcher = PhraseMatcher(COUNTRY_LEXICON)
        self.mood_matcher = PhraseMatcher(MOOD_LEXICON)
        self.neg_matcher = PhraseMatcher({"NEG": NEGATION_CUES})
        self.overrides_path = overrides_path
        self.overrides = load_overrides(overrides_path)

    # ---------- phủ định có phạm vi ----------
    def _negation_scopes(self, tokens: List[str], sentence_noacc: bool) -> List[Tuple[int, int]]:
        scopes: List[Tuple[int, int]] = []
        for cue in self.neg_matcher.find(tokens, sentence_noacc):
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
            if i < len(tokens) and tokens[i] in HEDGE_AFTER_NEG:
                continue
            # 'không đáng sợ' khi đi kèm 'quá' đã xử lý; 'chán' chỉ là phủ định khi theo sau là 'phim/mấy...'
            if cue.keyword == "chán" and not (i < len(tokens) and tokens[i] in {"phim", "mấy", "xem", "coi", "thể", "các", "những"}):
                continue
            if cue.keyword in {"miễn"} and not (i < len(tokens) and tokens[i] in {"không", "ko", "là", "đừng"}):
                continue
            while i < len(tokens) and tokens[i] in SCOPE_FILLERS:
                i += 1
            start = i
            j = i
            while j < len(tokens) and j - start < 6:
                t = tokens[j]
                if _PUNCT_RE.fullmatch(t) or (j > start and t in SCOPE_BREAKERS):
                    break
                j += 1
            if j > start:
                scopes.append((cue.start, j))
        return scopes

    def parse(self, query: str, known_titles: Optional[Iterable[Tuple[str, str]]] = None) -> QueryUnderstanding:
        raw = (query or "").strip()
        tokens = tokenize(raw)
        norm = " ".join(tokens)
        sentence_noacc = not has_diacritics(norm)

        scopes = self._negation_scopes(tokens, sentence_noacc)
        in_neg = lambda m: any(s <= m.start and m.end <= e for s, e in scopes)

        genre_matches = self.genre_matcher.find(tokens, sentence_noacc)
        raw_country_matches = self.country_matcher.find(tokens, sentence_noacc)
        # Tránh nhầm từ ghép tiếng Việt ('chủ nhật', 'sinh nhật', 'cập nhật', 'nhật ký') thành nước Nhật Bản
        country_matches = []
        for m in raw_country_matches:
            if m.keyword == "nhật":
                prev_t = strip_accents(tokens[m.start - 1]) if m.start > 0 else ""
                next_t = strip_accents(tokens[m.end]) if m.end < len(tokens) else ""
                if prev_t in {"chu", "sinh", "cap"} or next_t in {"ky"}:
                    continue
            country_matches.append(m)
        mood_matches = self.mood_matcher.find(tokens, sentence_noacc)

        inc: Set[str] = {m.label for m in genre_matches if not in_neg(m)}
        exc: Set[str] = {m.label for m in genre_matches if in_neg(m)}
        # 'phim kinh dị nhưng đừng có ma' -> loại một khía cạnh con, KHÔNG loại cả thể loại đang muốn
        exc -= inc
        countries = [c for c in dict.fromkeys(m.label for m in country_matches if not in_neg(m))]
        exc_countries = [c for c in dict.fromkeys(m.label for m in country_matches if in_neg(m)) if c not in countries]
        moods = [m for m in dict.fromkeys(mm.label for mm in mood_matches if not in_neg(mm))]

        res = QueryUnderstanding(
            raw_query=raw,
            normalized_query=norm,
            moods=moods,
            included_genres=sorted(inc),
            excluded_genres=sorted(exc),
            countries=countries,
            excluded_countries=exc_countries,
            negation_clauses=[" ".join(tokens[s:e]) for s, e in scopes],
        )
        self._apply_overrides(res, norm)
        res.referenced_titles = self._find_titles(norm, known_titles)
        res.confidence = self._confidence(res, tokens)
        return res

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
    if rule.confidence >= 0.8:
        # Luật đã chắc chắn: LLM chỉ được bổ sung thứ luật bỏ sót, không được xóa
        inc = sorted(set(rule.included_genres) | (set(inc) - set(rule.excluded_genres)))
        exc = sorted(set(rule.excluded_genres) | (set(exc) - set(inc)))
        ctry = list(dict.fromkeys(rule.countries + ctry))
    rule.included_genres, rule.excluded_genres, rule.countries = sorted(set(inc)), sorted(set(exc)), ctry
    rule.source = "qwen-json+rules"
    rule.confidence = max(rule.confidence, 0.8)
    return rule
