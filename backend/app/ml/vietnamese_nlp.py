"""
Mô-đun Xử lý Ngôn ngữ Tự nhiên Tiếng Việt (Vietnamese NLP):
1. Chuẩn hóa văn bản tiếng Việt & tách cụm từ
2. Phân tích ý định truy vấn phim (Intent, Mood, Genre, Country, Negation Handling)
   VD: "Tối nay mưa buồn muốn xem phim chữa lành, nhẹ nhàng, không kinh dị"
       -> moods=['chữa lành', 'nhẹ nhàng', 'buồn'], excluded_genres=['Kinh dị']
3. Phân tích cảm xúc bình luận tiếng Việt (Vietnamese Sentiment Analysis):
   - Hỗ trợ chạy trực tiếp PhoBERT (`wonrax/phobert-base-vietnamese-sentiment`) khi USE_TRANSFORMERS=true
   - Kèm bộ phân tích ML/Lexicon tiếng Việt có xử lý phủ định & từ nhấn mạnh làm fallback siêu nhanh
"""

from __future__ import annotations
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from app.config import ARTIFACTS_DIR, settings
from app.ml.movie_sentiment import NEG_WORDS, MovieSentimentRules
from app.ml.movie_sentiment import combine as combine_sentiment
from app.ml.query_understanding import QueryUnderstanding, RuleQueryParser, tokenize


def strip_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def normalize_vi(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\sÀ-ỹ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


# Ánh xạ từ khóa v1 (giữ để đối chứng). Bản v2 dùng GENRE_LEXICON trong query_understanding.py
GENRE_KEYWORDS_V1: Dict[str, List[str]] = {
    "Khoa học viễn tưởng": [
        "khoa học viễn tưởng", "sci-fi", "scifi", "viễn tưởng", "vũ trụ",
        "du hành thời gian", "không gian", "đa vũ trụ", "tương lai", "cyberpunk", "robot", "hành tinh",
    ],
    "Hack não": [
        "hack não", "xoắn não", "plot twist", "lật kèo", "đấu trí", "suy luận", "khó đoán", "tâm lý tội phạm",
    ],
    "Hoạt hình": [
        "hoạt hình", "anime", "ghibli", "pixar", "disney", "hoat hinh", "vẽ đẹp", "phim vẽ",
    ],
    "Gia đình": [
        "gia đình", "tình thân", "cha con", "mẹ con", "anh em", "tuổi thơ", "cả nhà", "ấm cúng",
    ],
    "Lãng mạn": [
        "lãng mạn", "tình cảm", "tình yêu", "yêu đương", "thanh xuân", "ngôn tình", "cặp đôi", "hẹn hò",
    ],
    "Hài hước": [
        "hài hước", "hài", "cười", "vui nhộn", "giải trí", "dễ thương", "lầy lội",
    ],
    "Hành động": [
        "hành động", "đánh nhau", "võ thuật", "bắn súng", "bạo lực", "mãn nhãn", "bom tấn", "siêu anh hùng", "điệp viên",
    ],
    "Kinh dị": [
        "kinh dị", "ma", "ma quái", "rùng rợn", "ám ảnh", "xác sống", "zombie", "dọa ma", "sợ hãi", "tâm linh", "máu me",
    ],
    "Giật gân": [
        "giật gân", "hồi hộp", "nghẹt thở", "căng thẳng", "sinh tồn", "rượt đuổi",
    ],
    "Bí ẩn": [
        "bí ẩn", "trinh thám", "phá án", "điều tra", "thám tử", "kỳ bí",
    ],
    "Tâm lý": [
        "tâm lý", "sâu sắc", "chính kịch", "triết lý", "nhân văn", "đời thường",
    ],
    "Âm nhạc": [
        "âm nhạc", "nhạc", "jazz", "ca nhạc", "piano", "trống",
    ],
    "Phiêu lưu": [
        "phiêu lưu", "khám phá", "du lịch", "hành trình", "chu du",
    ],
    "Hình sự": [
        "hình sự", "tội phạm", "mafia", "cảnh sát", "giang hồ", "sát thủ",
    ],
    "Lịch sử": [
        "lịch sử", "chiến tranh", "kháng chiến", "tiểu sử", "thế chiến",
    ],
    "Giả tưởng": [
        "giả tưởng", "phép thuật", "phù thủy", "fantasy", "thần thoại", "linh hồn",
    ],
}

# Ánh xạ tâm trạng / ngữ cảnh tiếng Việt
MOOD_KEYWORDS: Dict[str, List[str]] = {
    "chữa lành": [
        "chữa lành", "healing", "thư giãn", "bình yên", "xả stress", "mệt mỏi",
        "áp lực", "dịu nhẹ", "an ủi", "mưa buồn", "nhẹ đầu", "chill",
    ],
    "nhẹ nhàng": [
        "nhẹ nhàng", "êm đềm", "dễ xem", "chậm rãi", "bình dị", "đời thường",
    ],
    "ấm áp": [
        "ấm áp", "nhân văn", "tình người", "ngọt ngào", "dễ thương",
    ],
    "vui vẻ": [
        "vui vẻ", "vui", "cười", "tích cực", "yêu đời", "giải trí", "sảng khoái",
    ],
    "cảm động": [
        "cảm động", "rơi nước mắt", "xúc động", "lấy nước mắt", "ý nghĩa", "chạm đến trái tim",
    ],
    "truyền cảm hứng": [
        "truyền cảm hứng", "động lực", "vượt khó", "ước mơ", "nỗ lực", "hy vọng", "thành công",
    ],
    "hack não": [
        "hack não", "xoắn não", "đấu trí", "thông minh", "plot twist", "bất ngờ",
    ],
    "căng thẳng": [
        "căng thẳng", "kịch tính", "nghẹt thở", "hồi hộp", "cuốn", "gây cấn",
    ],
    "lãng mạn": [
        "lãng mạn", "tình yêu", "ngọt ngào", "mơ mộng", "thanh xuân", "hẹn hò",
    ],
    "buồn": [
        "buồn", "cô đơn", "tiếc nuối", "day dứt", "khóc", "tâm trạng", "mưa",
    ],
    "rùng rợn": [
        "rùng rợn", "sợ", "ám ảnh", "nổi da gà", "kinh dị",
    ],
    "mãn nhãn": [
        "mãn nhãn", "hoành tráng", "kỹ xảo", "hùng tráng", "đẹp mắt", "bom tấn",
    ],
    "hoài niệm": [
        "hoài niệm", "tuổi thơ", "ký ức", "ngày xưa", "xưa",
    ],
}

COUNTRY_KEYWORDS: Dict[str, List[str]] = {
    "Việt Nam": ["việt nam", "phim việt", "điện ảnh việt", "viet nam", "phim viet"],
    "Hàn Quốc": ["hàn quốc", "phim hàn", "han quoc", "k-movie", "seoul"],
    "Nhật Bản": ["nhật bản", "phim nhật", "anime", "ghibli", "tokyo", "nhat ban"],
    "Mỹ": ["hollywood", "phim mỹ", "âu mỹ", "phim my"],
    "Ấn Độ": ["ấn độ", "bollywood", "an do"],
}

from app.ml.query_understanding import GENRE_LEXICON as GENRE_KEYWORDS  # noqa: E402  (tương thích ngược)

NEGATION_TRIGGERS = [
    "không có", "không muốn", "không thích", "không phải", "không xem",
    "đừng có", "đừng", "tránh", "né", "loại trừ", "bỏ qua", "không", "ko", "k ", "ít ",
]

# Từ điển cảm xúc tiếng Việt cho Review Sentiment Analyzer
POS_LEXICON: Dict[str, float] = {
    "xuất sắc": 1.0, "tuyệt vời": 1.0, "kiệt tác": 1.0, "đỉnh": 0.9, "siêu phẩm": 1.0,
    "quá hay": 0.95, "rất hay": 0.9, "hay": 0.7, "cuốn": 0.8, "cuốn hút": 0.85,
    "cảm động": 0.8, "chữa lành": 0.85, "ấm áp": 0.8, "nhân văn": 0.8, "sâu sắc": 0.85,
    "mãn nhãn": 0.85, "chỉn chu": 0.75, "đáng xem": 0.85, "thích": 0.7, "yêu thích": 0.85,
    "tuyệt": 0.85, "đẹp": 0.65, "tự nhiên": 0.65, "bất ngờ": 0.6, "thông minh": 0.75,
    "hài hước": 0.7, "duyên dáng": 0.75, "dễ thương": 0.7, "nhẹ nhàng": 0.6, "bình yên": 0.7,
    "động lực": 0.75, "truyền cảm hứng": 0.85, "tinh tế": 0.75, "xuất thần": 0.95,
    "nổi da gà": 0.85, "chắc tay": 0.75, "tốt": 0.6, "ổn": 0.4, "ưng": 0.7, "mê": 0.85,
    "xịn": 0.8, "chất lượng": 0.75, "ý nghĩa": 0.8, "đáng tiền": 0.85, "hoàn hảo": 0.95,
}

NEG_LEXICON: Dict[str, float] = {
    "dở": -0.9, "tệ": -0.95, "chán": -0.85, "buồn ngủ": -0.85, "lê thê": -0.8,
    "nhạt": -0.75, "nhạt nhẽo": -0.85, "dễ đoán": -0.65, "thất vọng": -0.95,
    "phí thời gian": -1.0, "rác": -1.0, "kinh khủng": -0.8, "gượng": -0.75,
    "gượng gạo": -0.8, "đuối": -0.65, "hụt hẫng": -0.75, "khó chịu": -0.8,
    "chậm": -0.45, "rời rạc": -0.75, "lỗi": -0.6, "nhảm": -0.9, "vô lý": -0.8,
    "kém": -0.8, "xấu": -0.65, "dài dòng": -0.7, "khô khan": -0.7, "thiếu chiều sâu": -0.8,
    "quá tệ": -1.0, "không hay": -0.85, "không hợp": -0.6, "phí tiền": -0.95,
    "lạm dụng": -0.6, "nhàm chán": -0.85, "nhức đầu": -0.65, "cringe": -0.75,
}

INTENSIFIERS = {"rất": 1.3, "quá": 1.35, "cực": 1.4, "cực kỳ": 1.45, "siêu": 1.4, "thật sự": 1.25, "vô cùng": 1.4, "hơi": 0.65, "khá": 0.85}

# Aspect-Based Weighting cho review phim tiếng Việt:
# Đánh giá cốt lõi (phim, kịch bản, nội dung, cốt truyện) có trọng số cao hơn khía cạnh phụ (nhân vật, hình ảnh, trang phục)
CORE_ASPECTS = ["phim", "bộ phim", "kịch bản", "nội dung", "cốt truyện", "tổng thể", "mạch phim"]
SECONDARY_ASPECTS = ["nhân vật", "diễn viên", "hình ảnh", "kỹ xảo", "màu phim", "nhạc phim", "trang phục", "bối cảnh", "góc quay"]


@dataclass
class ParsedQuery:
    raw_query: str
    normalized_query: str
    moods: List[str] = field(default_factory=list)
    included_genres: List[str] = field(default_factory=list)
    excluded_genres: List[str] = field(default_factory=list)
    countries: List[str] = field(default_factory=list)
    negation_clauses: List[str] = field(default_factory=list)
    referenced_titles: List[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "raw_query": self.raw_query,
            "normalized_query": self.normalized_query,
            "moods": self.moods,
            "included_genres": self.included_genres,
            "excluded_genres": self.excluded_genres,
            "countries": self.countries,
            "negation_clauses": self.negation_clauses,
            "referenced_titles": self.referenced_titles,
        }


@dataclass
class SentimentResult:
    label: str  # "POS", "NEU", "NEG"
    label_vi: str  # "Tích cực", "Trung lập", "Tiêu cực"
    score: float  # [-1.0, +1.0]
    confidence: float  # [0.0, 1.0]
    implied_rating: float  # [1.0, 5.0]
    engine: str  # "phobert-vietnamese-sentiment" | "Custom ML (Linear SVM on UIT-VSFC) + Aspect NLP" | fallback
    matched_positive: List[str] = field(default_factory=list)
    matched_negative: List[str] = field(default_factory=list)
    ml_probabilities: Optional[Dict[str, float]] = None

    def to_dict(self) -> dict:
        out = {
            "label": self.label,
            "label_vi": self.label_vi,
            "score": round(self.score, 3),
            "confidence": round(self.confidence, 3),
            "implied_rating": round(self.implied_rating, 2),
            "engine": self.engine,
            "matched_positive": self.matched_positive,
            "matched_negative": self.matched_negative,
        }
        if self.ml_probabilities is not None:
            out["ml_probabilities"] = self.ml_probabilities
        return out


class VietnameseNLP:
    """Bộ xử lý NLP tiếng Việt thống nhất cho tìm kiếm ngữ nghĩa, phủ định và phân tích cảm xúc."""

    def __init__(self):
        self._phobert_pipeline = None
        self._phobert_loaded = False
        self._custom_ml_pipeline = None
        self._custom_ml_name: str = ""
        self._phobert_source: str = ""
        self.query_parser = RuleQueryParser()
        # Model 1 · cảm xúc miền phim v2: luật theo mệnh đề + ML thích nghi miền (artifacts/vi_sentiment_movie.joblib)
        self.movie_rules = MovieSentimentRules()
        self._movie_ml = None
        self._movie_ml_name = ""
        self._try_load_movie_ml()
        self._try_load_custom_ml()
        # Tự động nạp PhoBERT-v2 Fine-tuned nếu đã đặt thư mục `backend/artifacts/phobert_v2_uit_vsfc/` hoặc bật USE_TRANSFORMERS
        if (ARTIFACTS_DIR / "phobert_v2_uit_vsfc").exists() or settings.USE_TRANSFORMERS:
            self._try_load_phobert()

    def _try_load_custom_ml(self):
        model_path = ARTIFACTS_DIR / "vi_sentiment_ml.joblib"
        if not model_path.exists():
            return
        try:
            import joblib
            bundle = joblib.load(model_path)
            self._custom_ml_pipeline = bundle["pipeline"]
            self._custom_ml_name = bundle.get("model_name", "Custom ML Classifier")
            print(f"[VietnameseNLP] Đã nạp mô hình ML tự huấn luyện: {self._custom_ml_name} ({model_path.name})")
        except Exception as e:
            print(f"[VietnameseNLP] Không nạp được {model_path.name}: {e}")
            self._custom_ml_pipeline = None

    def _try_load_movie_ml(self):
        path = ARTIFACTS_DIR / "vi_sentiment_movie.joblib"
        if not path.exists():
            print("[VietnameseNLP] Chưa có vi_sentiment_movie.joblib -> chạy scripts/train_movie_sentiment.py; tạm dùng luật miền phim.")
            return
        try:
            import joblib

            bundle = joblib.load(path)
            self._movie_ml = bundle["pipeline"]
            self._movie_ml_name = bundle.get("model_name", "Movie-domain ML")
        except Exception as e:
            print(f"[VietnameseNLP] Không nạp được {path.name}: {e}")
            self._movie_ml = None

    def analyze_sentiment_v2(self, text: str) -> "SentimentResult":
        """Cảm xúc bình luận phim v2: luật theo mệnh đề (phủ định, tương phản, lóng) + ML thích nghi miền."""
        rule = self.movie_rules.analyze(text)
        probs = None
        if self._movie_ml is not None:
            try:
                p = self._movie_ml.predict_proba([" ".join(tokenize(text))])[0]
                order = list(self._movie_ml.classes_)
                probs = [float(p[order.index(lab)]) for lab in ("NEG", "NEU", "POS")]
            except Exception:
                probs = None
        label, score, conf = combine_sentiment(rule, probs)
        label_vi = {"POS": "Tích cực", "NEG": "Tiêu cực", "NEU": "Trung lập"}[label]
        hits = list(dict.fromkeys(rule["hits"]))
        neg_hits = [h for h in hits if h.startswith("không ") and not h.startswith("không có gì") or h in NEG_WORDS]
        pos_hits = [h for h in hits if h not in neg_hits]
        return SentimentResult(
            label=label,
            label_vi=label_vi,
            score=score,
            confidence=conf,
            implied_rating=max(1.0, min(5.0, 3.0 + score * 2.0)),
            engine=f"Movie-domain v2 (luật mệnh đề + {self._movie_ml_name or 'không ML'})",
            matched_positive=pos_hits[:5],
            matched_negative=neg_hits[:5],
            ml_probabilities=None if probs is None else {k: round(v, 3) for k, v in zip(("NEG", "NEU", "POS"), probs)},
        )

    def _try_load_phobert(self):
        try:
            from transformers import pipeline

            local_finetuned = ARTIFACTS_DIR / "phobert_v2_uit_vsfc"
            model_source = str(local_finetuned) if local_finetuned.exists() else settings.PHOBERT_SENTIMENT_MODEL
            self._phobert_pipeline = pipeline(
                "sentiment-analysis",
                model=model_source,
                tokenizer=model_source,
            )
            self._phobert_loaded = True
            self._phobert_source = "PhoBERT-v2 Fine-tuned (UIT-VSFC)" if local_finetuned.exists() else settings.PHOBERT_SENTIMENT_MODEL
            print(f"[VietnameseNLP] Đã nạp mô hình PhoBERT: {model_source}")
        except Exception as e:
            print(f"[VietnameseNLP] Dùng mô hình ML tự huấn luyện + Aspect NLP (chưa nạp PhoBERT: {e})")
            self._phobert_loaded = False

    def parse_query(self, query: str, known_titles: Optional[List[Tuple[str, str]]] = None) -> QueryUnderstanding:
        """
        Phân tích câu truy vấn tiếng Việt tự nhiên bằng bộ hiểu câu hỏi v2 (query_understanding.py):
        tách âm tiết + khớp cụm dài nhất, phủ định có phạm vi, khớp không dấu có kiểm soát,
        ghi đè tri thức và độ tin cậy. Bản v1 (khớp chuỗi con) vẫn giữ ở `parse_query_v1` để so sánh.
        """
        return self.query_parser.parse(query, known_titles)

    def parse_query_v1(self, query: str, known_titles: Optional[List[Tuple[str, str]]] = None) -> ParsedQuery:
        """Bản cũ (khớp chuỗi con, phủ định tới hết câu) — chỉ giữ để đối chứng trong báo cáo."""
        raw = query.strip()
        norm = normalize_vi(raw)
        pattern = re.compile(
            r"\b(không có|không muốn|không thích|không xem|không phải|đừng có|đừng|tránh|né|loại trừ|không|ko)\b([^,.;!?]+)",
            flags=re.IGNORECASE,
        )
        neg_clauses = [m.group(0).strip() for m in pattern.finditer(norm)]
        positive_text = norm
        for c in neg_clauses:
            positive_text = positive_text.replace(c, " ")
        neg_text = " ".join(neg_clauses)

        def _hit(kws, text):
            return any(kw in text or strip_accents(kw) in strip_accents(text) for kw in kws)

        excluded = {g for g, kws in GENRE_KEYWORDS_V1.items() if _hit(kws, neg_text)}
        included = {g for g, kws in GENRE_KEYWORDS_V1.items() if g not in excluded and _hit(kws, positive_text)}
        moods = [m for m, kws in MOOD_KEYWORDS.items() if _hit(kws, positive_text)]
        countries = [c for c, kws in COUNTRY_KEYWORDS.items() if _hit(kws, positive_text)]
        return ParsedQuery(raw, norm, moods, sorted(included), sorted(excluded), countries, neg_clauses, [])

    def analyze_sentiment(self, text: str) -> SentimentResult:
        """Phân tích sắc thái cảm xúc bình luận phim tiếng Việt."""
        cleaned = text.strip()
        if not cleaned:
            return SentimentResult(
                label="NEU",
                label_vi="Trung lập",
                score=0.0,
                confidence=0.5,
                implied_rating=3.0,
                engine="vietnamese-nlp-hybrid-lexicon",
            )

        # Nếu đã nạp PhoBERT thật -> dùng PhoBERT
        if self._phobert_loaded and self._phobert_pipeline is not None:
            try:
                res = self._phobert_pipeline(cleaned[:256])[0]
                raw_label = res["label"].upper()
                conf = float(res["score"])
                if "POS" in raw_label:
                    score = conf
                    label, label_vi = "POS", "Tích cực"
                elif "NEG" in raw_label:
                    score = -conf
                    label, label_vi = "NEG", "Tiêu cực"
                else:
                    score = 0.0
                    label, label_vi = "NEU", "Trung lập"
                implied = max(1.0, min(5.0, 3.0 + score * 2.0))
                return SentimentResult(
                    label=label,
                    label_vi=label_vi,
                    score=score,
                    confidence=conf,
                    implied_rating=implied,
                    engine="phobert-vietnamese-sentiment",
                )
            except Exception:
                pass

        # v2 (mặc định): luật miền phim + ML thích nghi miền. Bản v1 bên dưới chỉ chạy khi tắt v2.
        if settings.SENTIMENT_ENGINE == "v2":
            return self.analyze_sentiment_v2(cleaned)

        # Bộ phân tích cảm xúc tiếng Việt v1 có xử lý ranh giới từ (word boundary), phủ định & cường độ từ
        norm = normalize_vi(cleaned)
        matched_pos: List[str] = []
        matched_neg: List[str] = []
        used_spans: List[Tuple[int, int]] = []
        pos_sum = 0.0
        neg_sum = 0.0
        hits = 0
        phrase_seen_count: Dict[str, int] = {}

        def _overlaps(start: int, end: int) -> bool:
            return any(not (end <= s or start >= e) for s, e in used_spans)

        # Gộp & sắp xếp theo độ dài cụm từ giảm dần để ưu tiên cụm dài (VD: 'không hay', 'rất hay', 'cuốn hút')
        combined_lex = (
            [(p, w, "POS") for p, w in POS_LEXICON.items()]
            + [(p, w, "NEG") for p, w in NEG_LEXICON.items()]
        )
        combined_lex.sort(key=lambda x: -len(x[0]))

        for phrase, weight, polarity in combined_lex:
            pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")
            for m in pattern.finditer(norm):
                start, end = m.span()
                if _overlaps(start, end):
                    continue
                used_spans.append((start, end))

                prefix = norm[max(0, start - 24) : start].strip()
                negated = any(
                    re.search(rf"(?<!\w){re.escape(nt)}$", prefix)
                    for nt in ["không", "chẳng", "chả", "chưa", "ko", "không hề"]
                )
                mult = 1.0
                for inten, iv in sorted(INTENSIFIERS.items(), key=lambda x: -len(x[0])):
                    if re.search(rf"(?<!\w){re.escape(inten)}$", prefix):
                        mult = iv
                        break

                # Aspect-Based Weighting: 'phim dở / kịch bản tệ' nặng hơn 'nhân vật đẹp / hình ảnh đẹp'
                aspect_mult = 1.0
                if any(re.search(rf"(?<!\w){re.escape(ca)}(?!\w)", prefix) for ca in CORE_ASPECTS):
                    aspect_mult = 1.85
                elif any(re.search(rf"(?<!\w){re.escape(sa)}(?!\w)", prefix) for sa in SECONDARY_ASPECTS):
                    aspect_mult = 0.50

                # Diminishing returns: lặp lại cùng 1 từ (VD: 'đẹp quá đẹp') giảm trọng số lần lặp
                seen = phrase_seen_count.get(phrase, 0)
                repeat_mult = 1.0 if seen == 0 else 0.35
                phrase_seen_count[phrase] = seen + 1

                eff_mult = mult * aspect_mult * repeat_mult

                if polarity == "POS":
                    if negated:
                        val = abs(weight) * 0.9 * eff_mult
                        neg_sum += val
                        matched_neg.append(f"không {phrase}")
                    else:
                        val = abs(weight) * eff_mult
                        pos_sum += val
                        matched_pos.append(phrase)
                else:
                    if negated and not phrase.startswith("không "):
                        val = abs(weight) * 0.65 * eff_mult
                        pos_sum += val
                        matched_pos.append(f"không {phrase}")
                    else:
                        val = abs(weight) * eff_mult
                        neg_sum += val
                        matched_neg.append(phrase)
                hits += 1

        total_score = pos_sum - neg_sum
        import math
        aspect_score = math.tanh(total_score / 1.4) if hits > 0 else 0.0
        has_core_movie_aspect = any(
            re.search(rf"(?<!\w){re.escape(ca)}(?!\w)", norm) for ca in CORE_ASPECTS
        )

        # Kết hợp với mô hình ML tự huấn luyện trên UIT-VSFC (nếu đã nạp vi_sentiment_ml.joblib)
        ml_probs = None
        engine_name = "vietnamese-nlp-hybrid-lexicon"
        if self._custom_ml_pipeline is not None:
            try:
                probs = self._custom_ml_pipeline.predict_proba([norm])[0]
                p_neg, p_neu, p_pos = float(probs[0]), float(probs[1]), float(probs[2])
                ml_probs = {
                    "NEG": round(p_neg, 3),
                    "NEU": round(p_neu, 3),
                    "POS": round(p_pos, 3),
                }
                ml_score = p_pos - p_neg  # [-1, +1]
                ml_conf = max(p_neg, p_neu, p_pos)
                engine_name = f"Custom ML ({self._custom_ml_name} · UIT-VSFC) + Aspect NLP"

                if hits == 0:
                    # Hoàn toàn dựa vào mô hình ML tự train khi câu không chứa từ trong từ điển
                    norm_score = ml_score
                    confidence = ml_conf
                elif has_core_movie_aspect and pos_sum > 0 and neg_sum > 0:
                    # Câu khen-chê pha trộn có khía cạnh phim cốt lõi (VD: 'phim dở nhưng nhân vật đẹp') -> ưu tiên Aspect
                    norm_score = 0.30 * ml_score + 0.70 * aspect_score
                    dominance = abs(pos_sum - neg_sum) / max(1e-6, pos_sum + neg_sum)
                    confidence = min(0.95, 0.50 + 0.25 * ml_conf + 0.20 * dominance)
                else:
                    # Câu thông thường -> kết hợp mạnh mô hình ML tự huấn luyện (65%) + Aspect NLP (35%)
                    norm_score = 0.65 * ml_score + 0.35 * aspect_score
                    confidence = min(0.97, 0.60 * ml_conf + 0.37 * min(1.0, 0.5 + 0.15 * hits))
            except Exception:
                ml_probs = None

        if ml_probs is None:
            norm_score = aspect_score
            if hits > 0:
                dominance = abs(pos_sum - neg_sum) / max(1e-6, pos_sum + neg_sum)
                confidence = min(0.96, 0.48 + 0.10 * min(hits, 3) + 0.28 * dominance)
            else:
                confidence = 0.52

        if norm_score >= 0.20:
            label, label_vi = "POS", "Tích cực"
        elif norm_score <= -0.20:
            label, label_vi = "NEG", "Tiêu cực"
        else:
            label, label_vi = "NEU", "Trung lập"

        implied_rating = max(1.0, min(5.0, 3.0 + norm_score * 2.0))

        return SentimentResult(
            label=label,
            label_vi=label_vi,
            score=norm_score,
            confidence=confidence,
            implied_rating=implied_rating,
            engine=engine_name,
            matched_positive=list(dict.fromkeys(matched_pos))[:5],
            matched_negative=list(dict.fromkeys(matched_neg))[:5],
            ml_probabilities=ml_probs,
        )
