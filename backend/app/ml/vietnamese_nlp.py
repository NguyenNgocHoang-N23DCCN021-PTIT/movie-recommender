"""
Mô-đun Xử lý Ngôn ngữ Tự nhiên Tiếng Việt của Model 1:
1. Chuẩn hóa văn bản tiếng Việt (bỏ dấu, chuẩn hóa khoảng trắng)
2. Hiểu câu hỏi tìm phim: ủy quyền cho RuleQueryParser (query_understanding.py) — thể loại, tâm trạng,
   quốc gia, phủ định có phạm vi, khớp không dấu có kiểm soát, độ tin cậy
   VD: "Tối nay mưa buồn muốn xem phim chữa lành, nhẹ nhàng, không kinh dị"
       -> moods=['chữa lành', 'nhẹ nhàng', 'buồn'], excluded_genres=['Kinh dị']
3. Phân tích cảm xúc bình luận phim: luật theo mệnh đề (phủ định, tương phản, tiếng lóng) trong
   movie_sentiment.py kết hợp mô hình TF-IDF + LogReg thích nghi miền phim (artifacts/vi_sentiment_movie.joblib)
"""

from __future__ import annotations
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from app.config import ARTIFACTS_DIR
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


@dataclass
class SentimentResult:
    label: str  # "POS", "NEU", "NEG"
    label_vi: str  # "Tích cực", "Trung lập", "Tiêu cực"
    score: float  # [-1.0, +1.0]
    confidence: float  # [0.0, 1.0]
    implied_rating: float  # [1.0, 5.0]
    engine: str  # tên bộ máy đã dùng (luật miền phim + ML)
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
    """Bộ xử lý NLP tiếng Việt thống nhất: hiểu câu hỏi tìm phim và phân tích cảm xúc bình luận."""

    def __init__(self):
        self.query_parser = RuleQueryParser()
        self.movie_rules = MovieSentimentRules()
        self._movie_ml = None
        self._movie_ml_name = ""
        self._try_load_movie_ml()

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

    def parse_query(self, query: str, known_titles: Optional[List[Tuple[str, str]]] = None) -> QueryUnderstanding:
        """
        Phân tích câu truy vấn tiếng Việt tự nhiên bằng bộ hiểu câu hỏi v2 (query_understanding.py):
        tách âm tiết + khớp cụm dài nhất, phủ định có phạm vi, khớp không dấu có kiểm soát,
        ghi đè tri thức và độ tin cậy.
        """
        return self.query_parser.parse(query, known_titles)

    def analyze_sentiment(self, text: str) -> SentimentResult:
        """Phân tích cảm xúc bình luận phim tiếng Việt (luật mệnh đề + ML miền phim)."""
        cleaned = text.strip()
        if not cleaned:
            return SentimentResult(
                label="NEU",
                label_vi="Trung lập",
                score=0.0,
                confidence=0.5,
                implied_rating=3.0,
                engine="empty-text",
            )
        return self.analyze_sentiment_v2(cleaned)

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
