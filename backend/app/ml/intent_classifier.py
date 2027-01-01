"""
Model 1 · Phân loại ý định hội thoại v2 (chitchat / clarify_movie / recommend_movie).

Bản cũ: chỉ cần parser bắt được 1 tâm trạng ('vui', 'cười', 'yêu') là ép sang gợi ý phim
-> 'haha bạn vui tính ghê' bị gợi ý phim; 'phim của Tom Cruise' bị hỏi lại. Sai 31%.

Bản mới tách 2 câu hỏi (C1 - Nhận dạng và phân loại; C4 - Phân loại văn bản):
1. "Tin nhắn có liên quan tới phim không?"  -> bộ phân loại học máy TF-IDF (âm tiết + ký tự)
   + Logistic Regression, huấn luyện trên data/nlp/intent_train.csv và mẫu SFT của repo;
   kết hợp từ khóa miền phim (phim, xem, coi, movie...).
2. "Người dùng đã cho đủ RÀNG BUỘC (slot) để gợi ý chưa?" -> slot filling dựa trên kết quả
   parser v2 (thể loại, quốc gia, phủ định, tên phim, tâm trạng) + các slot thuộc tính
   (giống phim X, của/có <Tên riêng>, thời lượng, điểm số, giải thưởng, đạo diễn/diễn viên).
   Có slot -> recommend_movie; liên quan phim mà chưa có slot -> clarify_movie; còn lại -> chitchat.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.ml.query_understanding import strip_accents, tokenize

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "nlp"
SFT_PATH = (
    Path(__file__).resolve().parents[3]
    / "colab_finetune" / "01_model1_nlp_chatbot_qwen25" / "dataset" / "model1_multitask_train.jsonl"
)

FORCE_RECOMMEND = [
    "gợi ý luôn", "chọn luôn", "tùy bạn", "tuỳ bạn", "theo gu", "theo sở thích", "theo lịch sử", "khỏi hỏi",
    "đưa luôn", "chọn đại", "cứ gợi ý", "tự chọn", "chọn giùm", "chọn giúp", "bạn chọn", "bạn quyết",
]
MOVIE_WORDS = {
    "phim", "film", "movie", "movies", "xem", "coi", "netflix", "rạp", "series", "anime", "kdrama", "cdrama",
    "trailer", "recommend",
}
# Từ chỉ là đại từ/cảm thán, không phải tên riêng khi viết hoa đầu câu
_ATTR_PATTERNS = [
    r"(?<!\w)(giống|tương tự|kiểu như|na ná)(?!\w)",
    r"(?<!\w)(đạo diễn|diễn viên|tài tử|minh tinh|đóng chính)(?!\w)",
    r"(?<!\w)(oscar|imdb|rotten|metascore|cannes|quả cầu vàng|giải thưởng|đoạt giải|đạt giải)(?!\w)",
    r"(?<!\w)(dưới|trên|khoảng|tầm|ngắn|dài)\s*\d+(?:[.,]\d+)?\s*(phút|tiếng|giờ|điểm|sao)(?!\w)",
    r"(?<!\w)\d+(?:[.,]\d+)?\s*(phút|điểm)(?!\w)",
    r"(?<!\w)(năm|thập niên)\s*(19|20)\d\d(?!\w)",
    r"(?<!\w)(mới nhất|hay nhất|nổi tiếng nhất|đáng sợ nhất)(?!\w)",
    r"(?<!\w)(cho|dành cho)\s+(trẻ em|bé|con|người|dân|cả nhà|gia đình)(?!\w)",
    r"(?<!\w)(về)\s+\w+",
]


def _has_proper_noun_slot(raw: str) -> bool:
    """'phim của Tom Cruise', 'phim có Leonardo DiCaprio' -> có tên riêng (viết hoa) sau từ nối."""
    return bool(re.search(r"(?:của|có|do|với|cùng)\s+[A-ZÀ-Ỹ][\wÀ-ỹ'-]+", raw))


class IntentClassifier:
    def __init__(self, train_csv: Optional[Path] = None):
        self.train_csv = train_csv or (DATA_DIR / "intent_train.csv")
        self.model = None
        self.n_train = 0
        try:
            self._fit()
        except Exception as exc:  # pragma: no cover - an toàn khi thiếu sklearn/dữ liệu
            print(f"[IntentClassifier] Chạy chế độ luật (không có ML): {exc}")

    # ---------------- dữ liệu ----------------
    def _load_rows(self) -> List[Tuple[str, str]]:
        rows: List[Tuple[str, str]] = []
        if self.train_csv.exists():
            with open(self.train_csv, encoding="utf-8") as f:
                rows += [(r["text"], r["label"]) for r in csv.DictReader(f)]
        if SFT_PATH.exists():
            for line in open(SFT_PATH, encoding="utf-8"):
                d = json.loads(line)
                task = {"clarify_vague_query": "clarify_movie", "chitchat": "chitchat"}.get(d.get("task"))
                if task:
                    u = [m["content"] for m in d["messages"] if m["role"] == "user"][-1]
                    rows.append((u.strip(), task))
        return list(dict.fromkeys(rows))

    def _fit(self):
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.ensemble import VotingClassifier
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import FeatureUnion, Pipeline
        from sklearn.svm import LinearSVC

        rows = self._load_rows()
        X = [self._prep(t) for t, _ in rows]
        y = [0 if lab == "chitchat" else 1 for _, lab in rows]  # 1 = liên quan tới phim
        if len(set(y)) < 2:
            return
        self.model = Pipeline([
            ("feats", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
            ])),
            ("clf", VotingClassifier([
                ("lr", LogisticRegression(C=8.0, max_iter=2000, class_weight="balanced")),
                ("svc", CalibratedClassifierCV(LinearSVC(C=0.8, class_weight="balanced", random_state=42), cv=3)),
            ], voting="soft")),
        ])
        self.model.fit(X, y)
        self.n_train = len(rows)

    @staticmethod
    def _prep(text: str) -> str:
        toks = tokenize(text)
        return " ".join(toks) + " | " + strip_accents(" ".join(toks))

    # ---------------- suy luận ----------------
    def movie_probability(self, text: str) -> float:
        if self.model is None:
            return 0.5
        return float(self.model.predict_proba([self._prep(text)])[0][1])

    def predict(self, message: str, nlp_info: dict) -> Dict[str, object]:
        raw = (message or "").strip()
        toks = tokenize(raw)
        low = " ".join(toks)
        tokset = set(toks) | {strip_accents(t) for t in toks}

        has_movie_word = bool(tokset & MOVIE_WORDS)
        p_movie = self.movie_probability(raw)
        movie_related = has_movie_word or p_movie >= 0.6

        if any(kw in low or strip_accents(kw) in strip_accents(low) for kw in FORCE_RECOMMEND):
            return {"intent": "recommend_movie", "p_movie": p_movie, "reason": "người dùng bảo gợi ý luôn"}

        slots: List[str] = []
        for key in ("included_genres", "excluded_genres", "countries", "excluded_countries", "referenced_titles"):
            if nlp_info.get(key):
                slots.append(key)
        if any(re.search(p, low) for p in _ATTR_PATTERNS) or _has_proper_noun_slot(raw):
            slots.append("attribute")
        moods = bool(nlp_info.get("moods"))

        if movie_related and (slots or moods):
            return {"intent": "recommend_movie", "p_movie": p_movie, "reason": f"slot: {slots or ['moods']}"}
        if movie_related:
            return {"intent": "clarify_movie", "p_movie": p_movie, "reason": "hỏi phim nhưng chưa có ràng buộc"}
        return {"intent": "chitchat", "p_movie": p_movie, "reason": "không liên quan tới phim"}
