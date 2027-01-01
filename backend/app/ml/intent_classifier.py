"""
Model 1 · Phân loại ý định hội thoại v2 (chitchat / clarify_movie / recommend_movie).

Bản cũ: chỉ cần parser bắt được 1 tâm trạng ('vui', 'cười', 'yêu') là ép sang gợi ý phim
-> 'haha bạn vui tính ghê' bị gợi ý phim; 'phim của Tom Cruise' bị hỏi lại. Sai 31%.

Bản mới tách 2 câu hỏi (C1 - Nhận dạng và phân loại; C4 - Phân loại văn bản):
1. "Tin nhắn có liên quan tới phim không?"  -> bộ phân loại học máy TF-IDF (âm tiết + ký tự)
   + tổ hợp Logistic Regression & Calibrated LinearSVC, huấn luyện trên data/nlp/intent_train.csv,
   intent_train_extra.csv (câu bẫy từ ghép, có tiếng Anh) và mẫu SFT của repo; kết hợp từ khóa miền phim.
   Từ mạnh ('phim', 'movie') đủ kết luận; từ yếu ('xem', 'coi', 'watch') phải được mô hình đồng ý
   vì chúng cũng xuất hiện ngoài miền ('xem giúp mình thời tiết').
2. "Người dùng đã cho đủ RÀNG BUỘC (slot) để gợi ý chưa?" -> slot filling dựa trên kết quả
   parser v2 (thể loại, quốc gia, phủ định, tên phim, tâm trạng) + các slot thuộc tính
   (giống phim X, của/có <Tên riêng>, thời lượng, điểm số, giải thưởng, đạo diễn/diễn viên).
   Có slot -> recommend_movie; liên quan phim mà chưa có slot -> clarify_movie; còn lại -> chitchat.
"""

from __future__ import annotations

import csv
import json
import re
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.ml.model_choice import chosen
from app.ml.query_understanding import (
    COUNTRY_LEXICON, EN_COUNTRY_LEXICON, EN_GENRE_LEXICON, GENRE_LEXICON, has_diacritics, strip_accents, tidy_input, tokenize,
)

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "nlp"
EXTRA_CSV = DATA_DIR / "intent_train_extra.csv"
SFT_PATH = (
    Path(__file__).resolve().parents[3]
    / "colab_finetune" / "01_model1_nlp_chatbot_qwen25" / "dataset" / "model1_multitask_train.jsonl"
)

FORCE_RECOMMEND = [
    "gợi ý luôn", "chọn luôn", "tùy bạn", "tuỳ bạn", "theo gu", "theo sở thích", "theo lịch sử", "khỏi hỏi",
    "đưa luôn", "chọn đại", "cứ gợi ý", "tự chọn", "chọn giùm", "chọn giúp", "bạn chọn", "bạn quyết",
]
FORCE_RECOMMEND_EN = [
    "you choose", "you pick", "you decide", "pick one for me", "just pick", "choose for me", "surprise me",
    "up to you", "based on my taste", "just recommend",
]
# 'gợi ý đại đi', 'phim nào cũng được', 'recommend me something': để chatbot tự chọn, không cần hỏi thêm.
# Sau 'đại' phải là chữ khép ý, nếu không 'tìm phim đại chiến', 'phim đại dương' sẽ bị hiểu nhầm
_ANY_FILM = re.compile(
    r"(?<!\w)(?:gợi ý|đề xuất|giới thiệu|chọn|cho|kiếm|tìm|quăng|đưa|bốc|lấy|mở|xin)(?: \w+){0,3}? đại(?= (?:một|1|vài|mấy|phim|bộ|cái|cho|giùm|dùm|giúp|đi|nha|nhé|luôn)(?!\w)| ?[,.!?;]| ?$)"
    r"|(?<!\w)(?:nào|gì) cũng (?:được|đc|ok|oke|okay|xem|coi)(?!\w)|(?<!\w)(?:phim|bộ) (?:bất kỳ|bất kì|ngẫu nhiên)(?!\w)|(?<!\w)(?:random|ngẫu nhiên) (?:một|1|vài|phim|bộ|cho|đi)(?!\w)"
    r"|(?<!\w)(?:suggest|recommend|give|show|find|pick|play)(?: me| us)? (?:anything|something|whatever|any (?:movie|film|one)|(?:a )?random (?:movie|film|one))(?= ?[,.!?;]| ?$| (?:please|pls|tonight|now|for (?:me|us|tonight))(?!\w))"
    r"|(?<!\w)any(?:thing| movie| film) (?:is fine|is ok|is okay|works|will do|goes)(?!\w)")


def without_any_film_words(low: str) -> str:
    """Bỏ cụm 'gợi ý đại', 'phim nào cũng được' khỏi câu đã viết thường; câu không có cụm nào thì trả nguyên."""
    return _ANY_FILM.sub(" ", low)


MOVIE_WORDS = {
    "phim", "film", "films", "movie", "movies", "netflix", "rạp", "series", "anime", "kdrama", "cdrama", "trailer",
}
WEAK_MOVIE_WORDS = {"xem", "coi", "watch", "recommend", "suggest", "something"}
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
    # tiếng Anh
    r"(?<!\w)(similar to|movies? like|films? like|something like|directed by|starring|about)\s+\w+",
    r"(?<!\w)(under|over|less than|at least)\s*\d+\s*(minutes?|mins?|hours?)(?!\w)",
    r"(?<!\w)(award[- ]winning|oscars?|for (my )?(kids|children|family))(?!\w)",
]


# Từ không mô tả nội dung phim; bỏ hết chúng đi mà vẫn còn từ 3 âm tiết trở lên thì người dùng đang TẢ phim
NOT_CONTENT_WORDS = (
    "phim film movie xem coi gì nào có không ko k hay mới nhất cái bộ mấy một những các là thì mà rồi á à ạ ơi nha nhé nhỉ vậy ta "
    "đi với cho mình tôi em bạn tớ tui mi ta bây giờ nay hôm qua bữa tối đêm trưa sáng chiều tuần cuối này đó kia ấy nói tên "
    "gợi ý giới thiệu tìm kiếm giúp giùm muốn cần được chán quá buồn vui rảnh ngủ nghỉ thích đang lúc ai biết sao nữa thôi cũng "
    "ngon đáng thú vị ổn được lắm thật rất trên dưới ở nhà mạng rạp chiếu netflix gu hợp nên chọn đại nhiều ít vài đây hả hen vợ chồng đứa hai"
)
_NOT_CONTENT = set(strip_accents(NOT_CONTENT_WORDS).split())


_KIND_PHRASES = sorted({p.lower() for lexicon in (GENRE_LEXICON, COUNTRY_LEXICON, EN_GENRE_LEXICON, EN_COUNTRY_LEXICON) for words in (*lexicon.values(), lexicon) for p in words}, key=len, reverse=True)
_KIND = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, _KIND_PHRASES)) + r")(?!\w)")
_LINKING_WORDS = set(
    "của nhưng mà không ko đừng có phải và với hay hoặc trừ ngoại tránh né bỏ khỏi loại thuần nghiêm túc sâu lắng đời thường pha chút yếu tố kiểu thể nước một nha nhé đi giùm giúp mình thôi nào "
    "a an the but no not without except from in of with and or any skip isn't aren't don't is are that some please good something realistic serious pure t isn aren n't".split())


def only_names_a_kind(low: str) -> bool:
    """'hoạt hình Mỹ', 'sci-fi with no action': cả câu chỉ gồm tên thể loại, tên nước và từ nối, trên trang phim thì đó là xin phim."""
    rest = _KIND.sub(" ", low)
    return rest != low and all(t in _LINKING_WORDS for t in re.findall(r"[\w']+", rest))


def _describes_plot(raw: str) -> bool:
    toks = [strip_accents(t) for t in tokenize(raw) if re.match(r"\w", t)]
    # 'ăn cơm xong muốn coi phim': câu dừng ở chữ 'phim' thì phần trước là hoàn cảnh, không phải nội dung phim
    return "phim" in toks[:-1] and len({t for t in toks if t not in _NOT_CONTENT and len(t) > 1}) >= 3


def has_proper_noun_slot(raw: str) -> bool:
    """'phim của Tom Cruise', 'phim có Leonardo DiCaprio' -> có tên riêng (viết hoa) sau từ nối."""
    return bool(re.search(r"(?:của|có|do|với|cùng|by|with|starring)\s+[A-ZÀ-Ỹ][\wÀ-ỹ'-]+", raw))


class IntentClassifier:
    def __init__(self, train_csv: Optional[Path] = None):
        self.train_csv = train_csv or (DATA_DIR / "intent_train.csv")
        self.models: Dict[str, object] = {}  # theo tên bộ phân loại, bộ nào được chọn mới train
        self._fit_lock = threading.Lock()
        self.n_train = 0
        try:
            self.model_for("combined")
        except Exception as exc:  # pragma: no cover - an toàn khi thiếu sklearn/dữ liệu
            print(f"[IntentClassifier] Chạy chế độ luật (không có ML): {exc}")

    # ---------------- dữ liệu ----------------
    def _load_rows(self) -> List[Tuple[str, str]]:
        rows: List[Tuple[str, str]] = []
        for path in (self.train_csv, EXTRA_CSV):
            if path.exists():
                with open(path, encoding="utf-8") as f:
                    rows += [(r["text"], r["label"]) for r in csv.DictReader(f)]
        if SFT_PATH.exists():
            for line in open(SFT_PATH, encoding="utf-8"):
                d = json.loads(line)
                task = {"clarify_vague_query": "clarify_movie", "chitchat": "chitchat"}.get(d.get("task"))
                if task:
                    u = [m["content"] for m in d["messages"] if m["role"] == "user"][-1]
                    rows.append((u.strip(), task))
        return list(dict.fromkeys(rows))

    @property
    def model(self):
        return self.model_for("combined")

    def model_for(self, name: str):
        """Bộ phân loại đã train, None khi thiếu dữ liệu. Train trên vài trăm câu nên chỉ mất chưa tới một giây."""
        with self._fit_lock:
            if name not in self.models:
                self.models[name] = self._fit(name)
            return self.models[name]

    @staticmethod
    def _algorithm(name: str):
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.ensemble import RandomForestClassifier, VotingClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.naive_bayes import MultinomialNB
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.svm import LinearSVC

        def logreg():
            return LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced")

        def linear_svc():
            return CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"), cv=3)

        builders = {
            "combined": lambda: VotingClassifier([("logreg", logreg()), ("svc", linear_svc())], voting="soft"),
            "logreg": logreg,
            "linear_svc": linear_svc,
            "random_forest": lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=7),
            "naive_bayes": lambda: MultinomialNB(),
            "knn": lambda: KNeighborsClassifier(n_neighbors=5, metric="cosine"),
        }
        return builders[name]()

    def _fit(self, name: str):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import FeatureUnion, Pipeline

        rows = self._load_rows()
        X = [self._prep(t) for t, _ in rows]
        y = [0 if lab == "chitchat" else 1 for _, lab in rows]  # 1 = liên quan tới phim
        if len(set(y)) < 2:
            return None
        model = Pipeline([
            ("feats", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)),
            ])),
            ("clf", self._algorithm(name)),
        ])
        model.fit(X, y)
        self.n_train = len(rows)
        return model

    @staticmethod
    def _prep(text: str) -> str:
        toks = tokenize(text)
        return " ".join(toks) + " | " + strip_accents(" ".join(toks))

    def example_texts(self) -> List[str]:
        return [*(text for text, _ in self._load_rows()), *FORCE_RECOMMEND, *FORCE_RECOMMEND_EN]

    # ---------------- suy luận ----------------
    def movie_probability(self, text: str) -> float:
        model = self.model_for(chosen("understanding"))
        if model is None:
            return 0.5
        return float(model.predict_proba([self._prep(text)])[0][1])

    def predict(self, message: str, nlp_info: dict) -> Dict[str, object]:
        raw = tidy_input(message).strip()
        toks = tokenize(raw)
        low = " ".join(toks)
        tokset = set(toks) | {strip_accents(t) for t in toks}

        has_movie_word = bool(tokset & MOVIE_WORDS)
        p_movie = self.movie_probability(raw)
        weak = bool(tokset & WEAK_MOVIE_WORDS)
        movie_related = has_movie_word or p_movie >= (0.5 if weak else 0.6)

        noacc = not has_diacritics(low)
        if any(kw in low or (noacc and strip_accents(kw) in low) for kw in FORCE_RECOMMEND) or any(
            re.search(rf"(?<!\w){kw}(?!\w)", low) for kw in FORCE_RECOMMEND_EN
        ) or without_any_film_words(low) != low:
            return {"intent": "recommend_movie", "p_movie": p_movie, "reason": "người dùng bảo gợi ý luôn"}

        slots: List[str] = []
        for key in ("included_genres", "excluded_genres", "countries", "excluded_countries", "referenced_titles", "unwanted_moods"):
            if nlp_info.get(key):
                slots.append(key)
        if any(re.search(p, low) for p in _ATTR_PATTERNS) or has_proper_noun_slot(raw):
            slots.append("attribute")
        if _describes_plot(raw):
            slots.append("plot")
        moods = bool(nlp_info.get("moods"))

        # 'mình thích kinh dị lắm', 'my boyfriend loves action but I hate it, pick something for me': không có chữ 'phim'
        # nhưng nói rõ thích hay ghét thể loại nào thì vẫn là đang chọn phim
        # ('gia đình' không tính vì 'I love my family' không phải nói về phim)
        if set((nlp_info.get("included_genres") or []) + (nlp_info.get("excluded_genres") or [])) - {"Gia đình"} and re.search(
            r"(?<!\w)(thích|mê|ghiền|ghét|sợ|chán|ngán|ngấy|xem|coi|mood for|give me|loves?|likes?|hates?|watch|pick|tired|anything|something|suggest|recom+end)(?!\w)", low
        ):
            movie_related = True
        if (nlp_info.get("included_genres") or nlp_info.get("excluded_genres")) and nlp_info.get("included_genres") != ["Gia đình"] and only_names_a_kind(low):
            movie_related = True
        # 'không kinh dị, không hình sự, còn lại tùy': chỉ nêu điều muốn tránh cũng là đang chọn phim
        if len(nlp_info.get("excluded_genres") or []) >= 2:
            movie_related = True
        # 'that one with the dream inside a dream': tả một phim mà không gọi là 'movie'
        if re.search(r"^(the|that) (one|movie|film) (with|where|about|in which)(?!\w)", low):
            return {"intent": "recommend_movie", "p_movie": p_movie, "reason": "tả nội dung phim"}
        # 'xem với ông bà, nhẹ nhàng thôi': từ yếu nhưng đi kèm tâm trạng
        if weak and moods and p_movie >= 0.35:
            movie_related = True
        # 'buồn quá, cần gì đó chữa lành': xin một thứ theo tâm trạng, trên trang phim thì đó là phim
        if moods and re.search(r"(?<!\w)(cần|muốn|tìm|kiếm|có) (cái |thứ )?gì(?!\w)|(?<!\w)(need|want|find me) something(?!\w)", low):
            movie_related = True
        if movie_related and (slots or moods):
            return {"intent": "recommend_movie", "p_movie": p_movie, "reason": f"slot: {slots or ['moods']}"}
        if movie_related:
            return {"intent": "clarify_movie", "p_movie": p_movie, "reason": "hỏi phim nhưng chưa có ràng buộc"}
        return {"intent": "chitchat", "p_movie": p_movie, "reason": "không liên quan tới phim"}
