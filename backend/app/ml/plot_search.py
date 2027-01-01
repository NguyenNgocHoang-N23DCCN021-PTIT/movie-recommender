"""Tìm phim theo nội dung người dùng tả, và quyết định kho có phim đó hay không.

Có mô hình BGE-M3 (BAAI, giấy phép MIT, ONNX 8 bit, cài bằng scripts/install_plot_model.py) thì so theo nghĩa, câu Anh tìm được
tóm tắt tiếng Việt. Không có file thì so theo chữ bằng TF-IDF: vẫn chạy nhưng bỏ lỡ nhiều hơn và không so được câu tiếng Anh.
Mô hình chỉ so độ giống giữa câu hỏi và phim trong database, không sinh ra chữ nào nên không thể thêm thông tin từ bên ngoài.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from app.config import ARTIFACTS_DIR
from app.ml import trace
from app.ml.model_choice import chosen
from app.ml.query_understanding import has_diacritics, strip_accents, tokenize
from app.security import verify_artifact

MODEL_FILE = "plot_encoder.onnx"
TOKENIZER_FILE = "plot_encoder_tokenizer.json"
MAX_TOKENS = 256
LEXICAL_WEIGHT = 0.3  # so theo chữ giúp thêm khi câu có tên riêng, địa danh
# Phim chỉ được coi là khớp khi điểm cộng khoảng cách với phim đứng thứ hai vượt ngưỡng.
# Chọn trên tập dev với kho 60 phim (scripts/eval_ask_back.py --split dev); kho lớn lên nhiều thì phải chọn lại.
MIN_MEANING_SCORE = 0.58
MIN_LEXICAL_SCORE = 0.145
# Từ mức này và mọi chi tiết đều gần thì mới nói là khớp, còn lại nói 'mình nghĩ bạn đang tả phim này'. Thử 149 câu tả phim kho không có:
# 23 câu bị nhận nhầm sang phim khác, không câu nào được nói chắc (điểm cao nhất 0,743, hoặc cao hơn nhưng trượt một chi tiết)
SURE_MEANING_SCORE = 0.75
# Tả nhiều chi tiết cách nhau bằng dấu phẩy thì chi tiết nào xét riêng cũng phải xếp phim đó trong nhóm đầu: 'con tàu đâm vào tảng băng,
# chàng họa sĩ nghèo yêu tiểu thư' có cặp đôi trên tàu giống Before Sunrise nhưng tảng băng thì không.
# Cả câu rất gần mà một chi tiết trượt ('hai ảo thuật gia thành kẻ thù, tìm cách phá nhau': vế sau quá chung chung) thì vẫn đưa phim, chỉ không nói chắc
MAX_DETAIL_RANK = 5
MIN_DETAIL_LENGTH = 3


class PlotEncoder:
    def __init__(self, session, tokenizer):
        self.session, self.tokenizer = session, tokenizer
        self.inputs = {i.name for i in session.get_inputs()}

    def encode(self, text: str) -> np.ndarray:
        ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        hidden = self.session.run(None, {k: v for k, v in feed.items() if k in self.inputs})[0]
        vector = hidden[0, 0]  # BGE-M3 dùng vector của token đầu câu
        return vector / np.linalg.norm(vector)


def load_plot_encoder(folder=ARTIFACTS_DIR) -> Optional[PlotEncoder]:
    paths = [folder / f for f in (MODEL_FILE, TOKENIZER_FILE)]
    if not all(p.exists() for p in paths):
        return None
    try:
        for p in paths:
            verify_artifact(p)
        import onnxruntime as ort
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(paths[1]))
        tokenizer.no_padding()
        tokenizer.enable_truncation(MAX_TOKENS)
        return PlotEncoder(ort.InferenceSession(str(paths[0]), providers=["CPUExecutionProvider"]), tokenizer)
    except Exception as e:
        print(f"[PlotSearch] Không nạp được mô hình so nghĩa, dùng TF-IDF: {e}")
        return None


class PlotSearch:
    _encoder: Optional[PlotEncoder] = None
    _encoder_loaded = False
    _vectors: Dict[str, np.ndarray] = {}  # theo nội dung phim: thêm một phim trong trang quản trị thì chỉ tính phim đó

    def __init__(self, movies: List[dict], lexical_index):
        if not PlotSearch._encoder_loaded:
            PlotSearch._encoder, PlotSearch._encoder_loaded = load_plot_encoder(), True
        self.movies, self.lexical_index = movies, lexical_index
        self.movie_vectors = None
        if self._encoder and movies:
            docs = [f"{m['title_vi']}. {m['overview_vi']}" for m in movies]
            PlotSearch._vectors = {d: self._vectors[d] if d in self._vectors else self._encoder.encode(d) for d in docs}
            self.movie_vectors = np.stack([self._vectors[d] for d in docs])

    @property
    def reads_meaning(self) -> bool:
        return self.movie_vectors is not None and chosen("plot") == "bge_m3"

    def can_read(self, language: str) -> bool:
        """TF-IDF so theo chữ nên không so được câu tiếng Anh với tóm tắt tiếng Việt: lúc đó không được kết luận là kho không có."""
        return self.reads_meaning or language == "vi"

    def find(self, text: str, allowed_ids: Optional[Set[int]] = None) -> Tuple[Optional[dict], bool]:
        """(phim gần nhất, có đủ khớp để đưa ra không)."""
        return self.match(text, allowed_ids)[:2]

    def match(self, text: str, allowed_ids: Optional[Set[int]] = None) -> Tuple[Optional[dict], bool, bool]:
        """(phim gần nhất, có đủ khớp để đưa ra không, có đủ chắc để nói là khớp không)."""
        with trace.step("plot_search", reads_meaning=self.reads_meaning) as step:
            movie, score, needed, details_fit = self._closest(text, allowed_ids)
            very_close = self.reads_meaning and score >= SURE_MEANING_SCORE
            matched = movie is not None and score >= needed and (details_fit or very_close)
            sure = matched and details_fit and (very_close or not self.reads_meaning)
            if movie:
                step.update(closest=movie["title_vi"], score=round(score, 3), needed=needed, matched=matched)
            return movie, matched, sure

    def _closest(self, text: str, allowed_ids: Optional[Set[int]]) -> Tuple[Optional[dict], float, float, bool]:
        """(phim gần nhất, điểm, điểm cần đạt, mọi chi tiết đều khớp)."""
        lexical = dict(self.lexical_index.search_by_text(text, top_k=len(self.movies)))
        scores = np.array([max(0.0, lexical.get(m["id"], 0.0)) for m in self.movies])
        if self.reads_meaning:
            scores = self.movie_vectors @ self._encoder.encode(text) + LEXICAL_WEIGHT * scores
        ranked = sorted(((float(s), i) for i, s in enumerate(scores) if allowed_ids is None or self.movies[i]["id"] in allowed_ids), reverse=True)
        if not ranked:
            return None, 0.0, 0.0, False
        best, index = ranked[0]
        if not self.reads_meaning:
            return self.movies[index], best, MIN_LEXICAL_SCORE, True
        # so với cả kho chứ không chỉ các phim đúng điều kiện: lọc còn vài phim thì phim nào cũng có vẻ vượt trội
        runner_up = max((float(s) for i, s in enumerate(scores) if i != index), default=best)
        score = best + (best - runner_up)
        return self.movies[index], score, MIN_MEANING_SCORE, score >= MIN_MEANING_SCORE and self._every_detail_fits(text, index)

    def _every_detail_fits(self, text: str, index: int) -> bool:
        details = [d for d in text.split(",") if len(d.split()) >= MIN_DETAIL_LENGTH]
        if len(details) < 2:
            return True
        scores = (self.movie_vectors @ self._encoder.encode(d.strip()) for d in details)
        return all(int((s > s[index]).sum()) < MAX_DETAIL_RANK for s in scores)

    def about(self, topic: str) -> List[dict]:
        """Phim có nhắc đúng đề tài ngắn ('cá mập') trong tên hoặc tóm tắt."""
        accented = has_diacritics(topic)
        fold = (lambda t: " ".join(tokenize(t))) if accented else (lambda t: strip_accents(" ".join(tokenize(t))))
        texts = [f" {fold(' . '.join([m['title_vi'], m['overview_vi'], m.get('title_en') or '']))} " for m in self.movies]
        exact = [m for m, text in zip(self.movies, texts) if f" {fold(topic)} " in text]
        words = fold(topic).split()
        if exact or len(words) < 3:
            return exact
        # 'du hành thời gian' và 'du hành ngược thời gian': đề tài dài thì cho phép chen chữ, miễn đủ mọi chữ
        return [m for m, text in zip(self.movies, texts) if all(f" {w} " in text for w in words)]
