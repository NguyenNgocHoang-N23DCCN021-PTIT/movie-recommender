"""Bộ cảm xúc Việt + Anh huấn luyện trên Colab (XLM-RoBERTa, ONNX 8 bit), tùy chọn.

Chỉ chạy khi đã cài bằng scripts/install_bilingual_sentiment.py. Không có file, thiếu thư viện hoặc file không khớp
SHA-256 thì trả None và web tiếp tục dùng bộ TF-IDF.
"""

from __future__ import annotations

import json
from typing import Dict, Optional

from app.config import ARTIFACTS_DIR
from app.security import verify_artifact

MODEL_FILE = "sentiment_bilingual.onnx"
TOKENIZER_FILE = "sentiment_bilingual_tokenizer.json"
METRICS_FILE = "sentiment_bilingual_metrics.json"


class TransformerSentiment:
    def __init__(self, session, tokenizer, labels):
        self.session, self.tokenizer, self.labels = session, tokenizer, labels
        self.name = "XLM-RoBERTa Việt + Anh (ViMovieABSA, SST-5)"

    def predict_proba(self, text: str) -> Dict[str, float]:
        import numpy as np

        ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
        logits = self.session.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0]
        p = np.exp(logits - logits.max())
        return {lab: float(x) for lab, x in zip(self.labels, p / p.sum())}


def load_transformer_sentiment(folder=ARTIFACTS_DIR) -> Optional[TransformerSentiment]:
    paths = [folder / f for f in (MODEL_FILE, TOKENIZER_FILE, METRICS_FILE)]
    if not all(p.exists() for p in paths):
        return None
    try:
        for p in paths:
            verify_artifact(p)
        import onnxruntime as ort
        from tokenizers import Tokenizer

        meta = json.loads(paths[2].read_text(encoding="utf-8"))
        tokenizer = Tokenizer.from_file(str(paths[1]))
        tokenizer.no_padding()
        tokenizer.enable_truncation(int(meta["max_length"]))
        session = ort.InferenceSession(str(paths[0]), providers=["CPUExecutionProvider"])
        return TransformerSentiment(session, tokenizer, meta["labels"])
    except Exception as e:
        print(f"[TransformerSentiment] Không nạp được, dùng bộ TF-IDF: {e}")
        return None
