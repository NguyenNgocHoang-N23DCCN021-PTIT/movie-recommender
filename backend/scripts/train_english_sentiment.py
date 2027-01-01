"""Huấn luyện bộ cảm xúc TIẾNG ANH của Model 1 từ Stanford Sentiment Treebank (SST-5).

Socher et al., "Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank", EMNLP 2013.
5 mức gộp còn 3: 0-1 -> NEG, 2 -> NEU, 3-4 -> POS. Chọn C trên 10% tách từ train; tập test chỉ để báo cáo.

Tải dữ liệu (không commit vào repo):
  https://huggingface.co/datasets/SetFit/sst5/resolve/main/train.jsonl và test.jsonl
Chạy: cd backend && python scripts/train_english_sentiment.py <thư mục chứa train.jsonl, test.jsonl>
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import ARTIFACTS_DIR  # noqa: E402
from app.ml.query_understanding import tokenize  # noqa: E402
from app.security import register_artifact  # noqa: E402

LAB = {0: "NEG", 1: "NEG", 2: "NEU", 3: "POS", 4: "POS"}


def load(path):
    df = pd.read_json(path, lines=True)
    # SST tách sẵn "do n't", ghép lại cho giống câu người dùng gõ
    text = df["text"].str.replace(r"\s+(n't|'\w+)", r"\1", regex=True)
    return [" ".join(tokenize(t)) for t in text], list(df["label"].map(LAB))


def pipe(C):
    return Pipeline([
        ("feats", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2, token_pattern=r"(?u)\S+")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=3, max_features=40000)),
        ])),
        ("clf", LogisticRegression(C=C, max_iter=1000, class_weight="balanced")),
    ])


def rep(y, p):
    return {"n": len(y), "acc": round(accuracy_score(y, p), 4), "macro_f1": round(f1_score(y, p, average="macro"), 4)}


def main(src):
    X, y = load(Path(src) / "train.jsonl")
    Xt, yt = load(Path(src) / "test.jsonl")
    seen = set(Xt)
    X, y = zip(*[(a, b) for a, b in dict(zip(X, y)).items() if a not in seen])
    A, V, ya, yv = train_test_split(X, y, test_size=0.1, random_state=7, stratify=y)
    val = {C: rep(yv, pipe(C).fit(A, ya).predict(V)) for C in (0.5, 1.0, 3.0)}
    C = max(val, key=lambda c: val[c]["macro_f1"])
    m = pipe(C).fit(X, y)
    meta = {"dataset": "SST-5 (Socher et al., EMNLP 2013)", "C": C, "n_train": len(X), "val": val[C], "test": rep(yt, m.predict(Xt))}
    joblib.dump({"pipeline": m, "model_name": f"English TF-IDF + LogReg, SST-5 (C={C})"}, ARTIFACTS_DIR / "en_sentiment_movie.joblib", compress=3)
    register_artifact(ARTIFACTS_DIR / "en_sentiment_movie.joblib")
    (ARTIFACTS_DIR / "en_sentiment_movie_metrics.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
