"""Huấn luyện mô hình cảm xúc THÍCH NGHI MIỀN PHIM cho Model 1.

Dữ liệu: UIT-VSFC train (miền giáo dục, trọng số 0.35) + kho bình luận phim tự sinh bằng giám sát yếu
(app/ml/movie_sentiment.generate_movie_corpus, trọng số 1.0). KHÔNG dùng bộ test 100 ca hay bộ holdout.
Chọn C bằng tập validation = UIT val + 20% kho phim tự sinh.

Chạy: cd backend && python scripts/train_movie_sentiment.py
"""
import json, sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import ARTIFACTS_DIR  # noqa: E402
from app.ml.movie_sentiment import LABELS, generate_movie_corpus  # noqa: E402
from app.ml.query_understanding import tokenize  # noqa: E402

DS = Path(__file__).resolve().parents[2] / "colab_finetune" / "01_model1_nlp_chatbot_qwen25" / "dataset"
LAB = {0: "NEG", 1: "NEU", 2: "POS"}
prep = lambda t: " ".join(tokenize(str(t)))


def load_uit(name):
    df = pd.read_csv(DS / f"uit_vsfc_{name}.csv")
    return [prep(t) for t in df["text"]], [LAB[int(x)] for x in df["label"]]


def main():
    Xu, yu = load_uit("train")
    Xv, yv = load_uit("val")
    movie = generate_movie_corpus(n_per_class=1500, seed=7)
    cut = int(0.8 * len(movie))
    Xm, ym = [prep(t) for t, _ in movie[:cut]], [l for _, l in movie[:cut]]
    Xmv, ymv = [prep(t) for t, _ in movie[cut:]], [l for _, l in movie[cut:]]

    X = Xu + Xm
    y = yu + ym
    w = np.array([0.35] * len(Xu) + [1.0] * len(Xm))
    best = None
    for C in (1.0, 3.0, 8.0):
        pipe = Pipeline([
            ("feats", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_features=60000)),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=3, max_features=80000)),
            ])),
            ("clf", LogisticRegression(C=C, max_iter=3000, class_weight="balanced")),
        ])
        pipe.fit(X, y, clf__sample_weight=w)
        f_u = f1_score(yv, pipe.predict(Xv), average="macro")
        f_m = f1_score(ymv, pipe.predict(Xmv), average="macro")
        score = 0.5 * f_u + 0.5 * f_m
        print(f"C={C}: macro-F1 UIT val={f_u:.4f} | phim tự sinh val={f_m:.4f}")
        if best is None or score > best[0]:
            best = (score, C, pipe, f_u, f_m)
    _, C, pipe, f_u, f_m = best
    assert list(pipe.classes_) == LABELS
    joblib.dump({"pipeline": pipe, "model_name": f"TF-IDF + LogReg thích nghi miền phim (C={C})",
                 "labels": LABELS, "train": {"uit": len(Xu), "movie_weak": len(Xm)}}, ARTIFACTS_DIR / "vi_sentiment_movie.joblib", compress=3)
    Xt, yt = load_uit("test")
    meta = {"C": C, "val_macro_f1_uit": round(f_u, 4), "val_macro_f1_movie_weak": round(f_m, 4),
            "test_acc_uit": round(accuracy_score(yt, pipe.predict(Xt)), 4), "n_uit_train": len(Xu), "n_movie_weak_train": len(Xm)}
    (ARTIFACTS_DIR / "vi_sentiment_movie_metrics.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
