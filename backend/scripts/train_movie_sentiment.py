"""Huấn luyện mô hình cảm xúc THÍCH NGHI MIỀN PHIM cho Model 1.

Dữ liệu huấn luyện:
  - ViMovieABSA (bình luận phim thật, CC BY 4.0), phần `train`      trọng số 1.0
  - data/nlp/movie_reviews_labeled.csv (nhóm tự gán nhãn)           trọng số 1.0 (--real-weight)
  - UIT-VSFC train (miền giáo dục)                                  trọng số 0.2
  - kho phim tự sinh (phủ định/tương phản; câu mô tả trung lập)     trọng số 0.2; 0.4
Lớp Trung lập hiếm nên được nhân thêm NEU_BOOST.
Chọn cấu hình bằng phần `val` của ViMovieABSA; phần `test` chỉ dùng để báo cáo, không dùng để chọn.

Chạy: cd backend && python scripts/train_movie_sentiment.py
"""
import argparse, json, sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import ARTIFACTS_DIR  # noqa: E402
from app.ml.movie_sentiment import LABELS, RULE_WEIGHT, MovieSentimentRules, combine, generate_movie_corpus  # noqa: E402
from app.ml.query_understanding import tokenize  # noqa: E402
from app.security import register_artifact  # noqa: E402

DS = Path(__file__).resolve().parents[2] / "colab_finetune" / "01_model1_nlp_chatbot_qwen25" / "dataset"
LAB = {0: "NEG", 1: "NEU", 2: "POS"}
prep = lambda t: " ".join(tokenize(str(t)))


def load_uit(name):
    df = pd.read_csv(DS / f"uit_vsfc_{name}.csv")
    return [prep(t) for t in df["text"]], [LAB[int(x)] for x in df["label"]]


ABSA = Path(__file__).resolve().parent.parent / "data" / "nlp" / "vimovieabsa_overall.csv"
REAL_DEFAULT = Path(__file__).resolve().parent.parent / "data" / "nlp" / "movie_reviews_labeled.csv"
LABEL_ALIASES = {"POS": "POS", "NEU": "NEU", "NEG": "NEG", "2": "POS", "1": "NEU", "0": "NEG",
                 "TICH_CUC": "POS", "TRUNG_TINH": "NEU", "TIEU_CUC": "NEG",
                 "POSITIVE": "POS", "NEUTRAL": "NEU", "NEGATIVE": "NEG"}


def load_real_reviews(path: Path):
    """Đọc bình luận phim thật đã gán nhãn. Bỏ dòng trống, nhãn lạ và câu trùng lặp."""
    if not path or not Path(path).exists():
        return [], []
    df = pd.read_csv(path, encoding="utf-8-sig")
    cols = {c.lower().strip(): c for c in df.columns}
    tcol = cols.get("text") or cols.get("binh_luan")
    lcol = cols.get("label") or cols.get("nhan") or cols.get("gold_nhan")
    if tcol is None or lcol is None:
        raise SystemExit(f"{path}: cần cột 'text' và 'label' (đang có: {list(df.columns)})")
    texts, labels, seen, bad = [], [], set(), 0
    for t, l in zip(df[tcol], df[lcol]):
        t = str(t).strip() if pd.notna(t) else ""
        lab = LABEL_ALIASES.get(str(l).strip().upper().replace(".0", ""))
        if not t or lab is None:
            bad += 1
            continue
        key = t.lower()
        if key in seen:
            continue
        seen.add(key)
        texts.append(t)
        labels.append(lab)
    if bad:
        print(f"[cảnh báo] bỏ {bad} dòng thiếu chữ hoặc nhãn không hợp lệ trong {path}")
    return texts, labels


NEU_BOOST = 2.5
W_UIT = W_WEAK = 0.2
W_WEAK_NEU = 0.4  # câu mô tả phim khách quan gần như vắng mặt trong bình luận thật


def load_absa(split):
    df = pd.read_csv(ABSA)
    df = df[df["split"] == split]
    return list(df["text"]), list(df["label"])


def make_pipe(C):
    return Pipeline([
        ("feats", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=2, max_features=60000, token_pattern=r"(?u)\S+")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=3, max_features=60000)),
        ])),
        ("clf", VotingClassifier([
            ("logreg", LogisticRegression(C=C, max_iter=2000)),
            ("sgd", SGDClassifier(loss="modified_huber", alpha=2e-5, max_iter=60, random_state=7)),
        ], voting="soft", n_jobs=2)),
    ])


def report(y, pred):
    return {"n": len(y), "acc": round(accuracy_score(y, pred), 4), "macro_f1": round(f1_score(y, pred, average="macro"), 4)}


def full_predict(texts, probs, rules, rule_w):
    """Dự đoán đúng như lúc phục vụ: luật mệnh đề + mô hình học máy."""
    return [combine(rules.analyze(t), p, rule_w)[0] for t, p in zip(texts, probs)]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviews", type=Path, default=REAL_DEFAULT, help="CSV bình luận phim nhóm tự gán nhãn (text,label)")
    ap.add_argument("--real-weight", type=float, default=1.0, help="trọng số mẫu cho bình luận nhóm tự gán nhãn")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    ta, ya = load_absa("train")
    tr, yr = load_real_reviews(args.reviews)
    Xu, yu = load_uit("train")
    weak = generate_movie_corpus(n_per_class=1500, seed=7)
    X = [prep(t) for t in ta + tr] + Xu + [prep(t) for t, _ in weak]
    y = ya + yr + yu + [l for _, l in weak]
    w = np.array([1.0] * len(ta) + [args.real_weight] * len(tr) + [W_UIT] * len(Xu) + [W_WEAK if l != "NEU" else W_WEAK_NEU for _, l in weak])
    w *= np.array([NEU_BOOST if l == "NEU" else 1.0 for l in y])

    tv, yv = load_absa("val")
    best = None
    for C in (2.0, 6.0):
        pipe = make_pipe(C).fit(X, y, clf__sample_weight=w)
        r = report(yv, pipe.predict([prep(t) for t in tv]))
        print(f"C={C}: bình luận phim thật (val) {r}")
        if best is None or r["macro_f1"] > best[0]:
            best = (r["macro_f1"], C, pipe, r)
    _, C, pipe, val_ml = best
    assert list(pipe.classes_) == LABELS

    rules = MovieSentimentRules()
    probs = pipe.predict_proba([prep(t) for t in tv])
    print("Trọng số luật (val, macro-F1):", {rw: report(yv, full_predict(tv, probs, rules, rw))["macro_f1"]
                                              for rw in (0.0, 0.2, 0.3, 0.4, 0.6)}, "| đang dùng", RULE_WEIGHT)
    tt, yt = load_absa("test")
    pt = pipe.predict_proba([prep(t) for t in tt])
    Xut, yut = load_uit("test")
    meta = {
        "C": C, "rule_weight": RULE_WEIGHT,
        "n_train": {"vimovieabsa": len(ta), "hand_labeled": len(tr), "uit_vsfc": len(Xu), "generated": len(weak)},
        "val_real_reviews_ml_only": val_ml,
        "val_real_reviews_full": report(yv, full_predict(tv, probs, rules, RULE_WEIGHT)),
        "test_real_reviews_ml_only": report(yt, pipe.predict([prep(t) for t in tt])),
        "test_real_reviews_full": report(yt, full_predict(tt, pt, rules, RULE_WEIGHT)),
        "test_uit_ml_only": report(yut, pipe.predict(Xut)),
    }
    joblib.dump({"pipeline": pipe, "model_name": f"TF-IDF + LogReg & SGD, bình luận phim thật (C={C})",
                 "labels": LABELS, "train": meta["n_train"]}, ARTIFACTS_DIR / "vi_sentiment_movie.joblib", compress=3)
    register_artifact(ARTIFACTS_DIR / "vi_sentiment_movie.joblib")
    (ARTIFACTS_DIR / "vi_sentiment_movie_metrics.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
