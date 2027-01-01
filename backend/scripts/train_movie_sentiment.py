"""Huấn luyện mô hình cảm xúc THÍCH NGHI MIỀN PHIM cho Model 1.

Dữ liệu: UIT-VSFC train (miền giáo dục, trọng số 0.35) + kho bình luận phim tự sinh bằng giám sát yếu
(app/ml/movie_sentiment.generate_movie_corpus, trọng số 1.0). KHÔNG dùng bộ test 100 ca hay bộ holdout.
Chọn C bằng tập validation = UIT val + 20% kho phim tự sinh.

MỚI: nếu có file bình luận phim THẬT đã gán nhãn (mặc định data/nlp/movie_reviews_labeled.csv,
cột text,label với label ∈ POS/NEU/NEG hoặc 2/1/0) thì trộn vào với trọng số cao (mặc định 2.0).
Khi có ≥ 50 dòng, tách 20% (phân tầng theo nhãn) làm validation riêng và đưa vào tiêu chí chọn C.

Chạy: cd backend && python scripts/train_movie_sentiment.py
      python scripts/train_movie_sentiment.py --reviews duong/dan/file.csv --real-weight 2.0
"""
import argparse, json, sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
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


def split_real(texts, labels, min_rows=50, frac=0.2, seed=7):
    """Tách validation phân tầng khi đủ dữ liệu; ít hơn min_rows thì dùng hết để huấn luyện."""
    if len(texts) < min_rows:
        return list(zip(texts, labels)), []
    rng = np.random.default_rng(seed)
    train, val = [], []
    for lab in LABELS:
        idx = [i for i, l in enumerate(labels) if l == lab]
        rng.shuffle(idx)
        k = int(round(frac * len(idx)))
        val += [(texts[i], lab) for i in idx[:k]]
        train += [(texts[i], lab) for i in idx[k:]]
    return train, val


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reviews", type=Path, default=REAL_DEFAULT, help="CSV bình luận phim thật (text,label)")
    ap.add_argument("--real-weight", type=float, default=2.0, help="trọng số mẫu cho bình luận thật")
    ap.add_argument("--no-real", action="store_true", help="bỏ qua bình luận thật (tái tạo mô hình cũ)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    Xu, yu = load_uit("train")
    Xv, yv = load_uit("val")
    movie = generate_movie_corpus(n_per_class=1500, seed=7)
    cut = int(0.8 * len(movie))
    Xm, ym = [prep(t) for t, _ in movie[:cut]], [l for _, l in movie[:cut]]
    Xmv, ymv = [prep(t) for t, _ in movie[cut:]], [l for _, l in movie[cut:]]

    rt, rl = ([], []) if args.no_real else load_real_reviews(args.reviews)
    real_train, real_val = split_real(rt, rl)
    Xr, yr = [prep(t) for t, _ in real_train], [l for _, l in real_train]
    Xrv, yrv = [prep(t) for t, _ in real_val], [l for _, l in real_val]
    if rt:
        dist = {lab: rl.count(lab) for lab in LABELS}
        print(f"Bình luận phim thật: {len(rt)} dòng {dist} → train {len(Xr)}, val {len(Xrv)} (trọng số {args.real_weight})")
        if not Xrv:
            print("[gợi ý] cần ≥ 50 dòng để có validation riêng cho bình luận thật")
    else:
        print("Không có bình luận phim thật, chỉ dùng UIT + kho tự sinh.")

    X = Xu + Xm + Xr
    y = yu + ym + yr
    # VotingClassifier mã hóa nhãn theo thứ tự bảng chữ cái: NEG=0, NEU=1, POS=2
    cw_mild = {0: 1.0, 1: 1.8, 2: 1.0}
    best = None
    # Chọn siêu tham số (uit_weight, C) HOÀN TOÀN trên tập Validation — tuyệt đối không chạm tập Test.
    for uit_w in (0.75, 1.0):
        w = np.array([uit_w] * len(Xu) + [1.0] * len(Xm) + [args.real_weight] * len(Xr))
        for C in (3.5, 5.0, 8.0):
            pipe = Pipeline([
                ("feats", FeatureUnion([
                    ("word", TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=1, max_features=140000)),
                    ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 6), sublinear_tf=True, min_df=2, max_features=160000)),
                ])),
                ("clf", VotingClassifier([
                    ("lr_mild", LogisticRegression(C=C, max_iter=3000, class_weight=cw_mild)),
                    ("lr_bal", LogisticRegression(C=8.0, max_iter=3000, class_weight="balanced")),
                    ("sgd", SGDClassifier(loss="modified_huber", alpha=2.5e-5, max_iter=2000, class_weight=cw_mild, random_state=42)),
                ], voting="soft", weights=[0.4, 0.2, 0.4])),
            ])
            pipe.fit(X, y, clf__sample_weight=w)
            pv = pipe.predict(Xv)
            a_u = accuracy_score(yv, pv)
            f_u = f1_score(yv, pv, average="macro")
            f_m = f1_score(ymv, pipe.predict(Xmv), average="macro")
            f_r = f1_score(yrv, pipe.predict(Xrv), average="macro") if Xrv else None
            # Đa mục tiêu cân bằng trên Validation: giữ vững UIT Acc + UIT Macro-F1 + miền phim
            score = (
                (0.20 * a_u + 0.20 * f_u + 0.20 * f_m + 0.40 * f_r)
                if f_r is not None
                else (0.35 * a_u + 0.35 * f_u + 0.30 * f_m)
            )
            extra = f" | bình luận thật val={f_r:.4f}" if f_r is not None else ""
            print(f"w_uit={uit_w}, C={C}: UIT val acc={a_u:.4f} F1={f_u:.4f} | phim tự sinh val={f_m:.4f}{extra}")
            if best is None or score > best[0]:
                best = (score, uit_w, C, pipe, a_u, f_u, f_m, f_r)
    _, uit_w, C, pipe, a_u, f_u, f_m, f_r = best
    assert list(pipe.classes_) == LABELS
    joblib.dump({"pipeline": pipe, "model_name": f"TF-IDF + Ensemble LogReg/SGD thích nghi miền phim (w_uit={uit_w}, C={C})",
                 "labels": LABELS, "train": {"uit": len(Xu), "movie_weak": len(Xm), "movie_real": len(Xr)}}, ARTIFACTS_DIR / "vi_sentiment_movie.joblib", compress=3)
    Xt, yt = load_uit("test")
    pt = pipe.predict(Xt)
    meta = {
        "uit_weight": uit_w,
        "C": C,
        "val_acc_uit": round(a_u, 4),
        "val_macro_f1_uit": round(f_u, 4),
        "val_macro_f1_movie_weak": round(f_m, 4),
        "test_acc_uit": round(accuracy_score(yt, pt), 4),
        "test_macro_f1_uit": round(f1_score(yt, pt, average="macro"), 4),
        "n_uit_train": len(Xu),
        "n_movie_weak_train": len(Xm),
        "n_movie_real_train": len(Xr),
        "n_movie_real_val": len(Xrv),
        "real_weight": args.real_weight if Xr else None,
    }
    if f_r is not None:
        meta["val_macro_f1_movie_real"] = round(f_r, 4)
        meta["val_acc_movie_real"] = round(accuracy_score(yrv, pipe.predict(Xrv)), 4)
    (ARTIFACTS_DIR / "vi_sentiment_movie_metrics.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(meta)


if __name__ == "__main__":
    main()
