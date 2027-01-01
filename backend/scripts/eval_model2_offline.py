"""Đánh giá Model 2 OFFLINE trên bộ dữ liệu lớn hơn bộ seed 60 phim (chạy được trên Colab CPU).

So sánh 4 mô hình trên cùng một cách chia:
  - MostPop (mốc tham chiếu)
  - LightGCN (mô hình cũ)
  - EASE^R
  - Model 2 mới: ứng viên (EASE ∪ LightGCN) → GBDT re-ranker (tự chọn GBDT/EASE bằng champion–challenger nội bộ)

Nguồn dữ liệu:
  --source colab      : colab_finetune/02_model2_recsys_multibehavior_lightgcn/dataset (999 phim, 613 user,
                        đã chia sẵn train/test; không có thời gian thật)
  --source movielens  : MovieLens ml-latest-small (file ratings.csv có timestamp) → chia THEO THỜI GIAN
                        cho từng user: 20% đánh giá mới nhất làm test (học quá khứ, đoán tương lai).
                        Tải: https://files.grouplens.org/datasets/movielens/ml-latest-small.zip

Re-ranker học bằng stacking CHỈ trên phần train (tách tiếp theo thứ tự thời gian), không chạm tập test.

Chạy: cd backend
      python scripts/eval_model2_offline.py --source colab
      python scripts/eval_model2_offline.py --source movielens --ml-dir data/external/ml-latest-small --max-items 2500
"""
import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))
from app.ml.collaborative import EASERecommender, LightGCNRecommender  # noqa: E402
from app.ml.learned_ranker import make_context_factory, train_reranker_with_stacking  # noqa: E402

COLAB_DS = BACKEND.parent / "colab_finetune" / "02_model2_recsys_multibehavior_lightgcn" / "dataset"
LIKE = 4.0
K = 10


class NoSemantic:
    """Bộ dữ liệu offline không có mô tả phim → tắt đặc trưng ngữ nghĩa (chỉ đánh giá phần cộng tác)."""

    def content_scores_from_profile(self, *a, **k):
        return {}


def load_colab():
    tr = pd.read_csv(COLAB_DS / "ratings_train.csv")
    te = pd.read_csv(COLAB_DS / "ratings_test.csv")
    to_list = lambda df: list(zip(df.user_id.astype(int), df.movie_id.astype(int), df.rating.astype(float)))
    return to_list(tr), to_list(te), "colab (chia sẵn, không theo thời gian)"


def load_movielens(ml_dir: Path, max_items: int, test_frac: float = 0.2, min_items: int = 5):
    path = Path(ml_dir) / "ratings.csv"
    if not path.exists():
        raise SystemExit(f"Không thấy {path}. Tải ml-latest-small.zip từ grouplens rồi giải nén vào {ml_dir}.")
    df = pd.read_csv(path)
    if max_items and df.movieId.nunique() > max_items:
        keep = df.movieId.value_counts().index[:max_items]
        df = df[df.movieId.isin(keep)]
    train, test = [], []
    for u, g in df.sort_values(["userId", "timestamp"], kind="mergesort").groupby("userId"):
        rows = list(zip(g.userId.astype(int), g.movieId.astype(int), g.rating.astype(float)))
        if len(rows) < min_items:
            train += rows
            continue
        k = max(1, int(len(rows) * test_frac))
        train += rows[:-k]
        test += rows[-k:]
    return train, test, f"movielens ml-latest-small, top {df.movieId.nunique()} phim, chia theo thời gian {int(test_frac*100)}% mới nhất"


def ordered_split(train_by_user, seed=0, frac=0.2):
    """Tách cửa sổ mở rộng (expanding-window) rời nhau giữa các fold để Champion–Challenger
    luôn đánh giá trên tập val chưa từng nhìn thấy (tránh trùng fold khi n_folds >= 2)."""
    tr, va = {}, {}
    use_early = (seed % 2 == 1)
    for u, items in train_by_user.items():
        n = len(items)
        if n < 5:
            tr[u] = list(items)
            continue
        k = max(1, int(n * frac))
        if use_early and n >= 8:
            sub = items[:-k]
            k2 = max(1, int(len(sub) * frac))
            tr[u], va[u] = list(sub[:-k2]), list(sub[-k2:])
        else:
            tr[u], va[u] = list(items[:-k]), list(items[-k:])
    return tr, va


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["colab", "movielens"], default="colab")
    ap.add_argument("--ml-dir", type=Path, default=BACKEND / "data" / "external" / "ml-latest-small")
    ap.add_argument("--max-items", type=int, default=2500, help="giữ N phim phổ biến nhất (MovieLens) cho vừa RAM/CPU")
    ap.add_argument("--max-users", type=int, default=0, help="chỉ chấm N user ngẫu nhiên (0 = tất cả)")
    ap.add_argument("--epochs", type=int, default=70, help="số epoch LightGCN")
    ap.add_argument("--folds", type=int, default=2, help="số fold stacking cho re-ranker")
    ap.add_argument("--out", type=Path, default=BACKEND / "artifacts" / "model2_offline_eval.json")
    args = ap.parse_args(argv)
    os.chdir(BACKEND)

    train, test, desc = load_colab() if args.source == "colab" else load_movielens(args.ml_dir, args.max_items)
    items = sorted({m for _, m, _ in train} | {m for _, m, _ in test})
    movies = [{"id": m, "genres": []} for m in items]
    by_user = defaultdict(list)
    for u, m, r in train:
        by_user[u].append((m, r))
    seen = {u: {m for m, _ in v} for u, v in by_user.items()}
    rel = defaultdict(set)
    for u, m, r in test:
        if r >= LIKE and m not in seen.get(u, set()):
            rel[u].add(m)
    users = sorted(u for u in rel if u in by_user)
    if args.max_users and len(users) > args.max_users:
        users = sorted(np.random.default_rng(7).choice(users, size=args.max_users, replace=False).tolist())
    print(f"Dữ liệu: {desc}\n  train {len(train):,} | test {len(test):,} | {len(items):,} phim | chấm {len(users)} user")

    def gcn_builder(rr):
        g = LightGCNRecommender(emb_dim=64, n_layers=2, lr=0.050, reg=1e-4, epochs=args.epochs, bpr_blend=0.52)
        g.fit(rr, items, use_artifact=False)
        return g

    def ease_builder(rr):
        e = EASERecommender()
        e.fit(rr, items)
        return e

    times = {}
    t = time.time(); lg = gcn_builder(train); times["LightGCN"] = round(time.time() - t, 1)
    t = time.time(); ea = ease_builder(train); times["EASE"] = round(time.time() - t, 1)
    pop = defaultdict(int)
    for _, m, r in train:
        if r >= LIKE:
            pop[m] += 1
    print(f"  fit LightGCN {times['LightGCN']}s, EASE {times['EASE']}s; đang học re-ranker (stacking)...")

    t = time.time()
    factory = make_context_factory(movies, NoSemantic(), {}, gcn_builder, ease_builder=ease_builder)
    ranker, info = train_reranker_with_stacking(movies, dict(by_user), factory, n_folds=args.folds,
                                                compute_importance=False, use_pool=True, split_fn=ordered_split)
    ctx = make_context_factory(movies, NoSemantic(), {}, lambda _r: lg, ease_builder=lambda _r: ea)(train, dict(by_user))
    times["GBDT_stacking"] = round(time.time() - t, 1)

    def top_from_scores(u, sc, kk=K):
        s = seen.get(u, set())
        return [m for m, _ in sorted(((m, v) for m, v in sc.items() if m not in s), key=lambda kv: -kv[1])[:kk]]

    def ltr_top(u, kk=K):
        cands = [m for m in ctx.candidates(u) if m not in seen.get(u, set())]
        sc = ranker.score(ctx, u, cands)
        return sorted(cands, key=lambda m: -sc.get(m, -1e9))[:kk]

    models = {
        "MostPop": lambda u, kk=K: top_from_scores(u, pop, kk),
        "LightGCN (mô hình cũ)": lambda u, kk=K: top_from_scores(u, lg.predict_all(u), kk),
        "EASE^R": lambda u, kk=K: top_from_scores(u, ea.predict_rank_all(u), kk),
        "Model 2 mới: EASE ∪ LightGCN → GBDT": ltr_top,
    }
    idcg = lambda n: sum(1 / np.log2(i + 2) for i in range(min(n, K)))
    res = {}
    for name, fn in models.items():
        hits = hits20 = prec = rec = ndcg = 0.0
        cov = set()
        for u in users:
            top20 = fn(u, 20)
            top = top20[:K]
            cov |= set(top)
            h = [1 if m in rel[u] else 0 for m in top]
            hits += any(h)
            hits20 += any(m in rel[u] for m in top20)
            prec += sum(h) / K
            rec += sum(h) / len(rel[u])
            ndcg += sum(x / np.log2(i + 2) for i, x in enumerate(h)) / idcg(len(rel[u]))
        n = max(1, len(users))
        res[name] = {"HitRate@10_pct": round(100 * hits / n, 1), "HitRate@20_pct": round(100 * hits20 / n, 1),
                     "ty_le_loi_pct": round(100 - 100 * hits / n, 1),
                     "Precision@10": round(prec / n, 4), "Recall@10": round(rec / n, 4), "NDCG@10": round(ndcg / n, 4),
                     "phu_catalog_pct": round(100 * len(cov) / len(items), 1)}

    out = {"du_lieu": desc, "so_user_cham": len(users), "so_phim": len(items), "ket_qua": res,
           "reranker": info, "thoi_gian_train_s": times}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{'Mô hình':42s} {'Hit@10':>7s} {'Hit@20':>7s} {'NDCG@10':>8s} {'P@10':>7s} {'R@10':>7s} {'Phủ':>6s}")
    for k, v in res.items():
        print(f"{k:42s} {v['HitRate@10_pct']:6.1f}% {v['HitRate@20_pct']:6.1f}% {v['NDCG@10']:8.4f} {v['Precision@10']:7.4f} {v['Recall@10']:7.4f} {v['phu_catalog_pct']:5.1f}%")
    print(f"\nRe-ranker tự chọn: {info.get('selection')}\nĐã lưu {args.out}")


if __name__ == "__main__":
    main()
