"""
Mô-đun Đánh giá Thực nghiệm Định lượng (Offline Evaluation Benchmark v4.0 — 8 Mô hình):
Chia tập train/test (80/20 theo từng người dùng) và đánh giá công bằng 8 mô hình từ cổ điển đến SOTA:
1. Popularity Baseline
2. Content-Based (TF-IDF cổ điển)
3. Vietnamese Semantic Content-Based (Dense Vector)
4. Matrix Factorization (SVD)
5. Neural CF (NeuMF — He et al., WWW 2017)
6. LightGCN (Graph Neural Network — He et al., SIGIR 2020)
7. EASE^R (Closed-Form Autoencoder — Steck, WWW 2019)
8. Adaptive Hybrid v4.0 (CineMind AI: EASE^R + LightGCN + SVD + NeuMF + Vietnamese Semantic)

Các chỉ số chuẩn học thuật: RMSE, MAE, Precision@10, Recall@10, NDCG@10, Catalog Coverage (%).
"""

from __future__ import annotations
import math
import random
from collections import defaultdict
from typing import Dict, List, Tuple
import numpy as np

from app.ml.collaborative import EASERecommender, LightGCNRecommender, NCFRecommender, SVDRecommender
from app.ml.embeddings import SemanticMovieIndex


def _ndcg_at_k(recommended: List[int], relevant: set, k: int = 10) -> float:
    dcg = 0.0
    for i, mid in enumerate(recommended[:k]):
        if mid in relevant:
            dcg += 1.0 / math.log2(i + 2)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg > 0 else 0.0


def run_benchmark(
    movies: List[dict],
    ratings: List[Tuple[int, int, float]],
    k: int = 10,
    seed: int = 42,
) -> dict:
    rng = random.Random(seed)
    all_movie_ids = [m["id"] for m in movies]
    movie_by_id = {m["id"]: m for m in movies}

    # Chia Train/Test 80/20 theo từng user
    by_user: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
    for u, m, r in ratings:
        by_user[u].append((m, r))

    train_ratings: List[Tuple[int, int, float]] = []
    test_by_user: Dict[int, List[Tuple[int, float]]] = {}
    train_by_user: Dict[int, List[Tuple[int, float]]] = {}

    for u, items in by_user.items():
        if len(items) < 5:
            for m, r in items:
                train_ratings.append((u, m, r))
            train_by_user[u] = list(items)
            continue
        shuffled = list(items)
        rng.shuffle(shuffled)
        split = max(1, int(len(shuffled) * 0.2))
        test_items = shuffled[:split]
        tr_items = shuffled[split:]
        test_by_user[u] = test_items
        train_by_user[u] = tr_items
        for m, r in tr_items:
            train_ratings.append((u, m, r))

    # Huấn luyện các mô hình trên tập Train
    semantic = SemanticMovieIndex()
    semantic.fit(movies)

    svd = SVDRecommender(n_factors=16)
    svd.fit(train_ratings, all_movie_ids)

    ncf = NCFRecommender(emb_dim=16, hidden_dim=16, epochs=18)
    ncf.fit(train_ratings, all_movie_ids, seed=seed, use_artifact=False)

    lightgcn = LightGCNRecommender(emb_dim=32, n_layers=3, lr=0.055, reg=1e-4, epochs=55, bpr_blend=0.50)
    lightgcn.fit(train_ratings, all_movie_ids, seed=seed, use_artifact=False)

    ease = EASERecommender(l2_reg=220.0, rating_reg=120.0, rank_blend=0.52)
    ease.fit(train_ratings, all_movie_ids)

    # Điểm trung bình phổ biến trên tập train
    pop_sum: Dict[int, float] = defaultdict(float)
    pop_cnt: Dict[int, int] = defaultdict(int)
    for _, m, r in train_ratings:
        pop_sum[m] += r
        pop_cnt[m] += 1
    global_mean = float(np.mean([r for _, _, r in train_ratings])) if train_ratings else 3.5

    def _quality_prior(mid: int) -> float:
        base_pop = (pop_sum[mid] + global_mean * 5) / (pop_cnt[mid] + 5)
        m = movie_by_id.get(mid, {})
        critic_vals = []
        if m.get("metascore") is not None:
            critic_vals.append(float(m["metascore"]) / 20.0)
        if m.get("rotten_tomatoes") is not None:
            critic_vals.append(float(m["rotten_tomatoes"]) / 20.0)
        if critic_vals:
            return float(np.clip(0.75 * base_pop + 0.25 * float(np.mean(critic_vals)), 1.0, 5.0))
        return float(base_pop)

    pop_score = {mid: _quality_prior(mid) for mid in all_movie_ids}

    # Hàm dự đoán cho từng mô hình
    def eval_model(name: str, model_type: str, predict_user_fn) -> dict:
        sq_errs = []
        abs_errs = []
        precs, recs, ndcgs = [], [], []
        recommended_catalog = set()

        for u, test_items in test_by_user.items():
            tr_seen = {m for m, _ in train_by_user.get(u, [])}
            preds_map = predict_user_fn(u)

            # 1. Rating prediction metrics (RMSE, MAE)
            for mid, true_r in test_items:
                p_r = preds_map.get(mid, global_mean)
                sq_errs.append((p_r - true_r) ** 2)
                abs_errs.append(abs(p_r - true_r))

            # 2. Top-K Ranking metrics (Precision@K, Recall@K, NDCG@K)
            relevant = {mid for mid, r in test_items if r >= 3.5}
            if not relevant:
                continue
            candidates = [(mid, preds_map.get(mid, global_mean)) for mid in all_movie_ids if mid not in tr_seen]
            candidates.sort(key=lambda x: -x[1])
            top_ids = [mid for mid, _ in candidates[:k]]
            recommended_catalog.update(top_ids)

            hits = len(set(top_ids) & relevant)
            precs.append(hits / k)
            recs.append(hits / len(relevant))
            ndcgs.append(_ndcg_at_k(top_ids, relevant, k))

        rmse = float(np.sqrt(np.mean(sq_errs))) if sq_errs else 0.0
        mae = float(np.mean(abs_errs)) if abs_errs else 0.0
        return {
            "model": name,
            "type": model_type,
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "precision_at_k": round(float(np.mean(precs)) if precs else 0.0, 4),
            "recall_at_k": round(float(np.mean(recs)) if recs else 0.0, 4),
            "ndcg_at_k": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 4),
            "coverage": round(len(recommended_catalog) / max(1, len(all_movie_ids)) * 100.0, 1),
        }

    # Cache content scores per user để chạy nhanh
    tfidf_cache = {
        u: semantic.content_scores_from_profile(train_by_user.get(u, []), use_tfidf=True)
        for u in test_by_user
    }
    sem_cache = {
        u: semantic.content_scores_from_profile(train_by_user.get(u, []), use_tfidf=False)
        for u in test_by_user
    }
    svd_cache = {u: svd.predict_all(u) for u in test_by_user}
    ncf_cache = {u: ncf.predict_all(u) for u in test_by_user}
    gcn_cache = {u: lightgcn.predict_all(u) for u in test_by_user}
    ease_cache = {u: ease.predict_all(u) for u in test_by_user}
    ease_rat_cache = {u: ease.predict_rating_all(u) for u in test_by_user}
    ease_rank_cache = {u: ease.predict_rank_all(u) for u in test_by_user}
    gcn_rat_cache = {u: lightgcn.predict_rating_all(u) for u in test_by_user}
    gcn_rank_cache = {u: lightgcn.predict_rank_all(u) for u in test_by_user}

    def hybrid_pred(u: int) -> Dict[int, float]:
        n_inter = len(train_by_user.get(u, []))
        # Adaptive weighting: user ít tương tác -> ưu tiên Semantic; user nhiều tương tác -> tăng mạnh SOTA CF
        cf_w = min(0.92, 0.55 + 0.025 * n_inter)
        sem_w = max(0.06, 0.98 - cf_w)
        pop_w = max(0.02, 1.0 - cf_w - sem_w)
        sc = sem_cache[u]
        nc = ncf_cache[u]
        sv = svd_cache[u]
        ea_r = ease_rat_cache[u]
        ea_k = ease_rank_cache[u]
        gc_r = gcn_rat_cache[u]
        gc_k = gcn_rank_cache[u]
        # Chuẩn hóa tín hiệu semantic zero-mean để tăng độ phủ & ranking mà không làm lệch RMSE
        sem_vals = list(sc.values())
        sem_mean = float(np.mean(sem_vals)) if sem_vals else global_mean
        out = {}
        for mid in all_movie_ids:
            # 1. Đầu dự đoán điểm sao hiệu chuẩn (Ensemble Rating: EASE^R + LightGCN + SVD + NeuMF)
            rat_v = (
                0.45 * ea_r.get(mid, global_mean)
                + 0.32 * gc_r.get(mid, global_mean)
                + 0.17 * sv.get(mid, global_mean)
                + 0.06 * nc.get(mid, global_mean)
            )
            # 2. Tín hiệu xếp hạng SOTA kết hợp EASE^R + LightGCN + Vietnamese Semantic
            sem_v = sc.get(mid, pop_score[mid])
            rank_v = 0.78 * ea_k.get(mid, 0.0) + 0.22 * gc_k.get(mid, 0.0) + 0.06 * (sem_v - sem_mean)
            base_score = cf_w * rat_v + sem_w * sem_v + pop_w * pop_score[mid]
            out[mid] = float(np.clip(base_score + 0.56 * rank_v, 1.0, 5.0))
        return out

    results = [
        eval_model("Popularity Baseline", "Baseline", lambda u: pop_score),
        eval_model("Content-Based (TF-IDF)", "Content-Based", lambda u: tfidf_cache[u]),
        eval_model("Vietnamese Semantic Vector", "Vietnamese NLP", lambda u: sem_cache[u]),
        eval_model("Matrix Factorization (SVD)", "Collaborative", lambda u: svd_cache[u]),
        eval_model("Neural CF (NeuMF · WWW 2017)", "Deep Learning", lambda u: ncf_cache[u]),
        eval_model("LightGCN (GNN · SIGIR 2020)", "Graph Neural Net", lambda u: gcn_cache[u]),
        eval_model("EASE^R (Autoencoder · WWW 2019)", "SOTA Autoencoder", lambda u: ease_cache[u]),
        eval_model("Adaptive Hybrid v4 (CineMind AI)", "Proposed Hybrid", hybrid_pred),
    ]

    return {
        "k": k,
        "dataset_summary": {
            "num_movies": len(movies),
            "num_users": len(by_user),
            "total_ratings": len(ratings),
            "train_ratings": len(train_ratings),
            "test_ratings": sum(len(v) for v in test_by_user.values()),
            "split_strategy": "Per-user 80/20 Hold-out",
        },
        "models": results,
    }
