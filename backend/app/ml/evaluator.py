"""
Mô-đun Đánh giá Định lượng xoay quanh ĐÚNG 2 MÔ HÌNH CHỦ LỰC (CineMind AI 2-Model Architecture):
- Model 1: Qwen2.5-3B Multi-Task NLP & Chatbot (đánh giá UIT-VSFC & Hội thoại/JSON Review).
- Model 2: Multi-Behavior LightGCN (đánh giá Per-user 80/20 Hold-out:
    1. Model 2 (Chỉ Ratings): LightGCN học thuần từ 49.273 ratings lịch sử
    2. Model 2 (Full: Ratings + Hành vi Đa kênh + Ngữ nghĩa): LightGCN kết hợp hành vi Web/Chat/Review & Nội dung phim).
"""

from __future__ import annotations
import math
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
import numpy as np

from app.ml.collaborative import EASERecommender, LightGCNRecommender
from app.ml.embeddings import SemanticMovieIndex
from app.ml.learned_ranker import RankingContext, hybrid_blend_scores, make_context_factory, train_reranker_with_stacking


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
    behavior_events: Optional[List[Tuple[int, int, str, float]]] = None,
    include_reranker: bool = True,
    ratings_time: Optional[Dict[Tuple[int, int], str]] = None,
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
        split = max(1, int(len(items) * 0.2))
        if ratings_time:
            # Chia THEO THỜI GIAN: 20% lượt chấm mới nhất làm test (mốc trùng -> xáo trộn trong nhóm trùng)
            ordered = sorted(items, key=lambda it: (ratings_time.get((u, it[0]), ""), rng.random()))
            test_items, tr_items = ordered[-split:], ordered[:-split]
        else:
            shuffled = list(items)
            rng.shuffle(shuffled)
            test_items = shuffled[:split]
            tr_items = shuffled[split:]
        test_by_user[u] = test_items
        train_by_user[u] = tr_items
        for m, r in tr_items:
            train_ratings.append((u, m, r))

    # Lọc các behavior_events KHÔNG thuộc tập test để tránh rò rỉ dữ liệu
    test_pairs = {(u, m) for u, items in test_by_user.items() for m, _ in items}
    safe_behaviors = [
        ev for ev in (behavior_events or []) if (ev[0], ev[1]) not in test_pairs
    ]

    # 1. Model 2 — Bản chỉ học Ratings (Ablation)
    gcn_ratings_only = LightGCNRecommender(emb_dim=32, n_layers=3, lr=0.055, reg=1e-4, epochs=55, bpr_blend=0.50)
    gcn_ratings_only.fit(train_ratings, all_movie_ids, seed=seed, use_artifact=False, behavior_events=None)

    # 2. Model 2 — Bản Full (Ratings + Hành vi Web/Chat/Review + Nội dung phim cho Cold-Start)
    gcn_multi = LightGCNRecommender(emb_dim=32, n_layers=3, lr=0.055, reg=1e-4, epochs=55, bpr_blend=0.52)
    gcn_multi.fit(train_ratings, all_movie_ids, seed=seed, use_artifact=False, behavior_events=safe_behaviors)

    semantic = SemanticMovieIndex()
    semantic.fit(movies)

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

    def eval_model(name: str, model_type: str, predict_user_fn, rank_user_fn=None) -> dict:
        sq_errs, abs_errs, precs, recs, ndcgs = [], [], [], [], []
        recommended_catalog = set()

        for u, test_items in test_by_user.items():
            tr_seen = {m for m, _ in train_by_user.get(u, [])}
            preds_map = predict_user_fn(u)

            for mid, true_r in test_items:
                p_r = preds_map.get(mid, global_mean)
                sq_errs.append((p_r - true_r) ** 2)
                abs_errs.append(abs(p_r - true_r))

            relevant = {mid for mid, r in test_items if r >= 3.5}
            if not relevant:
                continue
            rank_map = rank_user_fn(u) if rank_user_fn is not None else preds_map
            candidates = [(mid, rank_map.get(mid, global_mean)) for mid in all_movie_ids if mid not in tr_seen]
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

    gcn_only_cache = {u: gcn_ratings_only.predict_all(u) for u in test_by_user}
    gcn_rat_cache = {u: gcn_multi.predict_rating_all(u) for u in test_by_user}
    gcn_rank_cache = {u: gcn_multi.predict_rank_all(u) for u in test_by_user}
    sem_cache = {
        u: semantic.content_scores_from_profile(train_by_user.get(u, []), use_tfidf=False)
        for u in test_by_user
    }

    def _hybrid_blend(n_inter: int, sc: Dict[int, float], gr: Dict[int, float], gk: Dict[int, float]) -> Dict[int, float]:
        return hybrid_blend_scores(all_movie_ids, n_inter, sc, gr, gk, pop_score, global_mean)

    full_cache: Dict[int, Dict[int, float]] = {}

    def model2_full_pred(u: int) -> Dict[int, float]:
        if u not in full_cache:
            full_cache[u] = _hybrid_blend(
                len(train_by_user.get(u, [])), sem_cache[u], gcn_rat_cache[u], gcn_rank_cache[u]
            )
        return full_cache[u]

    results = [
        eval_model(
            "Baseline · Phổ biến + Chất lượng (không cá nhân hóa)",
            "Baseline (Popularity)",
            lambda u: pop_score,
        ),
        eval_model("Model 2 · LightGCN (Chỉ Ratings)", "Model 2 (Ratings Only)", lambda u: gcn_only_cache[u]),
        eval_model(
            "Model 2 · Multi-Behavior LightGCN (Full: Ratings + Web/Chat/Review)",
            "Model 2 (Full)",
            model2_full_pred,
        ),
    ]

    reranker_info: Optional[dict] = None
    if include_reranker:
        def _gcn_builder(tr_ratings):
            gcn = LightGCNRecommender(emb_dim=32, n_layers=3, lr=0.055, reg=1e-4, epochs=55, bpr_blend=0.52)
            gcn.fit(tr_ratings, all_movie_ids, seed=seed, use_artifact=False, behavior_events=safe_behaviors)
            return gcn

        def _ease_builder(tr_ratings):
            ease = EASERecommender()
            ease.fit(tr_ratings, all_movie_ids)
            return ease

        _base_factory = make_context_factory(movies, semantic, pop_score, _gcn_builder, ease_builder=_ease_builder)
        ranker, reranker_info = train_reranker_with_stacking(movies, train_by_user, _base_factory, seed=seed)
        ease_full = _ease_builder(train_ratings)
        if ranker.is_fitted:
            # Mô hình nền dùng lúc test = đúng các mô hình đã fit trên toàn bộ TRAIN ở trên
            outer_ctx = RankingContext(
                movie_ids=all_movie_ids,
                movie_genres={m["id"]: list(m.get("genres") or []) for m in movies},
                train_by_user=train_by_user,
                gcn_rating=lambda uid: gcn_rat_cache.get(uid, {}),
                gcn_rank=lambda uid: gcn_rank_cache.get(uid, {}),
                semantic=lambda uid: sem_cache.get(uid, {}),
                quality_prior=pop_score,
                hybrid_blend=model2_full_pred,
                ease_rating=ease_full.predict_rating_all,
                ease_rank=ease_full.predict_rank_all,
            )

            def _rerank(u: int) -> Dict[int, float]:
                seen = {m for m, _ in train_by_user.get(u, [])}
                return ranker.score(outer_ctx, u, [m for m in all_movie_ids if m not in seen])

            results.append(
                eval_model(
                    "Model 2 · EASE + LightGCN → Learned Re-Ranker (GBDT LTR)",
                    "Model 2 (Full + LTR)",
                    model2_full_pred,
                    rank_user_fn=_rerank,
                )
            )

    return {
        "k": k,
        "dataset_summary": {
            "num_movies": len(movies),
            "num_users": len(by_user),
            "total_ratings": len(ratings),
            "train_ratings": len(train_ratings),
            "test_ratings": sum(len(v) for v in test_by_user.values()),
            "behavior_events_count": len(safe_behaviors),
            "split_strategy": "Per-user 80/20 theo thời gian (20% mới nhất làm test)" if ratings_time else "Per-user 80/20 Hold-out ngẫu nhiên",
        },
        "models": results,
        "reranker": reranker_info,
    }
