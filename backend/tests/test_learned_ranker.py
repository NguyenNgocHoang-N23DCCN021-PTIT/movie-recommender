"""
Kiểm thử Learned Re-Ranker (LTR). Chạy:  cd backend && python -m pytest tests/test_learned_ranker.py -q
Dùng bộ dữ liệu seed trong bộ nhớ (không cần SQLite / Ollama).
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.seed_dataset import MOVIES_DATA, generate_synthetic_interactions  # noqa: E402
from app.ml.collaborative import LightGCNRecommender  # noqa: E402
from app.ml.embeddings import SemanticMovieIndex  # noqa: E402
from app.ml.evaluator import run_benchmark  # noqa: E402
from app.ml.hybrid_engine import HybridRecommenderEngine  # noqa: E402
from app.ml.learned_ranker import (  # noqa: E402
    FEATURE_NAMES,
    LearnedReRanker,
    make_context_factory,
    per_user_split,
    percentile_scores,
    train_reranker_with_stacking,
)


@pytest.fixture(scope="module")
def data():
    _, ratings, _ = generate_synthetic_interactions(seed=42, num_synthetic_users=120)
    by_user = defaultdict(list)
    for u, m, r in ratings:
        by_user[u].append((m, r))
    return MOVIES_DATA, ratings, dict(by_user)


@pytest.fixture(scope="module")
def factory(data):
    movies, _, _ = data
    movie_ids = [m["id"] for m in movies]
    sem = SemanticMovieIndex()
    sem.fit(movies)
    quality = {m["id"]: float(m.get("vote_average", 7.0)) / 2.0 for m in movies}

    def _gcn(tr):
        g = LightGCNRecommender(emb_dim=16, n_layers=2, epochs=20)
        g.fit(tr, movie_ids, use_artifact=False)
        return g

    return make_context_factory(movies, sem, quality, _gcn)


def test_per_user_split_is_disjoint_and_complete(data):
    _, _, by_user = data
    train, held = per_user_split(by_user, seed=7)
    for u, items in by_user.items():
        tr_ids = {m for m, _ in train.get(u, [])}
        ho_ids = {m for m, _ in held.get(u, [])}
        assert not (tr_ids & ho_ids), "train và held-out không được trùng phim"
        assert tr_ids | ho_ids == {m for m, _ in items}
        if len(items) >= 5:
            assert ho_ids, "user đủ dữ liệu phải có phần held-out"


def test_percentile_scores_preserves_order():
    pct = percentile_scores({10: 0.2, 11: 0.9, 12: 0.5})
    assert pct[11] == 1.0 and pct[10] == 0.0
    assert pct[10] < pct[12] < pct[11]
    assert percentile_scores({}) == {}


def test_features_are_finite_and_well_shaped(data, factory):
    _, ratings, by_user = data
    ctx = factory(ratings, by_user)
    uid = next(iter(by_user))
    X = ctx.user_features(uid, ctx.movie_ids)
    assert X.shape == (len(ctx.movie_ids), len(FEATURE_NAMES))
    assert np.isfinite(X).all()


def test_stacking_trains_ranker_that_beats_random(data, factory):
    movies, _, by_user = data
    train, held = per_user_split(by_user, seed=99)
    ranker, info = train_reranker_with_stacking(movies, train, factory, n_folds=2, compute_importance=False)
    assert ranker.is_fitted and info["train_rows"] > 0
    assert 0.0 < info["positive_rate"] < 0.5

    # Đánh giá trên held-out mà re-ranker chưa từng thấy: AUC phải tốt hơn ngẫu nhiên rõ rệt
    from sklearn.metrics import roc_auc_score

    ctx = factory([(u, m, r) for u, its in train.items() for m, r in its], train)
    X, y = LearnedReRanker.build_training_set(ctx, held)
    auc = roc_auc_score(y, ranker.model.predict_proba(X)[:, 1])
    assert auc > 0.6, f"AUC={auc:.3f}"


def test_benchmark_reports_ltr_and_popularity_baseline(data):
    movies, ratings, _ = data
    bm = run_benchmark(movies, ratings, k=10, seed=1)
    types = [m["type"] for m in bm["models"]]
    assert "Baseline (Popularity)" in types
    assert "Model 2 (Full)" in types
    assert "Model 2 (Full + LTR)" in types
    assert bm["reranker"]["is_fitted"] is True
    assert set(bm["reranker"]["feature_importance"]) == set(FEATURE_NAMES)
    for m in bm["models"]:
        assert 0.0 <= m["ndcg_at_k"] <= 1.0

    no_ltr = run_benchmark(movies, ratings, k=10, seed=1, include_reranker=False)
    assert "Model 2 (Full + LTR)" not in [m["type"] for m in no_ltr["models"]]


@pytest.mark.parametrize("enabled", [True, False])
def test_engine_serves_with_and_without_reranker(data, enabled):
    movies, ratings, by_user = data
    eng = HybridRecommenderEngine()
    eng.enable_reranker = enabled
    eng.fit(movies, ratings)
    uid = next(u for u, its in by_user.items() if len(its) >= 8)
    out = eng.recommend_for_user(uid, by_user[uid], enable_exploration=False)
    assert len(out["items"]) >= 10
    rated = {m for m, _ in by_user[uid]}
    assert not rated & {it["movie"]["id"] for it in out["items"]}
    expected = "Learned Re-Ranker (Gradient Boosting LTR)" if enabled else "Hybrid Weighted Blend"
    assert out["ranking_engine"] == expected

    # Người dùng mới (cold-start) luôn dùng công thức chất lượng/ngữ cảnh, không dùng LTR
    cold = eng.recommend_for_user(999_999, [], enable_exploration=False)
    assert cold["ranking_engine"] == "Hybrid Weighted Blend"
