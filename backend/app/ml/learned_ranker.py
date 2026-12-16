"""
Learned Re-Ranker (Learning-to-Rank) cho Model 2.

Thay vì trộn điểm LightGCN + Ngữ nghĩa + Chất lượng bằng các trọng số viết tay
(cf_w = 0.55 + 0.022·n, rank_adj = 0.54·…), mô-đun này HỌC cách trộn từ dữ liệu:

1. Stacking không rò rỉ: tách tiếp tập TRAIN theo từng user thành inner-train / inner-val.
2. Huấn luyện các mô hình nền (LightGCN + SemanticIndex) trên inner-train.
3. Với mỗi user, mọi phim chưa xem trong inner-train là 1 ứng viên. Nhãn = 1 nếu phim nằm trong
   inner-val với rating >= ngưỡng thích, ngược lại 0.
4. Huấn luyện bộ phân loại Gradient Boosting trên vector đặc trưng (điểm của các mô hình nền + ngữ cảnh user/phim).
5. Lúc phục vụ / đánh giá: mô hình nền được fit lại trên toàn bộ TRAIN, re-ranker chấm điểm P(thích).
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

FEATURE_NAMES: List[str] = [
    "gcn_rating",        # Điểm dự đoán rating của LightGCN
    "gcn_rank",          # Điểm xếp hạng BPR của LightGCN
    "semantic",          # Độ tương đồng nội dung với hồ sơ user
    "semantic_dev",      # semantic - trung bình semantic của user
    "quality_prior",     # Điểm chất lượng (cộng đồng + phê bình)
    "log_item_pop",      # log(1 + số lượt rating của phim)
    "item_mean_dev",     # Rating TB của phim - TB toàn cục (đã làm trơn)
    "log_user_n",        # log(1 + số lượt rating của user)
    "user_mean_dev",     # Rating TB của user - TB toàn cục
    "genre_affinity",    # Tỉ lệ thể loại của phim mà user từng chấm >= ngưỡng thích
    "genre_dislike",     # Tỉ lệ thể loại của phim mà user từng chấm thấp
    "hybrid_blend",      # Điểm của công thức Hybrid viết tay hiện tại (để re-ranker chỉ học phần "sửa sai")
    "ease_rating",       # EASE^R: điểm rating tái tạo (nghiệm đóng, Steck 2019)
    "ease_rank",         # EASE^R: điểm xếp hạng implicit đã chuẩn hóa theo user
    "in_both_pools",     # 1 nếu phim nằm trong top ứng viên của CẢ EASE và LightGCN (đồng thuận 2 bộ sinh ứng viên)
    "ease_pct",          # thứ hạng phần trăm của EASE trong tập ứng viên của user (bất biến thang điểm)
    "gcn_pct",           # thứ hạng phần trăm của LightGCN trong tập ứng viên của user
]


@dataclass
class RankingContext:
    """Toàn bộ tín hiệu nền cần để tạo đặc trưng cho một tập train cố định."""

    movie_ids: List[int]
    movie_genres: Dict[int, List[str]]
    train_by_user: Dict[int, List[Tuple[int, float]]]
    gcn_rating: Callable[[int], Dict[int, float]]
    gcn_rank: Callable[[int], Dict[int, float]]
    semantic: Callable[[int], Dict[int, float]]
    quality_prior: Dict[int, float]
    hybrid_blend: Optional[Callable[[int], Dict[int, float]]] = None
    ease_rating: Optional[Callable[[int], Dict[int, float]]] = None
    ease_rank: Optional[Callable[[int], Dict[int, float]]] = None
    pool_k: int = 100
    like_threshold: float = 3.5
    global_mean: float = 3.5
    item_count: Dict[int, int] = field(default_factory=dict)
    item_mean: Dict[int, float] = field(default_factory=dict)

    def __post_init__(self):
        s: Dict[int, float] = defaultdict(float)
        c: Dict[int, int] = defaultdict(int)
        all_r = []
        for items in self.train_by_user.values():
            for m, r in items:
                s[m] += r
                c[m] += 1
                all_r.append(r)
        if all_r:
            self.global_mean = float(np.mean(all_r))
        self.item_count = dict(c)
        # Làm trơn Bayes để phim ít rating không bị cực đoan
        self.item_mean = {m: (s[m] + 5 * self.global_mean) / (c[m] + 5) for m in c}

    def _top(self, scores: Dict[int, float], seen: set, k: int) -> List[int]:
        return [m for m, _ in sorted(((m, v) for m, v in scores.items() if m not in seen), key=lambda kv: -kv[1])[:k]]

    def candidates(self, user_id: int, k: Optional[int] = None) -> List[int]:
        """Giai đoạn 1 (retrieval): hợp top-k của EASE^R và LightGCN (+ phổ biến nếu user mới).
        Giai đoạn 2 (ranking) do GBDT chấm trên tập này — kiến trúc 2 tầng chuẩn của hệ gợi ý."""
        k = k or self.pool_k
        seen = {m for m, _ in self.train_by_user.get(user_id, [])}
        pool: List[int] = []
        if self.ease_rank is not None:
            pool += self._top(self.ease_rank(user_id), seen, k)
        pool += self._top(self.gcn_rank(user_id), seen, k)
        if len(pool) < k:  # user mới / chưa có trong ma trận -> bổ sung phim phổ biến
            pool += self._top({m: float(c) for m, c in self.item_count.items()}, seen, k)
        pool = list(dict.fromkeys(pool))
        if not pool:
            pool = [m for m in self.movie_ids if m not in seen]
        return pool

    def user_features(self, user_id: int, candidates: Sequence[int]) -> np.ndarray:
        history = self.train_by_user.get(user_id, [])
        n = len(history)
        u_mean = float(np.mean([r for _, r in history])) if history else self.global_mean

        like_g: Dict[str, int] = defaultdict(int)
        dislike_g: Dict[str, int] = defaultdict(int)
        for m, r in history:
            for g in self.movie_genres.get(m, []):
                if r >= self.like_threshold:
                    like_g[g] += 1
                elif r <= 2.5:
                    dislike_g[g] += 1
        n_like = max(1, sum(1 for _, r in history if r >= self.like_threshold))
        n_dislike = max(1, sum(1 for _, r in history if r <= 2.5))

        gr = self.gcn_rating(user_id)
        gk = self.gcn_rank(user_id)
        sc = self.semantic(user_id)
        sem_mean = float(np.mean(list(sc.values()))) if sc else self.global_mean
        hb = self.hybrid_blend(user_id) if self.hybrid_blend is not None else {}
        er = self.ease_rating(user_id) if self.ease_rating is not None else {}
        ek = self.ease_rank(user_id) if self.ease_rank is not None else {}
        seen = {m for m, _ in history}
        both: set = set()
        if ek:
            both = set(self._top(ek, seen, self.pool_k)) & set(self._top(gk, seen, self.pool_k))

        def _pct(sc: Dict[int, float]) -> Dict[int, float]:
            vals = sorted(candidates, key=lambda m: sc.get(m, -1e9))
            n_c = max(1, len(vals) - 1)
            return {m: i / n_c for i, m in enumerate(vals)}

        e_pct = _pct(ek) if ek else {}
        g_pct = _pct(gk)
        rows = []
        for mid in candidates:
            sem_v = sc.get(mid, self.quality_prior.get(mid, self.global_mean))
            genres = self.movie_genres.get(mid, [])
            ng = max(1, len(genres))
            rows.append(
                [
                    gr.get(mid, self.global_mean),
                    gk.get(mid, 0.0),
                    sem_v,
                    sem_v - sem_mean,
                    self.quality_prior.get(mid, self.global_mean),
                    math.log1p(self.item_count.get(mid, 0)),
                    self.item_mean.get(mid, self.global_mean) - self.global_mean,
                    math.log1p(n),
                    u_mean - self.global_mean,
                    sum(like_g.get(g, 0) for g in genres) / (ng * n_like),
                    sum(dislike_g.get(g, 0) for g in genres) / (ng * n_dislike),
                    hb.get(mid, gr.get(mid, self.global_mean)),
                    er.get(mid, gr.get(mid, self.global_mean)),
                    ek.get(mid, 0.0),
                    1.0 if mid in both else 0.0,
                    e_pct.get(mid, 0.5),
                    g_pct.get(mid, 0.5),
                ]
            )
        return np.asarray(rows, dtype=np.float32).reshape(-1, len(FEATURE_NAMES))


def hybrid_blend_scores(
    movie_ids: Sequence[int],
    n_inter: int,
    sem: Dict[int, float],
    gcn_rating: Dict[int, float],
    gcn_rank: Dict[int, float],
    quality_prior: Dict[int, float],
    global_mean: float,
) -> Dict[int, float]:
    """Công thức trộn viết tay của Model 2 (Full) — giữ làm baseline và làm 1 đặc trưng đầu vào cho LTR."""
    cf_w = min(0.90, 0.55 + 0.022 * n_inter)
    sem_w = max(0.08, 0.98 - cf_w)
    pop_w = max(0.02, 1.0 - cf_w - sem_w)
    sem_vals = list(sem.values())
    sem_mean = float(np.mean(sem_vals)) if sem_vals else global_mean
    out = {}
    for mid in movie_ids:
        q = quality_prior.get(mid, global_mean)
        sem_v = sem.get(mid, q)
        base = cf_w * gcn_rating.get(mid, global_mean) + sem_w * sem_v + pop_w * q
        rank_adj = 0.54 * gcn_rank.get(mid, 0.0) + 0.08 * (sem_v - sem_mean)
        out[mid] = float(np.clip(base + rank_adj, 1.0, 5.0))
    return out


def per_user_split(
    by_user: Dict[int, List[Tuple[int, float]]],
    test_frac: float = 0.2,
    min_items: int = 5,
    seed: int = 42,
) -> Tuple[Dict[int, List[Tuple[int, float]]], Dict[int, List[Tuple[int, float]]]]:
    """Chia hold-out theo từng user (cùng chiến lược với evaluator)."""
    rng = random.Random(seed)
    train, held = {}, {}
    for u, items in by_user.items():
        if len(items) < min_items:
            train[u] = list(items)
            continue
        shuffled = list(items)
        rng.shuffle(shuffled)
        k = max(1, int(len(shuffled) * test_frac))
        held[u] = shuffled[:k]
        train[u] = shuffled[k:]
    return train, held


def temporal_user_split(
    by_user_time: Dict[int, List[Tuple[int, float, str]]],
    test_frac: float = 0.2,
    min_items: int = 5,
    seed: int = 42,
) -> Tuple[Dict[int, List[Tuple[int, float]]], Dict[int, List[Tuple[int, float]]]]:
    """Chia theo THỜI GIAN cho từng user: 20% tương tác MỚI NHẤT làm test (giống triển khai thật:
    học quá khứ, đoán tương lai). Mốc thời gian trùng nhau -> xáo trộn ngẫu nhiên trong nhóm trùng
    (dữ liệu demo chỉ có 3 mốc thời gian, nên phần trùng được xử lý công bằng chứ không theo thứ tự id)."""
    rng = random.Random(seed)
    train, held = {}, {}
    for u, items in by_user_time.items():
        pairs = [(m, r) for m, r, _ in items]
        if len(items) < min_items:
            train[u] = pairs
            continue
        keyed = [(str(t or ""), rng.random(), m, r) for m, r, t in items]
        keyed.sort()
        k = max(1, int(len(keyed) * test_frac))
        train[u] = [(m, r) for _, _, m, r in keyed[:-k]]
        held[u] = [(m, r) for _, _, m, r in keyed[-k:]]
    return train, held


class LearnedReRanker:
    """Gradient Boosting re-ranker học P(user thích phim | đặc trưng từ các mô hình nền)."""

    def __init__(self, max_iter: int = 200, learning_rate: float = 0.05, max_leaf_nodes: int = 15, seed: int = 42):
        self.model = HistGradientBoostingClassifier(
            max_iter=max_iter,
            learning_rate=learning_rate,
            max_leaf_nodes=max_leaf_nodes,
            min_samples_leaf=40,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=seed,
        )
        self.is_fitted = False
        self.n_train_rows = 0
        self.positive_rate = 0.0
        self.feature_importance: Dict[str, float] = {}
        self.selection: Optional[dict] = None

    @property
    def use_gbdt(self) -> bool:
        """False khi kiểm định nội bộ cho thấy EASE đơn lẻ tốt hơn GBDT -> phục vụ bằng EASE."""
        return self.is_fitted and (self.selection is None or self.selection.get("chosen") == "gbdt")

    @staticmethod
    def build_training_set(
        ctx: RankingContext, held_out: Dict[int, List[Tuple[int, float]]], use_pool: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        X_parts, y_parts = [], []
        for u, items in held_out.items():
            seen = {m for m, _ in ctx.train_by_user.get(u, [])}
            liked = {m for m, r in items if r >= ctx.like_threshold}
            if not liked:
                continue
            cands = ctx.candidates(u) if use_pool else [m for m in ctx.movie_ids if m not in seen]
            X_parts.append(ctx.user_features(u, cands))
            y_parts.append(np.array([1 if m in liked else 0 for m in cands], dtype=np.int32))
        if not X_parts:
            return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32), np.zeros(0, dtype=np.int32)
        return np.vstack(X_parts), np.concatenate(y_parts)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LearnedReRanker":
        if len(X) < 50 or len(set(y.tolist())) < 2:
            self.is_fitted = False
            return self
        self.model.fit(X, y)
        self.is_fitted = True
        self.n_train_rows = int(len(X))
        self.positive_rate = float(np.mean(y))
        return self

    def score(self, ctx: RankingContext, user_id: int, candidates: Sequence[int]) -> Dict[int, float]:
        """Trả về P(thích) ∈ [0, 1] cho từng phim ứng viên (hoặc điểm EASE nếu EASE thắng kiểm định nội bộ)."""
        if not self.is_fitted or not candidates:
            return {}
        if not self.use_gbdt and ctx.ease_rank is not None:
            ek = ctx.ease_rank(user_id)
            return {mid: float(ek.get(mid, -1e9)) for mid in candidates}
        X = ctx.user_features(user_id, candidates)
        proba = self.model.predict_proba(X)[:, 1]
        return {mid: float(p) for mid, p in zip(candidates, proba)}

    def compute_feature_importance(
        self, X: np.ndarray, y: np.ndarray, n_repeats: int = 3, seed: int = 42
    ) -> Dict[str, float]:
        """Permutation importance (giảm AUC khi xáo trộn từng đặc trưng) — dùng cho XAI/báo cáo."""
        from sklearn.inspection import permutation_importance

        if not self.is_fitted or len(X) == 0:
            return {}
        res = permutation_importance(
            self.model, X, y, scoring="roc_auc", n_repeats=n_repeats, random_state=seed
        )
        self.feature_importance = {
            name: round(float(v), 4) for name, v in zip(FEATURE_NAMES, res.importances_mean)
        }
        return self.feature_importance


def train_reranker_with_stacking(
    movies: List[dict],
    train_by_user: Dict[int, List[Tuple[int, float]]],
    base_factory: Callable[[List[Tuple[int, int, float]], Dict[int, List[Tuple[int, float]]]], RankingContext],
    seed: int = 42,
    n_folds: int = 3,
    compute_importance: bool = True,
    use_pool: bool = False,
    split_fn: Optional[Callable] = None,
) -> Tuple[LearnedReRanker, dict]:
    """
    Huấn luyện re-ranker KHÔNG rò rỉ: mô hình nền được fit trên inner-train (80% của TRAIN),
    nhãn lấy từ inner-val (20% còn lại của TRAIN). Tập TEST thật không bao giờ được chạm tới.
    Lặp lại n_folds lần với các cách chia khác nhau rồi gộp dữ liệu để re-ranker có đủ mẫu dương.

    base_factory(inner_train_ratings, inner_train_by_user) -> RankingContext
    """
    X_parts, y_parts = [], []
    fold_data = []
    for fold in range(max(1, n_folds)):
        inner_train, inner_val = (split_fn or per_user_split)(train_by_user, seed=seed + 1 + fold)
        inner_ratings = [(u, m, r) for u, items in inner_train.items() for m, r in items]
        ctx = base_factory(inner_ratings, inner_train)
        Xf, yf = LearnedReRanker.build_training_set(ctx, inner_val, use_pool=use_pool)
        X_parts.append(Xf)
        y_parts.append(yf)
        fold_data.append((ctx, inner_val))

    # Champion–Challenger nội bộ (C3: chỉ thay mô hình khi tốt hơn): GBDT học trên các fold trước,
    # so NDCG@10 với "chỉ EASE" trên fold cuối CHƯA dùng để học. Thắng mới dùng GBDT.
    selection = None
    if n_folds >= 2 and use_pool:
        probe = LearnedReRanker(seed=seed).fit(np.vstack(X_parts[:-1]), np.concatenate(y_parts[:-1]))
        ctx_last, val_last = fold_data[-1]
        if probe.is_fitted and ctx_last.ease_rank is not None:
            nd_gbdt = _pool_ndcg(ctx_last, val_last, lambda u, c: probe.score(ctx_last, u, c))
            nd_ease = _pool_ndcg(ctx_last, val_last, lambda u, c: ctx_last.ease_rank(u))
            selection = {"ndcg10_gbdt": round(nd_gbdt, 4), "ndcg10_ease": round(nd_ease, 4),
                         "chosen": "gbdt" if nd_gbdt > nd_ease else "ease"}

    X, y = np.vstack(X_parts), np.concatenate(y_parts)
    ranker = LearnedReRanker(seed=seed).fit(X, y)
    ranker.selection = selection
    info = {
        "n_folds": int(max(1, n_folds)),
        "train_rows": int(len(X)),
        "positive_rate": round(float(np.mean(y)) if len(y) else 0.0, 4),
        "is_fitted": ranker.is_fitted,
        "selection": selection,
    }
    if ranker.is_fitted and compute_importance:
        info["feature_importance"] = ranker.compute_feature_importance(X, y, seed=seed)
    return ranker, info


def _pool_ndcg(ctx: RankingContext, held: Dict[int, List[Tuple[int, float]]], score_fn, k: int = 10) -> float:
    vals = []
    for u, items in held.items():
        liked = {m for m, r in items if r >= ctx.like_threshold}
        if not liked:
            continue
        cands = ctx.candidates(u)
        sc = score_fn(u, cands)
        top = sorted(cands, key=lambda m: -sc.get(m, -1e9))[:k]
        dcg = sum(1.0 / math.log2(i + 2) for i, m in enumerate(top) if m in liked)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(liked), k)))
        vals.append(dcg / idcg if idcg else 0.0)
    return float(np.mean(vals)) if vals else 0.0


def make_context_factory(
    movies: List[dict],
    semantic,
    quality_prior: Dict[int, float],
    gcn_builder: Callable[[List[Tuple[int, int, float]]], object],
    ease_builder: Optional[Callable[[List[Tuple[int, int, float]]], object]] = None,
) -> Callable[[List[Tuple[int, int, float]], Dict[int, List[Tuple[int, float]]]], RankingContext]:
    """
    Tạo base_factory dùng chung cho cả Benchmark và Serving.
    gcn_builder(ratings) -> mô hình đã fit, có predict_rating_all / predict_rank_all.
    """
    movie_ids = [m["id"] for m in movies]
    movie_genres = {m["id"]: list(m.get("genres") or []) for m in movies}

    def _factory(tr_ratings, tr_by_user) -> RankingContext:
        gcn = gcn_builder(tr_ratings)
        ease = ease_builder(tr_ratings) if ease_builder is not None else None
        all_r = [r for _, _, r in tr_ratings]
        gmean = float(np.mean(all_r)) if all_r else 3.5
        sem_cache: Dict[int, Dict[int, float]] = {}

        def _sem(uid: int) -> Dict[int, float]:
            if uid not in sem_cache:
                sem_cache[uid] = semantic.content_scores_from_profile(tr_by_user.get(uid, []), use_tfidf=False)
            return sem_cache[uid]

        def _blend(uid: int) -> Dict[int, float]:
            return hybrid_blend_scores(
                movie_ids,
                len(tr_by_user.get(uid, [])),
                _sem(uid),
                gcn.predict_rating_all(uid),
                gcn.predict_rank_all(uid),
                quality_prior,
                gmean,
            )

        return RankingContext(
            movie_ids=movie_ids,
            movie_genres=movie_genres,
            train_by_user=tr_by_user,
            gcn_rating=gcn.predict_rating_all,
            gcn_rank=gcn.predict_rank_all,
            semantic=_sem,
            quality_prior=quality_prior,
            hybrid_blend=_blend,
            ease_rating=ease.predict_rating_all if ease is not None else None,
            ease_rank=ease.predict_rank_all if ease is not None else None,
        )

    return _factory


def percentile_scores(scores: Dict[int, float]) -> Dict[int, float]:
    """Đổi P(thích) sang thứ hạng phần trăm [0, 1] trong tập ứng viên của user (ổn định thang điểm)."""
    if not scores:
        return {}
    items = sorted(scores.items(), key=lambda kv: kv[1])
    n = len(items)
    if n == 1:
        return {items[0][0]: 1.0}
    return {mid: i / (n - 1) for i, (mid, _) in enumerate(items)}
