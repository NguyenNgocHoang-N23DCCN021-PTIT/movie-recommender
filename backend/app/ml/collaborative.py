"""
Mô-đun Lọc Cộng Tác (Collaborative Filtering):
1. SVDRecommender: Phân rã ma trận có khử trung bình người dùng (Mean-Centered TruncatedSVD).
2. NCFRecommender: Neural Collaborative Filtering (NeuMF: GMF + 2-layer ReLU MLP)
   được huấn luyện bằng mini-batch SGD + momentum để học tương tác phi tuyến User-Movie.
"""

from __future__ import annotations
from typing import Dict, List, Tuple
import numpy as np
from sklearn.decomposition import TruncatedSVD


class SVDRecommender:
    def __init__(self, n_factors: int = 16):
        self.n_factors = n_factors
        self.u2i: Dict[int, int] = {}
        self.m2i: Dict[int, int] = {}
        self.user_means: np.ndarray | None = None
        self.global_mean: float = 3.5
        self.pred_matrix: np.ndarray | None = None

    def fit(self, ratings: List[Tuple[int, int, float]], all_movie_ids: List[int]):
        if not ratings:
            return
        user_ids = sorted({r[0] for r in ratings})
        movie_ids = sorted(set(all_movie_ids) | {r[1] for r in ratings})
        self.u2i = {u: i for i, u in enumerate(user_ids)}
        self.m2i = {m: i for i, m in enumerate(movie_ids)}

        n_u, n_m = len(user_ids), len(movie_ids)
        R = np.zeros((n_u, n_m), dtype=np.float32)
        mask = np.zeros((n_u, n_m), dtype=np.float32)

        for uid, mid, val in ratings:
            R[self.u2i[uid], self.m2i[mid]] = val
            mask[self.u2i[uid], self.m2i[mid]] = 1.0

        self.global_mean = float(np.sum(R) / max(1.0, np.sum(mask)))
        counts = np.sum(mask, axis=1)
        self.user_means = np.where(counts > 0, np.sum(R, axis=1) / np.maximum(1.0, counts), self.global_mean)

        # Khử trung bình trên các ô đã đánh giá; ô chưa đánh giá = 0 (tương ứng user mean)
        R_centered = (R - self.user_means[:, None]) * mask

        k = min(self.n_factors, n_u - 1, n_m - 1)
        if k < 1:
            self.pred_matrix = np.tile(self.user_means[:, None], (1, n_m))
            return

        svd = TruncatedSVD(n_components=k, random_state=42)
        U = svd.fit_transform(R_centered)
        Vt = svd.components_
        reconstructed = U @ Vt + self.user_means[:, None]
        self.pred_matrix = np.clip(reconstructed, 1.0, 5.0)

    def predict(self, user_id: int, movie_id: int) -> float:
        if self.pred_matrix is None or user_id not in self.u2i or movie_id not in self.m2i:
            return self.global_mean
        return float(self.pred_matrix[self.u2i[user_id], self.m2i[movie_id]])

    def predict_all(self, user_id: int) -> Dict[int, float]:
        if self.pred_matrix is None or user_id not in self.u2i:
            return {}
        row = self.pred_matrix[self.u2i[user_id]]
        return {mid: float(row[idx]) for mid, idx in self.m2i.items()}


class NCFRecommender:
    """
    Neural Collaborative Filtering (NeuMF: kết hợp Generalized Matrix Factorization + MLP phi tuyến).
    Chạy nhanh trên CPU bằng NumPy (tối ưu vector hóa) để phục vụ train real-time & demo mượt mà.
    """

    def __init__(self, emb_dim: int = 16, hidden_dim: int = 16, lr: float = 0.015, reg: float = 0.015, epochs: int = 18):
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.reg = reg
        self.epochs = epochs

        self.u2i: Dict[int, int] = {}
        self.m2i: Dict[int, int] = {}
        self.global_mean: float = 3.5

        # Weights
        self.P_mf: np.ndarray | None = None
        self.Q_mf: np.ndarray | None = None
        self.P_mlp: np.ndarray | None = None
        self.Q_mlp: np.ndarray | None = None
        self.b_u: np.ndarray | None = None
        self.b_i: np.ndarray | None = None
        self.W1: np.ndarray | None = None
        self.b1: np.ndarray | None = None
        self.W_out: np.ndarray | None = None
        self.b_out: float = 0.0

    def fit(self, ratings: List[Tuple[int, int, float]], all_movie_ids: List[int], seed: int = 42):
        if not ratings:
            return
        rng = np.random.default_rng(seed)

        user_ids = sorted({r[0] for r in ratings})
        movie_ids = sorted(set(all_movie_ids) | {r[1] for r in ratings})
        self.u2i = {u: i for i, u in enumerate(user_ids)}
        self.m2i = {m: i for i, m in enumerate(movie_ids)}

        n_u, n_m = len(user_ids), len(movie_ids)
        d = self.emb_dim
        h = self.hidden_dim

        u_arr = np.array([self.u2i[r[0]] for r in ratings], dtype=np.int32)
        m_arr = np.array([self.m2i[r[1]] for r in ratings], dtype=np.int32)
        y_arr = np.array([r[2] for r in ratings], dtype=np.float32)
        self.global_mean = float(np.mean(y_arr))

        # Khởi tạo tham số
        self.P_mf = rng.normal(0, 0.1, (n_u, d)).astype(np.float32)
        self.Q_mf = rng.normal(0, 0.1, (n_m, d)).astype(np.float32)
        self.P_mlp = rng.normal(0, 0.1, (n_u, d)).astype(np.float32)
        self.Q_mlp = rng.normal(0, 0.1, (n_m, d)).astype(np.float32)
        self.b_u = np.zeros(n_u, dtype=np.float32)
        self.b_i = np.zeros(n_m, dtype=np.float32)

        self.W1 = rng.normal(0, np.sqrt(2.0 / (2 * d)), (2 * d, h)).astype(np.float32)
        self.b1 = np.zeros(h, dtype=np.float32)
        self.W_out = rng.normal(0, 0.1, (d + h,)).astype(np.float32)
        self.b_out = self.global_mean

        batch_size = 128
        n_samples = len(y_arr)

        for _ in range(self.epochs):
            perm = rng.permutation(n_samples)
            u_s, m_s, y_s = u_arr[perm], m_arr[perm], y_arr[perm]

            for start in range(0, n_samples, batch_size):
                bu = u_s[start : start + batch_size]
                bm = m_s[start : start + batch_size]
                by = y_s[start : start + batch_size]
                bs = len(by)

                # Forward: GMF branch
                p_mf = self.P_mf[bu]
                q_mf = self.Q_mf[bm]
                gmf = p_mf * q_mf  # (bs, d)

                # Forward: MLP branch
                p_mlp = self.P_mlp[bu]
                q_mlp = self.Q_mlp[bm]
                mlp_in = np.concatenate([p_mlp, q_mlp], axis=1)  # (bs, 2d)
                z1 = mlp_in @ self.W1 + self.b1
                h1 = np.maximum(0.0, z1)  # ReLU

                # NeuMF fusion
                feat = np.concatenate([gmf, h1], axis=1)  # (bs, d + h)
                preds = feat @ self.W_out + self.b_out + self.b_u[bu] + self.b_i[bm]

                err = (preds - by) / bs  # dL/dpred (MSE/2)

                # Gradients output layer
                dW_out = feat.T @ err + self.reg * self.W_out
                db_out = float(np.sum(err))

                dfeat = np.outer(err, self.W_out)
                dgmf = dfeat[:, :d]
                dh1 = dfeat[:, d:]
                dz1 = dh1 * (z1 > 0).astype(np.float32)

                dW1 = mlp_in.T @ dz1 + self.reg * self.W1
                db1 = np.sum(dz1, axis=0)
                dmlp_in = dz1 @ self.W1.T

                dp_mlp = dmlp_in[:, :d]
                dq_mlp = dmlp_in[:, d:]
                dp_mf = dgmf * q_mf
                dq_mf = dgmf * p_mf

                # Update weights
                self.W_out -= self.lr * dW_out
                self.b_out -= self.lr * db_out
                self.W1 -= self.lr * dW1
                self.b1 -= self.lr * db1

                # Sparse embedding updates (np.add.at để tránh overwrite trùng index trong batch)
                np.add.at(self.b_u, bu, -self.lr * (err + self.reg * self.b_u[bu]))
                np.add.at(self.b_i, bm, -self.lr * (err + self.reg * self.b_i[bm]))
                np.add.at(self.P_mf, bu, -self.lr * (dp_mf + self.reg * p_mf))
                np.add.at(self.Q_mf, bm, -self.lr * (dq_mf + self.reg * q_mf))
                np.add.at(self.P_mlp, bu, -self.lr * (dp_mlp + self.reg * p_mlp))
                np.add.at(self.Q_mlp, bm, -self.lr * (dq_mlp + self.reg * q_mlp))

    def predict(self, user_id: int, movie_id: int) -> float:
        if self.P_mf is None or user_id not in self.u2i or movie_id not in self.m2i:
            return self.global_mean
        ui = self.u2i[user_id]
        mi = self.m2i[movie_id]
        gmf = self.P_mf[ui] * self.Q_mf[mi]
        mlp_in = np.concatenate([self.P_mlp[ui], self.Q_mlp[mi]])
        h1 = np.maximum(0.0, mlp_in @ self.W1 + self.b1)
        feat = np.concatenate([gmf, h1])
        val = float(feat @ self.W_out + self.b_out + self.b_u[ui] + self.b_i[mi])
        return float(np.clip(val, 1.0, 5.0))

    def predict_all(self, user_id: int) -> Dict[int, float]:
        if self.P_mf is None or user_id not in self.u2i:
            return {}
        ui = self.u2i[user_id]
        n_m = len(self.m2i)
        p_mf = np.repeat(self.P_mf[ui : ui + 1], n_m, axis=0)
        gmf = p_mf * self.Q_mf
        p_mlp = np.repeat(self.P_mlp[ui : ui + 1], n_m, axis=0)
        mlp_in = np.concatenate([p_mlp, self.Q_mlp], axis=1)
        h1 = np.maximum(0.0, mlp_in @ self.W1 + self.b1)
        feat = np.concatenate([gmf, h1], axis=1)
        preds = np.clip(feat @ self.W_out + self.b_out + self.b_u[ui] + self.b_i, 1.0, 5.0)
        return {mid: float(preds[idx]) for mid, idx in self.m2i.items()}
