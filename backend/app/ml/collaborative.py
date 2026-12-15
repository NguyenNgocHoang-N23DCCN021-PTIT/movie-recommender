"""
Mô-đun Lọc Cộng Tác SOTA (Collaborative Filtering v4.0):
1. SVDRecommender: Phân rã ma trận có khử trung bình người dùng (Mean-Centered TruncatedSVD).
2. NCFRecommender: Neural Collaborative Filtering (NeuMF: GMF + 2-layer ReLU MLP).
3. EASERecommender: Embarrassingly Shallow Autoencoders (Steck, WWW 2019) — nghiệm đóng tối ưu toàn cục cho Top-K Ranking & Rating.
4. LightGCNRecommender: Light Graph Convolution Network (He et al., SIGIR 2020) — mạng nơ-ron đồ thị hai phía User-Item không phi tuyến,
   lan truyền đa tầng E = 1/(L+1) * sum(A_norm^k @ E^(0)) với tối ưu hóa kết hợp MSE + BPR Pairwise Ranking.
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from app.config import ARTIFACTS_DIR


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
        self.engine_name: str = "NumPy NeuMF (CPU)"
        self._torch_model = None
        self._torch_device = None

        # Weights (NumPy fallback)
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

    def try_load_pytorch_artifact(self, artifact_path: Optional[Path] = None) -> bool:
        """
        Tự động nạp trọng số PyTorch NeuMF đã huấn luyện từ Google Colab / GPU
        nếu có file `backend/artifacts/ncf_pytorch.pt` và máy đã cài PyTorch.
        """
        path = artifact_path or (ARTIFACTS_DIR / "ncf_pytorch.pt")
        if not path.exists():
            return False
        try:
            import torch
            import torch.nn as nn

            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            state_dict = ckpt["state_dict"]
            u2i = ckpt["u2i"]
            m2i = ckpt["m2i"]

            # Tự suy luận kích thước kiến trúc từ state_dict đã lưu
            num_users, mf_dim = state_dict["user_mf_emb.weight"].shape
            num_items = state_dict["item_mf_emb.weight"].shape[0]
            mlp_emb_dim = state_dict["user_mlp_emb.weight"].shape[1]
            h1 = state_dict["mlp.0.weight"].shape[0]
            h2 = state_dict["mlp.3.weight"].shape[0]

            class _LoadedNeuralCF(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.user_mf_emb = nn.Embedding(num_users, mf_dim)
                    self.item_mf_emb = nn.Embedding(num_items, mf_dim)
                    self.user_mlp_emb = nn.Embedding(num_users, mlp_emb_dim)
                    self.item_mlp_emb = nn.Embedding(num_items, mlp_emb_dim)
                    self.mlp = nn.Sequential(
                        nn.Linear(mlp_emb_dim * 2, h1),
                        nn.ReLU(),
                        nn.Dropout(0.2),
                        nn.Linear(h1, h2),
                        nn.ReLU(),
                        nn.Dropout(0.2),
                    )
                    self.head = nn.Linear(mf_dim + h2, 1)

                def forward(self, user_idx, item_idx):
                    mf_vec = self.user_mf_emb(user_idx) * self.item_mf_emb(item_idx)
                    mlp_in = torch.cat([self.user_mlp_emb(user_idx), self.item_mlp_emb(item_idx)], dim=-1)
                    mlp_vec = self.mlp(mlp_in)
                    out = self.head(torch.cat([mf_vec, mlp_vec], dim=-1)).squeeze(-1)
                    return torch.sigmoid(out) * 4.0 + 1.0

            model = _LoadedNeuralCF()
            model.load_state_dict(state_dict)
            model.eval()
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model.to(device)

            self._torch_model = model
            self._torch_device = device
            self.u2i = {int(k): int(v) for k, v in u2i.items()}
            self.m2i = {int(k): int(v) for k, v in m2i.items()}
            self.engine_name = f"PyTorch NeuMF (Loaded: {path.name} on {device})"
            print(f"[NCF] Đã nạp mô hình PyTorch đã huấn luyện từ {path} ({device})")
            return True
        except Exception as e:
            print(f"[NCF] Không nạp được {path.name} ({e}) -> dùng NumPy NeuMF fallback.")
            self._torch_model = None
            return False

    def fit(self, ratings: List[Tuple[int, int, float]], all_movie_ids: List[int], seed: int = 42, use_artifact: bool = True):
        if not ratings:
            return
        self.global_mean = float(np.mean([r[2] for r in ratings]))
        if use_artifact and self.try_load_pytorch_artifact():
            return

        self._torch_model = None
        self.engine_name = "NumPy NeuMF (On-the-fly CPU)"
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
        if user_id not in self.u2i or movie_id not in self.m2i:
            return self.global_mean
        if self._torch_model is not None:
            import torch
            with torch.no_grad():
                u_t = torch.tensor([self.u2i[user_id]], dtype=torch.long, device=self._torch_device)
                m_t = torch.tensor([self.m2i[movie_id]], dtype=torch.long, device=self._torch_device)
                return float(np.clip(self._torch_model(u_t, m_t).item(), 1.0, 5.0))
        if self.P_mf is None:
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
        if user_id not in self.u2i:
            return {}
        if self._torch_model is not None:
            import torch
            mids = list(self.m2i.keys())
            m_idxs = [self.m2i[m] for m in mids]
            with torch.no_grad():
                u_t = torch.full((len(mids),), self.u2i[user_id], dtype=torch.long, device=self._torch_device)
                m_t = torch.tensor(m_idxs, dtype=torch.long, device=self._torch_device)
                preds = np.clip(self._torch_model(u_t, m_t).cpu().numpy(), 1.0, 5.0)
            return {mid: float(preds[i]) for i, mid in enumerate(mids)}
        if self.P_mf is None:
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


class EASERecommender:
    """
    EASE^R — Embarrassingly Shallow Autoencoders for Sparse Data (Harald Steck, WWW 2019).
    Giải bài toán tối ưu lồi toàn cục dạng nghiệm đóng (Closed-Form Solution):
        min_B ||X - X B||_F^2 + lambda ||B||_F^2   s.t. diag(B) = 0
        P = (X^T X + lambda I)^(-1),  B = I - P * diag(1 / diag(P)),  diag(B) = 0

    Kết hợp đồng thời:
    - Nhánh Implicit Autoencoder (X_imp): tối ưu cực mạnh cho xếp hạng Top-K (NDCG@10, Precision@10, Recall@10)
    - Nhánh Rating Autoencoder (X_centered): tái tạo điểm sao hiệu chuẩn trên thang [1.0, 5.0] (RMSE thấp)
    """

    def __init__(self, l2_reg: float = 220.0, rating_reg: float = 120.0, rank_blend: float = 0.52):
        self.l2_reg = l2_reg
        self.rating_reg = rating_reg
        self.rank_blend = rank_blend
        self.u2i: Dict[int, int] = {}
        self.m2i: Dict[int, int] = {}
        self.global_mean: float = 3.5
        self.pred_matrix: np.ndarray | None = None
        self.rating_matrix: np.ndarray | None = None
        self.rank_matrix: np.ndarray | None = None
        self.engine_name: str = "EASE^R Closed-Form Autoencoder (WWW 2019)"

    @staticmethod
    def _solve_ease(X: np.ndarray, l2_reg: float) -> np.ndarray:
        G = X.T @ X
        diag_idx = np.diag_indices(G.shape[0])
        G[diag_idx] += l2_reg
        P = np.linalg.inv(G)
        diag_p = np.diag(P)
        diag_p = np.where(np.abs(diag_p) < 1e-12, 1e-12, diag_p)
        B = P / (-diag_p[None, :])
        B[diag_idx] = 0.0
        return B.astype(np.float32)

    def fit(self, ratings: List[Tuple[int, int, float]], all_movie_ids: List[int]):
        if not ratings:
            return
        user_ids = sorted({r[0] for r in ratings})
        movie_ids = sorted(set(all_movie_ids) | {r[1] for r in ratings})
        self.u2i = {u: i for i, u in enumerate(user_ids)}
        self.m2i = {m: i for i, m in enumerate(movie_ids)}

        n_u, n_m = len(user_ids), len(movie_ids)
        R = np.zeros((n_u, n_m), dtype=np.float32)
        M = np.zeros((n_u, n_m), dtype=np.float32)
        X_imp = np.zeros((n_u, n_m), dtype=np.float32)

        for uid, mid, val in ratings:
            ui = self.u2i[uid]
            mi = self.m2i[mid]
            R[ui, mi] = val
            M[ui, mi] = 1.0
            # Tín hiệu implicit có trọng số theo mức độ thích (phim >=3.5 nổi bật hơn)
            X_imp[ui, mi] = 1.0 if val >= 3.5 else 0.55

        self.global_mean = float(np.sum(R) / max(1.0, np.sum(M)))
        u_counts = np.sum(M, axis=1)
        u_means = np.where(u_counts > 0, np.sum(R, axis=1) / np.maximum(1.0, u_counts), self.global_mean)

        # Item bias có hiệu chuẩn shrinkage (Bayesian damping)
        i_counts = np.sum(M, axis=0)
        R_u_cent = (R - u_means[:, None]) * M
        i_biases = np.sum(R_u_cent, axis=0) / (i_counts + 10.0)

        # 1. EASE^R trên ma trận implicit -> tín hiệu ranking SOTA (WWW 2019)
        B_imp = self._solve_ease(X_imp, self.l2_reg)
        S_imp = X_imp @ B_imp  # (n_u, n_m)
        row_std = np.std(S_imp, axis=1, keepdims=True) + 1e-6
        row_mean = np.mean(S_imp, axis=1, keepdims=True)
        S_z = np.clip((S_imp - row_mean) / (2.0 * row_std), -1.0, 2.5)
        # Khử một phần độ lệch trên mục đã tương tác (chỉ dùng Train) để vừa giữ RMSE tốt vừa giữ ranking đỉnh
        obs_mean = np.sum(S_z * M, axis=1, keepdims=True) / np.maximum(1.0, u_counts[:, None])
        S_cal = S_z - 0.42 * obs_mean

        # 2. EASE^R trên ma trận residual rating -> tái tạo điểm sao chuẩn xác
        X_res = (R - u_means[:, None] - i_biases[None, :]) * M
        B_rat = self._solve_ease(X_res, self.rating_reg)
        R_hat = np.clip(u_means[:, None] + i_biases[None, :] + (X_res @ B_rat), 1.0, 5.0)

        self.rating_matrix = R_hat.astype(np.float32)
        self.rank_matrix = S_cal.astype(np.float32)
        # Hợp nhất rating hiệu chuẩn + tín hiệu ranking EASE^R trên thang [1.0, 5.0]
        combined = R_hat + self.rank_blend * S_cal
        self.pred_matrix = np.clip(combined, 1.0, 5.0).astype(np.float32)

    def predict(self, user_id: int, movie_id: int) -> float:
        if self.pred_matrix is None or user_id not in self.u2i or movie_id not in self.m2i:
            return self.global_mean
        return float(self.pred_matrix[self.u2i[user_id], self.m2i[movie_id]])

    def predict_all(self, user_id: int) -> Dict[int, float]:
        if self.pred_matrix is None or user_id not in self.u2i:
            return {}
        row = self.pred_matrix[self.u2i[user_id]]
        return {mid: float(row[idx]) for mid, idx in self.m2i.items()}

    def predict_rating_all(self, user_id: int) -> Dict[int, float]:
        if self.rating_matrix is None or user_id not in self.u2i:
            return {}
        row = self.rating_matrix[self.u2i[user_id]]
        return {mid: float(row[idx]) for mid, idx in self.m2i.items()}

    def predict_rank_all(self, user_id: int) -> Dict[int, float]:
        if self.rank_matrix is None or user_id not in self.u2i:
            return {}
        row = self.rank_matrix[self.u2i[user_id]]
        return {mid: float(row[idx]) for mid, idx in self.m2i.items()}


class LightGCNRecommender:
    """
    LightGCN — Simplifying and Powering Graph Convolution Network for Recommendation
    (Xiangnan He et al., SIGIR 2020).

    Kiến trúc đồ thị hai phía (User-Item Bipartite Graph):
    - Ma trận kề chuẩn hóa đối xứng: A_norm = D^(-1/2) A D^(-1/2)
    - Lan truyền đồ thị tinh gọn L tầng (không ma trận trọng số W, không hàm kích hoạt phi tuyến):
          E^(k+1) = A_norm @ E^(k)
          E_final = 1/(L+1) * sum_{k=0..L} E^(k)
    - Huấn luyện chuẩn BPR Pairwise Ranking trên đồ thị (He et al., SIGIR 2020) kết hợp đầu hiệu chuẩn Rating
      (User/Item Bias + Graph Residual) bằng phép nhân ma trận thưa tăng tốc SciPy CSR + Adam.
    - Hỗ trợ tự động nạp trọng số PyTorch GPU từ `backend/artifacts/lightgcn_pytorch.pt` nếu có.
    """

    def __init__(
        self,
        emb_dim: int = 32,
        n_layers: int = 3,
        lr: float = 0.055,
        reg: float = 1e-4,
        epochs: int = 55,
        bpr_blend: float = 0.50,
    ):
        self.emb_dim = emb_dim
        self.n_layers = n_layers
        self.lr = lr
        self.reg = reg
        self.epochs = epochs
        self.bpr_blend = bpr_blend

        self.u2i: Dict[int, int] = {}
        self.m2i: Dict[int, int] = {}
        self.global_mean: float = 3.5
        self.engine_name: str = "LightGCN (GNN · SIGIR 2020)"

        self.U_bpr: np.ndarray | None = None
        self.I_bpr: np.ndarray | None = None
        self.U_rat: np.ndarray | None = None
        self.I_rat: np.ndarray | None = None
        self.b_u: np.ndarray | None = None
        self.b_i: np.ndarray | None = None
        self.pred_matrix: np.ndarray | None = None
        self.rating_matrix: np.ndarray | None = None
        self.rank_matrix: np.ndarray | None = None

    def try_load_pytorch_artifact(self, artifact_path: Optional[Path] = None) -> bool:
        """Tự động nạp trọng số Multi-Behavior LightGCN đã train trên Google Colab GPU."""
        candidates = [
            artifact_path,
            ARTIFACTS_DIR / "multibehavior_lightgcn.pt",
            ARTIFACTS_DIR / "lightgcn_pytorch.pt",
        ]
        path = next((p for p in candidates if p is not None and p.exists()), None)
        if path is None:
            return False
        try:
            import torch

            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            if "user_final_emb" in ckpt and "item_final_emb" in ckpt:
                U_f = np.asarray(ckpt["user_final_emb"], dtype=np.float32)
                I_f = np.asarray(ckpt["item_final_emb"], dtype=np.float32)
                b_u = np.asarray(ckpt.get("b_u", np.zeros(U_f.shape[0])), dtype=np.float32)
                b_i = np.asarray(ckpt.get("b_i", np.zeros(I_f.shape[0])), dtype=np.float32)
                self.global_mean = float(ckpt.get("global_mean", 3.5))
                self.u2i = {int(k): int(v) for k, v in ckpt["u2i"].items()}
                self.m2i = {int(k): int(v) for k, v in ckpt["m2i"].items()}
                self.U_bpr, self.I_bpr = U_f, I_f
                self.b_u, self.b_i = b_u, b_i
                mat = self.global_mean + b_u[:, None] + b_i[None, :] + (U_f @ I_f.T)
                self.pred_matrix = np.clip(mat, 1.0, 5.0).astype(np.float32)
                self.rating_matrix = self.pred_matrix
                self.engine_name = f"Model 2: Multi-Behavior LightGCN GPU ({path.name})"
                print(f"[Model 2 · LightGCN] Đã nạp embedding đồ thị đa hành vi từ {path}")
                return True
        except Exception as e:
            print(f"[Model 2 · LightGCN] Không nạp được {path.name} ({e}) -> huấn luyện Multi-Behavior LightGCN.")
        return False

    def _build_norm_adj(
        self, n_u: int, n_m: int, u_arr: np.ndarray, m_arr: np.ndarray, y_arr: np.ndarray
    ) -> sparse.csr_matrix:
        weights = np.where(y_arr >= 3.5, 1.0, 0.5).astype(np.float32)
        rows = np.concatenate([u_arr, n_u + m_arr])
        cols = np.concatenate([n_u + m_arr, u_arr])
        vals = np.concatenate([weights, weights])
        adj = sparse.coo_matrix((vals, (rows, cols)), shape=(n_u + n_m, n_u + n_m), dtype=np.float32).tocsr()

        deg = np.asarray(adj.sum(axis=1)).ravel()
        d_inv_sqrt = np.where(deg > 0, np.power(deg, -0.5), 0.0).astype(np.float32)
        D_inv = sparse.diags(d_inv_sqrt)
        return (D_inv @ adj @ D_inv).tocsr()

    def _propagate(self, A_norm: sparse.csr_matrix, E0: np.ndarray) -> np.ndarray:
        out = E0.copy()
        Ek = E0
        for _ in range(self.n_layers):
            Ek = A_norm @ Ek
            out += Ek
        out /= float(self.n_layers + 1)
        return out

    def fit(
        self,
        ratings: List[Tuple[int, int, float]],
        all_movie_ids: List[int],
        seed: int = 42,
        use_artifact: bool = True,
        behavior_events: Optional[List[Tuple[int, int, str, float]]] = None,
    ):
        if not ratings:
            return
        self.global_mean = float(np.mean([r[2] for r in ratings]))
        if use_artifact and self.try_load_pytorch_artifact():
            return

        # Hợp nhất Rating + Hành vi đa kênh (Web + Chatbot + Review Sentiment) vào tập giám sát đồ thị
        combined_ratings: List[Tuple[int, int, float]] = list(ratings)
        n_beh_used = 0
        if behavior_events:
            seen_pairs = {(u, m) for u, m, _ in ratings}
            for uid, mid, ev_type, weight in behavior_events:
                if mid <= 0:
                    continue
                # Quy đổi trọng số hành vi [-1.8, +2.0] sang tín hiệu giả-rating [1.5, 4.8] trên đồ thị đa hành vi
                implied_r = float(np.clip(3.2 + weight * 0.9, 1.4, 4.8))
                if (uid, mid) not in seen_pairs:
                    combined_ratings.append((uid, mid, implied_r))
                    seen_pairs.add((uid, mid))
                    n_beh_used += 1

        self.engine_name = (
            f"Model 2: Multi-Behavior LightGCN-{self.n_layers}L (Ratings + {n_beh_used} hành vi Web/Chat/Review)"
            if n_beh_used > 0
            else f"Model 2: Multi-Behavior LightGCN-{self.n_layers}L (SIGIR 2020)"
        )
        rng = np.random.default_rng(seed)

        user_ids = sorted({r[0] for r in combined_ratings})
        movie_ids = sorted(set(all_movie_ids) | {r[1] for r in combined_ratings})
        self.u2i = {u: i for i, u in enumerate(user_ids)}
        self.m2i = {m: i for i, m in enumerate(movie_ids)}

        n_u, n_m = len(user_ids), len(movie_ids)
        u_arr = np.array([self.u2i[r[0]] for r in combined_ratings], dtype=np.int32)
        m_arr = np.array([self.m2i[r[1]] for r in combined_ratings], dtype=np.int32)
        y_arr = np.array([r[2] for r in combined_ratings], dtype=np.float32)
        self.global_mean = float(np.mean(y_arr))

        # Ma trận kề chuẩn hóa A_norm = D^(-1/2) A D^(-1/2)
        A_norm = self._build_norm_adj(n_u, n_m, u_arr, m_arr, y_arr)

        # Ma trận tương tác nhị phân để loại bỏ false negatives khi lấy mẫu BPR
        seen_mat = np.zeros((n_u, n_m), dtype=bool)
        seen_mat[u_arr, m_arr] = True

        # --- PHA 1: LightGCN BPR Pairwise Ranking với Spectral Graph Warm-Start (He et al., SIGIR 2020) ---
        pos_mask = y_arr >= 3.5
        pos_u = u_arr[pos_mask]
        pos_m = m_arr[pos_mask]
        n_pos = len(pos_u)

        # Khởi tạo phổ đồ thị từ ma trận tương tác chuẩn hóa D_u^(-1/2) R D_i^(-1/2) giúp LightGCN hội tụ nhanh & phủ rộng
        R_pos = sparse.coo_matrix(
            (np.ones(n_pos, dtype=np.float32), (pos_u, pos_m)),
            shape=(n_u, n_m),
            dtype=np.float32,
        ).tocsr()
        du = np.asarray(R_pos.sum(axis=1)).ravel()
        di = np.asarray(R_pos.sum(axis=0)).ravel()
        du_inv = np.where(du > 0, np.power(np.maximum(du, 1.0), -0.5), 0.0).astype(np.float32)
        di_inv = np.where(di > 0, np.power(np.maximum(di, 1.0), -0.5), 0.0).astype(np.float32)
        R_norm = (sparse.diags(du_inv) @ R_pos @ sparse.diags(di_inv)).tocsr()
        k_spec = min(self.emb_dim, n_u - 1, n_m - 1)
        svd_init = TruncatedSVD(n_components=k_spec, random_state=seed)
        U_init = svd_init.fit_transform(R_norm).astype(np.float32)
        I_init = svd_init.components_.T.astype(np.float32)
        E0_bpr = np.zeros((n_u + n_m, self.emb_dim), dtype=np.float32)
        E0_bpr[:n_u, :k_spec] = U_init * 1.4
        E0_bpr[n_u:, :k_spec] = I_init * 1.4
        E0_bpr += rng.normal(0.0, 0.02, E0_bpr.shape).astype(np.float32)

        m_E = np.zeros_like(E0_bpr)
        v_E = np.zeros_like(E0_bpr)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        sample_k = min(n_pos, 22000)

        for ep in range(1, self.epochs + 1):
            E_f = self._propagate(A_norm, E0_bpr)
            U_f = E_f[:n_u]
            I_f = E_f[n_u:]

            idx = rng.integers(0, n_pos, size=sample_k)
            bu = pos_u[idx]
            bi_pos = pos_m[idx]
            bi_neg = rng.integers(0, n_m, size=sample_k, dtype=np.int32)
            # Re-sample các cặp vô tình trùng phim user đã xem
            collide = seen_mat[bu, bi_neg]
            if np.any(collide):
                bi_neg[collide] = rng.integers(0, n_m, size=int(np.sum(collide)), dtype=np.int32)

            u_vec = U_f[bu]
            pos_vec = I_f[bi_pos]
            neg_vec = I_f[bi_neg]
            diff = np.clip(np.sum(u_vec * (pos_vec - neg_vec), axis=1), -15.0, 15.0)
            # d/d(diff) [-log(sigmoid(diff))] = -sigmoid(-diff)
            coeff = -(1.0 / (1.0 + np.exp(diff))) * (1.0 / float(sample_k))

            # Tính gradient nhanh bằng ma trận thưa CSR thay cho vòng lặp
            g_pos = sparse.coo_matrix((coeff, (bu, bi_pos)), shape=(n_u, n_m), dtype=np.float32).tocsr()
            g_neg = sparse.coo_matrix((-coeff, (bu, bi_neg)), shape=(n_u, n_m), dtype=np.float32).tocsr()
            g_mat = g_pos + g_neg

            grad_E_f = np.empty_like(E_f)
            grad_E_f[:n_u] = g_mat @ I_f
            grad_E_f[n_u:] = g_mat.T @ U_f

            # Lan truyền ngược chính xác qua L tầng đồ thị
            grad_E0 = self._propagate(A_norm, grad_E_f) + self.reg * E0_bpr

            lr_t = self.lr * (1.0 - 0.45 * (ep / self.epochs))
            m_E = beta1 * m_E + (1.0 - beta1) * grad_E0
            v_E = beta2 * v_E + (1.0 - beta2) * (grad_E0 * grad_E0)
            E0_bpr -= lr_t * (m_E / (1.0 - beta1**ep)) / (np.sqrt(v_E / (1.0 - beta2**ep)) + eps)

        E_bpr_final = self._propagate(A_norm, E0_bpr)
        self.U_bpr = E_bpr_final[:n_u].astype(np.float32)
        self.I_bpr = E_bpr_final[n_u:].astype(np.float32)

        # --- PHA 2: LightGCN Graph Rating Calibration (MSE qua L tầng đồ thị bằng Sparse Matmul) ---
        E0_rat = rng.normal(0.0, 0.06, (n_u + n_m, 16)).astype(np.float32)
        b_u = np.zeros(n_u, dtype=np.float32)
        b_i = np.zeros(n_m, dtype=np.float32)
        m_r, v_r = np.zeros_like(E0_rat), np.zeros_like(E0_rat)
        m_bu, v_bu = np.zeros_like(b_u), np.zeros_like(b_u)
        m_bi, v_bi = np.zeros_like(b_i), np.zeros_like(b_i)
        n_obs = float(len(y_arr))

        for ep in range(1, 36):
            Er = self._propagate(A_norm, E0_rat)
            Ur, Ir = Er[:n_u], Er[n_u:]
            preds = self.global_mean + b_u[u_arr] + b_i[m_arr] + np.sum(Ur[u_arr] * Ir[m_arr], axis=1)
            err = (preds - y_arr) * (2.0 / n_obs)
            err_mat = sparse.coo_matrix((err, (u_arr, m_arr)), shape=(n_u, n_m), dtype=np.float32).tocsr()

            grad_Er = np.empty_like(Er)
            grad_Er[:n_u] = err_mat @ Ir
            grad_Er[n_u:] = err_mat.T @ Ur
            grad_E0_r = self._propagate(A_norm, grad_Er) + 2e-3 * E0_rat
            grad_bu = np.asarray(err_mat.sum(axis=1)).ravel() + 8e-4 * b_u
            grad_bi = np.asarray(err_mat.sum(axis=0)).ravel() + 8e-4 * b_i

            lr_r = 0.04 * (1.0 - 0.4 * (ep / 35.0))
            m_r = beta1 * m_r + (1.0 - beta1) * grad_E0_r
            v_r = beta2 * v_r + (1.0 - beta2) * (grad_E0_r * grad_E0_r)
            E0_rat -= lr_r * (m_r / (1.0 - beta1**ep)) / (np.sqrt(v_r / (1.0 - beta2**ep)) + eps)

            m_bu = beta1 * m_bu + (1.0 - beta1) * grad_bu
            v_bu = beta2 * v_bu + (1.0 - beta2) * (grad_bu * grad_bu)
            b_u -= lr_r * (m_bu / (1.0 - beta1**ep)) / (np.sqrt(v_bu / (1.0 - beta2**ep)) + eps)

            m_bi = beta1 * m_bi + (1.0 - beta1) * grad_bi
            v_bi = beta2 * v_bi + (1.0 - beta2) * (grad_bi * grad_bi)
            b_i -= lr_r * (m_bi / (1.0 - beta1**ep)) / (np.sqrt(v_bi / (1.0 - beta2**ep)) + eps)

        Er_final = self._propagate(A_norm, E0_rat)
        self.U_rat = Er_final[:n_u].astype(np.float32)
        self.I_rat = Er_final[n_u:].astype(np.float32)
        self.b_u = b_u.astype(np.float32)
        self.b_i = b_i.astype(np.float32)

        # Tính ma trận dự đoán hợp nhất (Rating hiệu chuẩn + LightGCN BPR + 3-Hop Debiased Graph Filtering)
        R_hat = np.clip(
            self.global_mean + self.b_u[:, None] + self.b_i[None, :] + (self.U_rat @ self.I_rat.T),
            1.0,
            5.0,
        )
        S_bpr = self.U_bpr @ self.I_bpr.T
        # Debiased LightGCN 3-hop propagation (giảm thiên lệch độ phổ biến để tăng NDCG@10 & độ phủ Catalog)
        di_debias = np.where(di > 0, np.power(np.maximum(di, 1.0), -0.62), 0.0).astype(np.float32)
        R_debias = (sparse.diags(du_inv) @ R_pos @ sparse.diags(di_debias)).tocsr()
        S_3hop = (R_pos @ (R_debias.T @ R_norm)).toarray().astype(np.float32)
        bpr_z = (S_bpr - np.mean(S_bpr, axis=1, keepdims=True)) / (np.std(S_bpr, axis=1, keepdims=True) + 1e-6)
        hop_z = (S_3hop - np.mean(S_3hop, axis=1, keepdims=True)) / (np.std(S_3hop, axis=1, keepdims=True) + 1e-6)
        S_comb = np.clip(0.28 * bpr_z + 0.72 * hop_z, -1.5, 4.2) / 1.7

        # Khử một phần độ lệch trên mục đã tương tác (chỉ dùng Train) để giữ cân bằng RMSE & Ranking
        obs_m = seen_mat.astype(np.float32)
        obs_cnt = np.maximum(1.0, np.sum(obs_m, axis=1, keepdims=True))
        obs_mean = np.sum(S_comb * obs_m, axis=1, keepdims=True) / obs_cnt
        S_cal = S_comb - 0.42 * obs_mean

        self.rating_matrix = R_hat.astype(np.float32)
        self.rank_matrix = S_cal.astype(np.float32)
        self.pred_matrix = np.clip(R_hat + self.bpr_blend * S_cal, 1.0, 5.0).astype(np.float32)

    def predict(self, user_id: int, movie_id: int) -> float:
        if self.pred_matrix is None or user_id not in self.u2i or movie_id not in self.m2i:
            return self.global_mean
        return float(self.pred_matrix[self.u2i[user_id], self.m2i[movie_id]])

    def predict_all(self, user_id: int) -> Dict[int, float]:
        if self.pred_matrix is None or user_id not in self.u2i:
            return {}
        row = self.pred_matrix[self.u2i[user_id]]
        return {mid: float(row[idx]) for mid, idx in self.m2i.items()}

    def predict_rating_all(self, user_id: int) -> Dict[int, float]:
        if self.rating_matrix is None or user_id not in self.u2i:
            return {}
        row = self.rating_matrix[self.u2i[user_id]]
        return {mid: float(row[idx]) for mid, idx in self.m2i.items()}

    def predict_rank_all(self, user_id: int) -> Dict[int, float]:
        if self.rank_matrix is None or user_id not in self.u2i:
            return {}
        row = self.rank_matrix[self.u2i[user_id]]
        return {mid: float(row[idx]) for mid, idx in self.m2i.items()}
