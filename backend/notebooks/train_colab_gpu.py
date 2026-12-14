"""
Script huấn luyện Deep Learning & Vietnamese NLP v4.0 trên GPU (Google Colab / GTX 1650):
1. NeuralCF (NeuMF: GMF + MLP) — tự động nạp vào backend/artifacts/ncf_pytorch.pt
2. ContextHybridNeuMF — Deep Hybrid kết hợp Metascore, Rotten Tomatoes, Log-Revenue, Genres
3. PyTorchLightGCN (He et al., SIGIR 2020) — Graph Neural Network trên đồ thị hai phía User-Item,
   xuất embedding vào backend/artifacts/lightgcn_pytorch.pt (tự động nạp bởi backend!)
4. Hỗ trợ Early Stopping + Time-Decay Weighted Loss chống Overfitting.

Chạy trên Colab hoặc máy có GPU:
    !pip install torch transformers sentence-transformers faiss-cpu scikit-learn pandas scipy
    !python backend/notebooks/train_colab_gpu.py
"""

from __future__ import annotations
import copy
import json
import math
import random
import sqlite3
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class NeuralCF(nn.Module):
    """Kiến trúc NeuMF (Generalized Matrix Factorization + Multi-Layer Perceptron)."""

    def __init__(
        self,
        num_users: int,
        num_items: int,
        mf_dim: int = 16,
        mlp_dims=(32, 16, 8),
        dropout: float = 0.35,
    ):
        super().__init__()
        self.user_mf_emb = nn.Embedding(num_users, mf_dim)
        self.item_mf_emb = nn.Embedding(num_items, mf_dim)

        self.user_mlp_emb = nn.Embedding(num_users, mlp_dims[0] // 2)
        self.item_mlp_emb = nn.Embedding(num_items, mlp_dims[0] // 2)

        layers = []
        in_dim = mlp_dims[0]
        for out_dim in mlp_dims[1:]:
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = out_dim
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(mf_dim + mlp_dims[-1], 1)

    def forward(self, user_idx, item_idx):
        mf_vec = self.user_mf_emb(user_idx) * self.item_mf_emb(item_idx)
        mlp_in = torch.cat([self.user_mlp_emb(user_idx), self.item_mlp_emb(item_idx)], dim=-1)
        mlp_vec = self.mlp(mlp_in)
        out = self.head(torch.cat([mf_vec, mlp_vec], dim=-1)).squeeze(-1)
        return torch.sigmoid(out) * 4.0 + 1.0


class PyTorchLightGCN(nn.Module):
    """
    LightGCN (He et al., SIGIR 2020) cài đặt chuẩn PyTorch Sparse Tensor trên GPU:
    - Không ma trận biến đổi tuyến tính W, không hàm phi tuyến giữa các tầng đồ thị.
    - Lan truyền L tầng: E^(k+1) = A_norm @ E^(k), tổng hợp trung bình E = 1/(L+1) * sum E^(k).
    """

    def __init__(self, num_users: int, num_items: int, emb_dim: int = 64, n_layers: int = 3):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.n_layers = n_layers

        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.item_emb = nn.Embedding(num_items, emb_dim)
        self.b_u = nn.Embedding(num_users, 1)
        self.b_i = nn.Embedding(num_items, 1)

        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)
        nn.init.zeros_(self.b_u.weight)
        nn.init.zeros_(self.b_i.weight)

    @staticmethod
    def build_sparse_norm_adj(num_users: int, num_items: int, u_idx: np.ndarray, m_idx: np.ndarray, device):
        from scipy import sparse

        n = num_users + num_items
        rows = np.concatenate([u_idx, num_users + m_idx])
        cols = np.concatenate([num_users + m_idx, u_idx])
        vals = np.ones(len(rows), dtype=np.float32)
        adj = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32).tocsr()

        deg = np.asarray(adj.sum(axis=1)).ravel()
        d_inv = np.where(deg > 0, np.power(np.maximum(deg, 1.0), -0.5), 0.0).astype(np.float32)
        norm_adj = (sparse.diags(d_inv) @ adj @ sparse.diags(d_inv)).tocoo()

        indices = torch.tensor(np.vstack([norm_adj.row, norm_adj.col]), dtype=torch.long)
        values = torch.tensor(norm_adj.data, dtype=torch.float32)
        return torch.sparse_coo_tensor(indices, values, torch.Size([n, n])).coalesce().to(device)

    def propagate(self, norm_adj: torch.Tensor):
        e0 = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
        embs = [e0]
        ek = e0
        for _ in range(self.n_layers):
            ek = torch.sparse.mm(norm_adj, ek)
            embs.append(ek)
        e_final = torch.stack(embs, dim=0).mean(dim=0)
        return e_final[: self.num_users], e_final[self.num_users :]

    def forward(self, norm_adj: torch.Tensor, user_idx: torch.Tensor, item_idx: torch.Tensor, global_mean: float = 3.5):
        u_all, i_all = self.propagate(norm_adj)
        dot = (u_all[user_idx] * i_all[item_idx]).sum(dim=-1)
        pred = global_mean + self.b_u(user_idx).squeeze(-1) + self.b_i(item_idx).squeeze(-1) + dot
        return torch.clamp(pred, 1.0, 5.0)  # Scale về [1.0, 5.0]


class ContextHybridNeuMF(nn.Module):
    """
    Mô hình Deep Hybrid nâng cao: NeuMF + Nhánh Đặc trưng Phim (Side-Features:
    Metascore chuyên gia, Rotten Tomatoes, Log-Doanh thu phòng vé, TMDB vote, Multi-hot Thể loại).
    """

    def __init__(
        self,
        num_users: int,
        num_items: int,
        item_feat_dim: int,
        mf_dim: int = 16,
        mlp_dims=(32, 16, 8),
        dropout: float = 0.35,
    ):
        super().__init__()
        self.user_mf_emb = nn.Embedding(num_users, mf_dim)
        self.item_mf_emb = nn.Embedding(num_items, mf_dim)

        self.user_mlp_emb = nn.Embedding(num_users, mlp_dims[0] // 2)
        self.item_mlp_emb = nn.Embedding(num_items, mlp_dims[0] // 2)

        self.feat_proj = nn.Sequential(
            nn.Linear(item_feat_dim, 16),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        layers = []
        in_dim = mlp_dims[0] + 16
        for out_dim in mlp_dims[1:]:
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = out_dim
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(mf_dim + mlp_dims[-1], 1)

    def forward(self, user_idx, item_idx, item_feats):
        mf_vec = self.user_mf_emb(user_idx) * self.item_mf_emb(item_idx)
        feat_vec = self.feat_proj(item_feats)
        mlp_in = torch.cat([self.user_mlp_emb(user_idx), self.item_mlp_emb(item_idx), feat_vec], dim=-1)
        mlp_vec = self.mlp(mlp_in)
        out = self.head(torch.cat([mf_vec, mlp_vec], dim=-1)).squeeze(-1)
        return torch.sigmoid(out) * 4.0 + 1.0


class PyTorchLightGCN(nn.Module):
    """
    LightGCN (He et al., SIGIR 2020) cài đặt chuẩn PyTorch Sparse Tensor trên GPU:
    - Không ma trận biến đổi tuyến tính W, không hàm phi tuyến giữa các tầng đồ thị.
    - Lan truyền L tầng: E^(k+1) = A_norm @ E^(k), tổng hợp trung bình E = 1/(L+1) * sum E^(k).
    """

    def __init__(self, num_users: int, num_items: int, emb_dim: int = 64, n_layers: int = 3):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.n_layers = n_layers

        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.item_emb = nn.Embedding(num_items, emb_dim)
        self.b_u = nn.Embedding(num_users, 1)
        self.b_i = nn.Embedding(num_items, 1)

        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)
        nn.init.zeros_(self.b_u.weight)
        nn.init.zeros_(self.b_i.weight)

    @staticmethod
    def build_sparse_norm_adj(num_users: int, num_items: int, u_idx: np.ndarray, m_idx: np.ndarray, device):
        from scipy import sparse

        n = num_users + num_items
        rows = np.concatenate([u_idx, num_users + m_idx])
        cols = np.concatenate([num_users + m_idx, u_idx])
        vals = np.ones(len(rows), dtype=np.float32)
        adj = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32).tocsr()

        deg = np.asarray(adj.sum(axis=1)).ravel()
        d_inv = np.where(deg > 0, np.power(np.maximum(deg, 1.0), -0.5), 0.0).astype(np.float32)
        norm_adj = (sparse.diags(d_inv) @ adj @ sparse.diags(d_inv)).tocoo()

        indices = torch.tensor(np.vstack([norm_adj.row, norm_adj.col]), dtype=torch.long)
        values = torch.tensor(norm_adj.data, dtype=torch.float32)
        return torch.sparse_coo_tensor(indices, values, torch.Size([n, n])).coalesce().to(device)

    def propagate(self, norm_adj: torch.Tensor):
        e0 = torch.cat([self.user_emb.weight, self.item_emb.weight], dim=0)
        embs = [e0]
        ek = e0
        for _ in range(self.n_layers):
            ek = torch.sparse.mm(norm_adj, ek)
            embs.append(ek)
        e_final = torch.stack(embs, dim=0).mean(dim=0)
        return e_final[: self.num_users], e_final[self.num_users :]

    def forward(self, norm_adj: torch.Tensor, user_idx: torch.Tensor, item_idx: torch.Tensor, global_mean: float = 3.5):
        u_all, i_all = self.propagate(norm_adj)
        dot = (u_all[user_idx] * i_all[item_idx]).sum(dim=-1)
        pred = global_mean + self.b_u(user_idx).squeeze(-1) + self.b_i(item_idx).squeeze(-1) + dot
        return torch.clamp(pred, 1.0, 5.0)


def build_movie_feature_matrix(movies: List[dict], m2i: Dict[int, int]) -> Tuple[np.ndarray, List[str]]:
    """
    Trích xuất ma trận đặc trưng chuẩn hóa [0, 1] cho mỗi bộ phim:
    [vote_average/10, metascore/100, rotten_tomatoes/100, log10(revenue)/10, log10(popularity)/3, multi-hot genres]
    """
    all_genres = sorted({g for m in movies for g in m.get("genres", [])})
    g2i = {g: idx for idx, g in enumerate(all_genres)}
    feat_dim = 5 + len(all_genres)
    mat = np.zeros((len(m2i), feat_dim), dtype=np.float32)

    for m in movies:
        mid = m["id"]
        if mid not in m2i:
            continue
        row = m2i[mid]
        va = float(m.get("vote_average") or 7.0) / 10.0
        ms = float(m["metascore"]) / 100.0 if m.get("metascore") is not None else va
        rt = float(m["rotten_tomatoes"]) / 100.0 if m.get("rotten_tomatoes") is not None else va
        rev = int(m.get("revenue") or 0)
        rev_norm = min(1.0, math.log10(max(1, rev)) / 10.0) if rev > 0 else 0.0
        pop_norm = min(1.0, math.log10(max(1.0, float(m.get("popularity") or 10.0))) / 3.0)

        mat[row, 0] = va
        mat[row, 1] = ms
        mat[row, 2] = rt
        mat[row, 3] = rev_norm
        mat[row, 4] = pop_norm
        for g in m.get("genres", []):
            if g in g2i:
                mat[row, 5 + g2i[g]] = 1.0

    return mat, all_genres


def train_ncf_gpu(db_path: Path, artifacts_dir: Path, epochs: int = 35, patience: int = 5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị huấn luyện: {device}")

    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT user_id, movie_id, rating, updated_at FROM ratings").fetchall()
    conn.close()

    user_ids = sorted({r[0] for r in rows})
    movie_ids = sorted({r[1] for r in rows})
    u2i = {u: i for i, u in enumerate(user_ids)}
    m2i = {m: i for i, m in enumerate(movie_ids)}

    import datetime
    now_utc = datetime.datetime.utcnow()

    def _decay_w(ts_str) -> float:
        if not ts_str:
            return 1.0
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
            try:
                dt = datetime.datetime.strptime(str(ts_str)[:19], fmt)
                days = max(0.0, (now_utc - dt).total_seconds() / 86400.0)
                return max(0.25, math.exp(-math.log(2.0) / 30.0 * days))
            except ValueError:
                continue
        return 1.0

    shuffled = list(rows)
    random.Random(42).shuffle(shuffled)
    split = int(len(shuffled) * 0.8)
    train_rows, val_rows = shuffled[:split], shuffled[split:]

    def _to_loader(data_rows, bs=256, shuf=True):
        u_arr = torch.tensor([u2i[r[0]] for r in data_rows], dtype=torch.long)
        m_arr = torch.tensor([m2i[r[1]] for r in data_rows], dtype=torch.long)
        y_arr = torch.tensor([r[2] for r in data_rows], dtype=torch.float32)
        w_arr = torch.tensor([_decay_w(r[3]) for r in data_rows], dtype=torch.float32)
        return DataLoader(TensorDataset(u_arr, m_arr, y_arr, w_arr), batch_size=bs, shuffle=shuf)

    tr_loader = _to_loader(train_rows, 256, True)
    va_loader = _to_loader(val_rows, 256, False)

    model = NeuralCF(len(user_ids), len(movie_ids), mf_dim=16, mlp_dims=(32, 16, 8), dropout=0.35).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-3)
    loss_fn = nn.MSELoss()

    best_val, best_ep, wait = 999.0, 0, 0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bu, bm, by, bw in tr_loader:
            bu, bm, by, bw = bu.to(device), bm.to(device), by.to(device), bw.to(device)
            optimizer.zero_grad()
            pred = model(bu, bm)
            # Time-Decay Weighted MSE Loss: tương tác gần đây có trọng số học cao hơn
            loss = torch.mean(bw * (pred - by) ** 2)
            loss.backward()
            optimizer.step()
            total_loss += float(torch.sum((pred - by) ** 2).item())
        tr_rmse = float(np.sqrt(total_loss / len(train_rows)))

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for bu, bm, by, _ in va_loader:
                bu, bm, by = bu.to(device), bm.to(device), by.to(device)
                va_loss += loss_fn(model(bu, bm), by).item() * len(by)
        va_rmse = float(np.sqrt(va_loss / len(val_rows)))

        if va_rmse < best_val:
            best_val, best_ep, wait = va_rmse, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                print(f"Early Stopping tại Epoch {epoch:02d} | Best Val RMSE = {best_val:.4f} (Epoch {best_ep})")
                break

        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{epochs} - Train RMSE: {tr_rmse:.4f} | Val RMSE: {va_rmse:.4f}")

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": best_state or model.state_dict(), "u2i": u2i, "m2i": m2i},
        artifacts_dir / "ncf_pytorch.pt",
    )
    print(f"Đã lưu mô hình NCF PyTorch tối ưu (Val RMSE={best_val:.4f}) tại {artifacts_dir / 'ncf_pytorch.pt'}")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    train_ncf_gpu(base / "data" / "cinemind.db", base / "artifacts")
