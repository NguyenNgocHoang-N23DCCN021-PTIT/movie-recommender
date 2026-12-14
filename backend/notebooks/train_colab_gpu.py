"""
Script huấn luyện Deep Learning & Vietnamese NLP trên GPU (Google Colab / GTX 1650):
1. Tạo Vietnamese Semantic Embeddings bằng `BAAI/bge-m3` hoặc `bkai-foundation-models/vietnamese-bi-encoder`
2. Xây dựng FAISS Vector Index
3. Huấn luyện PyTorch Neural Collaborative Filtering (NCF - GMF + MLP)
4. Chạy kiểm thử PhoBERT Vietnamese Sentiment (`wonrax/phobert-base-vietnamese-sentiment`)

Chạy trên Colab:
    !pip install torch transformers sentence-transformers faiss-cpu scikit-learn pandas
    !python train_colab_gpu.py
"""

import json
import sqlite3
from pathlib import Path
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
        mf_dim: int = 32,
        mlp_dims=(64, 32, 16),
        dropout: float = 0.2,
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
        return torch.sigmoid(out) * 4.0 + 1.0  # Scale về [1.0, 5.0]


def train_ncf_gpu(db_path: Path, artifacts_dir: Path, epochs: int = 20):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị huấn luyện: {device}")

    conn = sqlite3.connect(db_path)
    rows = conn.execute("SELECT user_id, movie_id, rating FROM ratings").fetchall()
    conn.close()

    user_ids = sorted({r[0] for r in rows})
    movie_ids = sorted({r[1] for r in rows})
    u2i = {u: i for i, u in enumerate(user_ids)}
    m2i = {m: i for i, m in enumerate(movie_ids)}

    u_arr = torch.tensor([u2i[r[0]] for r in rows], dtype=torch.long)
    m_arr = torch.tensor([m2i[r[1]] for r in rows], dtype=torch.long)
    y_arr = torch.tensor([r[2] for r in rows], dtype=torch.float32)

    ds = TensorDataset(u_arr, m_arr, y_arr)
    loader = DataLoader(ds, batch_size=128, shuffle=True)

    model = NeuralCF(len(user_ids), len(movie_ids)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bu, bm, by in loader:
            bu, bm, by = bu.to(device), bm.to(device), by.to(device)
            optimizer.zero_grad()
            pred = model(bu, bm)
            loss = loss_fn(pred, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(by)
        rmse = np.sqrt(total_loss / len(rows))
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{epochs} - Train RMSE: {rmse:.4f}")

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": model.state_dict(), "u2i": u2i, "m2i": m2i},
        artifacts_dir / "ncf_pytorch.pt",
    )
    print(f"Đã lưu mô hình NCF PyTorch tại {artifacts_dir / 'ncf_pytorch.pt'}")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    train_ncf_gpu(base / "data" / "cinemind.db", base / "artifacts")
