"""
KHỐI 1a — Huấn luyện & Tinh chỉnh PyTorch LightGCN (Graph Neural Network · SIGIR 2020) trên GPU.
Độc lập hoàn toàn: chỉ cần đọc thư mục `./dataset/` cùng cấp.

Đầu vào:
  - ./dataset/movies.csv
  - ./dataset/ratings_train.csv
  - ./dataset/ratings_test.csv
Đầu ra (copy vào `backend/artifacts/` để hệ thống tự động nạp):
  - ./output/lightgcn_pytorch.pt
  - ./output/lightgcn_tuning_results.csv
  - ./output/lightgcn_learning_curve.png
"""

from __future__ import annotations
import copy
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
import torch
import torch.nn as nn
import matplotlib.pyplot as plt


class PyTorchLightGCN(nn.Module):
    """LightGCN chuẩn (He et al., SIGIR 2020): Lan truyền đồ thị hai phía L tầng không ma trận W, không phi tuyến."""

    def __init__(self, num_users: int, num_items: int, emb_dim: int = 64, n_layers: int = 3):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.n_layers = n_layers

        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.item_emb = nn.Embedding(num_items, emb_dim)
        self.b_u = nn.Embedding(num_users, 1)
        self.b_i = nn.Embedding(num_items, 1)

        nn.init.normal_(self.user_emb.weight, std=0.08)
        nn.init.normal_(self.item_emb.weight, std=0.08)
        nn.init.zeros_(self.b_u.weight)
        nn.init.zeros_(self.b_i.weight)

    @staticmethod
    def build_sparse_norm_adj(num_users: int, num_items: int, u_idx: np.ndarray, m_idx: np.ndarray, device):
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


def _ndcg_at_k(recommended, relevant, k=10):
    dcg = sum(1.0 / math.log2(i + 2) for i, mid in enumerate(recommended[:k]) if mid in relevant)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_lightgcn(u_emb, i_emb, b_u, b_i, global_mean, u2i, m2i, train_df, test_df, k=10):
    pred_mat = np.clip(global_mean + b_u[:, None] + b_i[None, :] + (u_emb @ i_emb.T), 1.0, 5.0)
    tr_seen = defaultdict(set)
    for u, m in zip(train_df["user_id"], train_df["movie_id"]):
        tr_seen[int(u)].add(int(m))

    test_by_u = defaultdict(list)
    for u, m, r in zip(test_df["user_id"], test_df["movie_id"], test_df["rating"]):
        test_by_u[int(u)].append((int(m), float(r)))

    sq_errs, abs_errs, precs, recs, ndcgs = [], [], [], [], []
    all_mids = list(m2i.keys())
    for u, items in test_by_u.items():
        if u not in u2i:
            continue
        ui = u2i[u]
        row = pred_mat[ui]
        for m, r in items:
            p = float(row[m2i[m]]) if m in m2i else global_mean
            sq_errs.append((p - r) ** 2)
            abs_errs.append(abs(p - r))

        rel = {m for m, r in items if r >= 3.5}
        if not rel:
            continue
        seen = tr_seen[u]
        cands = [(m, float(row[m2i[m]])) for m in all_mids if m not in seen]
        cands.sort(key=lambda x: -x[1])
        top_k = [m for m, _ in cands[:k]]
        hits = len(set(top_k) & rel)
        precs.append(hits / k)
        recs.append(hits / len(rel))
        ndcgs.append(_ndcg_at_k(top_k, rel, k))

    return {
        "rmse": round(float(np.sqrt(np.mean(sq_errs))), 4),
        "mae": round(float(np.mean(abs_errs)), 4),
        "precision_at_10": round(float(np.mean(precs)), 4),
        "recall_at_10": round(float(np.mean(recs)), 4),
        "ndcg_at_10": round(float(np.mean(ndcgs)), 4),
    }


def train_one_config(cfg, num_u, num_m, norm_adj, tr_u, tr_m, tr_y, pos_u, pos_m, te_u, te_m, te_y, global_mean, device):
    torch.manual_seed(42)
    model = PyTorchLightGCN(num_u, num_m, emb_dim=cfg["emb_dim"], n_layers=cfg["n_layers"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    mse_fn = nn.MSELoss()

    best_rmse, best_ep, wait = 999.0, 0, 0
    best_state = None
    tr_hist, va_hist = [], []
    n_pos = len(pos_u)

    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        opt.zero_grad()
        u_all, i_all = model.propagate(norm_adj)

        # 1. MSE Loss trên toàn bộ tập Train
        preds = global_mean + model.b_u(tr_u).squeeze(-1) + model.b_i(tr_m).squeeze(-1) + (u_all[tr_u] * i_all[tr_m]).sum(-1)
        loss_mse = mse_fn(torch.clamp(preds, 1.0, 5.0), tr_y)

        # 2. BPR Pairwise Ranking Loss (đẩy phim thích cao hơn phim chưa xem)
        sample_idx = torch.randint(0, n_pos, (min(16384, n_pos),), device=device)
        bu = pos_u[sample_idx]
        bi_pos = pos_m[sample_idx]
        bi_neg = torch.randint(0, num_m, (len(sample_idx),), device=device)
        s_pos = (u_all[bu] * i_all[bi_pos]).sum(-1) + model.b_i(bi_pos).squeeze(-1)
        s_neg = (u_all[bu] * i_all[bi_neg]).sum(-1) + model.b_i(bi_neg).squeeze(-1)
        loss_bpr = -torch.nn.functional.logsigmoid(s_pos - s_neg).mean()

        loss = loss_mse + cfg["bpr_w"] * loss_bpr
        loss.backward()
        opt.step()
        tr_rmse = float(torch.sqrt(loss_mse).item())

        model.eval()
        with torch.no_grad():
            u_e, i_e = model.propagate(norm_adj)
            te_p = global_mean + model.b_u(te_u).squeeze(-1) + model.b_i(te_m).squeeze(-1) + (u_e[te_u] * i_e[te_m]).sum(-1)
            va_rmse = float(torch.sqrt(mse_fn(torch.clamp(te_p, 1.0, 5.0), te_y)).item())

        tr_hist.append(tr_rmse)
        va_hist.append(va_rmse)
        if va_rmse < best_rmse:
            best_rmse, best_ep, wait = va_rmse, ep, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= 10:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        u_f, i_f = model.propagate(norm_adj)
    return {
        "u_emb": u_f.cpu().numpy(),
        "i_emb": i_f.cpu().numpy(),
        "b_u": model.b_u.weight.squeeze(-1).cpu().numpy(),
        "b_i": model.b_i.weight.squeeze(-1).cpu().numpy(),
        "best_rmse": best_rmse,
        "best_ep": best_ep,
        "tr_hist": tr_hist,
        "va_hist": va_hist,
    }


def main():
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "dataset"
    out_dir = base_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[LightGCN GPU] Thiết bị: {device}")

    movies_df = pd.read_csv(data_dir / "movies.csv")
    train_df = pd.read_csv(data_dir / "ratings_train.csv")
    test_df = pd.read_csv(data_dir / "ratings_test.csv")

    user_ids = sorted(set(train_df["user_id"]) | set(test_df["user_id"]))
    movie_ids = sorted(set(movies_df["id"]) | set(train_df["movie_id"]))
    u2i = {int(u): i for i, u in enumerate(user_ids)}
    m2i = {int(m): i for i, m in enumerate(movie_ids)}
    global_mean = float(train_df["rating"].mean())

    tr_u_np = np.array([u2i[int(u)] for u in train_df["user_id"]], dtype=np.int64)
    tr_m_np = np.array([m2i[int(m)] for m in train_df["movie_id"]], dtype=np.int64)
    norm_adj = PyTorchLightGCN.build_sparse_norm_adj(len(user_ids), len(movie_ids), tr_u_np, tr_m_np, device)

    tr_u = torch.tensor(tr_u_np, dtype=torch.long, device=device)
    tr_m = torch.tensor(tr_m_np, dtype=torch.long, device=device)
    tr_y = torch.tensor(train_df["rating"].values, dtype=torch.float32, device=device)
    pos_mask = train_df["rating"].values >= 3.5
    pos_u = torch.tensor(tr_u_np[pos_mask], dtype=torch.long, device=device)
    pos_m = torch.tensor(tr_m_np[pos_mask], dtype=torch.long, device=device)

    te_u = torch.tensor([u2i[int(u)] for u in test_df["user_id"]], dtype=torch.long, device=device)
    te_m = torch.tensor([m2i[int(m)] for m in test_df["movie_id"]], dtype=torch.long, device=device)
    te_y = torch.tensor(test_df["rating"].values, dtype=torch.float32, device=device)

    configs = [
        {"name": "LightGCN-2L (d=32, BPR=0.15)", "emb_dim": 32, "n_layers": 2, "lr": 2.5e-2, "wd": 2e-3, "bpr_w": 0.15, "epochs": 100},
        {"name": "LightGCN-3L (d=64, BPR=0.20)", "emb_dim": 64, "n_layers": 3, "lr": 2.0e-2, "wd": 3e-3, "bpr_w": 0.20, "epochs": 100},
        {"name": "LightGCN-3L (d=64, BPR=0.35)", "emb_dim": 64, "n_layers": 3, "lr": 2.0e-2, "wd": 4e-3, "bpr_w": 0.35, "epochs": 100},
        {"name": "LightGCN-4L (d=64, BPR=0.25)", "emb_dim": 64, "n_layers": 4, "lr": 1.8e-2, "wd": 3e-3, "bpr_w": 0.25, "epochs": 100},
    ]

    rows = []
    best_res = None
    best_cfg = None
    for cfg in configs:
        res = train_one_config(
            cfg, len(user_ids), len(movie_ids), norm_adj, tr_u, tr_m, tr_y, pos_u, pos_m, te_u, te_m, te_y, global_mean, device
        )
        metrics = evaluate_lightgcn(
            res["u_emb"], res["i_emb"], res["b_u"], res["b_i"], global_mean, u2i, m2i, train_df, test_df
        )
        row = {"config": cfg["name"], "best_epoch": res["best_ep"], **metrics}
        rows.append(row)
        print(
            f"  • {cfg['name']:30s} | RMSE={metrics['rmse']:.4f} | MAE={metrics['mae']:.4f} "
            f"| P@10={metrics['precision_at_10']*100:.2f}% | NDCG@10={metrics['ndcg_at_10']*100:.2f}%"
        )
        # Chọn theo sự cân bằng NDCG@10 cao và RMSE thấp
        score = metrics["ndcg_at_10"] - 0.15 * metrics["rmse"]
        if best_res is None or score > best_res["sel_score"]:
            res["sel_score"] = score
            res["metrics"] = metrics
            best_res, best_cfg = res, cfg

    df_res = pd.DataFrame(rows)
    df_res.to_csv(out_dir / "lightgcn_tuning_results.csv", index=False)

    torch.save(
        {
            "user_final_emb": best_res["u_emb"],
            "item_final_emb": best_res["i_emb"],
            "b_u": best_res["b_u"],
            "b_i": best_res["b_i"],
            "global_mean": global_mean,
            "u2i": u2i,
            "m2i": m2i,
            "config": best_cfg,
            "metrics": best_res["metrics"],
        },
        out_dir / "lightgcn_pytorch.pt",
    )

    plt.figure(figsize=(8, 4.5))
    plt.plot(best_res["tr_hist"], label="Train RMSE")
    plt.plot(best_res["va_hist"], label="Val RMSE")
    plt.axvline(best_res["best_ep"] - 1, color="green", linestyle="--", label=f"Best Epoch ({best_res['best_ep']})")
    plt.title(f"LightGCN Fine-tuning Curve — {best_cfg['name']}")
    plt.xlabel("Epoch")
    plt.ylabel("RMSE")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "lightgcn_learning_curve.png", dpi=150)

    print(f"\n✅ Đã lưu LightGCN tối ưu ({best_cfg['name']}) tại {out_dir / 'lightgcn_pytorch.pt'}")
    print("👉 Copy file `lightgcn_pytorch.pt` vào `backend/artifacts/` để hệ thống tự động nạp!")


if __name__ == "__main__":
    main()
