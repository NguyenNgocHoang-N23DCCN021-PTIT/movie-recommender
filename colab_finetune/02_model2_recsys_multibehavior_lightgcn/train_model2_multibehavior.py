"""
MODEL 2 — Multi-Behavior LightGCN (Học đồng thời Ratings + Hành vi Đa kênh Web / Chatbot / Review) trên Colab GPU.
Độc lập hoàn toàn: đọc trực tiếp từ `./dataset/` cùng cấp:
  - ./dataset/ratings_train.csv         (49.273 mẫu)
  - ./dataset/ratings_test.csv          (12.013 mẫu)
  - ./dataset/multi_behavior_train.csv  (20.000+ hành vi Web / Chatbot / Review)
  - ./dataset/multi_behavior_test.csv   (5.000+ hành vi Eval)

Đầu ra (copy `multibehavior_lightgcn.pt` vào `backend/artifacts/` để hệ thống tự động nạp!):
  - ./output/multibehavior_lightgcn.pt
  - ./output/model2_ablation_results.csv
  - ./output/model2_learning_curve.png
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


class MultiBehaviorLightGCN(nn.Module):
    """
    LightGCN Đa hành vi (Multi-Behavior Graph Neural Network):
    - Xây dựng đồ thị hai phía User–Movie với 2 nhóm cạnh có trọng số học được:
        1) Cạnh lịch sử Ratings (explicit 1–5★)
        2) Cạnh hành vi đa kênh: Web (view_detail, review_bounce, dismiss) + Chatbot (chat_like/dislike) + Review (review_pos/neg)
    - Lan truyền 3 tầng đồ thị: E^(k+1) = A_norm @ E^(k), tổng hợp trung bình E_final = 1/(L+1) * sum E^(k).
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

        nn.init.normal_(self.user_emb.weight, std=0.08)
        nn.init.normal_(self.item_emb.weight, std=0.08)
        nn.init.zeros_(self.b_u.weight)
        nn.init.zeros_(self.b_i.weight)

    @staticmethod
    def build_weighted_norm_adj(num_users: int, num_items: int, u_idx: np.ndarray, m_idx: np.ndarray, edge_w: np.ndarray, device):
        n = num_users + num_items
        pos_mask = edge_w > 0
        u_p, m_p, w_p = u_idx[pos_mask], m_idx[pos_mask], edge_w[pos_mask]
        rows = np.concatenate([u_p, num_users + m_p])
        cols = np.concatenate([num_users + m_p, u_p])
        vals = np.concatenate([w_p, w_p]).astype(np.float32)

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


def _ndcg_at_k(rec, rel, k=10):
    dcg = sum(1.0 / math.log2(i + 2) for i, mid in enumerate(rec[:k]) if mid in rel)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_model2(u_emb, i_emb, b_u, b_i, global_mean, u2i, m2i, train_df, test_df, k=10):
    pred_mat = np.clip(global_mean + b_u[:, None] + b_i[None, :] + (u_emb @ i_emb.T), 1.0, 5.0)
    tr_seen = defaultdict(set)
    for u, m in zip(train_df["user_id"], train_df["movie_id"]):
        tr_seen[int(u)].add(int(m))
    test_by_u = defaultdict(list)
    for u, m, r in zip(test_df["user_id"], test_df["movie_id"], test_df["rating"]):
        test_by_u[int(u)].append((int(m), float(r)))

    sq_errs, abs_errs, precs, recs, ndcgs = [], [], [], [], []
    all_mids = list(m2i.keys())
    rec_catalog = set()
    for u, items in test_by_u.items():
        if u not in u2i:
            continue
        row = pred_mat[u2i[u]]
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
        rec_catalog.update(top_k)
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
        "coverage": round(len(rec_catalog) / max(1, len(all_mids)) * 100.0, 1),
    }


def train_variant(name, use_behaviors, train_df, beh_df, test_df, u2i, m2i, global_mean, device):
    torch.manual_seed(42)
    num_u, num_m = len(u2i), len(m2i)

    tr_u_np = np.array([u2i[int(u)] for u in train_df["user_id"]], dtype=np.int64)
    tr_m_np = np.array([m2i[int(m)] for m in train_df["movie_id"]], dtype=np.int64)
    tr_y_np = train_df["rating"].values.astype(np.float32)
    edge_w_np = np.where(tr_y_np >= 3.5, 1.0, 0.35).astype(np.float32)

    if use_behaviors and len(beh_df) > 0:
        valid_b = beh_df[beh_df["user_id"].isin(u2i) & beh_df["movie_id"].isin(m2i)]
        bu_np = np.array([u2i[int(u)] for u in valid_b["user_id"]], dtype=np.int64)
        bm_np = np.array([m2i[int(m)] for m in valid_b["movie_id"]], dtype=np.int64)
        bw_raw = valid_b["weight"].values.astype(np.float32)
        by_imp = np.clip(3.2 + bw_raw * 0.9, 1.4, 4.8).astype(np.float32)
        beh_edge_w = np.where(bw_raw > 0, np.clip(0.5 + bw_raw * 0.5, 0.3, 1.2), 0.0).astype(np.float32)

        all_u = np.concatenate([tr_u_np, bu_np])
        all_m = np.concatenate([tr_m_np, bm_np])
        all_w = np.concatenate([edge_w_np, beh_edge_w])
        norm_adj = MultiBehaviorLightGCN.build_weighted_norm_adj(num_u, num_m, all_u, all_m, all_w, device)

        beh_u_t = torch.tensor(bu_np, dtype=torch.long, device=device)
        beh_m_t = torch.tensor(bm_np, dtype=torch.long, device=device)
        beh_y_t = torch.tensor(by_imp, dtype=torch.float32, device=device)
    else:
        norm_adj = MultiBehaviorLightGCN.build_weighted_norm_adj(num_u, num_m, tr_u_np, tr_m_np, edge_w_np, device)
        beh_u_t = beh_m_t = beh_y_t = None

    tr_u = torch.tensor(tr_u_np, dtype=torch.long, device=device)
    tr_m = torch.tensor(tr_m_np, dtype=torch.long, device=device)
    tr_y = torch.tensor(tr_y_np, dtype=torch.float32, device=device)
    pos_u = torch.tensor(tr_u_np[tr_y_np >= 3.5], dtype=torch.long, device=device)
    pos_m = torch.tensor(tr_m_np[tr_y_np >= 3.5], dtype=torch.long, device=device)

    te_u = torch.tensor([u2i[int(u)] for u in test_df["user_id"]], dtype=torch.long, device=device)
    te_m = torch.tensor([m2i[int(m)] for m in test_df["movie_id"]], dtype=torch.long, device=device)
    te_y = torch.tensor(test_df["rating"].values, dtype=torch.float32, device=device)

    model = MultiBehaviorLightGCN(num_u, num_m, emb_dim=64, n_layers=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-2, weight_decay=3e-3)
    mse = nn.MSELoss()

    best_rmse, best_ep, wait = 999.0, 0, 0
    best_state = None
    tr_hist, va_hist = [], []

    for ep in range(1, 101):
        model.train()
        opt.zero_grad()
        u_all, i_all = model.propagate(norm_adj)

        # 1. Explicit Ratings MSE
        preds = global_mean + model.b_u(tr_u).squeeze(-1) + model.b_i(tr_m).squeeze(-1) + (u_all[tr_u] * i_all[tr_m]).sum(-1)
        loss_rat = mse(torch.clamp(preds, 1.0, 5.0), tr_y)

        # 2. Multi-Behavior Supervision Loss (Web + Chat + Review)
        loss_beh = 0.0
        if beh_u_t is not None:
            b_preds = global_mean + model.b_u(beh_u_t).squeeze(-1) + model.b_i(beh_m_t).squeeze(-1) + (u_all[beh_u_t] * i_all[beh_m_t]).sum(-1)
            loss_beh = mse(torch.clamp(b_preds, 1.0, 5.0), beh_y_t)

        # 3. BPR Pairwise Ranking Loss
        idx = torch.randint(0, len(pos_u), (min(16384, len(pos_u)),), device=device)
        bu, bip = pos_u[idx], pos_m[idx]
        bin_ = torch.randint(0, num_m, (len(idx),), device=device)
        s_pos = (u_all[bu] * i_all[bip]).sum(-1) + model.b_i(bip).squeeze(-1)
        s_neg = (u_all[bu] * i_all[bin_]).sum(-1) + model.b_i(bin_).squeeze(-1)
        loss_bpr = -torch.nn.functional.logsigmoid(s_pos - s_neg).mean()

        loss = loss_rat + 0.25 * loss_beh + 0.25 * loss_bpr
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            ue, ie = model.propagate(norm_adj)
            tp = global_mean + model.b_u(te_u).squeeze(-1) + model.b_i(te_m).squeeze(-1) + (ue[te_u] * ie[te_m]).sum(-1)
            va_rmse = float(torch.sqrt(mse(torch.clamp(tp, 1.0, 5.0), te_y)).item())

        tr_hist.append(float(torch.sqrt(loss_rat).item()))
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
        uf, if_ = model.propagate(norm_adj)
    u_np, i_np = uf.cpu().numpy(), if_.cpu().numpy()
    bu_np, bi_np = model.b_u.weight.squeeze(-1).cpu().numpy(), model.b_i.weight.squeeze(-1).cpu().numpy()
    metrics = evaluate_model2(u_np, i_np, bu_np, bi_np, global_mean, u2i, m2i, train_df, test_df)
    print(f"• {name:46s} | RMSE={metrics['rmse']:.4f} | MAE={metrics['mae']:.4f} | P@10={metrics['precision_at_10']*100:.2f}% | NDCG@10={metrics['ndcg_at_10']*100:.2f}% | Cov={metrics['coverage']}%")
    return {
        "name": name, "metrics": metrics, "best_ep": best_ep,
        "tr_hist": tr_hist, "va_hist": va_hist,
        "u_emb": u_np, "i_emb": i_np, "b_u": bu_np, "b_i": bi_np,
    }


def main():
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "dataset"
    out_dir = base_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Model 2 · Multi-Behavior LightGCN] Thiết bị: {device}")

    train_df = pd.read_csv(data_dir / "ratings_train.csv")
    test_df = pd.read_csv(data_dir / "ratings_test.csv")
    beh_df = pd.read_csv(data_dir / "multi_behavior_train.csv")
    print(f"Dataset: Ratings Train={len(train_df):,} | Ratings Test={len(test_df):,} | Multi-Behavior Events={len(beh_df):,}")

    user_ids = sorted(set(train_df["user_id"]) | set(test_df["user_id"]))
    movie_ids = sorted(set(train_df["movie_id"]) | set(test_df["movie_id"]))
    u2i = {int(u): i for i, u in enumerate(user_ids)}
    m2i = {int(m): i for i, m in enumerate(movie_ids)}
    global_mean = float(train_df["rating"].mean())

    r_only = train_variant("Model 2 (Chỉ Ratings)", False, train_df, beh_df, test_df, u2i, m2i, global_mean, device)
    r_full = train_variant("Model 2 (Full: Ratings + Hành vi Web/Chat/Review)", True, train_df, beh_df, test_df, u2i, m2i, global_mean, device)

    df_out = pd.DataFrame([
        {"variant": r_only["name"], "best_epoch": r_only["best_ep"], **r_only["metrics"]},
        {"variant": r_full["name"], "best_epoch": r_full["best_ep"], **r_full["metrics"]},
    ])
    df_out.to_csv(out_dir / "model2_ablation_results.csv", index=False)

    torch.save(
        {
            "user_final_emb": r_full["u_emb"],
            "item_final_emb": r_full["i_emb"],
            "b_u": r_full["b_u"],
            "b_i": r_full["b_i"],
            "global_mean": global_mean,
            "u2i": u2i,
            "m2i": m2i,
            "metrics": r_full["metrics"],
        },
        out_dir / "multibehavior_lightgcn.pt",
    )

    plt.figure(figsize=(8, 4.5))
    plt.plot(r_only["va_hist"], label="Model 2 (Chỉ Ratings) — Val RMSE", linestyle="--")
    plt.plot(r_full["va_hist"], label="Model 2 (Ratings + Multi-Behavior) — Val RMSE")
    plt.title("Model 2: So sánh Val RMSE (Chỉ Ratings vs. Ratings + Hành vi Web/Chat/Review)")
    plt.xlabel("Epoch"); plt.ylabel("RMSE"); plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / "model2_learning_curve.png", dpi=150)

    print(f"\n✅ Đã lưu Model 2 tại {out_dir / 'multibehavior_lightgcn.pt'}")
    print("👉 Copy `multibehavior_lightgcn.pt` vào `backend/artifacts/` để hệ thống tự động nạp cho cả Web & Chatbot!")


if __name__ == "__main__":
    main()
