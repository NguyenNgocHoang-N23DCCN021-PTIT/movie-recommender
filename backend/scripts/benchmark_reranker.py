"""
So sánh Model 2 (Full, trọng số viết tay) với Model 2 + Learned Re-Ranker trên nhiều lần chia dữ liệu.
Chạy:  cd backend && python scripts/benchmark_reranker.py [số_seed]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.database import get_all_movies, get_all_ratings, get_all_user_events, init_db  # noqa: E402
from app.ml.evaluator import run_benchmark  # noqa: E402

n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
init_db()
M, R, E = get_all_movies(), get_all_ratings(), get_all_user_events()
agg = {}
for sd in range(1, n_seeds + 1):
    for m in run_benchmark(M, R, behavior_events=E, seed=sd)["models"]:
        agg.setdefault(m["type"], []).append([m["precision_at_k"], m["recall_at_k"], m["ndcg_at_k"], m["coverage"]])
print(f"Trung bình trên {n_seeds} lần chia 80/20 theo user (Top-10):")
for k, v in agg.items():
    a = np.array(v)
    print(f"  {k:24s} P@10 {a[:,0].mean():.4f}  R@10 {a[:,1].mean():.4f}  NDCG@10 {a[:,2].mean():.4f}±{a[:,2].std():.4f}  Coverage {a[:,3].mean():.1f}%")
