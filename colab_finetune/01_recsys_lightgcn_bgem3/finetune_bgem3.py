"""
KHỐI 1b — Contrastive Fine-tuning `BAAI/bge-m3` cho Tìm kiếm Ngữ nghĩa Phim Tiếng Việt & Cold-Start.
Sử dụng MultipleNegativesRankingLoss (InfoNCE) trên `./dataset/contrastive_pairs.jsonl`.

Đầu vào:
  - ./dataset/movies.csv
  - ./dataset/contrastive_pairs.jsonl
Đầu ra (copy vào `backend/artifacts/` để hệ thống tự động nạp):
  - ./output/movie_embeddings.npy
  - ./output/movie_faiss.index
  - ./output/bge_m3_cinemind/
"""

from __future__ import annotations
import json
from pathlib import Path
import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import InputExample, SentenceTransformer, losses
from torch.utils.data import DataLoader


def eval_recall_at_5(model: SentenceTransformer, movies_df: pd.DataFrame, eval_pairs: list) -> float:
    passages = [
        f"{r['title_vi']} ({r['year']}, {r['country']}). "
        f"Thể loại: {str(r['genres']).replace('|', ', ')}. Tâm trạng: {str(r['moods']).replace('|', ', ')}. "
        f"Đạo diễn: {r['director']}. {r['overview_vi']}"
        for _, r in movies_df.iterrows()
    ]
    mids = [int(x) for x in movies_df["id"].tolist()]
    m_emb = model.encode(passages, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    q_emb = model.encode([p["query"] for p in eval_pairs], normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    sims = q_emb @ m_emb.T
    hits = 0
    for i, p in enumerate(eval_pairs):
        top5 = [mids[j] for j in np.argsort(-sims[i])[:5]]
        if int(p["movie_id"]) in top5:
            hits += 1
    return hits / max(1, len(eval_pairs))


def main():
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "dataset"
    out_dir = base_dir / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "BAAI/bge-m3"
    print(f"[BGE-M3 Fine-tune] Thiết bị: {device} | Base model: {model_name}")

    movies_df = pd.read_csv(data_dir / "movies.csv")
    pairs = [json.loads(line) for line in (data_dir / "contrastive_pairs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    split = int(len(pairs) * 0.85)
    train_pairs, eval_pairs = pairs[:split], pairs[split:]

    model = SentenceTransformer(model_name, device=device)

    r5_before = eval_recall_at_5(model, movies_df, eval_pairs)
    print(f"• TRƯỚC Fine-tune — Retrieval Recall@5 trên {len(eval_pairs)} câu tiếng Việt: {r5_before*100:.2f}%")

    # Contrastive Fine-tuning bằng MultipleNegativesRankingLoss
    train_examples = [InputExample(texts=[p["query"], p["positive"]]) for p in train_pairs]
    train_loader = DataLoader(train_examples, shuffle=True, batch_size=16)
    train_loss = losses.MultipleNegativesRankingLoss(model=model)

    model.fit(
        train_objectives=[(train_loader, train_loss)],
        epochs=2,
        warmup_steps=int(len(train_loader) * 0.1),
        optimizer_params={"lr": 2e-5},
        use_amp=torch.cuda.is_available(),
        show_progress_bar=True,
    )

    r5_after = eval_recall_at_5(model, movies_df, eval_pairs)
    print(f"• SAU Fine-tune   — Retrieval Recall@5 trên {len(eval_pairs)} câu tiếng Việt: {r5_after*100:.2f}% (Δ = {(r5_after - r5_before)*100:+.2f}%)")

    # Xuất embeddings + FAISS Index cho 999 phim
    passages = [
        f"{r['title_vi']} ({r['year']}, {r['country']}). "
        f"Thể loại: {str(r['genres']).replace('|', ', ')}. Tâm trạng: {str(r['moods']).replace('|', ', ')}. "
        f"Đạo diễn: {r['director']}. {r['overview_vi']}"
        for _, r in movies_df.iterrows()
    ]
    emb = model.encode(passages, normalize_embeddings=True, batch_size=32, show_progress_bar=True).astype("float32")
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)

    np.save(out_dir / "movie_embeddings.npy", emb)
    faiss.write_index(index, str(out_dir / "movie_faiss.index"))
    model.save(str(out_dir / "bge_m3_cinemind"))
    print(f"\n✅ Đã xuất FAISS Index ({index.ntotal} x {emb.shape[1]}) vào {out_dir}")
    print("👉 Copy `movie_embeddings.npy` và `movie_faiss.index` vào `backend/artifacts/`!")


if __name__ == "__main__":
    main()
