"""Đánh giá Model 1: ý định, cảm xúc, truy xuất RAG và mức tuân thủ ràng buộc.

Chạy: cd backend && python scripts/eval_model1.py [--split dev|holdout] [--errors]
Bộ câu trong data/nlp/eval/ do AI soạn (không phải người dùng thật); riêng `phim_that` là 1.038 bình luận
thật tách từ ViMovieABSA. Chỉ dùng `dev` để sửa lỗi, `holdout`/`test` để báo cáo.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

from app.config import DATA_DIR  # noqa: E402
from app.ml.hybrid_engine import HybridRecommenderEngine  # noqa: E402
from app.ml.intent_classifier import IntentClassifier  # noqa: E402
from data.seed_dataset import MOVIES_DATA  # noqa: E402

NLP_DIR = DATA_DIR / "nlp"


class _NoCF:
    """Bỏ phần cá nhân hóa để đo riêng khả năng truy xuất theo câu hỏi."""

    def predict_all(self, user_id):
        return {}


def build_engine() -> HybridRecommenderEngine:
    eng = HybridRecommenderEngine()
    eng.movies = [dict(m) for m in MOVIES_DATA]
    eng.movie_by_id = {m["id"]: m for m in eng.movies}
    eng.known_titles = [(m["title_vi"], m["title_en"]) for m in eng.movies]
    eng.semantic.fit(eng.movies)
    eng.lightgcn = _NoCF()
    return eng


def rows(name):
    with open(NLP_DIR / "eval" / name, encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="|"))


def score(gold, pred, texts, errors):
    if errors:
        for g, p, t in zip(gold, pred, texts):
            if g != p:
                print(f"   [{g} -> {p}] {t}")
    return {"n": len(gold), "acc": round(accuracy_score(gold, pred), 4), "macro_f1": round(f1_score(gold, pred, average="macro"), 4)}


def evaluate(split: str = "dev", errors: bool = False) -> dict:
    eng = build_engine()
    clf = IntentClassifier()
    res = {}

    r = rows(f"intent_{split}.csv")
    pred = [clf.predict(x["text"], eng.nlp.parse_query(x["text"], eng.known_titles).to_dict())["intent"] for x in r]
    res["intent_vi"] = score([x["label"] for x in r], pred, [x["text"] for x in r], errors)

    r = rows(f"intent_en_{split}.csv")
    pred = [clf.predict(x["text"], eng.nlp.parse_query(x["text"], eng.known_titles).to_dict())["intent"] for x in r]
    res["intent_en"] = score([x["label"] for x in r], pred, [x["text"] for x in r], errors)

    r = rows(f"sentiment_{split}.csv")
    res["sentiment_written"] = score([x["label"] for x in r], [eng.nlp.analyze_sentiment(x["text"]).label for x in r],
                                    [x["text"] for x in r], errors)
    if split == "holdout":
        with open(NLP_DIR / "vimovieabsa_overall.csv", encoding="utf-8") as f:
            r = [x for x in csv.DictReader(f) if x["split"] == "test"]
        res["sentiment_real_reviews"] = score([x["label"] for x in r], [eng.nlp.analyze_sentiment(x["text"]).label for x in r], [], False)

    # RAG: câu tả nội dung phim -> phim đúng có nằm trong top-k không
    r = [x for x in rows("rag_queries.csv") if x["split"] == ("dev" if split == "dev" else "test")]
    ranks = []
    for x in r:
        ids = [it["movie"]["id"] for it in eng.mood_semantic_search(x["query"], top_k=60)["items"]]
        k = ids.index(int(x["movie_id"])) + 1 if int(x["movie_id"]) in ids else 999
        ranks.append(k)
        if errors and k > 1:
            print(f"   [RAG hạng {k}] {x['query']}")
    res["rag_retrieval"] = {"n": len(r), "recall@1": round(sum(k <= 1 for k in ranks) / len(r), 4),
                            "recall@5": round(sum(k <= 5 for k in ranks) / len(r), 4),
                            "mrr": round(sum(1 / k for k in ranks) / len(r), 4)}

    # RAG: 5 phim đưa vào ngữ cảnh có đúng quốc gia / thể loại / phủ định người dùng yêu cầu không
    ok = tot = 0
    for x in rows("rag_constraints.csv"):
        if x["split"] != ("dev" if split == "dev" else "test"):
            continue
        for it in eng.mood_semantic_search(x["query"], top_k=5)["items"][:5]:
            m = it["movie"]
            good = ((not x["country"] or m["country"] == x["country"]) and (not x["genre"] or x["genre"] in m["genres"])
                    and (not x["not_genre"] or x["not_genre"] not in m["genres"])
                    and (not x["not_country"] or m["country"] != x["not_country"]))
            ok, tot = ok + good, tot + 1
            if errors and not good:
                print(f"   [sai ràng buộc] {x['query']} -> {m['title_vi']}")
    res["rag_constraints"] = {"n_movies": tot, "rate": round(ok / max(1, tot), 4)}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "holdout"], default="dev")
    ap.add_argument("--errors", action="store_true")
    args = ap.parse_args()
    print(json.dumps(evaluate(args.split, args.errors), ensure_ascii=False, indent=1))
