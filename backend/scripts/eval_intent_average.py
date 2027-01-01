"""Chấm ý định nhiều lần rồi lấy trung bình, vì điểm của một bộ câu không nói lên nhiều.

Phần 1, năm đợt câu mới (data/nlp/eval/intent_batches.csv, mỗi đợt 40 câu do AI soạn, khóa trước khi chạy lần đầu):
         chấm đủ ba ý định (trò chuyện, cần hỏi thêm, xin phim) bằng riêng khâu phân loại ý định, chưa gồm các khâu sau của chatbot.
Phần 2, kiểm định chéo 5 phần lặp lại nhiều lần trên câu huấn luyện, mỗi lần chia ngẫu nhiên khác nhau:
         chỉ chấm mô hình học máy ở bước 'có liên quan tới phim không', không gồm luật.

Chạy: cd backend && python scripts/eval_intent_average.py [--repeats 20] [--errors] [--out file.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import DATA_DIR  # noqa: E402
from app.ml.intent_classifier import IntentClassifier  # noqa: E402
from scripts.eval_model1 import build_engine  # noqa: E402

FOLDS = 5


def summary(scores: list) -> dict:
    return {"runs": len(scores), "mean": round(100 * statistics.mean(scores), 1), "std": round(100 * statistics.stdev(scores), 1),
            "min": round(100 * min(scores), 1), "max": round(100 * max(scores), 1)}


def score_batches(clf: IntentClassifier, show_errors: bool) -> dict:
    engine, batches, by_label = build_engine(), defaultdict(list), defaultdict(list)
    with open(DATA_DIR / "nlp" / "eval" / "intent_batches.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="|"):
            guess = clf.predict(row["text"], engine.nlp.parse_query(row["text"], engine.known_titles).to_dict())["intent"]
            right = guess == row["label"]
            batches[row["batch"]].append(right)
            by_label[row["label"]].append(right)
            if show_errors and not right:
                print(f"  đợt {row['batch']}: {row['text']} | đúng là {row['label']}, đoán {guess}")
    scores = [statistics.mean(b) for b in batches.values()]
    return {**summary(scores), "each_batch": [round(100 * s, 1) for s in scores], "by_label": {k: round(100 * statistics.mean(v), 1) for k, v in by_label.items()}}


def score_cross_validation(clf: IntentClassifier, repeats: int) -> dict:
    rows = clf._load_rows()
    texts = np.array([clf._prep(t) for t, _ in rows], dtype=object)
    labels = np.array([int(label != "chitchat") for _, label in rows])
    folds = [accuracy_score(labels[test], clone(clf.model).fit(texts[train], labels[train]).predict(texts[test]))
             for train, test in RepeatedStratifiedKFold(n_splits=FOLDS, n_repeats=repeats, random_state=42).split(texts, labels)]
    each_repeat = [statistics.mean(folds[i:i + FOLDS]) for i in range(0, len(folds), FOLDS)]
    return {**summary(each_repeat), "questions": len(rows)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--errors", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    clf = IntentClassifier()
    result = {"new_batches": score_batches(clf, args.errors), "cross_validation": score_cross_validation(clf, args.repeats)}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
