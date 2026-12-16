"""Đánh giá bộ phân loại ý định (Model 1) bằng kiểm định chéo 5 phần, phân tầng theo nhãn.

Dữ liệu: data/nlp/intent_train.csv (+ các câu chitchat/clarify trong bộ SFT), giống hệt lúc server khởi động.
Bạn thêm câu mới vào intent_train.csv (cột text,label) rồi chạy lại script để xem điểm có tăng không.
Nhãn: chitchat = trò chuyện ngoài lề; mọi nhãn khác = liên quan tới phim.

Chạy: cd backend && python scripts/eval_intent_cv.py
"""
import json, sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import ARTIFACTS_DIR  # noqa: E402
from app.ml.intent_classifier import IntentClassifier  # noqa: E402


def main():
    clf = IntentClassifier()
    if clf.model is None:
        raise SystemExit("Không huấn luyện được bộ phân loại ý định (thiếu dữ liệu hoặc sklearn).")
    rows = clf._load_rows()
    X = np.array([clf._prep(t) for t, _ in rows], dtype=object)
    y = np.array([0 if lab == "chitchat" else 1 for _, lab in rows])
    print(f"Số câu: {len(rows)} | nhãn gốc: {dict(Counter(lab for _, lab in rows))}")
    n_splits = min(5, int(np.bincount(y).min()))
    if n_splits < 2:
        raise SystemExit("Mỗi lớp cần ít nhất 2 câu để kiểm định chéo.")
    pred = np.zeros_like(y)
    for tr, te in StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=7).split(X, y):
        m = clone(clf.model).fit(list(X[tr]), y[tr])
        pred[te] = m.predict(list(X[te]))
    wrong = [(rows[i][0], rows[i][1]) for i in np.where(pred != y)[0]]
    res = {"so_cau": len(rows), "so_fold": n_splits, "accuracy": round(accuracy_score(y, pred), 4),
           "macro_f1": round(f1_score(y, pred, average="macro"), 4), "so_cau_sai": len(wrong),
           "vi_du_sai": [{"text": t, "label": l} for t, l in wrong[:20]]}
    print(f"Kiểm định chéo {n_splits} phần: accuracy {res['accuracy']:.4f} | macro-F1 {res['macro_f1']:.4f} | sai {len(wrong)} câu")
    for t, l in wrong[:20]:
        print(f"  [sai] ({l}) {t}")
    out = ARTIFACTS_DIR / "intent_cv_metrics.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Đã lưu {out}")


if __name__ == "__main__":
    main()
