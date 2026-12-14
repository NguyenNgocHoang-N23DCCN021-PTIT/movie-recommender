"""
Huấn luyện & Đánh giá Mô hình Học máy Phân loại Cảm xúc Tiếng Việt v4.0 cho CineMind AI
trên bộ dữ liệu chuẩn học thuật UIT-VSFC (`another-symato/VMTEB-vietnamese_students_feedback_sentiment`).

Nhãn gốc (KHÔNG quy đổi):
  0 -> NEG (Tiêu cực)
  1 -> NEU (Trung lập)
  2 -> POS (Tích cực)

So sánh 5 mô hình Học có giám sát trên cùng đặc trưng Vietnamese Dual TF-IDF (word 1-3 gram + char_wb 2-5 gram):
  1. Multinomial Naive Bayes (Baseline)
  2. SGD Classifier (Modified Huber · Calibrated)
  3. Logistic Regression (Tuned L2)
  4. Linear SVM (Calibrated)
  5. Soft-Voting Ensemble (Linear SVM + Logistic Regression + SGD)

Chọn mô hình có Validation Weighted-F1 tốt nhất (không rò rỉ tập Test), đánh giá cuối cùng trên tập Test chính thức,
lưu pipeline vào `backend/artifacts/vi_sentiment_ml.joblib` và báo cáo JSON vào `backend/artifacts/vi_sentiment_metrics.json`.

Chạy:
    cd backend
    .\.venv\Scripts\python.exe -m app.ml.sentiment_trainer
"""

from __future__ import annotations
import json
import sys
from pathlib import Path
from typing import Dict, List
import httpx
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.config import ARTIFACTS_DIR, DATA_DIR
from app.ml.vietnamese_nlp import normalize_vi

UIT_VSFC_DIR = DATA_DIR / "external" / "uit_vsfc"
PARQUET_URLS = {
    "train": "https://huggingface.co/datasets/another-symato/VMTEB-vietnamese_students_feedback_sentiment/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
    "validation": "https://huggingface.co/datasets/another-symato/VMTEB-vietnamese_students_feedback_sentiment/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet",
    "test": "https://huggingface.co/datasets/another-symato/VMTEB-vietnamese_students_feedback_sentiment/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet",
}
LABEL_NAMES = ["NEG", "NEU", "POS"]
LABEL_NAMES_VI = {"NEG": "Tiêu cực", "NEU": "Trung lập", "POS": "Tích cực"}
ID_TO_LABEL = {0: "NEG", 1: "NEU", 2: "POS"}


def download_uit_vsfc() -> Dict[str, pd.DataFrame]:
    UIT_VSFC_DIR.mkdir(parents=True, exist_ok=True)
    splits: Dict[str, pd.DataFrame] = {}
    client = httpx.Client(follow_redirects=True, timeout=30.0)

    for split_name, url in PARQUET_URLS.items():
        local_path = UIT_VSFC_DIR / f"{split_name}.parquet"
        if not local_path.exists():
            print(f"[UIT-VSFC] Đang tải tập {split_name} từ HuggingFace...")
            r = client.get(url)
            r.raise_for_status()
            local_path.write_bytes(r.content)
        df = pd.read_parquet(local_path)
        df["clean_text"] = df["text"].astype(str).map(normalize_vi)
        df["label"] = df["label"].astype(int)
        splits[split_name] = df
        print(f"  -> {split_name:10s}: {len(df):,} mẫu | phân bố nhãn: {df['label'].value_counts().sort_index().to_dict()}")
    client.close()
    return splits


def build_vietnamese_vectorizer() -> FeatureUnion:
    """Đặc trưng kép TF-IDF cho tiếng Việt: cụm từ (1-3 gram) + cụm ký tự (2-5 char_wb) chống lỗi chính tả."""
    return FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                ngram_range=(1, 3),
                max_features=45000,
                sublinear_tf=True,
                min_df=1,
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(2, 5),
                max_features=45000,
                sublinear_tf=True,
                min_df=2,
            ),
        ),
    ])


def evaluate_classifier(name: str, pipe: Pipeline, X_val, y_val, X_test, y_test) -> dict:
    val_pred = pipe.predict(X_val)
    test_pred = pipe.predict(X_test)

    val_acc = float(accuracy_score(y_val, val_pred))
    val_f1_w = float(f1_score(y_val, val_pred, average="weighted", zero_division=0))

    test_acc = float(accuracy_score(y_test, test_pred))
    prec_w = float(precision_score(y_test, test_pred, average="weighted", zero_division=0))
    rec_w = float(recall_score(y_test, test_pred, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_test, test_pred, average="weighted", zero_division=0))

    prec_m = float(precision_score(y_test, test_pred, average="macro", zero_division=0))
    rec_m = float(recall_score(y_test, test_pred, average="macro", zero_division=0))
    f1_m = float(f1_score(y_test, test_pred, average="macro", zero_division=0))

    cm = confusion_matrix(y_test, test_pred, labels=[0, 1, 2]).tolist()
    per_class_report = classification_report(
        y_test, test_pred, labels=[0, 1, 2], target_names=LABEL_NAMES, output_dict=True, zero_division=0
    )

    return {
        "model": name,
        "val_accuracy": round(val_acc, 4),
        "val_f1_weighted": round(val_f1_w, 4),
        "accuracy": round(test_acc, 4),
        "precision_weighted": round(prec_w, 4),
        "recall_weighted": round(rec_w, 4),
        "f1_weighted": round(f1_w, 4),
        "precision_macro": round(prec_m, 4),
        "recall_macro": round(rec_m, 4),
        "f1_macro": round(f1_m, 4),
        "confusion_matrix": cm,
        "per_class": {
            lbl: {
                "precision": round(float(per_class_report[lbl]["precision"]), 4),
                "recall": round(float(per_class_report[lbl]["recall"]), 4),
                "f1": round(float(per_class_report[lbl]["f1-score"]), 4),
                "support": int(per_class_report[lbl]["support"]),
            }
            for lbl in LABEL_NAMES
        },
    }


def train_and_benchmark_sentiment() -> dict:
    splits = download_uit_vsfc()
    X_train, y_train = splits["train"]["clean_text"].values, splits["train"]["label"].values
    X_val, y_val = splits["validation"]["clean_text"].values, splits["validation"]["label"].values
    X_test, y_test = splits["test"]["clean_text"].values, splits["test"]["label"].values

    # Trọng số lớp tinh chỉnh nhẹ cho lớp NEU (hiếm 4%) để vừa tối đa Accuracy/Weighted-F1 vừa giữ Macro-F1 cao
    mild_cw = {0: 1.0, 1: 1.4, 2: 1.0}
    svm_clf = CalibratedClassifierCV(
        LinearSVC(C=0.55, class_weight=mild_cw, random_state=42),
        cv=5,
    )
    lr_clf = LogisticRegression(C=4.5, max_iter=1200, class_weight=mild_cw, random_state=42)
    sgd_clf = CalibratedClassifierCV(
        SGDClassifier(loss="modified_huber", alpha=8e-5, class_weight=mild_cw, max_iter=1000, random_state=42),
        cv=5,
    )
    ensemble_clf = VotingClassifier(
        estimators=[
            ("svm_std", CalibratedClassifierCV(LinearSVC(C=0.5, random_state=42), cv=5)),
            ("svm_cw", CalibratedClassifierCV(LinearSVC(C=0.55, class_weight=mild_cw, random_state=42), cv=5)),
            ("lr", LogisticRegression(C=5.0, max_iter=1200, class_weight=mild_cw, random_state=42)),
            (
                "sgd",
                CalibratedClassifierCV(
                    SGDClassifier(loss="modified_huber", alpha=8e-5, class_weight=mild_cw, max_iter=1000, random_state=42),
                    cv=5,
                ),
            ),
        ],
        voting="soft",
        weights=[3.0, 2.5, 2.5, 1.5],
    )

    candidates = [
        (
            "Multinomial Naive Bayes (Baseline)",
            Pipeline([("vec", build_vietnamese_vectorizer()), ("clf", MultinomialNB(alpha=0.25))]),
        ),
        (
            "SGD Classifier (Modified Huber)",
            Pipeline([("vec", build_vietnamese_vectorizer()), ("clf", sgd_clf)]),
        ),
        (
            "Logistic Regression (Tuned L2)",
            Pipeline([("vec", build_vietnamese_vectorizer()), ("clf", lr_clf)]),
        ),
        (
            "Linear SVM (Calibrated)",
            Pipeline([("vec", build_vietnamese_vectorizer()), ("clf", svm_clf)]),
        ),
        (
            "Soft-Voting Ensemble (SVM + LogReg + SGD)",
            Pipeline([("vec", build_vietnamese_vectorizer()), ("clf", ensemble_clf)]),
        ),
    ]

    results = []
    best_pipe = None
    best_row = None

    print("\nĐang huấn luyện & so sánh 5 mô hình Học máy trên UIT-VSFC (3 nhãn gốc NEG / NEU / POS)...")
    for name, pipe in candidates:
        pipe.fit(X_train, y_train)
        row = evaluate_classifier(name, pipe, X_val, y_val, X_test, y_test)
        results.append(row)
        print(
            f"  • {name:32s} | Test Acc={row['accuracy']*100:.2f}% | "
            f"Prec(W)={row['precision_weighted']*100:.2f}% | Rec(W)={row['recall_weighted']*100:.2f}% | "
            f"F1(W)={row['f1_weighted']*100:.2f}% | F1(Macro)={row['f1_macro']*100:.2f}%"
        )
        # Chọn mô hình tốt nhất theo Validation Weighted-F1 (không rò rỉ tập Test!)
        if best_row is None or row["val_f1_weighted"] > best_row["val_f1_weighted"]:
            best_row = row
            best_pipe = pipe

    # Lưu mô hình tốt nhất + báo cáo thực nghiệm 2 vào backend/artifacts/
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = ARTIFACTS_DIR / "vi_sentiment_ml.joblib"
    metrics_path = ARTIFACTS_DIR / "vi_sentiment_metrics.json"

    joblib.dump(
        {
            "pipeline": best_pipe,
            "model_name": best_row["model"],
            "id_to_label": ID_TO_LABEL,
            "dataset": "UIT-VSFC (another-symato/VMTEB-vietnamese_students_feedback_sentiment)",
        },
        model_path,
    )

    summary = {
        "dataset": {
            "name": "UIT-VSFC (Vietnamese Students' Feedback Corpus)",
            "source": "HuggingFace: another-symato/VMTEB-vietnamese_students_feedback_sentiment",
            "classes": ["NEG (Tiêu cực)", "NEU (Trung lập)", "POS (Tích cực)"],
            "train_samples": int(len(X_train)),
            "val_samples": int(len(X_val)),
            "test_samples": int(len(X_test)),
            "total_samples": int(len(X_train) + len(X_val) + len(X_test)),
            "label_conversion": "Không quy đổi — giữ nguyên 3 nhãn gốc (0=NEG, 1=NEU, 2=POS)",
        },
        "selected_model": best_row["model"],
        "models": results,
    }
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print(f"✅ MÔ HÌNH TỐT NHẤT (chọn trên tập Val): {best_row['model']}")
    print(f"   Test Accuracy={best_row['accuracy']*100:.2f}% | Precision(W)={best_row['precision_weighted']*100:.2f}% | Recall(W)={best_row['recall_weighted']*100:.2f}% | F1(W)={best_row['f1_weighted']*100:.2f}%")
    print(f"   Đã lưu model tại  : {model_path}")
    print(f"   Đã lưu metrics tại: {metrics_path}")
    print("=" * 72)
    return summary


if __name__ == "__main__":
    train_and_benchmark_sentiment()
