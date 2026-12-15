"""
KHỐI 2 — Full Fine-tuning `vinai/phobert-base-v2` trên bộ dữ liệu chuẩn UIT-VSFC (3 nhãn gốc NEG / NEU / POS).
Độc lập hoàn toàn: chỉ đọc từ `./dataset/` cùng cấp.

Đầu vào:
  - ./dataset/uit_vsfc_train.csv (11.426 mẫu)
  - ./dataset/uit_vsfc_val.csv   (1.583 mẫu)
  - ./dataset/uit_vsfc_test.csv  (3.166 mẫu)
Đầu ra (copy thư mục `phobert_v2_uit_vsfc/` vào `backend/artifacts/` để hệ thống tự động nạp!):
  - ./output/phobert_v2_uit_vsfc/
  - ./output/phobert_v2_test_metrics.json
  - ./output/phobert_v2_confusion_matrix.png
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    pipeline,
)

LABEL_NAMES = ["NEG", "NEU", "POS"]


class VSFCDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, max_len: int = 128):
        self.enc = tokenizer(
            [str(t) for t in texts],
            truncation=True,
            padding="max_length",
            max_length=max_len,
        )
        self.labels = [int(y) for y in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
    p_m, r_m, f1_m, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return {
        "accuracy": float(acc),
        "precision_weighted": float(p_w),
        "recall_weighted": float(r_w),
        "f1_weighted": float(f1_w),
        "precision_macro": float(p_m),
        "recall_macro": float(r_m),
        "f1_macro": float(f1_m),
    }


def main():
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "dataset"
    out_dir = base_dir / "output"
    model_out = out_dir / "phobert_v2_uit_vsfc"
    out_dir.mkdir(parents=True, exist_ok=True)

    model_name = "vinai/phobert-base-v2"
    print(f"[PhoBERT-v2 Fine-tune] Thiết bị: {'CUDA GPU' if torch.cuda.is_available() else 'CPU'} | Base: {model_name}")

    train_df = pd.read_csv(data_dir / "uit_vsfc_train.csv")
    val_df = pd.read_csv(data_dir / "uit_vsfc_val.csv")
    test_df = pd.read_csv(data_dir / "uit_vsfc_test.csv")
    print(f"Dataset UIT-VSFC (3 nhãn gốc 0=NEG, 1=NEU, 2=POS): Train={len(train_df):,} | Val={len(val_df):,} | Test={len(test_df):,}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tr_ds = VSFCDataset(train_df["text"], train_df["label"], tokenizer)
    va_ds = VSFCDataset(val_df["text"], val_df["label"], tokenizer)
    te_ds = VSFCDataset(test_df["text"], test_df["label"], tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=3,
        id2label={0: "NEG", 1: "NEU", 2: "POS"},
        label2id={"NEG": 0, "NEU": 1, "POS": 2},
    )

    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        num_train_epochs=4,
        warmup_ratio=0.1,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1_weighted",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        logging_steps=100,
        save_total_limit=1,
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tr_ds,
        eval_dataset=va_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    # Đánh giá chính thức trên tập Test (3.166 mẫu)
    pred_out = trainer.predict(te_ds)
    y_true = test_df["label"].values
    y_pred = np.argmax(pred_out.predictions, axis=-1)

    metrics = compute_metrics((pred_out.predictions, y_true))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    report = classification_report(y_true, y_pred, labels=[0, 1, 2], target_names=LABEL_NAMES, output_dict=True, zero_division=0)

    print("\n" + "=" * 70)
    print("✅ KẾT QUẢ PHOBERT-BASE-V2 FINE-TUNED TRÊN TẬP TEST UIT-VSFC (3.166 mẫu):")
    print(f"   • Accuracy      : {metrics['accuracy']*100:.2f}%")
    print(f"   • Precision (W) : {metrics['precision_weighted']*100:.2f}%")
    print(f"   • Recall    (W) : {metrics['recall_weighted']*100:.2f}%")
    print(f"   • F1-Score  (W) : {metrics['f1_weighted']*100:.2f}%")
    print(f"   • F1-Score Macro: {metrics['f1_macro']*100:.2f}%")
    print("=" * 70)

    # Lưu model + tokenizer để backend tự động nạp
    trainer.save_model(str(model_out))
    tokenizer.save_pretrained(str(model_out))

    # Lưu báo cáo JSON & biểu đồ Confusion Matrix
    summary = {
        "model": "vinai/phobert-base-v2 (Full Fine-tuned on UIT-VSFC)",
        "test_samples": int(len(y_true)),
        "metrics": {k: round(v, 4) for k, v in metrics.items()},
        "confusion_matrix": cm.tolist(),
        "per_class": {
            lbl: {
                "precision": round(float(report[lbl]["precision"]), 4),
                "recall": round(float(report[lbl]["recall"]), 4),
                "f1": round(float(report[lbl]["f1-score"]), 4),
                "support": int(report[lbl]["support"]),
            }
            for lbl in LABEL_NAMES
        },
    }
    (out_dir / "phobert_v2_test_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES)
    plt.title(f"PhoBERT-v2 Confusion Matrix (Test Acc: {metrics['accuracy']*100:.2f}%)")
    plt.xlabel("Dự đoán")
    plt.ylabel("Thực tế")
    plt.tight_layout()
    plt.savefig(out_dir / "phobert_v2_confusion_matrix.png", dpi=150)

    # Kiểm thử nhanh trên các câu bình luận phim tiếng Việt
    clf = pipeline("sentiment-analysis", model=str(model_out), tokenizer=str(model_out), device=0 if torch.cuda.is_available() else -1)
    samples = [
        "Phim quá xuất sắc, kịch bản hack não xem xong nổi da gà!",
        "Phim dở tệ, nội dung lê thê buồn ngủ quá.",
        "Phim xem cũng tạm ổn, không quá xuất sắc nhưng giải trí được.",
        "Phim chữa lành rất nhẹ nhàng, cả nhà xem đều cảm động.",
    ]
    print("\nKiểm thử suy luận nhanh trên bình luận phim:")
    for s in samples:
        r = clf(s)[0]
        print(f"  [{r['label']:3s} | {r['score']:.2%}] {s}")

    print(f"\n👉 Copy nguyên thư mục `{model_out}` vào `backend/artifacts/phobert_v2_uit_vsfc/` để hệ thống tự động kích hoạt!")


if __name__ == "__main__":
    main()
