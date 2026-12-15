"""
MODEL 1 — Multi-Task QLoRA 4-bit Fine-tuning `Qwen/Qwen2.5-3B-Instruct` trên Google Colab T4 GPU.
Huấn luyện đồng thời trên 2 nguồn dữ liệu (2.400 mẫu Train / 1.000 mẫu Eval):
  1. UIT-VSFC Sentiment (3 nhãn gốc NEG / NEU / POS) -> xuất Accuracy, Precision, Recall, F1, Confusion Matrix 3x3
  2. CineMind Chatbot & AI Review 2 góc nhìn (RAG có phủ định, Review JSON, Hỏi tư vấn chủ động khi user nhắn chung chung)

Đầu ra:
  - ./output/model1_qwen25_lora/          (LoRA adapter)
  - ./output/model1_qwen25_merged/        (FP16 merged sẵn sàng xuất GGUF cho Ollama)
  - ./output/model1_qwen25_metrics.json   (Copy vào `backend/artifacts/` để hiện trên Phòng Lab!)
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"
LABELS = ["NEG", "NEU", "POS"]


def load_jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def eval_multitask(model, tokenizer, eval_rows: list, max_sent: int = 120, max_json: int = 20) -> dict:
    model.eval()
    # 1. Đánh giá phân loại cảm xúc UIT-VSFC (Accuracy, Precision, Recall, F1, Confusion Matrix)
    sent_rows = [r for r in eval_rows if r.get("task") == "uit_vsfc_sentiment"][:max_sent]
    y_true, y_pred = [], []
    for r in sent_rows:
        p_txt = tokenizer.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True)
        inp = tokenizer(p_txt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        gen = tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).upper()
        pred_lbl = "NEU"
        for cand in LABELS:
            if f'"{cand}"' in gen or cand in gen:
                pred_lbl = cand
                break
        y_true.append(LABELS.index(r["true_label"]))
        y_pred.append(LABELS.index(pred_lbl))

    acc = float(accuracy_score(y_true, y_pred))
    p_w, r_w, f1_w, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    p_m, r_m, f1_m, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()

    # 2. Đánh giá tỷ lệ sinh đúng JSON Review 2 góc nhìn
    rev_rows = [r for r in eval_rows if r.get("task") == "dual_review_json"][:max_json]
    valid_json = 0
    for r in rev_rows:
        p_txt = tokenizer.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True)
        inp = tokenizer(p_txt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=512, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        gen = tokenizer.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        try:
            s, e = gen.find("{"), gen.rfind("}")
            if s != -1 and e != -1:
                parsed = json.loads(gen[s : e + 1])
                if "critic_review" in parsed and "audience_review" in parsed:
                    valid_json += 1
        except Exception:
            pass

    return {
        "sentiment_tested": len(sent_rows),
        "accuracy": round(acc, 4),
        "precision_weighted": round(float(p_w), 4),
        "recall_weighted": round(float(r_w), 4),
        "f1_weighted": round(float(f1_w), 4),
        "precision_macro": round(float(p_m), 4),
        "recall_macro": round(float(r_m), 4),
        "f1_macro": round(float(f1_m), 4),
        "confusion_matrix": cm,
        "json_review_tested": len(rev_rows),
        "json_review_valid_rate": round(valid_json / max(1, len(rev_rows)), 4),
    }


def main():
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "dataset"
    out_dir = base_dir / "output"
    lora_dir = out_dir / "model1_qwen25_lora"
    merged_dir = out_dir / "model1_qwen25_merged"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(data_dir / "model1_multitask_train.jsonl")
    eval_rows = load_jsonl(data_dir / "model1_multitask_eval.jsonl")
    print(f"[Model 1 · Qwen2.5 Multi-Task QLoRA] Train={len(train_rows):,} | Eval={len(eval_rows):,}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, quantization_config=bnb_cfg, device_map="auto", trust_remote_code=True
    )
    model.config.use_cache = False

    print("Đang đánh giá TRƯỚC QLoRA Fine-tune...")
    before = eval_multitask(model, tokenizer, eval_rows, max_sent=80, max_json=10)
    print(f"• TRƯỚC Fine-tune | UIT-VSFC Acc={before['accuracy']*100:.2f}% | F1(W)={before['f1_weighted']*100:.2f}% | JSON Review={before['json_review_valid_rate']*100:.1f}%")

    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    def tok_ds(rows):
        texts = [tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False) for r in rows]
        return Dataset.from_dict({"text": texts}).map(
            lambda b: tokenizer(b["text"], truncation=True, max_length=768, padding="max_length"),
            batched=True,
            remove_columns=["text"],
        )

    tr_ds = tok_ds(train_rows)
    ev_ds = tok_ds(eval_rows[:250])

    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=2,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        fp16=True,
        logging_steps=20,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        optim="paged_adamw_8bit",
        report_to="none",
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tr_ds,
        eval_dataset=ev_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()

    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))

    print("\nĐang đánh giá SAU QLoRA Fine-tune...")
    model.config.use_cache = True
    after = eval_multitask(model, tokenizer, eval_rows, max_sent=200, max_json=20)
    print(f"✅ SAU Fine-tune   | UIT-VSFC Acc={after['accuracy']*100:.2f}% | Prec(W)={after['precision_weighted']*100:.2f}% | Rec(W)={after['recall_weighted']*100:.2f}% | F1(W)={after['f1_weighted']*100:.2f}% | JSON Review={after['json_review_valid_rate']*100:.1f}%")

    # Xuất báo cáo JSON tương thích 100% với Phòng Lab Backend (`backend/artifacts/model1_qwen25_metrics.json`)
    lab_report = {
        "dataset": {
            "name": "UIT-VSFC + CineMind Multi-Task Vietnamese SFT",
            "train_samples": len(train_rows),
            "val_samples": 1583,
            "test_samples": len(eval_rows),
            "label_conversion": "Giữ nguyên 3 nhãn gốc (0=NEG, 1=NEU, 2=POS) + Hội thoại/JSON Review",
        },
        "selected_model": "Model 1 · Qwen2.5-3B Multi-Task QLoRA (Sau Fine-tune)",
        "models": [
            {"model": "Model 1 · Qwen2.5-3B Gốc (Trước Fine-tune)", **before},
            {"model": "Model 1 · Qwen2.5-3B Multi-Task QLoRA (Sau Fine-tune)", **after},
        ],
    }
    (out_dir / "model1_qwen25_metrics.json").write_text(
        json.dumps(lab_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Gộp LoRA -> FP16 để xuất GGUF cho Ollama
    del model, trainer
    torch.cuda.empty_cache()
    base_fp16 = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float16, device_map="cpu", trust_remote_code=True)
    merged = PeftModel.from_pretrained(base_fp16, str(lora_dir)).merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    print(f"\n✅ Đã xuất Model 1 merged tại {merged_dir} và báo cáo tại {out_dir / 'model1_qwen25_metrics.json'}")


if __name__ == "__main__":
    main()
