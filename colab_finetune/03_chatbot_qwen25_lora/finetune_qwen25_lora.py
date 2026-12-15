"""
KHỐI 3 — QLoRA 4-bit Fine-tuning `Qwen/Qwen2.5-3B-Instruct` cho Chatbot Tư vấn Phim & AI Review 2 Góc Nhìn Tiếng Việt.
Độc lập hoàn toàn: chỉ đọc từ `./dataset/` cùng cấp, chạy vừa khít trên Google Colab Free T4 GPU (15GB VRAM).

Đầu vào:
  - ./dataset/cinemind_chat_sft.jsonl (500 mẫu ChatML: RAG tư vấn có phủ định + AI Review 2 góc nhìn JSON)
  - ./dataset/cinemind_eval.jsonl     (60 mẫu kiểm thử)
Đầu ra:
  - ./output/qwen25_3b_cinemind_lora/    (LoRA Adapter weights)
  - ./output/qwen25_3b_cinemind_merged/  (Mô hình đã gộp FP16 sẵn sàng xuất GGUF cho Ollama)
  - ./output/eval_before_after.json      (Báo cáo kiểm thử JSON validity & thời gian suy luận)
"""

from __future__ import annotations
import json
from pathlib import Path
import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)

BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"


def load_jsonl(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def format_chat_example(example: dict, tokenizer) -> str:
    return tokenizer.apply_chat_template(
        example["messages"],
        tokenize=False,
        add_generation_prompt=False,
    )


def evaluate_json_review_rate(model, tokenizer, eval_rows: list, max_samples: int = 12) -> dict:
    """Đánh giá tỷ lệ sinh đúng định dạng JSON 2 góc nhìn (critic_review + audience_review) trên tập Eval."""
    review_rows = [r for r in eval_rows if r.get("task") == "dual_review_json"][:max_samples]
    valid_json = 0
    model.eval()
    for row in review_rows:
        prompt_msgs = row["messages"][:2]  # system + user
        prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_text = tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        try:
            start, end = gen_text.find("{"), gen_text.rfind("}")
            if start != -1 and end != -1:
                parsed = json.loads(gen_text[start : end + 1])
                if "critic_review" in parsed and "audience_review" in parsed:
                    valid_json += 1
        except Exception:
            pass
    rate = valid_json / max(1, len(review_rows))
    return {"tested": len(review_rows), "valid_json": valid_json, "valid_rate": round(rate, 4)}


def main():
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "dataset"
    out_dir = base_dir / "output"
    lora_dir = out_dir / "qwen25_3b_cinemind_lora"
    merged_dir = out_dir / "qwen25_3b_cinemind_merged"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(data_dir / "cinemind_chat_sft.jsonl")
    eval_rows = load_jsonl(data_dir / "cinemind_eval.jsonl")
    print(f"[Qwen2.5 QLoRA] Base: {BASE_MODEL} | Train={len(train_rows)} mẫu | Eval={len(eval_rows)} mẫu")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    print("Đang đánh giá nhanh TRƯỚC QLoRA Fine-tune trên tập Eval JSON Review...")
    before_stats = evaluate_json_review_rate(model, tokenizer, eval_rows, max_samples=8)
    print(f"• TRƯỚC Fine-tune — Tỷ lệ JSON 2 góc nhìn chuẩn: {before_stats['valid_json']}/{before_stats['tested']} ({before_stats['valid_rate']*100:.1f}%)")

    # Chuẩn bị QLoRA (r=16, alpha=32 trên toàn bộ tầng Linear của Attention & MLP)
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

    # Tokenize dữ liệu ChatML
    def tokenize_rows(rows):
        texts = [format_chat_example(r, tokenizer) for r in rows]
        ds = Dataset.from_dict({"text": texts})
        return ds.map(
            lambda batch: tokenizer(batch["text"], truncation=True, max_length=1024, padding="max_length"),
            batched=True,
            remove_columns=["text"],
        )

    tr_ds = tokenize_rows(train_rows)
    ev_ds = tokenize_rows(eval_rows)

    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=2,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=8,  # Effective batch size = 16
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        fp16=True,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        optim="paged_adamw_8bit",
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tr_ds,
        eval_dataset=ev_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    trainer.train()

    # Lưu LoRA Adapter
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))
    print(f"\n✅ Đã lưu LoRA Adapter tại {lora_dir}")

    print("Đang đánh giá SAU QLoRA Fine-tune trên tập Eval JSON Review...")
    model.config.use_cache = True
    after_stats = evaluate_json_review_rate(model, tokenizer, eval_rows, max_samples=8)
    print(f"• SAU Fine-tune   — Tỷ lệ JSON 2 góc nhìn chuẩn: {after_stats['valid_json']}/{after_stats['tested']} ({after_stats['valid_rate']*100:.1f}%)")

    (out_dir / "eval_before_after.json").write_text(
        json.dumps({"before": before_stats, "after": after_stats}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Giải phóng VRAM 4-bit và gộp LoRA Adapter vào Base FP16 để xuất sang GGUF cho Ollama
    del model, trainer
    torch.cuda.empty_cache()
    print("\nĐang gộp LoRA Adapter vào Qwen2.5-3B-Instruct FP16 để xuất GGUF cho Ollama...")
    base_fp16 = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True,
    )
    merged = PeftModel.from_pretrained(base_fp16, str(lora_dir))
    merged = merged.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    print(f"✅ Đã lưu mô hình gộp hoàn chỉnh tại {merged_dir}")


if __name__ == "__main__":
    main()
