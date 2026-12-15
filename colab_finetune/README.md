# CineMind AI v5.0 — Bộ 3 Thư mục Fine-tune Độc Lập trên Google Colab (T4 GPU)

Hệ thống được tinh gọn về **3 Khối AI × 1 Mô hình Chủ Lực**, mỗi khối có **thư mục riêng chứa đầy đủ Dataset + Code Python + Notebook `.ipynb` chạy 1-click** trên Google Colab (chỉ cần upload đúng thư mục đó hoặc để Notebook tự `git clone` từ GitHub):

| Thư mục | Khối chức năng | Mô hình chủ lực & Kỹ thuật Fine-tune | Dataset đi kèm (tự đủ 100%) | File đầu ra nạp lại vào hệ thống |
| :--- | :--- | :--- | :--- | :--- |
| **`01_recsys_lightgcn_bgem3/`** | **Khối 1: Hệ gợi ý phim** | **PyTorch LightGCN (SIGIR 2020)** (Grid Search + MSE & BPR Loss) + **Contrastive `BAAI/bge-m3`** (InfoNCE) | `movies.csv` (999 phim), `ratings_train.csv` (49.273), `ratings_test.csv` (12.013), `contrastive_pairs.jsonl` (1.998 cặp) | Copy `lightgcn_pytorch.pt`, `movie_embeddings.npy`, `movie_faiss.index` vào **`backend/artifacts/`** |
| **`02_sentiment_phobert_v2/`** | **Khối 2: Cảm xúc Tiếng Việt** | **Full Fine-tune `vinai/phobert-base-v2`** (`fp16`, `lr=2e-5`, 4 epochs, Best Checkpoint theo `f1_weighted`) | `uit_vsfc_train.csv` (11.426), `uit_vsfc_val.csv` (1.583), `uit_vsfc_test.csv` (3.166) — 3 nhãn gốc `0=NEG, 1=NEU, 2=POS` + `movie_reviews_vi.csv` | Copy nguyên thư mục **`phobert_v2_uit_vsfc/`** vào **`backend/artifacts/`** |
| **`03_chatbot_qwen25_lora/`** | **Khối 3: Chatbot & AI Review** | **QLoRA 4-bit (`r=16, alpha=32`) trên `Qwen/Qwen2.5-3B-Instruct`** → gộp FP16 → lượng tử hóa `GGUF Q4_K_M` | `cinemind_chat_sft.jsonl` (500 hội thoại RAG + Review 2 góc nhìn JSON), `cinemind_eval.jsonl` (60 mẫu) | Chạy `ollama create cinemind-qwen -f Modelfile` rồi chọn **`cinemind-qwen`** trong ⚙️ Chatbot |

---

## Quy trình 3 bước để đưa mô hình sau Fine-tune vào Web App

1. **Chạy trên Google Colab (T4 GPU):**
   - Mở 1 trong 3 file `.ipynb` trên Colab (upload thư mục tương ứng lên Colab hoặc bấm chạy trực tiếp — Cell 2 tự động tải code & dataset từ GitHub).
   - Chọn **Runtime → Change runtime type → T4 GPU → Save** rồi bấm **Runtime → Run all (`Ctrl + F9`)**.
2. **Đặt kết quả về máy:**
   - **Khối 1:** giải nén `lightgcn_pytorch.pt`, `movie_embeddings.npy`, `movie_faiss.index` vào `backend/artifacts/`.
   - **Khối 2:** giải nén thư mục `phobert_v2_uit_vsfc/` vào `backend/artifacts/phobert_v2_uit_vsfc/` (Backend sẽ **tự động phát hiện và nạp PhoBERT-v2** thay cho fallback CPU!).
   - **Khối 3:** đặt `cinemind-qwen25-3b-q4_k_m.gguf` vào `colab_finetune/03_chatbot_qwen25_lora/` rồi chạy:
     ```powershell
     cd colab_finetune\03_chatbot_qwen25_lora
     ollama create cinemind-qwen -f Modelfile
     ```
3. **Khởi động lại Backend** (`uvicorn app.main:app --port 8000`) và kiểm tra 4 thẻ **Active Engines** trong tab **Phòng Lab ML & NLP** — mọi mô hình fine-tune sẽ tự động kích hoạt!

---

*Nếu sau này bạn cập nhật thêm phim/ratings mới vào `backend/data/cinemind.db`, chạy lại lệnh sau để làm mới toàn bộ dataset trong 3 thư mục:*
```powershell
cd backend
.\.venv\Scripts\python.exe ..\colab_finetune\export_datasets.py
```
