# CineMind AI v5.0 — Hệ thống Thông minh Gợi ý Xem Phim (3 Khối AI Chủ Lực + Fine-tune Google Colab)

Đồ án cuối kỳ môn **Hệ thống Thông minh (HTTM)**: Hệ thống gợi ý phim cá nhân hóa tự chủ 100%, tinh gọn theo kiến trúc **3 Khối AI × 1 Mô hình Chủ lực SOTA** (mỗi khối có thư mục code + dataset + Notebook Colab riêng để fine-tune sâu):

---

## 1. Kiến trúc Tinh gọn 3 Khối AI Chủ Lực (v5.0)

| Khối chức năng | Mô hình chủ lực (Production) | Kỹ thuật Fine-tune (Google Colab GPU) | Thư mục Fine-tune độc lập |
| :--- | :--- | :--- | :--- |
| **Khối 1: Hệ gợi ý phim** | **LightGCN (GNN · SIGIR 2020)** + **Semantic `BAAI/bge-m3`** (LSA fallback trên CPU) + Thompson Sampling Bandit | Grid Search + MSE & BPR Loss (`lightgcn_pytorch.pt`) + Contrastive InfoNCE `BGE-M3` (`movie_embeddings.npy`, `movie_faiss.index`) | [`colab_finetune/01_recsys_lightgcn_bgem3/`](colab_finetune/01_recsys_lightgcn_bgem3/) |
| **Khối 2: Cảm xúc Tiếng Việt** | **`vinai/phobert-base-v2`** *(tự nạp `backend/artifacts/phobert_v2_uit_vsfc/`, fallback ML UIT-VSFC trên CPU)* | Full Fine-tune 4 epochs (`fp16`, `lr=2e-5`) trên **UIT-VSFC** (11.426 Train / 1.583 Val / 3.166 Test — 3 nhãn gốc `NEG/NEU/POS`) | [`colab_finetune/02_sentiment_phobert_v2/`](colab_finetune/02_sentiment_phobert_v2/) |
| **Khối 3: Chatbot & AI Review 2 góc nhìn** | **Ollama Local LLM (`qwen2.5:3b` / `cinemind-qwen`)** + RAG Grounding | **QLoRA 4-bit** (`r=16, alpha=32`) trên 500 hội thoại RAG + Review 2 góc nhìn JSON → xuất `GGUF Q4_K_M` nạp vào Ollama | [`colab_finetune/03_chatbot_qwen25_lora/`](colab_finetune/03_chatbot_qwen25_lora/) |

*(Các mô hình cổ điển như Popularity, TF-IDF, SVD, NeuMF, EASE^R, Naive Bayes vẫn được giữ trong `backend/app/ml/evaluator.py` & `sentiment_trainer.py` để chạy bảng Benchmark đối chứng định lượng trong tab Phòng Lab ML & NLP).*

### Các tính năng nổi bật của ứng dụng
- **CSDL thực tế:** 999 phim tiếng Việt (TMDB `vi-VN`), 61.285 ratings MovieLens thật, điểm giới phê bình (**Metacritic Metascore, Rotten Tomatoes, giải Oscar**) và **Doanh thu phòng vé toàn cầu (Box Office USD)**.
- **5 Bảng Xếp Hạng Điện Ảnh:** Top Trending, Top Doanh Thu Phòng Vé, Top Chuyên Gia Đánh Giá Cao Nhất, Top Khán Giả Yêu Thích (IMDb Bayesian), Kiệt Tác Đoạt Giải Oscar.
- **Đăng nhập + Cold-Start Onboarding (có nút Bỏ qua) + Ràng buộc hôm nay:** Hiểu câu tự nhiên *"Không được đề xuất phim kinh dị cho tôi hôm nay, muốn phim chữa lành"*, luôn trả về $\ge 10$ phim đề xuất.
- **Continual Learning v3.0:** Time-Decay 30 ngày, Implicit Feedback phạt tức thời `review_bounce` (`-0.65`) khi user đọc review rồi bấm X thoát ra, Thompson Sampling Bandit (2 slot khám phá gu mới), Time-of-Day Context, MLOps Champion–Challenger.
- **AI Review 2 góc nhìn:** Phân tích song song góc nhìn *Nhà phê bình điện ảnh* và *Khán giả thực tế* bằng Ollama Local LLM.

---

## 2. Hướng dẫn Chạy Nhanh trên Máy Cá Nhân

### Bước 1: Bật Ollama Local LLM
```powershell
ollama pull qwen2.5:3b
ollama serve
```

### Bước 2: Chạy Backend (FastAPI + ML/NLP)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### Bước 3: Chạy Frontend (React + Vite + Tailwind CSS)
```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```
Mở trình duyệt tại: **http://localhost:5173**

---

## 3. Fine-tune 3 Mô hình trên Google Colab GPU

Xem hướng dẫn chi tiết từng bước tại [`colab_finetune/README.md`](colab_finetune/README.md). Mỗi thư mục trong `colab_finetune/` đã có sẵn **dataset + code Python + Notebook `.ipynb` chạy 1-click**:
1. `colab_finetune/01_recsys_lightgcn_bgem3/Colab_01_Finetune_LightGCN_BGEM3.ipynb`
2. `colab_finetune/02_sentiment_phobert_v2/Colab_02_Finetune_PhoBERT_v2.ipynb`
3. `colab_finetune/03_chatbot_qwen25_lora/Colab_03_Finetune_Qwen25_LoRA.ipynb`
