# CineMind AI v4.0 — Hệ thống Thông minh Gợi ý Xem Phim (SOTA ML + Vietnamese NLP + Ollama Local LLM)

Đồ án cuối kỳ môn **Hệ thống Thông minh (HTTM)**: Hệ thống gợi ý phim cá nhân hóa tự chủ 100% theo kiến trúc **Adaptive Hybrid v4.0 SOTA** kết hợp **LightGCN (GNN · SIGIR 2020)**, **EASE^R (WWW 2019)**, **Phân loại Cảm xúc Tiếng Việt (UIT-VSFC Ensemble & PhoBERT-v2)**, **Continual Learning v3.0**, và **Ollama Local LLM RAG Chatbot (không phụ thuộc Gemini/OpenAI trả phí)**.

---

## 1. Kiến trúc hệ thống & Điểm nổi bật (v4.0 SOTA)

1. **Adaptive Hybrid v4.0 Recommendation Engine (`backend/app/ml/hybrid_engine.py`, `collaborative.py`)**
   - **EASE^R (Steck, WWW 2019)**: Closed-Form Shallow Autoencoder giải nghiệm lồi toàn cục cho xếp hạng Top-K & tái tạo điểm sao.
   - **LightGCN (He et al., SIGIR 2020)**: Graph Neural Network 3 tầng trên đồ thị hai phía User–Item (`A_norm = D^{-1/2} A D^{-1/2}`) tối ưu BPR Pairwise Ranking + Rating Calibration (kèm `PyTorchLightGCN` cho Google Colab GPU).
   - **Ensemble đầy đủ**: Kết hợp **EASE^R + LightGCN + Mean-Centered SVD + NeuMF + Vietnamese Semantic Embeddings (`BAAI/bge-m3` / Dual TF-IDF+LSA)**.
   - **Continual Learning v3.0 (`continual_learning.py`)**: Time-Decay (chu kỳ bán rã 30 ngày), Implicit Feedback (`review_bounce` khi xem review rồi bấm X thoát ra), Thompson Sampling Bandit (2 slot khám phá gu mới), Time-of-Day Context và vòng lặp MLOps Champion–Challenger.
   - **Dynamic Constraints & Cold-Start**: Đăng ký / Đăng nhập thật, Khảo sát Cold-Start 4 bước (có nút Bỏ qua), Điều chỉnh gu hôm nay (*"Không đề xuất phim kinh dị cho tôi hôm nay"*), luôn đảm bảo $\ge 10$ phim đề xuất.
2. **Phân loại Cảm xúc Tiếng Việt chuẩn học thuật (`sentiment_trainer.py`, `vietnamese_nlp.py`)**
   - Huấn luyện & đánh giá trực tiếp trên bộ dữ liệu chuẩn **UIT-VSFC** (11.426 Train / 1.583 Val / 3.166 Test — giữ nguyên 3 nhãn gốc `NEG / NEU / POS`, không quy đổi).
   - **Soft-Voting Ensemble (Linear SVM + Logistic Regression + SGD Modified Huber)** trên đặc trưng kép Vietnamese TF-IDF (word 1–3 gram + char 2–5 gram) + hỗ trợ tự động nạp **`vinai/phobert-base-v2`** đã fine-tune trên Colab GPU.
3. **Chatbot Tư vấn Phim & AI Review 2 Góc Nhìn chạy 100% nội bộ với Ollama Local LLM (`chatbot.py`)**
   - Chạy hoàn toàn tự chủ bằng **Ollama Local** (`qwen2.5:3b` mặc định, chuyển đổi sang `qwen3.5:4b` ngay trên giao diện web), không cần API key bên ngoài, tự động fallback sang Local Grounded RAG nếu Ollama tắt.
   - **AI Review phim 2 góc nhìn** song song: *Nhà phê bình chuyên gia* (Metascore, Rotten Tomatoes, Oscar) & *Khán giả thực tế* (MovieLens, TMDB, doanh thu).
4. **Bảng Xếp Hạng Điện Ảnh Thực Tế (`GET /api/movies/rankings`)**
   - **Top Trending Hiện Tại**, **Top Doanh Thu Phòng Vé Toàn Cầu**, **Top Chuyên Gia Đánh Giá Cao Nhất**, **Top Khán Giả Yêu Thích Nhất (IMDb Bayesian)**, và **Kiệt Tác Đoạt Giải Oscar** trên 999 phim tiếng Việt & 61.285 ratings thực tế.
5. **Phòng Lab Đánh giá Thực nghiệm 8 Mô hình (`evaluator.py`, `AnalyticsDashboard.jsx`)**
   - So sánh trực tiếp 8 mô hình RecSys (**Popularity, TF-IDF, Vietnamese Semantic, SVD, NeuMF, LightGCN, EASE^R, Adaptive Hybrid v4**) và 5 mô hình phân loại cảm xúc UIT-VSFC kèm Confusion Matrix 3×3.

---

## 2. Hướng dẫn Cài đặt & Chạy nhanh

### Bước 1: Khởi chạy Ollama Local LLM (Tư vấn & Review Phim 100% nội bộ)
```powershell
ollama pull qwen2.5:3b
ollama serve
```
*(Tùy chọn thêm `ollama pull qwen3.5:4b` để chuyển đổi trực tiếp trong phần Cài đặt của khung Chatbot).*

### Bước 2: Cài đặt & chạy Backend (FastAPI + ML/NLP)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
.\.venv\Scripts\python.exe -m app.ml.sentiment_trainer
uvicorn app.main:app --reload --port 8000
```

### Bước 3: Cài đặt & chạy Frontend (React + Vite + Tailwind CSS)
Mở terminal thứ 2:
```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```
Truy cập ứng dụng tại: **http://localhost:5173**

---

## 3. Huấn luyện Deep Learning & Transformer trên Google Colab GPU

Mở notebook [`backend/notebooks/CineMind_AI_Colab_GPU.ipynb`](backend/notebooks/CineMind_AI_Colab_GPU.ipynb) trên Google Colab (T4 GPU):
- Huấn luyện **PyTorch LightGCN** → `backend/artifacts/lightgcn_pytorch.pt`
- Huấn luyện **PyTorch NeuMF** → `backend/artifacts/ncf_pytorch.pt`
- Trích xuất **Vietnamese Dense Embeddings (`BAAI/bge-m3`)** + **FAISS Index**
- **Fine-tune `vinai/phobert-base-v2`** trên UIT-VSFC → `backend/artifacts/phobert_v2_uit_vsfc/` (đặt vào `backend/artifacts/` và bật `USE_TRANSFORMERS=true` trong `.env` để Backend tự động nạp).

---

## 4. Hướng dẫn Làm việc Nhóm (Git Workflow & Phân công)

```powershell
# 1. Kéo code mới nhất từ main
git checkout main
git pull origin main

# 2. Tạo nhánh riêng cho tính năng
git checkout -b feat/ten-thanh-vien-tinh-nang

# 3. Kiểm thử trước khi tạo Pull Request
cd backend; .\.venv\Scripts\python.exe tests/verify_e2e.py
cd frontend; npm.cmd run build
```

- **Tuyệt đối không commit file `.env`** hay thư mục `.venv/`, `node_modules/`.
