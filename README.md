# CineMind AI — Hệ thống Thông minh Gợi ý Xem Phim (ML + NLP Tiếng Việt + RAG LLM)

Đồ án cuối kỳ môn **Hệ thống Thông minh (HTTM)**: Hệ thống gợi ý phim cá nhân hóa theo kiến trúc **Adaptive Hybrid Machine Learning** kết hợp **Xử lý Ngôn ngữ Tự nhiên Tiếng Việt (Vietnamese NLP)** và **Chatbot Tư vấn Phim RAG + LLM**.

---

## 1. Kiến trúc hệ thống & Điểm nổi bật

1. **Adaptive Hybrid Recommendation Engine (`backend/app/ml/hybrid_engine.py`)**
   - Kết hợp 4 nguồn tín hiệu:
     - **Deep Collaborative Filtering (`collaborative.py`)**: Ensemble giữa **Neural Collaborative Filtering (NeuMF: GMF + MLP)** và **Mean-Centered SVD Matrix Factorization**.
     - **Vietnamese Semantic Content-Based (`embeddings.py`)**: Biểu diễn ngữ nghĩa phim tiếng Việt (hỗ trợ `Sentence-Transformers` đa ngữ/Việt như `intfloat/multilingual-e5-small`, `bkai-foundation-models/vietnamese-bi-encoder`, `BAAI/bge-m3`, kèm chế độ nhanh Dual Vietnamese TF-IDF + LSA Dense Vector).
     - **Vietnamese Review Sentiment Boost (`vietnamese_nlp.py`)**: Phân tích sắc thái bình luận tiếng Việt (hỗ trợ **PhoBERT** `wonrax/phobert-base-vietnamese-sentiment` + bộ phân tích tiếng Việt có xử lý phủ định & từ nhấn mạnh) để quy đổi thành tín hiệu sở thích cập nhật real-time.
     - **Adaptive Weighting (Trọng số thích nghi)**: Tự động điều chỉnh tỷ trọng CF vs Content theo độ trưởng thành hồ sơ người dùng (xử lý mượt bài toán **Cold-Start** với màn hình Onboarding).
2. **Tìm kiếm theo Tâm trạng & Xử lý Phủ định Tiếng Việt (`vietnamese_nlp.py`)**
   - Hiểu câu tự nhiên: *"Tối nay mưa buồn muốn xem phim chữa lành, nhẹ nhàng, không kinh dị"*.
   - Tự động nhận diện tâm trạng, thể loại, quốc gia, phim tham chiếu (*"giống Inception"*) và **lọc cứng mệnh đề phủ định** (*"không kinh dị"*, *"tránh bạo lực"*).
3. **Chatbot Tư vấn Phim RAG + LLM (`chatbot.py`)**
   - Pipeline **RAG (Retrieval-Augmented Generation)**: Phân tích NLP tiếng Việt $\rightarrow$ Truy xuất phim cá nhân hóa từ Hybrid Engine $\rightarrow$ Đưa vào **Google Gemini API** (hoặc OpenAI / Local RAG fallback khi chưa nhập key) kèm thẻ phim bấm xem trực tiếp.
4. **Explainable AI (XAI) & Phòng Lab Đánh giá Thực nghiệm (`evaluator.py`, `AnalyticsDashboard.jsx`)**
   - Giải thích rõ bằng tiếng Việt lý do gợi ý từng phim + phân rã điểm thành phần.
   - Đánh giá định lượng trực tiếp 6 mô hình (*Popularity, TF-IDF, Vietnamese Semantic, SVD, Neural CF, Adaptive Hybrid*) bằng **RMSE, MAE, Precision@10, Recall@10, NDCG@10, Coverage**.

---

## 2. Hướng dẫn Cài đặt & Chạy nhanh

### Bước 1: Cài đặt & chạy Backend (FastAPI + ML/NLP)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
*Lưu ý: Lần đầu khởi động, hệ thống tự động tạo cơ sở dữ liệu `backend/data/cinemind.db`, seed 60 phim tiếng Việt + 224 người dùng + đánh giá + bình luận và huấn luyện mô hình.*

### Bước 2: Cài đặt & chạy Frontend (React + Vite + Tailwind CSS)
Mở terminal thứ 2:
```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```
Truy cập ứng dụng tại: **http://localhost:5173**

---

## 3. Nâng cấp LLM Chatbot (Gemini) & Transformer GPU/Colab

- **Kích hoạt Gemini LLM Chatbot:**
  - Cách 1: Bấm biểu tượng **Cài đặt (⚙️)** ngay trong khung **Trợ lý AI** trên giao diện web và dán `GEMINI_API_KEY` (lấy miễn phí tại Google AI Studio).
  - Cách 2: Copy `.env.example` thành `.env` và điền `GEMINI_API_KEY=...`.
- **Chạy PhoBERT & Sentence-Transformers thật trên GPU / Colab:**
  - Cài thêm `torch transformers sentence-transformers faiss-cpu` và đặt `USE_TRANSFORMERS=true` trong `.env`.
  - Chạy script huấn luyện PyTorch NCF trên GPU: `python backend/notebooks/train_colab_gpu.py`.
- **Mở rộng dữ liệu lên MovieLens 100K + TMDB tiếng Việt:**
  - Điền `TMDB_API_KEY` vào `.env` và chạy: `python backend/data/fetch_movielens_tmdb.py --limit 1000`.

---

## 4. Hướng dẫn Làm việc Nhóm (Git Workflow & Phân công)

### 4.1. Cài đặt lần đầu cho thành viên mới
```powershell
git clone https://github.com/NguyenNgocHoang-N23DCCN021-PTIT/movie-recommender.git
cd movie-recommender
```
Sau đó làm theo **Mục 2** để tạo `.venv` cho `backend/` và `npm install` cho `frontend/`.

### 4.2. Quy tắc làm việc với Git (Tránh xung đột code)
**KHÔNG push trực tiếp lên `main`**, mỗi người làm trên nhánh riêng theo chức năng:

```powershell
# 1. Cập nhật code mới nhất từ main trước khi làm
git checkout main
git pull origin main

# 2. Tạo nhánh riêng cho phần việc của mình
git checkout -b feat/ten-thanh-vien-tinh-nang
# Ví dụ: feat/hoang-colab-ncf, feat/an-vietnamese-nlp, feat/binh-ui-chatbot

# 3. Code xong -> kiểm tra, commit & push nhánh của mình
git status
git add .
git commit -m "feat: mô tả ngắn gọn thay đổi"
git push -u origin feat/ten-thanh-vien-tinh-nang
```
4. Lên GitHub bấm **Compare & pull request** $\rightarrow$ nhờ nhóm trưởng / thành viên khác review rồi **Merge vào `main`**.

### 4.3. Gợi ý phân chia công việc theo vai trò (Nhóm 3–4 người)

| Vai trò | Thư mục phụ trách chính | Đầu việc chính |
| :--- | :--- | :--- |
| **1. Data & ML Core** | `backend/data/`, `backend/app/ml/collaborative.py`, `backend/notebooks/` | Mở rộng dữ liệu TMDB/MovieLens, huấn luyện PyTorch NeuMF trên Google Colab, tối ưu RMSE & NDCG@10. |
| **2. Vietnamese NLP & RAG LLM** | `backend/app/ml/vietnamese_nlp.py`, `embeddings.py`, `chatbot.py` | Chạy PhoBERT Sentiment & Sentence-Transformers trên Colab, mở rộng từ điển phủ định/tâm trạng tiếng Việt, tinh chỉnh prompt Gemini RAG. |
| **3. Backend & Evaluation** | `backend/app/routers/`, `database.py`, `evaluator.py`, `tests/` | Hoàn thiện API, viết test, chạy benchmark 6 mô hình xuất bảng số liệu & biểu đồ cho báo cáo. |
| **4. Frontend UI & Báo cáo/Demo** | `frontend/src/`, `README.md` | Hoàn thiện giao diện Netflix-style, kiểm thử trải nghiệm người dùng, tổng hợp biểu đồ làm báo cáo & kịch bản demo thuyết trình. |

### 4.4. Quy tắc vàng khi làm nhóm
- **Tuyệt đối không commit file `.env`** (chứa API key) hay thư mục `.venv/`, `node_modules/` (đã được chặn sẵn trong `.gitignore`).
- Trước khi tạo Pull Request, luôn chạy kiểm thử:
  - Backend: `cd backend && .\.venv\Scripts\python.exe tests/verify_e2e.py`
  - Frontend: `cd frontend && npm.cmd run build`

