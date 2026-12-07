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
