# SmartCinema — Hệ thống Hỗ trợ Ra quyết định Xem phim Thông minh

Đồ án môn **Phát triển các Hệ thống Thông minh** — Học viện Công nghệ Bưu chính Viễn thông (Cơ sở tại TP. Hồ Chí Minh).

---

## 1. Mô tả dự án

**SmartCinema** là hệ thống web hỗ trợ ra quyết định xem phim thông minh vận hành theo kiến trúc 3 tầng (**React 18 + Vite 6**, **FastAPI**, **SQLite 10 bảng**) và vòng lặp học thích nghi khép kín xoay quanh **2 mô hình học máy chuyên biệt**:

```text
Người dùng ⇄ [Model 1: NLP Tiếng Việt & Chatbot RAG (Soft-Voting + Qwen2.5-3B)]
                     ⇅  (Đồng bộ tức thời: ý định, phủ định thể loại, tâm trạng, cảm xúc)
             [Model 2: Gợi ý 2 tầng (EASE^R + LightGCN → LightGBM LTR + Champion–Challenger)]
                     ▲
             (Đánh giá sao + 12 hành vi ngầm + 6 cơ chế học thích nghi theo thời gian)
```

### Tính năng và điểm nổi bật
- **Gợi ý cá nhân hóa hai tầng ($\ge 10$ phim kèm giải thích XAI):** Kết hợp `EASE^R` (hỗ trợ suy giảm thời gian thích nghi & khử thiên lệch phổ biến), `LightGCN` 2 tầng và tầng tái xếp hạng `LightGBM` (`Expanding-Window Stacking` chống rò rỉ nhãn + cổng tự kiểm định `Champion–Challenger`).
- **Xử lý ngôn ngữ tự nhiên tiếng Việt & Chatbot RAG (`Model 1`):** Phân loại 8 ý định hội thoại (`99,32%` 5-Fold CV; `93,33%` OOD), phân tích cảm xúc có tách mệnh đề tương phản *"nhưng/mà"* (`89,83%` UIT-VSFC Test; `100%` OOD), trích xuất ràng buộc phủ định đồng bộ trực tiếp lên trang chủ và đảm bảo `0%` bịa đặt tên phim nhờ RAG.
- **AI Review hai góc nhìn:** Tổng hợp đánh giá phim tách bạch giữa góc nhìn **Chuyên gia phê bình** và **Khán giả đại chúng**.
- **Trí thông minh thích nghi theo thời gian (6 cơ chế):**
  1. Tự hiệu chuẩn trọng số hành vi cá nhân hóa (`EVENT_SPECS`).
  2. Thăm dò ngữ cảnh bằng `Beta–Bernoulli Thompson Sampling` phá vỡ bong bóng lọc.
  3. Phạt tín hiệu phủ định ngầm (`review_bounce` khi xem review rồi đóng nhanh `< 10s`).
  4. Đồng bộ ràng buộc phiên tức thời từ Chatbot sang Trang chủ.
  5. Tái xếp hạng đa dạng hóa thích nghi (`MMR`).
  6. Phân tách **Đổi gu thật theo thời gian** và **Nhiễu phong trào đám đông (`Conformity Guard`)** trên cửa sổ ngắn hạn 14 ngày.
- **Trải nghiệm đầy đủ:** Đăng nhập, khảo sát khởi động lạnh (`Onboarding` 4 bước, có thể bỏ qua), bảng xếp hạng thực tế (*Top Trending, Doanh thu, Chuyên gia, Khán giả, Oscar*) và thanh theo dõi trạng thái AI tự học.

---

## 2. Cấu trúc thư mục Git

```text
movie-recommender/
├── README.md                                  # Tài liệu tổng quan & hướng dẫn cài đặt
├── .env.example                               # Mẫu biến môi trường (Ollama, cấu hình hệ thống)
├── .gitignore                                 # Loại trừ venv, node_modules, DB cục bộ & cache
│
├── backend/                                   # Máy chủ FastAPI & lõi Học máy (Python)
│   ├── requirements.txt                       # Danh sách thư viện Python
│   ├── app/
│   │   ├── main.py                            # Khởi tạo ứng dụng FastAPI & CORS
│   │   ├── config.py                          # Cấu hình đường dẫn & tham số hệ thống
│   │   ├── database.py                        # Khởi tạo & truy vấn SQLite 10 bảng
│   │   ├── auth.py                            # Xác thực phiên đăng nhập (X-Auth-Token)
│   │   ├── schemas.py                         # Lược đồ dữ liệu Pydantic
│   │   ├── state.py                           # Quản lý AppState, cache khởi động & retrain nền
│   │   ├── admin/                             # Mô-đun quản trị hệ thống, giám sát & nhật ký Model 1
│   │   ├── routers/                           # REST API (auth, movies, recommend, chat, interactions, admin)
│   │   └── ml/
│   │       ├── collaborative.py               # EASE^R (Time-Decay/Debias) & LightGCN
│   │       ├── learned_ranker.py              # GBDT Re-Ranker, Stacking & Champion–Challenger
│   │       ├── hybrid_engine.py               # Động cơ gợi ý lai, XAI & tích hợp 6 cơ chế thích nghi
│   │       ├── continual_learning.py          # Time-Decay, Bandit, Conformity Guard & 3-State Drift
│   │       ├── embeddings.py                  # Chỉ mục ngữ nghĩa phim (Semantic/TF-IDF)
│   │       ├── vietnamese_nlp.py              # Tiền xử lý & đường ống NLP tiếng Việt
│   │       ├── intent_classifier.py           # Phân loại ý định hội thoại (Soft-Voting)
│   │       ├── movie_sentiment.py             # Phân tích cảm xúc & tách mệnh đề tương phản
│   │       ├── query_understanding.py         # Trích xuất thể loại, tâm trạng & phủ định
│   │       ├── chatbot.py                     # Chatbot RAG & AI Review 2 góc nhìn
│   │       └── evaluator.py                   # Kiểm chuẩn ngoại tuyến, Bootstrap CI95, ARP, TailHit, KL
│   ├── artifacts/                             # Mô hình đã huấn luyện (.joblib) & kết quả đo (.json)
│   ├── data/
│   │   ├── seed_dataset.py                    # Danh mục 60 phim song ngữ khởi tạo DB mặc định
│   │   ├── nlp/                               # intent_train.csv (1.030), movie_reviews_labeled.csv (1.080)
│   │   └── fetch_*.py / load_movielens_to_db.py # Kịch bản tải dữ liệu TMDB/MovieLens bổ sung
│   ├── reports/                               # Báo cáo & biểu đồ đo kiểm các phiên bản Model 1
│   ├── scripts/                               # Kịch bản đánh giá CV, offline 999 phim & drift/conformity
│   └── tests/                                 # Bộ kiểm thử tự động Pytest (44 ca kiểm thử)
│
├── frontend/                                  # Giao diện web (React 18 + Vite 6 + Tailwind CSS)
│   ├── package.json                           # Cấu hình dự án & thư viện npm
│   ├── vite.config.js                         # Cấu hình máy chủ phát triển Vite
│   └── src/
│       ├── App.jsx                            # Bố cục chính Trang chủ, Xếp hạng & quản lý trạng thái
│       ├── api/client.js                      # Kết nối REST API tới FastAPI
│       ├── admin/                             # Giao diện trang quản trị (/admin: tổng quan, phim, user, AI)
│       └── components/                        # Navbar, MoodSearchBar, TodayPreferencesBar,
│                                              # LearningStatusBar, MovieCard, RankingRow,
│                                              # OnboardingModal, MovieDetailModal, ChatbotWidget, AuthModal
│
├── colab_finetune/                            # Bộ mã nguồn & dataset (>= 1.000 mẫu/tập) cho Google Colab
│   ├── README.md                              # Hướng dẫn chạy Fine-tune trên Colab GPU/CPU
│   ├── 01_model1_nlp_chatbot_qwen25/          # QLoRA 4-bit NF4 cho Qwen2.5-3B + UIT-VSFC & SFT JSONL
│   ├── 02_model2_recsys_multibehavior_lightgcn/ # Multi-Behavior LightGCN + 61K ratings & 25K events
│   └── 03_train_them_cpu/                     # Notebook huấn luyện bổ sung trên CPU
│
└── docs/                                      # Tài liệu kỹ thuật (admin_page.md, model1_upgrade.md)
```

---

## 3. Hướng dẫn cài đặt

### 3.1. Yêu cầu môi trường
- **Python** `3.10+` (khuyến nghị `3.11`)
- **Node.js** `18+` và **npm**
- **Ollama** *(tùy chọn, dùng cho sinh hội thoại cục bộ với `qwen2.5:3b`; hệ thống có sẵn cơ chế fallback nếu chưa bật Ollama)*

### 3.2. Tải mã nguồn
```bash
git clone https://github.com/NguyenNgocHoang-N23DCCN021-PTIT/movie-recommender.git
cd movie-recommender
```

Sao chép tệp cấu hình môi trường (nếu cần tùy chỉnh cổng hoặc địa chỉ Ollama):
```powershell
Copy-Item .env.example .env
```

### 3.3. Cài đặt và khởi chạy Backend (FastAPI)
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Khởi chạy máy chủ Backend (tự động tạo SQLite và huấn luyện/nạp cache Model 1 & Model 2)
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
- Tài liệu API tương tác (Swagger UI): **http://127.0.0.1:8000/docs**

### 3.4. Cài đặt và khởi chạy Frontend (React + Vite)
Mở một cửa sổ Terminal mới:
```powershell
cd frontend
npm install
npm run dev
```
- Truy cập giao diện ứng dụng tại: **http://localhost:5173**
- Trang quản trị hệ thống: **http://localhost:5173/admin** *(hướng dẫn tạo tài khoản quản trị xem [`docs/admin_page.md`](docs/admin_page.md))*
- Tài liệu cài đặt lần đầu, đánh giá và bảo mật Model 1: xem [`docs/model1_upgrade.md`](docs/model1_upgrade.md)

### 3.5. Kích hoạt mô hình ngôn ngữ cục bộ Ollama *(tùy chọn)*
```powershell
ollama pull qwen2.5:3b
ollama serve
```

### 3.6. Chạy kiểm thử và đánh giá mô hình
```powershell
cd backend

# Chạy toàn bộ bộ kiểm thử tự động (Model 1, Model 2, API, Đổi gu & Chống phong trào)
.\.venv\Scripts\python.exe -m pytest -q

# Chạy đánh giá ngoại tuyến Model 2 trên tập 999 phim
.\.venv\Scripts\python.exe scripts/eval_model2_offline.py --source colab
```

> Để tinh chỉnh **Model 1 (QLoRA 4-bit Qwen2.5-3B)** và **Model 2 (Multi-Behavior LightGCN)** trên GPU Google Colab, xem hướng dẫn chi tiết tại [`colab_finetune/README.md`](colab_finetune/README.md).
