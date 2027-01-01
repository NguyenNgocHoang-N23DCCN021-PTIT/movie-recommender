# CineMind AI — Hệ thống Thông minh Gợi ý Xem Phim (Kiến trúc 2 Mô hình Khép kín)

Đồ án cuối kỳ môn **Hệ thống Thông minh (HTTM)**: Hệ thống gợi ý phim thông minh vận hành tự chủ 100% xoay quanh **ĐÚNG 2 MÔ HÌNH CHỦ LỰC** giao tiếp vòng tròn khép kín và đồng bộ tức thời theo phiên:

```text
Người dùng ⇄ [Model 1: Qwen2.5-3B Multi-Task NLP & Chatbot (Ollama)]
                      ⇅  (Đồng bộ tức thời: gu phim, tâm trạng, phủ định, cảm xúc review)
             [Model 2: Multi-Behavior LightGCN RecSys] ──► Gợi ý đồng nhất trên Web & Chatbot
                      ▲
             (61K Ratings thật + Hành vi Web: click, review_bounce, dismiss, thời gian xem)
```

---

## 1. Kiến trúc 2 Mô hình & Bộ 2 Thư mục Fine-tune Google Colab (mỗi dataset ≥ 1.000 mẫu)

| Mô hình | Nhiệm vụ trong hệ thống | Dataset Fine-tune (đều ≥ 1.000 mẫu) | Thư mục Colab độc lập |
| :--- | :--- | :--- | :--- |
| **Model 1: `Qwen2.5-3B` Multi-Task QLoRA (Ollama Local)** | • Chatbot tư vấn tiếng Việt (chủ động hỏi tư vấn khi user nhắn chung chung như *"chán quá có phim gì hay không"*)<br>• Phân loại cảm xúc bình luận 3 nhãn gốc (`NEG/NEU/POS`)<br>• Viết AI Review 2 góc nhìn (*Chuyên gia & Khán giả*)<br>• Trích xuất gu phim & phủ định đồng bộ tức thời sang Model 2 | • `uit_vsfc_{train,val,test}.csv` (**11.426 / 1.583 / 3.166** — HuggingFace UIT-VSFC)<br>• `cinemind_chatbot_sft.jsonl` (**1.200**)<br>• `model1_multitask_train.jsonl` (**2.400**)<br>• `model1_multitask_eval.jsonl` (**1.000**) | [`colab_finetune/01_model1_nlp_chatbot_qwen25/`](colab_finetune/01_model1_nlp_chatbot_qwen25/) |
| **Model 2: `Multi-Behavior LightGCN` (GNN · SIGIR 2020)** | • Học đồng thời từ lịch sử đánh giá sao MovieLens + hành vi đa kênh (**Web + Chatbot + Review Sentiment**)<br>• Học liên tục theo thời gian (`Time-Decay`, `review_bounce = -0.65`, `Thompson Sampling Bandit`, MLOps Champion–Challenger)<br>• Gợi ý đồng nhất trên cả **Trang chủ Web** lẫn **Hộp Chatbot** | • `ratings_train.csv` (**49.273**)<br>• `ratings_test.csv` (**12.013**)<br>• `multi_behavior_train.csv` (**20.046**)<br>• `multi_behavior_test.csv` (**5.000**) | [`colab_finetune/02_model2_recsys_multibehavior_lightgcn/`](colab_finetune/02_model2_recsys_multibehavior_lightgcn/) |

---

## 2. Hướng dẫn Chạy Nhanh trên Máy Cá Nhân

```powershell
# Terminal 1 — Bật Ollama Local cho Model 1
ollama pull qwen2.5:3b
ollama serve

# Terminal 2 — Bật Backend (FastAPI + Model 2 Multi-Behavior LightGCN)
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000

# Terminal 3 — Bật Frontend (React + Vite)
cd frontend
npm.cmd run dev
```
Truy cập ứng dụng tại: **http://localhost:5173**

Trang quản trị: **http://localhost:5173/admin**, cách tạo quản trị viên xem [`docs/admin_page.md`](docs/admin_page.md).

Cài lần đầu, kết quả đo và phần bảo mật của Model 1: xem [`docs/model1_upgrade.md`](docs/model1_upgrade.md).

Xem hướng dẫn chi tiết cách chạy 2 Notebook Fine-tune trên Google Colab tại [`colab_finetune/README.md`](colab_finetune/README.md).
