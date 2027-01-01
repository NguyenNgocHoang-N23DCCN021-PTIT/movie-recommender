# CineMind AI — Bộ 2 Thư mục Fine-tune Độc Lập cho Kiến Trúc 2 Mô Hình (Colab T4 GPU)

Toàn bộ hệ thống sử dụng **ĐÚNG 2 MÔ HÌNH KHÉP KÍN** và **mỗi tập dataset đều có ≥ 1.000 mẫu** (tổng > 100.000 mẫu dữ liệu):

| Thư mục | Mô hình | Dataset bên trong (mỗi file ≥ 1.000 mẫu) | File đầu ra nạp vào hệ thống |
| :--- | :--- | :--- | :--- |
| **`01_model1_nlp_chatbot_qwen25/`** | **Model 1: Qwen2.5-3B Multi-Task QLoRA** *(NLP Tiếng Việt + Cảm xúc UIT-VSFC + Chatbot hỏi tư vấn + AI Review 2 góc nhìn)* | • `uit_vsfc_train.csv` (**11.426**)<br>• `uit_vsfc_val.csv` (**1.583**)<br>• `uit_vsfc_test.csv` (**3.166**)<br>• `cinemind_chatbot_sft.jsonl` (**1.200**)<br>• `model1_multitask_train.jsonl` (**2.400**)<br>• `model1_multitask_eval.jsonl` (**1.000**) | 1. Nạp `cinemind-model1-q4_k_m.gguf` vào Ollama bằng `ollama create cinemind-model1 -f Modelfile`<br>2. Copy `model1_qwen25_metrics.json` vào **`backend/artifacts/`** |
| **`02_model2_recsys_multibehavior_lightgcn/`** | **Model 2: Multi-Behavior LightGCN** *(Học đồng thời Ratings + Hành vi Web/Chat/Review cho cả trang Web & hộp Chatbot)* | • `ratings_train.csv` (**49.273**)<br>• `ratings_test.csv` (**12.013**)<br>• `multi_behavior_train.csv` (**20.046**)<br>• `multi_behavior_test.csv` (**5.000**) | Copy `multibehavior_lightgcn.pt` vào **`backend/artifacts/`** (Backend tự nạp ngay!) |
| **`03_train_them_cpu/`** | **Huấn luyện thêm 2 mô hình đang chạy trong backend** *(cảm xúc + ý định của Model 1, đánh giá EASE ∪ LightGCN → GBDT của Model 2)*, chạy CPU | `backend/data/nlp/movie_reviews_labeled.csv` (bình luận thật bạn gán nhãn), `intent_train.csv`, bộ 999 phim, MovieLens ml-latest-small | Copy `vi_sentiment_movie.joblib` + `vi_sentiment_movie_metrics.json` vào **`backend/artifacts/`**, rồi ghi mã SHA-256 (xem `03_train_them_cpu/README.md`) |
| **`04_model1_bilingual_sentiment/`** | **Bộ cảm xúc Việt + Anh của Model 1** *(XLM-RoBERTa, học từ bình luận phim ViMovieABSA và SST-5)*, chạy GPU T4 | Notebook tự tải | Chạy `python scripts/install_bilingual_sentiment.py <file zip>` trong thư mục `backend` |

---

## Cách chạy trên Google Colab (T4 GPU)
1. Mở `Colab_Model1_NLP_Chatbot_Qwen25.ipynb` hoặc `Colab_Model2_RecSys_MultiBehavior_LightGCN.ipynb` trên Google Colab (upload thư mục tương ứng hoặc để Cell 2 tự clone từ GitHub).
2. Chọn **Runtime → Change runtime type → T4 GPU → Save** → bấm **Runtime → Run all (`Ctrl + F9`)**.
3. Copy artifact tải về vào đúng vị trí như bảng trên và khởi động lại Backend!
