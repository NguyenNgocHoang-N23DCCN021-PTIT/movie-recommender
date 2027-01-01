# 03 — Huấn luyện thêm & đánh giá 2 mô hình đang chạy trong backend (Colab CPU)

Mở `Colab_Train_Them_2_Model.ipynb` trên Google Colab: **File → Open notebook → GitHub**, dán link repo, chọn notebook này, rồi **Runtime → Run all**. Không cần GPU.

| Script (trong `backend/scripts/`) | Việc | Kết quả |
|---|---|---|
| `train_movie_sentiment.py` | Huấn luyện lại cảm xúc: UIT-VSFC (0.35) + kho phim tự sinh (1.0) + **bình luận phim thật** `data/nlp/movie_reviews_labeled.csv` (2.0) | `artifacts/vi_sentiment_movie.joblib`, `vi_sentiment_movie_metrics.json` |
| `eval_intent_cv.py` | Kiểm định chéo 5 phần bộ phân loại ý định từ `data/nlp/intent_train.csv` | `artifacts/intent_cv_metrics.json` |
| `eval_model2_offline.py` | So sánh MostPop, LightGCN, EASE^R, EASE ∪ LightGCN → GBDT trên bộ 999 phim hoặc MovieLens thật chia theo thời gian | `artifacts/model2_eval_*.json` |

## Gán nhãn bình luận phim thật
File `backend/data/nlp/movie_reviews_labeled.csv`, 2 cột `text,label`, nhãn `POS` / `NEU` / `NEG`. File mẫu có 24 dòng.
Từ 50 dòng trở lên script tự tách 20% để chấm riêng (`val_macro_f1_movie_real`). Không chép câu của bộ test 100 ca hoặc bộ holdout vào file này, nếu không điểm đánh giá sẽ bị “học tủ”.

Chạy trên máy (Windows PowerShell): `$env:PYTHONUTF8="1"; cd backend; python scripts/train_movie_sentiment.py`

## Ghi mã SHA-256 sau khi chép file

Backend chỉ nạp file `.joblib` có mã SHA-256 trong `backend/artifacts/checksums.json`, vì joblib có thể chứa mã lạ. Sau khi chép `vi_sentiment_movie.joblib` do chính bạn huấn luyện, chạy:

```powershell
cd backend
.\.venv\Scripts\python.exe -c "from app.config import ARTIFACTS_DIR; from app.security import register_artifact; register_artifact(ARTIFACTS_DIR / 'vi_sentiment_movie.joblib')"
```
