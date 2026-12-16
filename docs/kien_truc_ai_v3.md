# Kiến trúc AI CineMind sau nâng cấp (v3)

```mermaid
flowchart TB
    IN1["Văn bản người dùng<br/>chat · tìm theo tâm trạng · review"]
    IN2["Tương tác có xác thực<br/>chấm sao · hành vi web<br/>(user_id lấy từ token phiên)"]

    subgraph M1["Model 1 · NLP và chatbot"]
        S["Cảm xúc miền phim v2<br/>luật theo mệnh đề + ML thích nghi miền"]
        P["Hiểu câu hỏi v2<br/>tách âm tiết · phủ định có phạm vi<br/>từ điển mở rộng · luật ghi đè tri thức"]
        Q["Qwen trả JSON (tùy chọn)<br/>chỉ khi độ tin cậy < 0,8<br/>lỗi/timeout → giữ kết quả luật"]
        I["Ý định v2<br/>ML liên quan phim + slot filling<br/>chitchat / hỏi lại / gợi ý"]
        P --> Q --> I
    end

    subgraph M2["Model 2 · Gợi ý phim"]
        R["Huấn luyện lại chạy nền<br/>gom 3 giây · chia theo thời gian<br/>tráo engine mới; lỗi giữ bản cũ"]
        C["Sinh ứng viên<br/>top 100 EASE^R ∪ top 100 LightGCN"]
        G["GBDT Re-Ranker<br/>17 đặc trưng · stacking<br/>thua EASE ở fold nội bộ → dùng EASE"]
        X["Lớp ngữ cảnh<br/>ràng buộc phủ định · bandit · time-decay<br/>→ top 10 + lý do XAI"]
        R -->|engine mới| C --> G --> X
    end

    IN1 --> M1
    IN2 --> R
    S -->|điểm sao ngầm| R
    I -->|"ràng buộc (ghi hồ sơ khi tin cậy ≥ 0,7)"| X
    style Q stroke-dasharray: 5 5
    style G stroke-width:2px
```

| Khối | Lý thuyết gốc | File |
| --- | --- | --- |
| Hiểu câu hỏi v2 + ghi đè tri thức | C1 nhận dạng/phân loại; C3 ghi đè tri thức, thể hiện theo mức chắc chắn | `backend/app/ml/query_understanding.py`, `backend/artifacts/nlu_overrides.json` |
| Qwen JSON có fallback | C3 hạ cấp an toàn; C1 RTIS | `backend/app/ml/llm_query_parser.py` |
| Ý định v2 | C1, C4 phân loại văn bản | `backend/app/ml/intent_classifier.py` |
| Cảm xúc miền phim v2 | C1 dữ liệu là trung tâm; C3 dữ liệu đúng miền | `backend/app/ml/movie_sentiment.py` |
| EASE ∪ LightGCN → GBDT | C1 hệ khuyến nghị; C3 Champion–Challenger | `backend/app/ml/learned_ranker.py` |
| Chia theo thời gian | C3 kiểm thử và đánh giá | `backend/app/ml/evaluator.py` |
| Retrain nền | C3 kiến trúc triển khai, ràng buộc độ trễ | `backend/app/state.py` |
| user_id từ phiên | C3 đạo đức, chống đầu độc dữ liệu | `backend/app/auth.py` |
