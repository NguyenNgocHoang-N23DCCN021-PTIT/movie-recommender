# Kế hoạch Nâng cấp Hệ thống Tự học Theo Thời gian (CineMind AI v3.0 — Continual Learning)

Tài liệu này tổng hợp đầy đủ **5 cơ chế Học máy thích nghi theo thời gian** giúp hệ thống gợi ý phim **CineMind AI** không đứng yên mà ngày càng thông minh hơn sau từng thao tác của người dùng.

---

## 1. Suy giảm Trọng số theo Thời gian (Time-Decay Weighting)

### Vấn đề
Sở thích xem phim của người dùng thay đổi theo từng giai đoạn (concept drift). Nếu mô hình coi một lượt chấm điểm từ 6 tháng trước ngang trọng số với lượt chấm điểm hôm nay, hệ thống sẽ phản ứng chậm với gu mới.

### Công thức & Triển khai
- Áp dụng hàm suy giảm mũ theo độ tuổi $\Delta t$ (tính bằng ngày) của mỗi tương tác:
  $$w(t) = e^{-\lambda \cdot \Delta t}, \quad \lambda = \frac{\ln 2}{T_{1/2}}$$
  với chu kỳ bán rã mặc định $T_{1/2} = 30$ ngày (tương tác hôm nay có trọng số `1.0`, sau 30 ngày còn `0.5`, sau 90 ngày còn `0.125`, có sàn tối thiểu `0.15` để không quên hoàn toàn sở thích dài hạn).
- **Áp dụng ở 2 tầng:**
  1. **Online Profile (`embeddings.py` & `hybrid_engine.py`):** Khi dựng vector sở thích từ ratings & implicit events, nhân từng tương tác với $w(t)$.
  2. **Offline GPU Training (`train_colab_gpu.py`):** Hỗ trợ hàm mất mát **Time-Decayed Weighted MSE** khi huấn luyện PyTorch `NeuralCF`.

---

## 2. Học từ Hành vi Ngầm — Đặc biệt xử lý Thoát sau khi xem Review (Implicit Feedback & Review Bounce)

### Vấn đề
Phần lớn người dùng thực tế không chấm sao hay viết bình luận, nhưng hành vi lướt web của họ lại chứa rất nhiều tín hiệu sở thích — đặc biệt là tín hiệu **từ chối ngầm**: *người dùng bấm vào phim, mở đọc review (AI Review / bình luận) để cân nhắc xem có nên xem không, rồi bấm `X` thoát ra chuyển sang phim khác mà không chấm điểm/không lưu $\rightarrow$ chứng tỏ sau khi đọc review họ thấy không hợp gu!*

### Bảng trọng số Hành vi Ngầm (`user_events`)

| Loại hành vi (`event_type`) | Ý nghĩa thực tế | Trọng số tín hiệu | Tác động vào AI |
| :--- | :--- | :---: | :--- |
| `rate_high` ($\ge 4\star$) | Người dùng khen/chấm điểm cao | `+2.00` | Kéo mạnh vector sở thích về phim & tăng Bandit $\alpha$ |
| `review_pos` | Bình luận tiếng Việt tích cực | `+1.20` | Tăng trọng số thể loại & ngữ nghĩa phim |
| `ai_review_viewed` | Chủ động bấm xem AI Review | `+0.35` | Ghi nhận sự quan tâm ban đầu |
| `view_detail` | Bấm xem chi tiết phim ($\ge 5$ giây) | `+0.25` | Tín hiệu quan tâm nhẹ |
| `quick_bounce` | Bấm mở chi tiết rồi bấm `X` thoát ngay ($< 5$s) | `-0.30` | Phim không đủ hấp dẫn, giảm nhẹ ưu tiên |
| **`review_bounce`** | **Mở xem AI Review/bình luận phim rồi bấm `X` thoát ra xem phim khác mà KHÔNG đánh giá/chọn** | **`-0.65`** | **Tín hiệu ngầm KHÔNG THÍCH: giảm mạnh điểm chính phim đó (`-0.9`), giảm nhẹ các phim quá giống nó trong phiên (`-0.25`), và tăng Bandit $\beta$** |
| `review_neg` / `rate_low` | Bình luận tiêu cực / chấm $\le 2.5\star$ | `-1.20` / `-1.50` | Đẩy vector sở thích ra xa phong cách phim |
| `dismiss` | Bấm "Không quan tâm / Ẩn phim này" | `-1.80` | Loại bỏ vĩnh viễn phim & giảm điểm Bandit $\beta$ |

---

## 3. Cân bằng Khai thác & Khám phá (Thompson Sampling Multi-Armed Bandit)

### Vấn đề
Nếu chỉ gợi ý các thể loại user đã thích, hệ thống rơi vào **Bong bóng lọc (Filter Bubble)** gây nhàm chán và không bao giờ phát hiện ra gu mới của người dùng.

### Cơ chế triển khai (`continual_learning.py` + bảng `bandit_genre_stats`)
- Mỗi cặp `(user_id, genre)` được mô hình hóa bằng phân phối **Beta($\alpha, \beta$)** (khởi tạo $\alpha = 1, \beta = 1$):
  - Phản hồi tích cực (`rate_high`, `review_pos`, `view_detail` lâu): cập nhật $\alpha \leftarrow \alpha + \Delta^+$.
  - Phản hồi tiêu cực (`review_bounce`, `quick_bounce`, `dismiss`, `rate_low`): cập nhật $\beta \leftarrow \beta + \Delta^-$.
- Khi sinh danh sách $\ge 12$ phim đề xuất:
  - **~83% (10/12 phim — Exploitation):** Chọn phim đạt điểm Adaptive Hybrid cao nhất theo gu hiện tại.
  - **~17% (2/12 phim — Exploration):** Lấy mẫu Thompson Sampling $\theta_g \sim \text{Beta}(\alpha_g, \beta_g)$ trên các thể loại user ít xem (và không thuộc danh sách chặn `excluded_genres`), chọn phim xuất sắc (*Metascore $\ge 75$* hoặc *TMDB $\ge 7.8$*) rồi gắn huy hiệu **`✨ Khám phá gu mới`**.
- Nếu user bấm xem và thích phim khám phá $\rightarrow$ $\alpha_g$ tăng, thể loại đó dần trở thành gu chính; nếu user xem review rồi bấm `X` thoát ra (`review_bounce`) $\rightarrow$ $\beta_g$ tăng, hệ thống tự rút kinh nghiệm!

---

## 4. Tách Sở thích Dài hạn vs. Ngắn hạn & Ngữ cảnh Thời điểm (Short-term / Long-term & Time-of-Day Context)

### Cơ chế triển khai
1. **Hồ sơ Dài hạn (Long-Term Profile):** Học từ toàn bộ ratings + lịch sử tương tác có Time-Decay kết hợp **SVD + NeuMF**.
2. **Hồ sơ Ngắn hạn phiên hiện tại (Short-Term Session Profile):** Tính từ **5 tương tác gần nhất** (`user_events`), phản ánh đúng gu ngay lúc này của người dùng (`0.72 × Long-Term + 0.28 × Short-Term`).
3. **Ngữ cảnh Thời điểm (Time-of-Day / Day-of-Week Context):**
   - **Cuối tuần (Tối T6 / T7 / CN):** Tăng ưu tiên phim giải trí, bom tấn hành động, phiêu lưu, gia đình.
   - **Đêm muộn (22h–04h):** Ưu tiên phim chữa lành, nhẹ nhàng, tâm lý sâu lắng (hoặc bí ẩn/giật gân nếu hợp gu).
   - **Buổi tối ngày thường (18h–22h):** Cân bằng giữa thư giãn, hài hước, tình cảm và kịch tính.
   - **Ban ngày ngày thường (05h–18h):** Ưu tiên phim dễ xem, hoạt hình, truyền cảm hứng.
   - Đồng thời ghi nhớ `time_slot` trong `user_events` để học dần thói quen riêng của từng user theo từng khung giờ.

---

## 5. Vòng lặp MLOps Tự động Huấn luyện lại (Online Update + Champion–Challenger Retraining)

### Cơ chế triển khai (`state.py` + bảng `model_versions`)
1. **Cập nhật Online tức thời (< 10ms):** Sau mỗi hành vi (`view_detail`, `review_bounce`, `rate`, `dismiss`), hệ thống cập nhật ngay `user_events`, tham số Bandit $\text{Beta}(\alpha, \beta)$ và Short-term Profile.
2. **Cơ chế Champion–Challenger (Quản lý phiên bản mô hình):**
   - Đếm số tương tác mới kể từ lần huấn luyện gần nhất (`pending_new_interactions`).
   - Khi đạt ngưỡng (mặc định `10` tương tác mới, hoặc bấm nút **"⚡ Chạy Champion–Challenger Retrain ngay"** trong Phòng Lab ML & NLP):
     1. Huấn luyện mô hình **Challenger** trên dữ liệu mới nhất.
     2. Chạy đánh giá so sánh **NDCG@10** & **RMSE** giữa **Challenger** và **Champion** đang phục vụ.
     3. Nếu Challenger đạt `NDCG@10` tốt hơn hoặc tương đương ($\ge \text{Champion} - 0.002$) $\rightarrow$ **Promote thành Champion mới**; ngược lại ghi trạng thái `rejected` và giữ nguyên Champion cũ để đảm bảo hệ thống không bao giờ suy giảm chất lượng.
   - Toàn bộ lịch sử phiên bản được lưu trong bảng `model_versions` và hiển thị trực quan trên giao diện **Phòng Lab ML & NLP**.
