# Trang quản trị

Địa chỉ: http://localhost:5173/admin, chạy cùng web và backend như bình thường.

## Tạo quản trị viên đầu tiên

1. Khởi động lại backend một lần để kho tự thêm cột còn thiếu. Dữ liệu cũ giữ nguyên.
2. Mở http://localhost:5173 và đăng ký một tài khoản bình thường, tự đặt mật khẩu.
3. Mở cửa sổ lệnh trong thư mục `backend`, chạy: `.\.venv\Scripts\python.exe -m app.set_role grant TÊN_ĐĂNG_NHẬP`
4. Vào http://localhost:5173/admin và đăng nhập lại bằng tài khoản đó.

Thu quyền: thay `grant` bằng `revoke`, có hiệu lực ngay.

## Cho thầy xem AI 1 xử lý từng câu

1. Ở trang quản trị, bấm **Model AI 1**. Mục **Xử lý từng câu** mở sẵn.
2. Gõ một câu hoặc bấm câu mẫu. Trang hiện lần lượt từng bước: kiểm tra an toàn, hiểu câu hỏi, tra kho, so lời tả, xếp hạng, gọi Qwen; mỗi bước có giải thích và thời gian. Cuối cùng là kết quả và câu trả lời.
3. Muốn xem câu từ trang xem phim: mở cửa sổ ẩn danh, nhắn cho chatbot khi chưa đăng nhập hoặc bằng tài khoản dùng thử. Câu đó tự hiện trong danh sách, chậm nhất khoảng 1,5 giây.

Câu của người dùng đã đăng ký chỉ hiện các bước, không hiện chữ. Câu quản trị viên tự nhắn cho chatbot thì chỉ người đó thấy chữ.

## Làm được gì

| Mục | Việc |
|---|---|
| Tổng quan | số phim, người dùng, bình luận, thao tác gần đây |
| Model AI 1 | xem từng bước xử lý, đổi mô hình đang chạy, so các mô hình với cùng một câu, xem điểm và phiên bản |
| Phim | tìm, thêm, sửa, ẩn, hiện lại |
| Người dùng | tìm, khóa, mở khóa, xóa hẳn kèm toàn bộ dữ liệu |
| Bình luận | tìm, lọc khen chê, xóa, có thể xóa luôn điểm sao |
| Nhật ký | ai làm gì, lúc nào, từ địa chỉ nào, lý do, kết quả |

**Chọn mô hình:** mỗi việc một khối, mỗi mô hình một thẻ có điểm, lý do chọn và nút "Dùng mô hình này". Đổi là có hiệu lực với mọi người dùng từ câu tiếp theo, khởi động lại vẫn giữ. Nút "Về mặc định" đưa lại bộ đã chọn sau khi so điểm. Mô hình không chạy được trên máy thì nút bị khóa kèm lý do, máy chủ cũng từ chối và giữ mô hình đang chạy.

**Điểm:** chép từ `backend/reports/` vào `backend/data/model_card.json`, test báo nếu lệch. Đây là điểm bản v9. Các bản cũ chỉ xem điểm vì mỗi bản là một bộ mã khác.

**Dữ liệu riêng:** câu người dùng gõ chỉ nằm trong bộ nhớ của backend, tối đa 20 câu mỗi loại và không quá 60 phút, khởi động lại là mất. Email, số điện thoại, số giấy tờ được che. Câu nhắc tới mật khẩu hay thông tin tài khoản thì không hiện chữ, trừ câu quản trị viên tự gõ thử. Tên riêng người dùng tự gõ trong câu thì không nhận ra để che được.

## Mã nằm ở đâu

| Phần | Chỗ |
|---|---|
| Đường web `/api/admin/*` | `backend/app/routers/admin.py` |
| Câu lệnh SQL, nhật ký | `backend/app/admin/store.py`, `audit.py` |
| Ghi từng bước AI 1 | `backend/app/admin/activity.py`, `ai1.py`, `backend/app/ml/trace.py` |
| Đổi và so mô hình | `backend/app/admin/serving.py`, `models.py`, `comparison.py`, `backend/app/ml/model_choice.py` |
| Giao diện | `frontend/src/admin/` |
| Kiểm thử | `backend/tests/test_admin.py` |

## Bảo mật, đối chiếu OWASP Top 10 (2021)

| Mục | Cách làm |
|---|---|
| A01 Kiểm soát truy cập | Quyền kiểm tra ở máy chủ cho mọi đường `/api/admin/*`, khai báo một lần cho cả nhóm, có test quét từng đường. Quyền đọc thẳng từ kho ở từng yêu cầu. Trên web không có đường nào để cấp quyền |
| A03 Chèn mã | Câu lệnh SQL dùng tham số. Địa chỉ ảnh chỉ nhận `https://`. Nội dung người dùng viết hiện ra dạng chữ |
| A04 Thiết kế | Không khóa hay xóa được quản trị viên và tài khoản dùng thử. Xóa người dùng phải nhập lại mật khẩu. Phim chỉ ẩn, không xóa |
| A05 Cấu hình | Không có tài khoản hay mật khẩu quản trị mặc định |
| A07 Xác thực | Phiên quản trị 8 giờ, phiên thường 7 ngày. Đổi quyền hoặc khóa thì đóng mọi phiên cũ. Đăng nhập sai nhiều lần bị chặn tạm |
| A09 Nhật ký | Ghi trước khi làm, chốt kết quả sau; không ghi được thì không cho làm. Trang web chỉ đọc được nhật ký |

## Giới hạn

- Chưa có xác thực hai lớp cho quản trị viên.
- Nhật ký nằm trong `cinemind.db`. Ai mở được file này thì vẫn sửa được nhật ký.
- Phim vừa thêm, sửa hay ẩn có hiệu lực ngay ở danh sách phim. Trợ lý và phần gợi ý phải học lại ở nền nên chậm hơn một chút.
