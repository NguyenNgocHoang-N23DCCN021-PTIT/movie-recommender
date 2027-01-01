"""
Cấp hoặc thu quyền quản trị. Chạy trong thư mục backend:
    .\\.venv\\Scripts\\python.exe -m app.set_role grant TÊN_ĐĂNG_NHẬP
    .\\.venv\\Scripts\\python.exe -m app.set_role revoke TÊN_ĐĂNG_NHẬP

Chỉ người ngồi ở máy chủ làm được, trên web không có đường nào đổi quyền. Vì vậy hệ thống không cần tài khoản quản trị có sẵn mật khẩu.
"""

import sys

from app.admin import store
from app.database import init_db

ROLES = {"grant": store.ADMIN, "revoke": "user"}


def main(command: str, username: str) -> int:
    init_db()  # kho tạo từ bản trước chưa có cột quyền và bảng nhật ký
    log_id = store.start_log(0, "Người vận hành máy chủ", f"{command}_admin", None, username.strip(), "", "")
    user = store.set_role(username, ROLES[command])
    store.finish_log(log_id, user is not None, user and user["id"])
    if user is None:
        print(f"Không đổi được quyền của '{username}'. Hãy đăng ký tài khoản này trên web trước. Tài khoản dùng thử và tài khoản đang bị khóa thì không dùng được.")
        return 1
    print(f"Đã {'cấp' if command == 'grant' else 'thu'} quyền quản trị của '{user['username']}'. Người này cần đăng nhập lại.")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # cửa sổ lệnh Windows có thể không dùng UTF-8
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) != 3 or sys.argv[1] not in ROLES or not sys.argv[2].strip():
        sys.exit("Cách dùng: python -m app.set_role grant|revoke TÊN_ĐĂNG_NHẬP")
    sys.exit(main(sys.argv[1], sys.argv[2]))
