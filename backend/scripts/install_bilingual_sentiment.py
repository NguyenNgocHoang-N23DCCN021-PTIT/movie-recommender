"""Cài bộ cảm xúc Việt + Anh tải từ Colab (bilingual_sentiment.zip) vào backend/artifacts.

Chỉ lấy đúng 3 file cần dùng, đối chiếu SHA-256 rồi mới ghi vào danh sách tin cậy checksums.json.
Số liệu và biểu đồ của lượt train (thư mục report trong zip) được chép vào backend/reports/<run_id>.
Chạy: cd backend && python scripts/install_bilingual_sentiment.py <đường dẫn bilingual_sentiment.zip>
"""
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import ARTIFACTS_DIR  # noqa: E402
from app.ml.transformer_sentiment import METRICS_FILE, MODEL_FILE, TOKENIZER_FILE, load_transformer_sentiment  # noqa: E402
from app.security import register_artifact  # noqa: E402
from scripts.report_model1 import REPORTS_DIR, update_runs_csv  # noqa: E402

MAX_BYTES = 2_000_000_000
# Tên file và khóa trong gói xuất trước khi notebook đổi sang tên tiếng Anh (lượt huấn luyện ngày 25/12/2026)
LEGACY_PREFIX, LEGACY_SMOKE_KEY = "sentiment_song_ngu", "chay_thu"


def install(zip_path: Path, folder: Path = ARTIFACTS_DIR) -> dict:
    with zipfile.ZipFile(zip_path) as z:
        members = {n: n for n in (MODEL_FILE, TOKENIZER_FILE, METRICS_FILE)}  # tên cài đặt -> tên trong zip
        if METRICS_FILE not in z.namelist():
            members = {n: n.replace("sentiment_bilingual", LEGACY_PREFIX) for n in members}
        missing = set(members.values()) - set(z.namelist())
        if missing:
            raise ValueError(f"File zip thiếu {', '.join(sorted(missing))}")
        if sum(z.getinfo(n).file_size for n in members.values()) > MAX_BYTES:
            raise ValueError("File zip quá lớn")
        meta = json.loads(z.read(members[METRICS_FILE]))
        if meta.get("smoke_test") or meta.get(LEGACY_SMOKE_KEY):
            raise ValueError("Đây là kết quả chạy thử (SMOKE_TEST = True), không dùng cho web")
        # ghi ra file tạm và kiểm tra xong mới thay file đang dùng
        tmp = {n: folder / (n + ".tmp") for n in members}
        try:
            for name, dst in tmp.items():
                h = hashlib.sha256()
                with z.open(members[name]) as src, open(dst, "wb") as out:
                    while chunk := src.read(1 << 20):
                        h.update(chunk)
                        out.write(chunk)
                if name != METRICS_FILE and h.hexdigest() != meta["sha256"][members[name]]:
                    raise ValueError(f"{name} bị hỏng hoặc đã bị sửa")
            for name, dst in tmp.items():
                dst.replace(folder / name)
                register_artifact(folder / name)
        finally:
            for dst in tmp.values():
                dst.unlink(missing_ok=True)
    return meta


def install_report(zip_path: Path, reports: Path = REPORTS_DIR) -> Optional[Path]:
    """Chép metrics.json và các biểu đồ PNG của lượt train. Gói cũ không có thư mục report thì bỏ qua."""
    with zipfile.ZipFile(zip_path) as z:
        if "report/metrics.json" not in z.namelist():
            return None
        run_id = json.loads(z.read("report/metrics.json"))["run_id"]
        if not re.fullmatch(r"[\w-]{1,80}", run_id):
            raise ValueError("Tên lượt train không hợp lệ")
        folder = reports / run_id
        folder.mkdir(parents=True, exist_ok=True)
        for name in z.namelist():
            if re.fullmatch(r"report/(metrics\.json|[a-z_]+\.png)", name):
                (folder / Path(name).name).write_bytes(z.read(name))
    update_runs_csv(reports)
    return folder


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    try:
        info = install(Path(sys.argv[1]))
        report = install_report(Path(sys.argv[1]))
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as e:
        sys.exit(f"Chưa cài được: {e}")
    model = load_transformer_sentiment()
    if model is None:
        sys.exit("Đã chép file nhưng chưa nạp được. Chạy: python -m pip install -r requirements-bilingual.txt")
    print("Đã cài. Tiếng Việt:", info["test_vi"], "| Tiếng Anh:", info["test_en"])
    for t in ("Phim không hề dở như lời đồn", "The plot was dull"):
        p = model.predict_proba(t)
        print(f"  {max(p, key=p.get)}  {t}")
    if report:
        print("Số liệu và biểu đồ:", report)
    print("Khởi động lại backend để dùng mô hình mới.")
