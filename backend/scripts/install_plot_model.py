"""Cài mô hình so nghĩa BGE-M3 để tìm phim theo nội dung người dùng tả, dùng được cả câu tiếng Anh.

Nguồn: huggingface.co/Xenova/bge-m3, bản ONNX 8 bit của BAAI/bge-m3 (giấy phép MIT), tải khoảng 587 MB.
Chỉ nhận đúng phiên bản và đúng mã SHA-256 ghi bên dưới. Không cài thì chatbot vẫn chạy bằng TF-IDF, chỉ kém chính xác hơn.
Chạy: cd backend && python scripts/install_plot_model.py [thư mục đã tải sẵn model_quantized.onnx và tokenizer.json]
"""
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import ARTIFACTS_DIR  # noqa: E402
from app.ml.plot_search import MODEL_FILE, TOKENIZER_FILE, load_plot_encoder  # noqa: E402
from app.security import register_artifact, sha256_file  # noqa: E402

SOURCE = "https://huggingface.co/Xenova/bge-m3/resolve/4de13258303883538bd53b696b452bf8099f0858/"
FILES = {  # tên cài đặt -> (đường dẫn trong kho Hugging Face, SHA-256)
    MODEL_FILE: ("onnx/model_quantized.onnx", "0826f8c1ab9edf1801db86c61919d4d108e8bfc0b809ec823ad366882ff0b77d"),
    TOKENIZER_FILE: ("tokenizer.json", "6710678b12670bc442b99edc952c4d996ae309a7020c1fa0096dd245c2faf790"),
}


def install(downloaded: Path | None = None, folder: Path = ARTIFACTS_DIR) -> None:
    tmp = {name: folder / (name + ".tmp") for name in FILES}
    try:
        for name, (path, sha256) in FILES.items():
            if downloaded:
                shutil.copyfile(downloaded / Path(path).name, tmp[name])
            else:
                print(f"Đang tải {path} ...")
                with urllib.request.urlopen(SOURCE + path) as src, open(tmp[name], "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
            if sha256_file(tmp[name]) != sha256:
                raise ValueError(f"{path} không đúng mã SHA-256, không cài")
        for name, dst in tmp.items():
            dst.replace(folder / name)
            register_artifact(folder / name)
    finally:
        for dst in tmp.values():
            dst.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        install(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    except (ValueError, OSError) as e:
        sys.exit(f"Chưa cài được: {e}")
    if load_plot_encoder() is None:
        sys.exit("Đã chép file nhưng chưa nạp được. Chạy: python -m pip install -r requirements-bilingual.txt")
    print("Đã cài. Khởi động lại backend để dùng.")
