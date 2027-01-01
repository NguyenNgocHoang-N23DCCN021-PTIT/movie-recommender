"""Đo chatbot của Model 1 rồi lưu số liệu và biểu đồ vào backend/reports/<run_id>, để so các phiên bản với nhau.

Chạy: cd backend && python scripts/report_model1.py --name after_fix [--noise results.jsonl] [--previous <run_id>]
--noise: file do `eval_noise.py --llm --out` ghi ra. --previous: lượt cũ muốn đặt cạnh trên biểu đồ.
Báo cáo của mô hình cảm xúc do notebook Colab tạo, install_bilingual_sentiment.py chép vào cùng thư mục.
"""
import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND))
REPORTS_DIR = BACKEND.parent / "backend/reports"
RUNS_CSV_FIELDS = ["run_id", "date", "task", "model", "test_set", "n", "metric", "value"]
# phép đo -> (tên trên biểu đồ, chỉ số dùng để so)
CHATBOT_METRICS = {
    "intent_vi": ("Ý định, câu Việt", "acc"),
    "intent_en": ("Ý định, câu Anh", "acc"),
    "rag_constraints": ("Đúng thể loại,\nquốc gia, phủ định", "rate"),
    "reading": ("Câu gõ hỏng,\nthiếu ý, lạc đề", "rate"),
    "no_wrong_guess": ("Phim không có trong\nkho: không đoán bừa", "rate"),
    "right_film_shown": ("Tả phim có trong\nkho: ra đúng phim", "rate"),
    "plot_absent": ("Câu mới, phim không\ncó: không đoán bừa", "rate"),
    "plot_present": ("Câu mới, phim có\ntrong kho: ra đúng", "rate"),
}


def update_runs_csv(reports: Path = REPORTS_DIR) -> Path:
    """Gom điểm của mọi lượt vào runs.csv, dựng lại từ các metrics.json nên chạy nhiều lần không bị trùng dòng."""
    rows = []
    for path in sorted(reports.glob("*/metrics.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        for test_set, test in run["test"].items():
            rows += [[run["run_id"], run["date"], run["task"], run["model"], test_set, test["n"], metric, value]
                     for metric, value in test.items() if isinstance(value, float)]
    target = reports / "runs.csv"
    with open(target, "w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig để Excel đọc đúng dấu
        csv.writer(f, lineterminator="\n").writerows([RUNS_CSV_FIELDS, *rows])
    return target


def noise_score(path: Path) -> dict:
    results = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    passed = sum(not r["errors"] for r in results)
    return {"n": len(results), "passed": passed, "rate": round(passed / len(results), 4)}


def ask_back_scores(result: dict) -> dict:
    """Đổi tỉ lệ lỗi thành tỉ lệ làm đúng để mọi cột trên biểu đồ đều là càng cao càng tốt."""
    done_right = lambda wrong: {"n": wrong["n"], "rate": round(1 - wrong["rate"], 4)}
    return {"reading": result["read_right"], "no_wrong_guess": done_right(result["wrong_guess"]),
            "no_needless_question": done_right(result["needless_question"]), "right_film_shown": result["right_film_shown"]}


def compare(runs: list) -> dict:
    """Đặt các lượt cạnh nhau trên cùng những phép đo mà lượt mới nhất có."""
    keys = [k for k in CHATBOT_METRICS if k in runs[-1]["test"]]
    return {"title": "Chatbot trên các tập đánh giá", "groups": [f"{CHATBOT_METRICS[k][0]}\n(n = {runs[-1]['test'][k]['n']})" for k in keys],
            "versions": [{"name": r["model"], "values": [r["test"].get(k, {}).get(CHATBOT_METRICS[k][1]) for k in keys]} for r in runs]}


def write_report(run: dict, previous: list = (), reports: Path = REPORTS_DIR) -> Path:
    from scripts.model1_charts import draw_all  # cần matplotlib, chỉ nạp khi vẽ

    folder = reports / run["run_id"]
    folder.mkdir(parents=True, exist_ok=True)
    run["comparison"] = compare([*previous, run])
    (folder / "metrics.json").write_text(json.dumps(run, ensure_ascii=False, indent=1), encoding="utf-8")
    draw_all(folder)
    update_runs_csv(reports)
    return folder


def main():
    from scripts.eval_ask_back import evaluate as ask_back, evaluate_new_plots
    from scripts.eval_model1 import evaluate

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="tên ngắn, viết liền, ví dụ after_fix")
    ap.add_argument("--noise", type=Path)
    ap.add_argument("--previous", nargs="*", default=[])
    a = ap.parse_args()
    test = {k: v for k, v in evaluate("holdout").items() if k in CHATBOT_METRICS or k == "rag_retrieval"}
    test["rag_constraints"]["n"] = test["rag_constraints"].pop("n_movies")
    test |= ask_back_scores(ask_back("test")) | evaluate_new_plots()
    if a.noise:
        test["noise"] = noise_score(a.noise)
    previous = [json.loads((REPORTS_DIR / run_id / "metrics.json").read_text(encoding="utf-8")) for run_id in a.previous]
    today = f"{date.today():%Y-%m-%d}"
    print("Đã lưu", write_report({"run_id": f"{today}_{a.name}", "date": today, "task": "chatbot", "model": a.name, "test": test}, previous))


if __name__ == "__main__":
    main()
