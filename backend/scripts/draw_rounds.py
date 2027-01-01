"""Vẽ kết quả chấm nhiều đợt (eval_rounds.py) từ một file rounds_metrics.json: điểm từng hạng mục và so các bản.

Chạy: cd backend && python scripts/draw_rounds.py rounds_metrics.json <thư mục ảnh>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.model1_charts import BLUES, GRID, INK, MUTED, SERIES, _save, plt  # noqa: E402


def number(value: float) -> str:
    return f"{value:.1f}".replace(".", ",")


def draw_categories(metrics: dict, folder: Path) -> Path:
    """Chấm là trung bình, vạch là đợt thấp nhất và cao nhất; ba cột số bên phải là trung bình các đợt."""
    rows = metrics["categories"]
    fig, ax = plt.subplots(figsize=(11.5, 0.56 * len(rows) + 2.1))
    fig.subplots_adjust(left=0.31, right=0.70, top=0.80, bottom=0.13)
    for y, row in enumerate(reversed(rows)):
        score = row["accuracy"]
        ax.plot([score["min"], score["max"]], [y, y], color="#84b9f3", linewidth=5, solid_capstyle="round", zorder=2)
        ax.plot(score["mean"], y, "o", color=SERIES[0], markersize=11, markeredgecolor="white", markeredgewidth=2, zorder=3)
        ax.text(-0.03, y, row["name"], transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=10.5)
        for x, key in ((1.13, "accuracy"), (1.40, "micro_f1"), (1.67, "macro_f1")):
            value = row[key]["mean"] if isinstance(row[key], dict) else row[key]
            ax.text(x, y, number(value), transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=11, weight="bold" if key == "accuracy" else "normal")
    for x, name in ((1.13, "Accuracy"), (1.40, "Micro F1"), (1.67, "Macro F1")):
        ax.text(x, len(rows) - 0.25, name, transform=ax.get_yaxis_transform(), ha="center", va="center", color=MUTED, fontsize=10)
    mean = metrics["overall"]
    ax.axhline(-0.6, xmin=-0.8, xmax=1.8, color=GRID, clip_on=False)
    ax.text(-0.03, -1.0, "Trung bình cộng các hạng mục", transform=ax.get_yaxis_transform(), ha="right", va="center", weight="bold", fontsize=10.5)
    ax.plot(mean["accuracy"], -1.0, "D", color=INK, markersize=8, zorder=3)
    for x, key in ((1.13, "accuracy"), (1.40, "micro_f1"), (1.67, "macro_f1")):
        ax.text(x, -1.0, number(mean[key]), transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=11, weight="bold")
    ax.set_xlim(40, 102)
    ax.set_ylim(-1.5, len(rows) - 0.4)
    ax.set_xticks(range(40, 101, 10), [f"{v}%" for v in range(40, 101, 10)])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    fig.text(0.02, 0.955, metrics["title"], fontsize=14, weight="bold")
    fig.text(0.02, 0.905, metrics["subtitle"], fontsize=10, color=MUTED)
    fig.text(0.02, 0.868, "Chấm tròn: accuracy trung bình 10 đợt. Vạch nhạt: từ đợt thấp nhất tới đợt cao nhất.", fontsize=10, color=MUTED)
    fig.text(0.02, 0.012, metrics["note"], fontsize=8.5, color=MUTED, va="bottom")
    return _save(fig, folder / "rounds_by_category.png")


def draw_versions(metrics: dict, folder: Path) -> Path:
    """Bảng màu accuracy trung bình 10 đợt của từng bản trên cùng một bộ câu."""
    versions, names = metrics["versions"], metrics["version_columns"]
    cells = [[*v["accuracy"], v["mean"]] for v in versions]
    fig, ax = plt.subplots(figsize=(11.5, 0.62 * len(versions) + 2.2))
    ax.imshow(cells, cmap=BLUES, vmin=0, vmax=115, aspect="auto")
    for y, row in enumerate(cells):
        for x, value in enumerate(row):
            ax.text(x, y, number(value), ha="center", va="center", color="white" if value > 62 else INK, weight="bold" if x == len(row) - 1 or versions[y].get("chosen") else "normal")
    ax.set_xticks(range(len(names) + 1), [*names, "Trung\nbình"], color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(versions)), [v["name"] for v in versions], color=INK)
    for label, version in zip(ax.get_yticklabels(), versions):
        label.set_fontweight("bold" if version.get("chosen") else "normal")
    ax.set_xticks([i + 0.5 for i in range(len(names))], minor=True)
    ax.set_yticks([i + 0.5 for i in range(len(versions) - 1)], minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(metrics["versions_title"], fontsize=14, pad=16, x=-0.26)
    ax.text(-0.26, -0.04, metrics["versions_note"], transform=ax.transAxes, fontsize=8.5, color=MUTED, va="top")
    return _save(fig, folder / "rounds_by_version.png")


def draw_bars(title: str, groups: list, series: list, note: str, path: Path) -> Path:
    """Cột nhóm; `series` là danh sách (tên, các giá trị theo nhóm)."""
    fig, ax = plt.subplots(figsize=(1.95 * len(groups), 4.6))
    width = 0.86 / len(series)
    for i, (color, (name, values)) in enumerate(zip(SERIES, series)):
        xs = [x + (i - (len(series) - 1) / 2) * width for x in range(len(groups))]
        ax.bar(xs, values, width * 0.92, color=color, label=name, zorder=2)
        for x, value in zip(xs, values):
            ax.text(x, value + 1.2, number(value).removesuffix(",0") + "%", ha="center", va="bottom", fontsize=8.6)
    ax.set_xticks(range(len(groups)), groups, fontsize=9.8)
    ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    ax.set_ylim(0, 108)
    ax.tick_params(length=0)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.set_axisbelow(True)
    ax.margins(x=0.02)
    ax.set_title(title, pad=34, fontsize=12)
    ax.legend(ncols=len(series), frameon=False, loc="lower left", bbox_to_anchor=(-0.01, 1.0))
    fig.text(0.125, -0.10, note, fontsize=8.8, color=MUTED, va="top", linespacing=1.5)
    return _save(fig, path)


def draw_version_bars(metrics: dict, folder: Path) -> Path:
    chart = metrics["version_bars"]
    return draw_bars(chart["title"], chart["groups"], [(s["name"], s["values"]) for s in chart["series"]], chart["note"], folder / "rounds_versions_bars.png")


def draw_metric_bars(metrics: dict, folder: Path) -> Path:
    mean = lambda v: v["mean"] if isinstance(v, dict) else v
    rows = metrics["categories"]
    series = [(name, [*(mean(r[key]) for r in rows), metrics["overall"][key]]) for name, key in (("Accuracy", "accuracy"), ("Micro F1", "micro_f1"), ("Macro F1", "macro_f1"))]
    groups = [f"{r['short_name']}\n(n = {r['questions']})" for r in rows] + ["TRUNG BÌNH\nCỘNG"]
    return draw_bars("Model 1 đang dùng: điểm trung bình 10 đợt", groups, series, metrics["note"], folder / "rounds_metrics_bars.png")


if __name__ == "__main__":
    data, out = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    print(draw_categories(data, out), draw_versions(data, out), draw_version_bars(data, out), draw_metric_bars(data, out))
