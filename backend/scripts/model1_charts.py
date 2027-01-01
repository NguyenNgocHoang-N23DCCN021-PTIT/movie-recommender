"""Vẽ biểu đồ cho mỗi lượt huấn luyện hoặc đánh giá Model 1, chỉ dựa vào metrics.json của lượt đó.

Notebook 04_model1_bilingual_sentiment chép nguyên file này, nên lượt train trên Colab và báo cáo trong repo vẽ giống nhau.
Cần matplotlib (requirements-report.txt).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # thứ tự cố định, phân biệt được khi mù màu
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
LANGUAGES = {"vi": "Tiếng Việt", "en": "Tiếng Anh"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left"})


def percent(value: float) -> str:
    return f"{value * 100:.1f}".replace(".", ",").removesuffix(",0") + "%"


def _save(fig, path: Path) -> Path:
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def draw_history(metrics: dict, folder: Path) -> Path:
    """Loss và điểm trên tập val sau từng vòng học."""
    history = metrics["history"]
    epochs = [h["epoch"] for h in history]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    losses = {"train": [h["loss"] for h in history]}
    if all("val_loss" in h for h in history):
        losses["val"] = [h["val_loss"] for h in history]
    f1_scores = {LANGUAGES[k]: [h[f"val_{k}"]["macro_f1"] for h in history] for k in LANGUAGES}
    for ax, lines, title in ((left, losses, "Loss theo vòng học"), (right, f1_scores, "Macro-F1 trên tập val")):
        for color, (name, values) in zip(SERIES, lines.items()):
            ax.plot(epochs, values, color=color, linewidth=2, marker="o", markersize=7, markeredgecolor="white", label=name)
            ax.annotate(f"{values[-1]:.3f}".replace(".", ","), (epochs[-1], values[-1]), xytext=(8, -3), textcoords="offset points")
        ax.set_title(title)
        ax.set_xlabel("Vòng")
        ax.set_xticks(epochs)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.margins(y=0.2)
        ax.legend(frameon=False)
    kept = metrics.get("best_epoch")
    if kept:
        right.axvline(kept, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=0)
        right.annotate(f"Giữ vòng {kept}", (kept, right.get_ylim()[0]), xytext=(-6, 6), textcoords="offset points", ha="right", color=MUTED)
    return _save(fig, folder / "training_history.png")


def draw_confusion(metrics: dict, folder: Path) -> Path:
    """Ma trận nhầm lẫn trên tập test. Màu theo phần trăm của từng nhãn đúng."""
    tests = [(name, metrics["test"][k]) for k, name in LANGUAGES.items() if "confusion_matrix" in metrics["test"].get(k, {})]
    fig, axes = plt.subplots(1, len(tests), figsize=(4.7 * len(tests), 4), squeeze=False)
    for ax, (name, test) in zip(axes[0], tests):
        labels, matrix = test.get("labels") or metrics["labels"], test["confusion_matrix"]
        shares = [[c / max(1, sum(row)) for c in row] for row in matrix]
        ax.imshow(shares, cmap=BLUES, vmin=0, vmax=1)
        for i, row in enumerate(matrix):
            for j, count in enumerate(row):
                ax.text(j, i, f"{shares[i][j]:.0%}\n({count})", ha="center", va="center", color="white" if shares[i][j] > 0.5 else INK)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("Mô hình đoán")
        ax.set_ylabel("Nhãn đúng")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        size = f"{test['n']:,}".replace(",", ".")
        ax.set_title(f"{name}, {size} câu, đúng {percent(test['acc'])}")
    fig.tight_layout()
    return _save(fig, folder / "confusion_matrix.png")


def draw_comparison(metrics: dict, folder: Path) -> Path:
    """Cột nhóm: mỗi nhóm là một phép đo, mỗi màu là một phiên bản. Mọi giá trị nằm trong khoảng 0 đến 1."""
    chart = metrics["comparison"]
    groups, versions = chart["groups"], chart["versions"]
    width = 0.8 / len(versions)
    fig, ax = plt.subplots(figsize=(max(6.5, 1.0 + 0.74 * len(groups) * len(versions), 1.85 * len(groups)), 4))
    for k, (color, version) in enumerate(zip(SERIES, versions)):
        spots = [g + (k - (len(versions) - 1) / 2) * width for g in range(len(groups))]
        found = [(x, v) for x, v in zip(spots, version["values"]) if v is not None]
        ax.bar([x for x, _ in found], [v for _, v in found], width=width * 0.92, color=color, label=version["name"])
        for x, v in found:
            ax.annotate(percent(v), (x, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.set_title(chart["title"], pad=30)
    ax.legend(frameon=False, ncols=len(versions), loc="lower left", bbox_to_anchor=(-0.01, 1.0))
    return _save(fig, folder / "comparison.png")


def draw_all(folder: Path) -> list:
    """Vẽ mọi biểu đồ mà metrics.json trong thư mục có đủ số liệu."""
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    drawn = [draw_history(metrics, folder)] if metrics.get("history") else []
    if any("confusion_matrix" in t for t in metrics.get("test", {}).values()):
        drawn.append(draw_confusion(metrics, folder))
    if metrics.get("comparison"):
        drawn.append(draw_comparison(metrics, folder))
    return drawn
