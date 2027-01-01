"""Chấm chatbot nhiều đợt rồi lấy trung bình, thay cho cách chấm một lần.

data/nlp/eval/rounds.jsonl có 8 hạng mục, mỗi hạng mục 10 đợt, mỗi đợt 10 câu, tổng 800 câu do AI soạn ngày 2026-12-25, khóa trước lần chạy đầu tiên.
Sau lần chạy đầu chỉ sửa đáp án của s541: câu trả lời đúng nhưng đáp án đòi chữ 'directed', nay nhận cả 'director'.
Điểm khách quan là điểm của lần chạy đầu, lưu trong backend/reports. Đã sửa mã theo câu sai thì điểm chạy lại không còn khách quan.

Accuracy: tỉ lệ câu đúng. Micro F1: gộp mọi nhãn rồi tính F1. Macro F1: tính F1 từng nhãn rồi lấy trung bình.
Hạng mục mỗi câu chỉ có một nhãn thì Micro F1 luôn bằng Accuracy; hạng mục `constraints` (một câu nhiều điều kiện) và `plot` (có thể bỏ sót) mới khác.

Chạy: cd backend && python scripts/eval_rounds.py [--errors] [--out metrics.json] [--answers answers.jsonl]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.config import settings  # noqa: E402
from app.ml.chatbot import MovieRAGChatbot  # noqa: E402
from app.ml.intent_classifier import IntentClassifier  # noqa: E402
from scripts.eval_model1 import build_engine  # noqa: E402
from scripts.eval_noise import check  # noqa: E402

QUESTIONS = ROOT / "data" / "nlp" / "eval" / "rounds.jsonl"
CONSTRAINT_FIELDS = {"g": "included_genres", "ng": "excluded_genres", "c": "countries", "nc": "excluded_countries"}
# Câu mẫu của bản hiện tại, không phải dữ kiện phim: khi so với bản cũ thì không bắt bản cũ nói đúng từng chữ này
WORDING = {"không tìm thấy phim nào tên", "no movie called", "không chọn thay một trong hai", "won't pick a side", "vừa muốn vừa tránh", "asked to avoid",
           "diễn viên chính", "main cast", "Our library lists", "Our library lists the main cast", "rated", "direct", "came out in", "dài", "runs", "không ghi phim nào có"}
Label = Tuple[str, str]  # (nhãn đúng, nhãn đoán); chuỗi rỗng là không có


def action(res: dict) -> str:
    return "films" if res["recommended_movies"] else "declines" if res["intent"] == "chitchat" else "asks_or_says_none"


def grade(row: dict, res: dict, intent: str, by_id: Dict[int, dict]) -> Tuple[bool, List[Label], List[str]]:
    """(câu đúng hay sai, các cặp nhãn để tính F1, lý do sai)."""
    expect = row.get("expect", {})
    if "label" in row:
        return intent == row["label"], [(row["label"], intent)], [] if intent == row["label"] else [f"đoán {intent}"]
    if "movie_id" in expect:
        shown = res["recommended_movies"][0]["id"] if res["recommended_movies"] else None
        right = shown == expect["movie_id"]
        pairs = [("in_library", "in_library")] if right else [("in_library", "")] + ([("", "in_library")] if shown else [])
        return right, pairs, [] if right else [f"ra {by_id[shown]['title_vi']}" if shown else "không ra phim"]
    if "clarify" in expect:
        errors = [] if action(res) == "asks_or_says_none" else [f"đáng lẽ hỏi thêm, chatbot {action(res)}"]
    else:
        errors = check(expect, res, by_id)
    if row["category"] == "constraints":
        read = res["nlp_analysis"]
        wanted = {(key, v) for key in CONSTRAINT_FIELDS for v in ([expect[key]] if isinstance(expect.get(key), str) else expect.get(key, []))}
        found = {(key, v) for key, field in CONSTRAINT_FIELDS.items() for v in read[field]}
        return not errors, [*((v, v) for _, v in wanted & found), *((v, "") for _, v in wanted - found), *(("", v) for _, v in found - wanted)], errors
    if row["category"] == "plot_absent":
        return not errors, [("", "in_library")] if errors else [], errors
    wanted_action = "films" if expect.keys() & {"g", "c", "title", "child", "film"} else "asks_or_says_none" if "clarify" in expect else "no_films"
    got = wanted_action if not errors else action(res) if action(res) != wanted_action else "wrong_content"
    return not errors, [(wanted_action, got)], errors


def fair_to_old_versions(row: dict) -> dict | None:
    """Bỏ câu thuộc quy tắc mới chốt ở v9 và phần đáp án đòi đúng câu chữ; câu không còn gì để chấm thì bỏ (None)."""
    if row.get("new_rule"):
        return None
    if "expect" not in row:
        return row
    expect = {k: v for k, v in row["expect"].items() if k != "says" or v not in WORDING}
    return {**row, "expect": expect} if expect else None


def f1(pairs: List[Label]) -> Tuple[float, float]:
    """(micro F1, macro F1). Macro chỉ tính trên các nhãn có trong đáp án."""
    right, gold, guessed = Counter(g for g, p in pairs if g and g == p), Counter(g for g, _ in pairs if g), Counter(p for _, p in pairs if p)
    micro = 2 * sum(right.values()) / max(1, sum(gold.values()) + sum(guessed.values()))
    return micro, statistics.mean(2 * right[k] / (gold[k] + guessed[k]) for k in gold) if gold else 1.0


def summary(values: List[float]) -> dict:
    return {"mean": round(100 * statistics.mean(values), 1), "std": round(100 * statistics.pstdev(values), 1), "min": round(100 * min(values), 1), "max": round(100 * max(values), 1)}


def summarise(graded: List[dict]) -> dict:
    result = {}
    groups = {**{c: [c] for c in dict.fromkeys(r["category"] for r in graded)}, "plot": ["plot_present", "plot_absent"]}
    for name, members in groups.items():
        rounds = defaultdict(list)
        for r in graded:
            if r["category"] in members:
                rounds[r["round"]].append(r)
        scores = [(statistics.mean(r["right"] for r in rows), *f1([tuple(p) for r in rows for p in r["pairs"]])) for rows in rounds.values()]
        every = [tuple(p) for rows in rounds.values() for r in rows for p in r["pairs"]]
        result[name] = {"rounds": len(rounds), "questions": sum(map(len, rounds.values())), "accuracy": summary([s[0] for s in scores]),
                        "each_round": [round(100 * s[0], 1) for s in scores]}
        if not name.startswith("plot_"):  # F1 của phần tả phim tính chung hai nhóm có và không có trong kho
            # mỗi đợt có ít câu nên macro F1 từng đợt dao động theo nhãn vắng mặt: tính trên toàn bộ câu
            result[name] |= {"micro_f1": summary([s[1] for s in scores]), "macro_f1_all_questions": round(100 * f1(every)[1], 1)}
    parts = [result[c]["accuracy"]["mean"] for c in result if c != "plot"]
    return {"by_category": result, "overall_accuracy": round(statistics.mean(parts), 1)}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(QUESTIONS))
    ap.add_argument("--compare-versions", action="store_true", help="chỉ chấm những câu công bằng với cả bản cũ")
    ap.add_argument("--errors", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--answers")
    args = ap.parse_args()
    settings.ENABLE_LLM_QUERY_PARSER = False
    engine = build_engine()
    bot, clf = MovieRAGChatbot(engine), IntentClassifier()

    async def llm_is_off(**_):
        raise ConnectionError

    bot._call_ollama = llm_is_off
    by_id, graded = {m["id"]: m for m in engine.movies}, []
    for line in open(args.questions, encoding="utf-8"):
        row = json.loads(line)
        if args.compare_versions and not (row := fair_to_old_versions(row)):
            continue
        res = await bot.reply(message=row["message"], user_id=None, user_name="Minh", user_ratings=[], history=[])
        intent = str(clf.predict(row["message"], engine.nlp.parse_query(row["message"], engine.known_titles).to_dict())["intent"])
        right, pairs, errors = grade(row, res, intent, by_id)
        graded.append({**row, "right": right, "pairs": pairs, "errors": errors, "reply": res["reply"][:300], "movies": [m["title_vi"] for m in res["recommended_movies"]]})
        if args.errors and not right:
            print(f"{row['category']} {row['id']} | {row['message']} | {'; '.join(errors)[:160]}")
    metrics = summarise(graded)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.answers:
        Path(args.answers).write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in graded), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
