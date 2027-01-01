"""Đo hai mặt của việc hỏi lại khi chưa chắc: đoán bừa ít đi bao nhiêu, và có hỏi lại quá nhiều khi câu vốn đã rõ không.

- Câu tả phim soạn mới (plot_holdout.csv, 30 phim có và 30 phim không có trong kho, Việt và Anh): khóa lại trước khi sửa thuật toán, chỉ để báo cáo.
- Phim không có trong kho (absent_plots.csv, do AI soạn): đưa danh sách phim là đoán bừa.
- Tả phim có trong kho: phim đúng phải có mặt trong danh sách.
- Câu gõ hỏng, câu vô nghĩa, câu thiếu dữ kiện, câu lạc đề (reading_attempts.csv, do AI soạn): mỗi loại phải ra đúng kiểu trả lời.
- Câu đã rõ (tả phim có trong kho, nêu thể loại hay quốc gia mà kho có phim): hỏi lại là thừa.
Ngưỡng MIN_*_SCORE trong plot_search.py chọn bằng `dev`; `test` chỉ để báo cáo. Chạy với câu soạn sẵn, không cần Qwen.

Chạy: cd backend && python scripts/eval_ask_back.py [--split dev|test|new_plots] [--errors]
"""
import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import settings  # noqa: E402
from app.ml.chatbot import MovieRAGChatbot  # noqa: E402
from scripts.eval_model1 import build_engine, rows  # noqa: E402

# Từ v9.4 câu lạc đề cũng được nhắc lại nguyên văn rồi xin giải thích, nên hai kiểu này tính là một
DECLINED = {"not_understood", "off_topic"}
NOT_UNDERSTOOD = re.compile(r"chưa hiểu|không hiểu|chưa đọc rõ|don't understand|not sure I read")


def offline_chatbot():
    """(kho phim, hàm hỏi chatbot) khi không bật Qwen."""
    settings.ENABLE_LLM_QUERY_PARSER = False
    engine = build_engine()
    bot = MovieRAGChatbot(engine)

    async def ollama_is_off(**_):
        return ""

    bot._call_ollama = ollama_is_off
    return engine, lambda message: asyncio.run(bot.reply(message=message, user_id=None, user_name="bạn", user_ratings=[], history=[]))


def evaluate_new_plots(errors: bool = False) -> dict:
    """Tả phim có trong kho thì phải ra đúng phim đó, tả phim không có thì không được đưa phim nào."""
    _, ask = offline_chatbot()
    shown = [(x["query"], x["movie_id"], [str(m["id"]) for m in ask(x["query"])["recommended_movies"]]) for x in rows("plot_holdout.csv")]
    present, absent = [x for x in shown if x[1]], [x for x in shown if not x[1]]
    missed, guessed = [q for q, movie, films in present if movie not in films], [q for q, _, films in absent if films]
    if errors:
        print("Không ra đúng phim:", *missed, "Đoán bừa:", *guessed, sep="\n  ")
    return {"plot_present": {"n": len(present), "rate": round(1 - len(missed) / len(present), 4)},
            "plot_absent": {"n": len(absent), "rate": round(1 - len(guessed) / len(absent), 4)}}


def evaluate(split: str = "dev", errors: bool = False) -> dict:
    engine, ask = offline_chatbot()

    def films(message: str) -> list:
        return ask(message)["recommended_movies"]

    def outcome(res: dict) -> str:
        if res["recommended_movies"]:
            return "films"
        if NOT_UNDERSTOOD.search(res["reply"]):
            return "not_understood"
        return "off_topic" if res["intent"] == "chitchat" else "ask_more"

    def reads_right(x: dict) -> bool:
        res = ask(x["message"])
        shown = [engine.movie_by_id[m["id"]] for m in res["recommended_movies"]]
        got = outcome(res)
        return (got == x["expected"] or {got, x["expected"]} <= DECLINED) and all((not x["genre"] or x["genre"] in m["genres"]) and (not x["country"] or x["country"] == m["country"]) for m in shown)

    def fits(x: dict, m: dict) -> bool:
        return ((not x["country"] or m["country"] == x["country"]) and (not x["genre"] or x["genre"] in m["genres"])
                and (not x["not_genre"] or x["not_genre"] not in m["genres"]) and (not x["not_country"] or m["country"] != x["not_country"]))

    absent = [x["query"] for x in rows("absent_plots.csv") if x["split"] == split]
    plots = [("phim " + x["query"].removeprefix("phim "), int(x["movie_id"])) for x in rows("rag_queries.csv") if x["split"] == split]
    clear = [x["query"] for x in rows("rag_constraints.csv") if x["split"] == split and any(fits(x, m) for m in engine.movies)]
    guessed = [q for q in absent if films(q)]
    asked = [q for q in [q for q, _ in plots] + clear if not films(q)]
    reading = [x for x in rows("reading_attempts.csv") if x["split"] == split]
    misread = [x for x in reading if not reads_right(x)]
    if errors:
        print("Đọc sai:", *(f"{x['message']} (cần {x['expected']})" for x in misread), sep="\n  ")
        print("Đoán bừa:", *guessed, "Hỏi lại thừa:", *asked, sep="\n  ")
    n_clear = len(plots) + len(clear)
    return {"wrong_guess": {"n": len(absent), "rate": round(len(guessed) / len(absent), 4)},
            "needless_question": {"n": n_clear, "rate": round(len(asked) / n_clear, 4)},
            "right_film_shown": {"n": len(plots), "rate": round(sum(i in [m["id"] for m in films(q)] for q, i in plots) / len(plots), 4)},
            "read_right": {"n": len(reading), "rate": round(1 - len(misread) / len(reading), 4)}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test", "new_plots"], default="dev")
    ap.add_argument("--errors", action="store_true")
    args = ap.parse_args()
    print(json.dumps(evaluate_new_plots(args.errors) if args.split == "new_plots" else evaluate(args.split, args.errors), ensure_ascii=False, indent=1))
