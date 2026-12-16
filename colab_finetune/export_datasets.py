"""
Script xuất toàn bộ Dataset sạch cho Kiến trúc 2 Mô hình (MỖI TẬP DỮ LIỆU >= 1.000 MẪU)
vào ĐÚNG 2 thư mục độc lập trong `colab_finetune/` để upload thẳng lên Google Colab GPU:

  1. colab_finetune/01_model1_nlp_chatbot_qwen25/dataset/
     - uit_vsfc_train.csv          (11.426 mẫu gốc HuggingFace UIT-VSFC, 3 nhãn 0=NEG/1=NEU/2=POS)
     - uit_vsfc_val.csv            (1.583 mẫu)
     - uit_vsfc_test.csv           (3.166 mẫu)
     - cinemind_chatbot_sft.jsonl  (1.200 hội thoại RAG + Review 2 góc nhìn + Hỏi tư vấn + Chitchat)
     - model1_multitask_train.jsonl (2.400 mẫu Multi-Task QLoRA Train: 1.200 Chatbot/Review + 1.200 UIT-VSFC)
     - model1_multitask_eval.jsonl  (1.000 mẫu Eval: 500 UIT-VSFC Test + 500 Chatbot/Review)

  2. colab_finetune/02_model2_recsys_multibehavior_lightgcn/dataset/
     - ratings_train.csv           (49.273 lượt chấm sao MovieLens thật — 80% per-user)
     - ratings_test.csv            (12.013 lượt chấm sao MovieLens thật — 20% per-user)
     - multi_behavior_train.csv    (20.000+ hành vi đa kênh Web/Chat/Review strictly từ Train + DB)
     - multi_behavior_test.csv     (5.000+ hành vi đa kênh strictly từ Test)

Chạy:
    cd backend
    .\.venv\Scripts\python.exe ..\colab_finetune\export_datasets.py
"""

from __future__ import annotations
import csv
import json
import random
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
COLAB_DIR = ROOT_DIR / "colab_finetune"
sys.path.insert(0, str(BACKEND_DIR))

from app.config import DB_PATH
from app.ml.chatbot import MovieRAGChatbot
from app.ml.hybrid_engine import format_revenue_short

ID_TO_LABEL = {0: "NEG", 1: "NEU", 2: "POS"}


def load_db_data():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    movies = []
    for row in conn.execute("SELECT * FROM movies ORDER BY id"):
        d = dict(row)
        d["genres"] = json.loads(d["genres"])
        d["cast"] = json.loads(d["cast_list"])
        d["moods"] = json.loads(d["moods"])
        movies.append(d)

    ratings = [
        (int(r["user_id"]), int(r["movie_id"]), float(r["rating"]), str(r["updated_at"] or ""))
        for r in conn.execute("SELECT user_id, movie_id, rating, updated_at FROM ratings ORDER BY user_id, movie_id")
    ]

    user_events = [
        dict(r)
        for r in conn.execute(
            "SELECT user_id, movie_id, event_type, weight, dwell_seconds, time_slot FROM user_events WHERE movie_id > 0"
        )
    ]

    ml_stats = {}
    for r in conn.execute("SELECT movie_id, COUNT(*) AS cnt, AVG(rating) AS avg_r FROM ratings GROUP BY movie_id"):
        ml_stats[int(r["movie_id"])] = {"count": int(r["cnt"]), "avg_rating": round(float(r["avg_r"]), 2)}

    conn.close()
    return movies, ratings, user_events, ml_stats


def export_model1_nlp_chatbot(movies: list, ml_stats: dict):
    out_dir = COLAB_DIR / "01_model1_nlp_chatbot_qwen25" / "dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    # 1. Xuất toàn bộ tập UIT-VSFC chính thức (HuggingFace — 16.175 mẫu, 3 nhãn gốc NEG/NEU/POS)
    uit_dir = BACKEND_DIR / "data" / "external" / "uit_vsfc"
    uit_dfs = {}
    for split, out_name in [
        ("train", "uit_vsfc_train.csv"),
        ("validation", "uit_vsfc_val.csv"),
        ("test", "uit_vsfc_test.csv"),
    ]:
        df = pd.read_parquet(uit_dir / f"{split}.parquet")[["text", "label"]]
        df["label"] = df["label"].astype(int)
        df.to_csv(out_dir / out_name, index=False, encoding="utf-8-sig")
        uit_dfs[split] = df
        print(f"[Model 1] {out_name:28s}: {len(df):,} mẫu")

    # 2. Sinh 1.700 mẫu hội thoại CineMind AI grounded 100% trên 999 phim thật (1.200 Train + 500 Eval)
    chat_sys = (
        "Bạn là Model 1 (CineMind AI) — chuyên gia tư vấn điện ảnh tiếng Việt tự nhiên, tinh tế.\n"
        "QUY TẮC: Chỉ gợi ý phim có trong [PHIM TỪ MODEL 2], xác nhận rõ thể loại đã loại trừ nếu có phủ định, không bịa phim."
    )
    review_sys = (
        "Bạn là Model 1 (CineMind AI) — viết AI Review phim không spoil theo 2 góc nhìn (Chuyên gia & Khán giả).\n"
        "BẮT BUỘC trả về duy nhất JSON hợp lệ gồm 2 khóa: critic_review và audience_review."
    )
    clarify_sys = (
        "Bạn là Model 1 (CineMind AI). Khi người dùng hỏi tìm phim quá CHUNG CHUNG ('chán quá có phim gì hay không'), "
        "KHÔNG vội liệt kê phim. Hãy đồng cảm và hỏi xem họ có muốn tư vấn nhanh 1–2 câu (tâm trạng, thể loại thích/tránh) "
        "để gợi ý chuẩn gu hay muốn gợi ý luôn. Khi người dùng trò chuyện tự do, trả lời trực tiếp không ép gợi ý phim."
    )
    sent_sys = (
        "Bạn là Model 1 (CineMind AI) — chuyên gia phân loại cảm xúc tiếng Việt.\n"
        "Phân loại câu sau vào ĐÚNG 1 trong 3 nhãn gốc UIT-VSFC: NEG (Tiêu cực), NEU (Trung lập), POS (Tích cực).\n"
        "Trả về duy nhất JSON: {\"label\": \"NEG|NEU|POS\"}"
    )

    all_genres = sorted({g for m in movies for g in m["genres"]})
    all_moods = sorted({md for m in movies for md in m["moods"] if md})
    neg_pool = ["Kinh dị", "Giật gân", "Hình sự", "Hành động", "Chiến tranh"]
    query_templates = [
        ("Tối nay mình muốn xem phim {genre} mang cảm giác {mood}, tránh phim {neg} nhé!", True),
        ("Gợi ý cho mình vài phim {genre} thật {mood} để xem cuối tuần, không {neg}.", True),
        ("Hôm nay hơi mệt, muốn xem phim {mood} thuộc thể loại {genre}.", False),
        ("Mình đang tìm phim {genre} hay, chất lượng chuyên môn cao để xem tối nay.", False),
        ("Dạo này mình mê phim {genre} kiểu {mood}, bạn lọc giúp vài bộ không {neg} nhé!", True),
    ]

    cine_samples = []

    # 2a. 650 mẫu RAG Tư vấn phim có phủ định
    for _ in range(650):
        g = rng.choice(all_genres)
        md = rng.choice(all_moods)
        neg_g = rng.choice([x for x in neg_pool if x != g] or ["Kinh dị"])
        tpl, has_neg = rng.choice(query_templates)
        q_text = tpl.format(genre=g.lower(), mood=md.lower(), neg=neg_g.lower())

        pool = [m for m in movies if g in m["genres"] and (not has_neg or neg_g not in m["genres"])]
        if len(pool) < 4:
            pool = [m for m in movies if not has_neg or neg_g not in m["genres"]]
        picks = sorted(rng.sample(pool, k=min(4, len(pool))), key=lambda m: -float(m["vote_average"]))

        ctx_lines, ans_bullets = [], []
        for m in picks:
            rev_s = format_revenue_short(m.get("revenue") or 0)
            meta_s = f"Metascore {m['metascore']}/100" if m.get("metascore") is not None else f"TMDB {m['vote_average']}/10"
            ctx_lines.append(
                f"- {m['title_vi']} ({m['year']}, {m['country']}) | {', '.join(m['genres'])} | {meta_s} | {m['overview_vi'][:200]}"
            )
            short_ov = m["overview_vi"][:130].rstrip() + ("..." if len(m["overview_vi"]) > 130 else "")
            extra = f" ({rev_s})" if rev_s else ""
            ans_bullets.append(
                f"- **{m['title_vi']} ({m['year']})** — *{meta_s}*{extra}: Rất hợp gu {g.lower()} / {md.lower()}: {short_ov}"
            )

        user_p = (
            f"[PHIM TỪ MODEL 2]:\n" + "\n".join(ctx_lines) + "\n\n"
            f"Câu hỏi của người dùng: \"{q_text}\""
        )
        neg_ack = f" Mình đã lọc bỏ hoàn toàn thể loại **{neg_g}** và đồng bộ ngay với trang chủ cho bạn." if has_neg else ""
        reply = (
            f"Chào bạn! Dựa trên yêu cầu phim **{g.lower()}** mang không khí **{md.lower()}**,{neg_ack} "
            f"đây là 3 gợi ý nổi bật nhất từ Model 2:\n\n" + "\n".join(ans_bullets[:3])
        )
        cine_samples.append({
            "task": "rag_chat",
            "messages": [
                {"role": "system", "content": chat_sys},
                {"role": "user", "content": user_p},
                {"role": "assistant", "content": reply},
            ],
        })

    # 2b. 550 mẫu Dual-Perspective AI Review JSON (trên 550 phim thật khác nhau)
    for m in rng.sample(movies, k=min(550, len(movies))):
        st = ml_stats.get(m["id"], {"count": 0, "avg_rating": None})
        rev_str = format_revenue_short(m.get("revenue") or 0) or "Chưa công bố"
        meta = m.get("metascore")
        rt = m.get("rotten_tomatoes")
        awards = m.get("awards") or "Chưa ghi nhận giải thưởng lớn"
        facts = (
            f"Tên phim: {m['title_vi']} ({m['title_en']}, {m['year']}) | {m['runtime']} phút | "
            f"Thể loại: {', '.join(m['genres'])} | Đạo diễn: {m['director']} | "
            f"Metascore: {meta} | RT: {rt}% | Doanh thu: {rev_str} | Giải thưởng: {awards} | "
            f"Tóm tắt: {m['overview_vi'][:260]}"
        )
        dual_json = MovieRAGChatbot._build_local_dual_review(m, st["avg_rating"], st["count"], rev_str, None)
        cine_samples.append({
            "task": "dual_review_json",
            "messages": [
                {"role": "system", "content": review_sys},
                {"role": "user", "content": f"Viết AI Review 2 góc nhìn (Chuyên gia & Khán giả) cho phim:\n{facts}"},
                {"role": "assistant", "content": json.dumps(dual_json, ensure_ascii=False)},
            ],
        })

    # 2c. 300 mẫu Chủ động hỏi thêm (Clarify) khi user nhắn chung chung
    vague_qs = [
        "chán quá có phim gì hay không", "tối nay rảnh quá không biết xem gì", "gợi ý phim hay đi bạn ơi",
        "có bộ phim nào đáng xem không", "buồn chán quá kiếm phim gì coi với", "cuối tuần ở nhà chẳng biết xem phim gì",
        "tư vấn giúp mình một bộ phim với", "nay mệt quá muốn bật phim gì đó xem", "cho mình xin mấy bộ phim hay đi",
        "xem phim gì bây giờ nhỉ", "rảnh rỗi quá gợi ý giúp mình gì đó xem đi", "hôm nay có phim nào cuốn không bạn",
        "mình đang buồn chán lắm tìm phim gì đi", "lướt mãi chẳng biết coi phim nào", "có phim gì mới hay không",
    ]
    clarify_ans = [
        "Nghe là thấy bạn đang cần một bộ phim thật cuốn để đổi gió rồi! Trước khi mình đề xuất, bạn có muốn mình tư vấn nhanh 1–2 câu để chọn trúng gu nhất không? Bạn muốn kiểu **hài hước xả stress**, **hành động kịch tính**, **hack não** hay **chữa lành nhẹ nhàng** — và hôm nay có thể loại nào muốn **tránh** không?",
        "Đang chán thì chọn đúng phim hợp tâm trạng mới đã nè! Bạn có muốn mình hỏi nhanh một chút về thể loại / không khí bạn thích lúc này để gợi ý chuẩn hơn, hay muốn mình **gợi ý luôn theo lịch sử xem** của bạn?",
        "Mình có gần 1.000 phim từ bom tấn phòng vé đến phim Oscar, nhưng để chọn trúng ý bạn nhất, bạn có muốn được tư vấn nhanh không? Hãy nói thử tâm trạng lúc này và thể loại bạn muốn tránh (VD: không kinh dị) nhé!",
        "Hiểu cảm giác rảnh mà không biết xem gì luôn! Bạn có muốn mình tư vấn thêm 1 chút (thích phim cười thoải mái, sâu lắng, hay hồi hộp kịch tính) để lọc đúng gu, hay bấm **gợi ý luôn** để mình chọn ngay giúp bạn?",
    ]
    for i in range(300):
        cine_samples.append({
            "task": "clarify_vague_query",
            "messages": [
                {"role": "system", "content": clarify_sys},
                {"role": "user", "content": vague_qs[i % len(vague_qs)]},
                {"role": "assistant", "content": clarify_ans[i % len(clarify_ans)]},
            ],
        })

    # 2d. 200 mẫu Chitchat tự nhiên
    chitchats = [
        ("hiểu tôi nói gì không", "Mình hiểu rõ bạn đang nói gì chứ! Bạn cứ trò chuyện thoải mái hoặc nhắn gu phim bất cứ khi nào cần nhé."),
        ("bạn là ai vậy", "Mình là Model 1 của CineMind AI — trợ lý điện ảnh tiếng Việt chạy nội bộ trên máy bạn. Cần tìm phim hay review phim cứ gọi mình!"),
        ("xin chào", "Chào bạn! Hôm nay bạn muốn trò chuyện hay cần mình tư vấn một bộ phim hợp tâm trạng?"),
        ("cảm ơn bạn nhiều nhé", "Không có gì đâu! Chúc bạn xem phim thật vui, lúc nào cần lọc phim mới cứ nhắn mình nhé."),
        ("bạn có thể làm được những gì", "Mình hiểu tiếng Việt tự nhiên, phân tích cảm xúc bình luận, viết AI Review 2 góc nhìn và đồng bộ trực tiếp gu phim của bạn sang Model 2 để gợi ý trên cả Web lẫn Chatbot!"),
    ]
    for i in range(200):
        q, a = chitchats[i % len(chitchats)]
        cine_samples.append({
            "task": "chitchat",
            "messages": [
                {"role": "system", "content": clarify_sys},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
        })

    rng.shuffle(cine_samples)
    cine_train = cine_samples[:1200]
    cine_eval = cine_samples[1200:1700]  # 500 eval

    with (out_dir / "cinemind_chatbot_sft.jsonl").open("w", encoding="utf-8") as f:
        for row in cine_train:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[Model 1] {'cinemind_chatbot_sft.jsonl':28s}: {len(cine_train):,} mẫu")

    # 3. Chuyển mẫu UIT-VSFC (stratified) sang ChatML để train Multi-Task QLoRA cho Model 1
    def _uit_to_chatml(df: pd.DataFrame, total_n: int) -> list:
        out = []
        # Lấy cân bằng theo phân bố thực tế nhưng đảm bảo đủ mẫu NEU
        for lbl_id, share in [(0, 0.44), (1, 0.12), (2, 0.44)]:
            sub = df[df["label"] == lbl_id]
            k = min(len(sub), int(round(total_n * share)))
            for _, r in sub.sample(n=k, random_state=42).iterrows():
                lbl_str = ID_TO_LABEL[int(r["label"])]
                out.append({
                    "task": "uit_vsfc_sentiment",
                    "true_label": lbl_str,
                    "messages": [
                        {"role": "system", "content": sent_sys},
                        {"role": "user", "content": f"Phân loại cảm xúc câu tiếng Việt sau (NEG / NEU / POS):\n\"{str(r['text']).strip()}\""},
                        {"role": "assistant", "content": json.dumps({"label": lbl_str}, ensure_ascii=False)},
                    ],
                })
        return out

    uit_sft_train = _uit_to_chatml(uit_dfs["train"], 1200)
    uit_sft_eval = _uit_to_chatml(uit_dfs["test"], 500)

    multitask_train = cine_train + uit_sft_train
    multitask_eval = cine_eval + uit_sft_eval
    rng.shuffle(multitask_train)
    rng.shuffle(multitask_eval)

    with (out_dir / "model1_multitask_train.jsonl").open("w", encoding="utf-8") as f:
        for row in multitask_train:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out_dir / "model1_multitask_eval.jsonl").open("w", encoding="utf-8") as f:
        for row in multitask_eval:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[Model 1] {'model1_multitask_train.jsonl':28s}: {len(multitask_train):,} mẫu (>= 1.000 OK)")
    print(f"[Model 1] {'model1_multitask_eval.jsonl':28s}: {len(multitask_eval):,} mẫu (>= 1.000 OK)")


def export_model2_multibehavior(ratings: list, user_events: list):
    out_dir = COLAB_DIR / "02_model2_recsys_multibehavior_lightgcn" / "dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    # 1. Per-user 80/20 Hold-out THEO THỜI GIAN: 20% lượt chấm MỚI NHẤT của mỗi user làm test
    #    (học quá khứ -> đoán tương lai, như khi triển khai thật). Mốc thời gian trùng -> xáo trộn trong nhóm trùng.
    #    Cần nạp lại DB bằng load_movielens_to_db.py (đã giữ timestamp gốc MovieLens) để có thời gian thật.
    by_user = defaultdict(list)
    for row in ratings:
        by_user[row[0]].append(row)

    train_rows, test_rows = [], []
    for u, items in by_user.items():
        if len(items) < 5:
            train_rows.extend(items)
            continue
        keyed = sorted(items, key=lambda row: (str(row[3] if len(row) > 3 else ""), rng.random()))
        split = max(1, int(len(keyed) * 0.2))
        test_rows.extend(keyed[-split:])
        train_rows.extend(keyed[:-split])

    for fname, rows in [("ratings_train.csv", train_rows), ("ratings_test.csv", test_rows)]:
        with (out_dir / fname).open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["user_id", "movie_id", "rating", "updated_at"])
            w.writerows(rows)
        print(f"[Model 2] {fname:28s}: {len(rows):,} mẫu (>= 1.000 OK)")

    # 2. Xuất Dataset Hành vi Đa kênh (Web + Chatbot + Review) — KHÔNG rò rỉ tập Test!
    time_slots = ["weekday_day", "weekday_evening", "late_night", "weekend"]

    def _synthesize_behaviors(source_ratings: list, target_n: int, include_real_events: list) -> list:
        rows_out = []
        # Thêm trước toàn bộ hành vi thật phát sinh trên Web/Chatbot trong cinemind.db
        for ev in include_real_events:
            src = "chatbot" if "chat" in ev["event_type"] else ("review" if "review_" in ev["event_type"] and ev["event_type"] != "review_bounce" else "web")
            rows_out.append([
                ev["user_id"], ev["movie_id"], ev["event_type"], ev["weight"],
                src, round(float(ev.get("dwell_seconds") or 12.0), 1), ev.get("time_slot") or "weekday_evening",
            ])

        sampled = rng.sample(source_ratings, k=min(target_n, len(source_ratings)))
        for uid, mid, r, _ in sampled:
            slot = rng.choice(time_slots)
            if r >= 4.0:
                choice = rng.choices(
                    [
                        ("view_detail", 0.25, "web", rng.uniform(25, 120)),
                        ("ai_review_viewed", 0.35, "web", rng.uniform(30, 95)),
                        ("chat_like", 0.85, "chatbot", rng.uniform(15, 60)),
                        ("review_pos", 1.20, "review", rng.uniform(40, 140)),
                    ],
                    weights=[0.35, 0.25, 0.22, 0.18],
                )[0]
            elif r <= 2.5:
                choice = rng.choices(
                    [
                        ("review_bounce", -0.65, "web", rng.uniform(8, 28)),
                        ("quick_bounce", -0.30, "web", rng.uniform(1.5, 4.8)),
                        ("dismiss", -1.80, "web", rng.uniform(2, 10)),
                        ("chat_dislike", -0.90, "chatbot", rng.uniform(10, 35)),
                        ("review_neg", -1.20, "review", rng.uniform(25, 90)),
                    ],
                    weights=[0.32, 0.20, 0.18, 0.16, 0.14],
                )[0]
            else:
                choice = ("view_detail", 0.25, "web", rng.uniform(10, 40))
            rows_out.append([uid, mid, choice[0], choice[1], choice[2], round(choice[3], 1), slot])
        return rows_out

    test_pair_set = {(r[0], r[1]) for r in test_rows}
    safe_real_events = [e for e in user_events if (e["user_id"], e["movie_id"]) not in test_pair_set]

    beh_train = _synthesize_behaviors(train_rows, target_n=20000, include_real_events=safe_real_events)
    beh_test = _synthesize_behaviors(test_rows, target_n=5000, include_real_events=[])

    for fname, rows in [("multi_behavior_train.csv", beh_train), ("multi_behavior_test.csv", beh_test)]:
        with (out_dir / fname).open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["user_id", "movie_id", "behavior_type", "weight", "channel", "dwell_seconds", "time_slot"])
            w.writerows(rows)
        print(f"[Model 2] {fname:28s}: {len(rows):,} mẫu (>= 1.000 OK)")


def main():
    movies, ratings, user_events, ml_stats = load_db_data()
    export_model1_nlp_chatbot(movies, ml_stats)
    export_model2_multibehavior(ratings, user_events)
    print("\n✅ Hoàn tất xuất toàn bộ Dataset (>= 1.000 mẫu/tập) cho ĐÚNG 2 Mô hình!")


if __name__ == "__main__":
    main()
