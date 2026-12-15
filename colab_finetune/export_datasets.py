"""
Script xuất toàn bộ Dataset sạch vào 3 thư mục độc lập trong `colab_finetune/`
để người dùng chỉ cần upload từng thư mục lên Google Colab và chạy Fine-tune 1-click:
  1. colab_finetune/01_recsys_lightgcn_bgem3/dataset/
  2. colab_finetune/02_sentiment_phobert_v2/dataset/
  3. colab_finetune/03_chatbot_qwen25_lora/dataset/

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

    reviews = [
        dict(r)
        for r in conn.execute(
            "SELECT movie_id, content, rating, sentiment_label, sentiment_score FROM reviews ORDER BY id"
        )
    ]

    ml_stats = {}
    for r in conn.execute("SELECT movie_id, COUNT(*) AS cnt, AVG(rating) AS avg_r FROM ratings GROUP BY movie_id"):
        ml_stats[int(r["movie_id"])] = {"count": int(r["cnt"]), "avg_rating": round(float(r["avg_r"]), 2)}

    conn.close()
    return movies, ratings, reviews, ml_stats


def export_block1_recsys(movies: list, ratings: list):
    out_dir = COLAB_DIR / "01_recsys_lightgcn_bgem3" / "dataset"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. movies.csv
    movie_fields = [
        "id", "title_vi", "title_en", "year", "runtime", "genres", "moods",
        "director", "cast", "country", "vote_average", "popularity",
        "metascore", "rotten_tomatoes", "revenue", "awards", "overview_vi",
    ]
    with (out_dir / "movies.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=movie_fields)
        w.writeheader()
        for m in movies:
            w.writerow({
                "id": m["id"],
                "title_vi": m["title_vi"],
                "title_en": m["title_en"],
                "year": m["year"],
                "runtime": m["runtime"],
                "genres": "|".join(m["genres"]),
                "moods": "|".join(m["moods"]),
                "director": m["director"],
                "cast": "|".join(m["cast"][:5]),
                "country": m["country"],
                "vote_average": m["vote_average"],
                "popularity": m["popularity"],
                "metascore": m["metascore"] if m["metascore"] is not None else "",
                "rotten_tomatoes": m["rotten_tomatoes"] if m["rotten_tomatoes"] is not None else "",
                "revenue": m["revenue"] or 0,
                "awards": m["awards"] or "",
                "overview_vi": m["overview_vi"],
            })

    # 2. Per-user 80/20 Hold-out split (khớp 100% evaluator.py)
    rng = random.Random(42)
    by_user = defaultdict(list)
    for row in ratings:
        by_user[row[0]].append(row)

    train_rows, test_rows = [], []
    for u, items in by_user.items():
        if len(items) < 5:
            train_rows.extend(items)
            continue
        shuf = list(items)
        rng.shuffle(shuf)
        split = max(1, int(len(shuf) * 0.2))
        test_rows.extend(shuf[:split])
        train_rows.extend(shuf[split:])

    for fname, rows in [("ratings_train.csv", train_rows), ("ratings_test.csv", test_rows)]:
        with (out_dir / fname).open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["user_id", "movie_id", "rating", "updated_at"])
            w.writerows(rows)

    # 3. Contrastive pairs (query tiếng Việt -> movie passage) cho fine-tune BAAI/bge-m3
    templates = [
        "Gợi ý phim {genres} mang không khí {moods}",
        "Tối nay muốn xem phim {moods}, thể loại {genres} của {country}",
        "Tìm phim hay của đạo diễn {director} thể loại {genres}",
        "Phim {genres} phát hành khoảng năm {year} có nội dung {moods}",
        "Phim {title_vi} hoặc các phim có phong cách {moods}, {genres}",
    ]
    pairs = []
    for m in movies:
        passage = (
            f"{m['title_vi']} ({m['year']}, {m['country']}). "
            f"Thể loại: {', '.join(m['genres'])}. Tâm trạng: {', '.join(m['moods'])}. "
            f"Đạo diễn: {m['director']}. {m['overview_vi']}"
        )
        g_str = ", ".join(m["genres"][:2]) or "Tâm lý"
        md_str = ", ".join(m["moods"][:2]) or "cuốn hút"
        chosen = rng.sample(templates, k=2)
        for tpl in chosen:
            q = tpl.format(
                genres=g_str.lower(),
                moods=md_str.lower(),
                country=m["country"],
                director=m["director"],
                year=m["year"],
                title_vi=m["title_vi"],
            )
            pairs.append({"query": q, "positive": passage, "movie_id": m["id"]})

    with (out_dir / "contrastive_pairs.jsonl").open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(
        f"[Khối 1] Đã xuất {len(movies)} phim, {len(train_rows):,} train ratings, "
        f"{len(test_rows):,} test ratings, {len(pairs):,} contrastive pairs -> {out_dir}"
    )


def export_block2_sentiment(reviews: list):
    out_dir = COLAB_DIR / "02_sentiment_phobert_v2" / "dataset"
    out_dir.mkdir(parents=True, exist_ok=True)

    uit_dir = BACKEND_DIR / "data" / "external" / "uit_vsfc"
    for split, out_name in [
        ("train", "uit_vsfc_train.csv"),
        ("validation", "uit_vsfc_val.csv"),
        ("test", "uit_vsfc_test.csv"),
    ]:
        df = pd.read_parquet(uit_dir / f"{split}.parquet")[["text", "label"]]
        df["label"] = df["label"].astype(int)
        df.to_csv(out_dir / out_name, index=False, encoding="utf-8-sig")
        print(f"[Khối 2] {out_name}: {len(df):,} mẫu | phân bố nhãn: {df['label'].value_counts().sort_index().to_dict()}")

    # Xuất thêm bình luận phim tiếng Việt thật từ CSDL cho Domain-Adaptive Fine-tuning (Giai đoạn 2)
    label_to_id = {"NEG": 0, "NEU": 1, "POS": 2}
    with (out_dir / "movie_reviews_vi.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["text", "label", "sentiment_label"])
        for rv in reviews:
            lbl = rv["sentiment_label"]
            if lbl in label_to_id and rv["content"].strip():
                w.writerow([rv["content"].strip(), label_to_id[lbl], lbl])
    print(f"[Khối 2] movie_reviews_vi.csv: {len(reviews)} bình luận phim tiếng Việt -> {out_dir}")


def export_block3_chatbot_lora(movies: list, ml_stats: dict):
    out_dir = COLAB_DIR / "03_chatbot_qwen25_lora" / "dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    chat_sys = (
        "Bạn là CineMind AI — chuyên gia tư vấn điện ảnh thông minh nói tiếng Việt tự nhiên, thân thiện và tinh tế.\n"
        "QUY TẮC BẮT BUỘC (RAG Grounding):\n"
        "1. CHỈ gợi ý các bộ phim nằm trong danh sách [PHIM ĐÃ TRUY XUẤT] bên dưới, tuyệt đối không bịa phim ngoài danh sách.\n"
        "2. Giải thích ngắn gọn, giàu cảm xúc tại sao từng bộ phim hợp với tâm trạng/yêu cầu của người dùng.\n"
        "3. Nếu người dùng có yêu cầu phủ định (ví dụ: không kinh dị, tránh phim buồn), hãy xác nhận rõ bạn đã lọc bỏ thể loại đó.\n"
        "4. Trình bày gọn gàng bằng tiếng Việt (120–220 từ), dùng gạch đầu dòng cho 3–4 phim nổi bật nhất."
    )

    review_sys = (
        "Bạn là hệ thống AI Review Điện ảnh song song 2 góc nhìn bằng tiếng Việt tự nhiên, sắc sảo và KHÔNG SPOIL kết phim.\n"
        "BẮT BUỘC trả về duy nhất một đối tượng JSON hợp lệ (không bọc markdown ```json) gồm 2 khóa: critic_review và audience_review."
    )

    all_genres = sorted({g for m in movies for g in m["genres"]})
    all_moods = sorted({md for m in movies for md in m["moods"] if md})

    sft_samples = []

    # A. 260 mẫu RAG Movie Consultation (bao gồm phủ định, tâm trạng, thể loại)
    neg_pool = ["Kinh dị", "Giật gân", "Hình sự", "Hành động", "Chiến tranh"]
    query_templates = [
        ("Tối nay mình muốn xem phim {genre} mang cảm giác {mood}, tránh phim {neg} nhé!", True),
        ("Gợi ý cho mình vài phim {genre} thật {mood} để xem cuối tuần, không {neg}.", True),
        ("Hôm nay hơi mệt, muốn xem phim {mood} thuộc thể loại {genre}.", False),
        ("Mình đang tìm phim {genre} hay, chất lượng chuyên môn cao để xem tối nay.", False),
    ]

    for _ in range(280):
        g = rng.choice(all_genres)
        md = rng.choice(all_moods)
        neg_g = rng.choice([x for x in neg_pool if x != g] or ["Kinh dị"])
        tpl, has_neg = rng.choice(query_templates)
        q_text = tpl.format(genre=g.lower(), mood=md.lower(), neg=neg_g.lower())

        pool = [
            m for m in movies
            if g in m["genres"] and (not has_neg or neg_g not in m["genres"])
        ]
        if len(pool) < 4:
            pool = [m for m in movies if not has_neg or neg_g not in m["genres"]]
        picks = rng.sample(pool, k=min(4, len(pool)))
        picks.sort(key=lambda m: -float(m["vote_average"]))

        ctx_lines = []
        ans_bullets = []
        for idx, m in enumerate(picks, start=1):
            rev_s = format_revenue_short(m.get("revenue") or 0)
            meta_s = f"Metascore {m['metascore']}/100" if m.get("metascore") is not None else f"TMDB {m['vote_average']}/10"
            ctx_lines.append(
                f"- [{idx}] {m['title_vi']} ({m['year']}, {m['country']}) | "
                f"Thể loại: {', '.join(m['genres'])} | Điểm: {m['vote_average']}/10 ({meta_s}) | "
                f"Tóm tắt: {m['overview_vi'][:220]}"
            )
            short_ov = m["overview_vi"][:140].rstrip() + ("..." if len(m["overview_vi"]) > 140 else "")
            extra = f" (doanh thu toàn cầu {rev_s})" if rev_s else ""
            ans_bullets.append(
                f"- **{m['title_vi']} ({m['year']})** — *{meta_s}*{extra}: "
                f"Rất hợp gu {g.lower()} / {md.lower()} nhờ câu chuyện giàu cuốn hút: {short_ov}"
            )

        user_prompt = (
            f"Phân tích NLP tiếng Việt: tâm trạng={[md]}, thể loại={[g]}, "
            f"loại trừ={[neg_g] if has_neg else []}\n\n"
            f"[PHIM ĐÃ TRUY XUẤT TỪ HỆ THỐNG HYBRID RECSYS]:\n" + "\n".join(ctx_lines) + "\n\n"
            f"Câu hỏi của người dùng: \"{q_text}\""
        )

        neg_ack = f" Mình đã lọc bỏ hoàn toàn các phim thuộc thể loại **{neg_g}** theo đúng yêu cầu của bạn." if has_neg else ""
        assistant_reply = (
            f"Chào bạn! Dựa trên yêu cầu tìm phim **{g.lower()}** với không khí **{md.lower()}**,{neg_ack} "
            f"dưới đây là những bộ phim phù hợp nhất trong kho CineMind AI:\n\n"
            + "\n".join(ans_bullets[:3])
            + "\n\nBạn có thể bấm trực tiếp vào thẻ phim để xem AI Review 2 góc nhìn hoặc nhờ mình lọc kỹ hơn nhé!"
        )

        sft_samples.append({
            "task": "rag_chat",
            "messages": [
                {"role": "system", "content": chat_sys},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": assistant_reply},
            ],
        })

    # B. 280 mẫu Dual-Perspective AI Movie Review (JSON chuẩn grounded 100% vào dữ liệu phim thật)
    sampled_movies = rng.sample(movies, k=min(280, len(movies)))
    for m in sampled_movies:
        st = ml_stats.get(m["id"], {"count": 0, "avg_rating": None})
        rev_str = format_revenue_short(m.get("revenue") or 0) or "Chưa công bố"
        meta = m.get("metascore")
        rt = m.get("rotten_tomatoes")
        awards = m.get("awards") or "Chưa ghi nhận giải thưởng lớn"
        critic_label = " · ".join(
            p for p in [
                f"Metascore {meta}/100" if meta is not None else "",
                f"Rotten Tomatoes {rt}%" if rt is not None else "",
            ] if p
        ) or f"TMDB {m['vote_average']}/10"
        aud_label = " · ".join(
            p for p in [
                f"TMDB {m['vote_average']}/10",
                f"MovieLens {st['avg_rating']:.2f}/5 ({st['count']} lượt)" if st["avg_rating"] else "",
                f"Doanh thu {rev_str}" if rev_str != "Chưa công bố" else "",
            ] if p
        )
        facts = (
            f"Tên phim: {m['title_vi']} ({m['title_en']}, {m['year']})\n"
            f"Thời lượng: {m['runtime']} phút | Thể loại: {', '.join(m['genres'])} | Tâm trạng: {', '.join(m['moods'])}\n"
            f"Đạo diễn: {m['director']} | Diễn viên: {', '.join(m['cast'][:5])}\n"
            f"Điểm chuyên gia: {critic_label} | Giải thưởng: {awards}\n"
            f"Điểm khán giả: {aud_label}\n"
            f"Tóm tắt: {m['overview_vi']}"
        )
        dual_json = MovieRAGChatbot._build_local_dual_review(
            movie=m,
            ml_avg=st["avg_rating"],
            ml_cnt=st["count"],
            rev_str=rev_str,
            user_predicted_score=None,
        )
        sft_samples.append({
            "task": "dual_review_json",
            "messages": [
                {"role": "system", "content": review_sys},
                {"role": "user", "content": f"Hãy viết bài AI review phim theo 2 góc nhìn (Chuyên gia & Người xem) dựa trên dữ liệu thực tế sau:\n\n{facts}"},
                {"role": "assistant", "content": json.dumps(dual_json, ensure_ascii=False)},
            ],
        })

    # C. 120 mẫu Hội thoại chủ động hỏi thêm (Clarification SFT) khi user nhắn chung chung + Chitchat tự nhiên
    clarify_sys = (
        "Bạn là CineMind AI — chuyên gia tư vấn điện ảnh thông minh nói tiếng Việt tự nhiên, tinh tế và biết lắng nghe.\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. Khi người dùng hỏi phim quá CHUNG CHUNG (ví dụ: 'chán quá có phim gì hay không', 'rảnh quá xem gì giờ'), "
        "KHÔNG vội tung danh sách phim ngay. Hãy đồng cảm ngắn gọn và hỏi xem họ có muốn được tư vấn nhanh 1–2 câu "
        "(tâm trạng, thể loại muốn xem, thể loại muốn tránh) để gợi ý chuẩn gu nhất hay muốn gợi ý luôn theo lịch sử.\n"
        "2. Khi người dùng chỉ trò chuyện bình thường ('xin chào', 'hiểu tôi nói gì không'), trả lời trực tiếp, tự nhiên và không liệt kê phim."
    )
    vague_queries = [
        "chán quá có phim gì hay không",
        "tối nay rảnh quá không biết xem gì",
        "gợi ý phim hay đi bạn ơi",
        "có bộ phim nào đáng xem không",
        "buồn chán quá kiếm phim gì coi với",
        "cuối tuần ở nhà chẳng biết xem phim gì",
        "tư vấn giúp mình một bộ phim với",
        "nay mệt quá muốn bật phim gì đó xem",
        "cho mình xin mấy bộ phim hay đi",
        "xem phim gì bây giờ nhỉ",
        "rảnh rỗi quá gợi ý giúp mình gì đó xem đi",
        "hôm nay có phim nào cuốn không bạn",
    ]
    clarify_replies = [
        "Nghe là biết bạn đang cần một bộ phim thật cuốn để đổi gió rồi! Để mình chọn trúng gu nhất thay vì đoán bừa, bạn có muốn mình tư vấn nhanh 1 chút trước khi gợi ý không? Bạn đang nghiêng về phim **cười xả stress**, **hành động kịch tính**, **hack não** hay **chữa lành nhẹ nhàng** — và hôm nay có thể loại nào muốn **tránh** không?",
        "Đang chán thì chọn đúng phim hợp tâm trạng mới thấy đã nè! Bạn có muốn mình hỏi nhanh 1–2 câu để hiểu rõ gu lúc này rồi gợi ý chuẩn hơn không? Chẳng hạn bạn muốn xem thể loại gì, không khí vui vẻ hay sâu lắng, hay cứ muốn mình **gợi ý luôn theo gu sẵn có** của bạn?",
        "Mình có rất nhiều phim hay từ bom tấn phòng vé đến phim đạt giải Oscar, nhưng để gợi ý sát ý bạn nhất, bạn có muốn được tư vấn thêm 1 chút không? Hãy cho mình biết bạn thích cảm giác gì tối nay (hài hước, hồi hộp, cảm động, viễn tưởng...) và có muốn lọc bỏ thể loại nào như kinh dị không nhé!",
        "Hiểu cảm giác rảnh mà lướt mãi không biết xem gì luôn! Trước khi mình đề xuất danh sách, bạn có muốn mình tư vấn nhanh để lọc đúng gu không — VD bạn thích phim ngắn gọn dễ xem hay phim chiều sâu, thích điện ảnh Việt/Hàn/Mỹ, hay muốn mình chọn nhanh luôn giúp bạn?",
    ]
    for i in range(100):
        q = vague_queries[i % len(vague_queries)]
        a = clarify_replies[i % len(clarify_replies)]
        sft_samples.append({
            "task": "clarify_vague_query",
            "messages": [
                {"role": "system", "content": clarify_sys},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
        })

    chitchat_pairs = [
        ("hiểu tôi nói gì không", "Mình hiểu rõ bạn đang nói gì chứ! Bạn cứ thoải mái trò chuyện hoặc nói gu phim hôm nay bất cứ lúc nào cần nhé."),
        ("bạn là ai vậy", "Mình là CineMind AI — trợ lý tư vấn và review điện ảnh tiếng Việt chạy nội bộ trên máy bạn. Khi nào cần tìm phim hay cứ gọi mình!"),
        ("xin chào", "Chào bạn! Rất vui được đồng hành cùng bạn. Hôm nay bạn muốn trò chuyện hay cần mình tư vấn một bộ phim hợp tâm trạng không?"),
        ("cảm ơn bạn nhiều nhé", "Không có gì đâu! Chúc bạn xem phim thật vui, lúc nào cần lọc phim mới hay xem AI Review 2 góc nhìn cứ nhắn mình nhé."),
        ("bạn có thể làm được những gì", "Mình có thể tư vấn phim tiếng Việt theo tâm trạng, lọc cứng thể loại bạn muốn tránh (như không kinh dị), và phân tích review phim theo cả 2 góc nhìn Chuyên gia & Khán giả!"),
    ]
    for i in range(25):
        q, a = chitchat_pairs[i % len(chitchat_pairs)]
        sft_samples.append({
            "task": "chitchat",
            "messages": [
                {"role": "system", "content": clarify_sys},
                {"role": "user", "content": q},
                {"role": "assistant", "content": a},
            ],
        })

    rng.shuffle(sft_samples)
    eval_split = sft_samples[:75]
    train_split = sft_samples[75:]

    with (out_dir / "cinemind_chat_sft.jsonl").open("w", encoding="utf-8") as f:
        for row in train_split:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with (out_dir / "cinemind_eval.jsonl").open("w", encoding="utf-8") as f:
        for row in eval_split:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"[Khối 3] Đã xuất {len(train_split)} mẫu SFT Train & {len(eval_split)} mẫu Eval -> {out_dir}")


def main():
    movies, ratings, reviews, ml_stats = load_db_data()
    export_block1_recsys(movies, ratings)
    export_block2_sentiment(reviews)
    export_block3_chatbot_lora(movies, ml_stats)
    print("\n✅ Hoàn tất xuất toàn bộ Dataset vào 3 thư mục colab_finetune/!")


if __name__ == "__main__":
    main()
