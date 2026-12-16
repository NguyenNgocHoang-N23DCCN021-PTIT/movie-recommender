r"""
Script tải dữ liệu đánh giá từ giới phê bình chuyên gia (Metacritic Metascore, Rotten Tomatoes,
và Giải thưởng điện ảnh) qua OMDb API bằng cột `imdbId` trong MovieLens `links.csv`,
sau đó cập nhật thẳng vào cơ sở dữ liệu `backend/data/cinemind.db`.

Đăng ký OMDb API Key miễn phí (1.000 lượt/ngày): https://www.omdbapi.com/apikey.aspx
Thêm vào file .env:
    OMDB_API_KEY=your_key_here

Chạy:
    cd backend
    .\.venv\Scripts\python.exe data/fetch_critic_scores.py --limit 500
"""

from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path
import httpx
import pandas as pd
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))

load_dotenv(ROOT_DIR / ".env")
load_dotenv(BACKEND_DIR / ".env")

from app.database import get_conn, init_db

EXTERNAL_DIR = BACKEND_DIR / "data" / "external"
LINKS_CSV = EXTERNAL_DIR / "ml-latest-small" / "links.csv"
CACHE_JSON = EXTERNAL_DIR / "critic_scores.json"


def _parse_int(val) -> int | None:
    if not val or str(val).strip() in {"N/A", "None", ""}:
        return None
    digits = "".join(ch for ch in str(val) if ch.isdigit())
    return int(digits) if digits else None


def fetch_critic_scores(limit: int = 500):
    api_key = os.getenv("OMDB_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Thiếu OMDB_API_KEY trong file .env. Đăng ký miễn phí tại https://www.omdbapi.com/apikey.aspx rồi thêm OMDB_API_KEY=... vào .env."
        )
    if not LINKS_CSV.exists():
        raise FileNotFoundError(f"Không tìm thấy {LINKS_CSV}. Hãy chạy fetch_movielens_tmdb.py trước.")

    init_db()
    conn = get_conn()
    movie_rows = conn.execute("SELECT id, title_vi FROM movies ORDER BY popularity DESC LIMIT ?", (limit,)).fetchall()
    db_movie_ids = [r["id"] for r in movie_rows]

    links_df = pd.read_csv(LINKS_CSV)
    imdb_map = {
        int(row.movieId): f"tt{int(row.imdbId):07d}"
        for row in links_df.dropna(subset=["imdbId"]).itertuples(index=False)
    }

    # Nạp cache cũ nếu đã tải dở để không gọi lại API
    cache: dict[str, dict] = {}
    if CACHE_JSON.exists():
        try:
            cache = json.loads(CACHE_JSON.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    client = httpx.Client(timeout=15.0)
    updated = 0
    fetched_new = 0

    print(f"Đang tải điểm chuyên gia (Metascore & Rotten Tomatoes) cho tối đa {len(db_movie_ids)} phim...")
    for idx, mid in enumerate(db_movie_ids, start=1):
        key = str(mid)
        info = cache.get(key)

        if info is None:
            imdb_id = imdb_map.get(mid)
            if not imdb_id:
                continue
            try:
                r = client.get("https://www.omdbapi.com/", params={"i": imdb_id, "apikey": api_key})
                if r.status_code != 200:
                    continue
                d = r.json()
                if d.get("Response") != "True":
                    if "limit" in str(d.get("Error", "")).lower():
                        print(f"[Dừng sớm] OMDb API hết hạn mức ngày: {d.get('Error')}")
                        break
                    continue

                metascore = _parse_int(d.get("Metascore"))
                rt_score = None
                for rt in d.get("Ratings", []):
                    if rt.get("Source") == "Rotten Tomatoes":
                        rt_score = _parse_int(rt.get("Value"))
                        break
                awards = d.get("Awards", "")
                if awards == "N/A":
                    awards = ""

                info = {
                    "imdb_id": imdb_id,
                    "metascore": metascore,
                    "rotten_tomatoes": rt_score,
                    "awards": awards,
                }
                cache[key] = info
                fetched_new += 1
                time.sleep(0.06)
            except Exception as e:
                print(f"  [Bỏ qua movie_id={mid}]: {e}")
                continue

        conn.execute(
            "UPDATE movies SET metascore = ?, rotten_tomatoes = ?, awards = ? WHERE id = ?",
            (info.get("metascore"), info.get("rotten_tomatoes"), info.get("awards", ""), mid),
        )
        updated += 1
        if idx % 50 == 0:
            conn.commit()
            CACHE_JSON.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  -> Đã xử lý {idx}/{len(db_movie_ids)} phim (mới tải: {fetched_new})...")

    conn.commit()
    conn.close()
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_JSON.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 60)
    print(f"HOÀN TẤT! Đã cập nhật điểm chuyên gia cho {updated} phim trong cinemind.db.")
    print(f"Cache lưu tại: {CACHE_JSON}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()
    fetch_critic_scores(limit=args.limit)
