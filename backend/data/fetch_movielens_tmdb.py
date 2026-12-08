"""
Script mở rộng dữ liệu lên quy mô lớn (MovieLens Latest Small 100K + TMDB tiếng Việt vi-VN).
Chạy:
    python backend/data/fetch_movielens_tmdb.py --limit 1000
Yêu cầu đặt TMDB_API_KEY trong file .env
"""

import argparse
import io
import json
import os
import time
import zipfile
from pathlib import Path
import httpx
import pandas as pd
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")
load_dotenv(BACKEND_DIR / ".env")

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
TMDB_BASE = "https://api.themoviedb.org/3"


def fetch_movielens_and_tmdb(output_dir: Path, limit: int = 500):
    api_key = os.getenv("TMDB_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Thiếu TMDB_API_KEY trong file .env. Đăng ký miễn phí tại themoviedb.org.")

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[1/3] Đang tải MovieLens Latest Small từ {MOVIELENS_URL}...")
    resp = httpx.get(MOVIELENS_URL, timeout=60.0)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        zf.extractall(output_dir)

    ml_dir = output_dir / "ml-latest-small"
    movies_df = pd.read_csv(ml_dir / "movies.csv")
    links_df = pd.read_csv(ml_dir / "links.csv")
    ratings_df = pd.read_csv(ml_dir / "ratings.csv")

    # Lấy top phim có nhiều lượt đánh giá nhất để tối ưu thời gian crawl TMDB
    top_counts = ratings_df.groupby("movieId").size().reset_index(name="count")
    merged = movies_df.merge(links_df, on="movieId").merge(top_counts, on="movieId")
    merged = merged.dropna(subset=["tmdbId"]).sort_values("count", ascending=False).head(limit)

    print(f"[2/3] Đang tải metadata tiếng Việt (vi-VN) cho {len(merged)} phim từ TMDB API...")
    enriched = []
    client = httpx.Client(timeout=15.0)

    for idx, row in merged.iterrows():
        tmdb_id = int(row["tmdbId"])
        try:
            r_vi = client.get(
                f"{TMDB_BASE}/movie/{tmdb_id}",
                params={"api_key": api_key, "language": "vi-VN", "append_to_response": "credits"},
            )
            if r_vi.status_code != 200:
                continue
            d = r_vi.json()
            overview_vi = d.get("overview", "").strip()
            if not overview_vi:
                # Fallback tiếng Anh nếu phim chưa có tóm tắt tiếng Việt
                r_en = client.get(
                    f"{TMDB_BASE}/movie/{tmdb_id}",
                    params={"api_key": api_key, "language": "en-US"},
                )
                if r_en.status_code == 200:
                    overview_vi = r_en.json().get("overview", "").strip()

            credits = d.get("credits", {})
            directors = [c["name"] for c in credits.get("crew", []) if c.get("job") == "Director"]
            cast = [c["name"] for c in credits.get("cast", [])[:5]]

            enriched.append({
                "id": int(row["movieId"]),
                "tmdb_id": tmdb_id,
                "title_vi": d.get("title") or row["title"],
                "title_en": d.get("original_title") or row["title"],
                "year": int((d.get("release_date") or "2000")[:4]),
                "runtime": d.get("runtime") or 110,
                "genres": [g["name"] for g in d.get("genres", [])],
                "director": ", ".join(directors[:2]) or "Đang cập nhật",
                "cast": cast,
                "overview_vi": overview_vi,
                "poster_url": f"https://image.tmdb.org/t/p/w500{d['poster_path']}" if d.get("poster_path") else "",
                "backdrop_url": f"https://image.tmdb.org/t/p/w1280{d['backdrop_path']}" if d.get("backdrop_path") else "",
                "vote_average": round(float(d.get("vote_average") or 7.0), 1),
                "popularity": round(float(d.get("popularity") or 50.0), 1),
            })
            if len(enriched) % 50 == 0:
                print(f"  -> Đã lấy {len(enriched)}/{len(merged)} phim...")
            time.sleep(0.05)
        except Exception as e:
            print(f"  [Bỏ qua tmdbId={tmdb_id}]: {e}")

    out_file = output_dir / "movielens_tmdb_vi.json"
    out_file.write_text(json.dumps(enriched, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[3/3] Hoàn tất! Đã lưu {len(enriched)} phim tiếng Việt vào {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()
    fetch_movielens_and_tmdb(Path(__file__).resolve().parent / "external", limit=args.limit)
