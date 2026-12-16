r"""
Script tải dữ liệu Doanh thu phòng vé (Box Office Revenue, Budget, Vote Count, Popularity/Trending)
cho toàn bộ phim trong `cinemind.db` qua TMDB API (bất đồng bộ nhanh trong ~20 giây),
và cập nhật trực tiếp vào SQLite + cache JSON.

Chạy:
    cd backend
    .\.venv\Scripts\python.exe data/fetch_revenue_data.py
"""

from __future__ import annotations
import asyncio
import json
import os
import sys
from pathlib import Path
import httpx
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BACKEND_DIR.parent
sys.path.insert(0, str(BACKEND_DIR))

load_dotenv(ROOT_DIR / ".env")
load_dotenv(BACKEND_DIR / ".env")

from app.database import get_conn, init_db

EXTERNAL_DIR = BACKEND_DIR / "data" / "external"
TMDB_JSON = EXTERNAL_DIR / "movielens_tmdb_vi.json"
REV_CACHE = EXTERNAL_DIR / "revenue_cache.json"
TMDB_BASE = "https://api.themoviedb.org/3"


async def fetch_all_revenue():
    api_key = os.getenv("TMDB_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Thiếu TMDB_API_KEY trong file .env")
    if not TMDB_JSON.exists():
        raise FileNotFoundError(f"Không tìm thấy {TMDB_JSON}")

    init_db()
    movies_raw = json.loads(TMDB_JSON.read_text(encoding="utf-8"))
    cache: dict[str, dict] = {}
    if REV_CACHE.exists():
        try:
            cache = json.loads(REV_CACHE.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    sem = asyncio.Semaphore(12)

    async with httpx.AsyncClient(timeout=15.0) as client:
        # Lấy danh sách phim đang Trending tuần này từ TMDB để cộng điểm trending_score thực tế
        trending_tmdb_ids: dict[int, float] = {}
        try:
            r_tr = await client.get(f"{TMDB_BASE}/trending/movie/week", params={"api_key": api_key, "language": "vi-VN"})
            if r_tr.status_code == 200:
                for rank, item in enumerate(r_tr.json().get("results", []), start=1):
                    trending_tmdb_ids[int(item["id"])] = max(50.0, 200.0 - rank * 6.0)
        except Exception:
            pass

        async def fetch_one(m: dict):
            mid = str(m["id"])
            if mid in cache:
                return mid, cache[mid]
            tmdb_id = m.get("tmdb_id")
            if not tmdb_id:
                return mid, {"revenue": 0, "budget": 0, "vote_count": 0, "popularity": float(m.get("popularity", 20.0))}
            async with sem:
                try:
                    r = await client.get(f"{TMDB_BASE}/movie/{tmdb_id}", params={"api_key": api_key, "language": "en-US"})
                    if r.status_code == 200:
                        d = r.json()
                        info = {
                            "revenue": int(d.get("revenue") or 0),
                            "budget": int(d.get("budget") or 0),
                            "vote_count": int(d.get("vote_count") or 0),
                            "popularity": round(float(d.get("popularity") or m.get("popularity") or 20.0), 2),
                            "vote_average": round(float(d.get("vote_average") or m.get("vote_average") or 7.0), 1),
                        }
                        cache[mid] = info
                        return mid, info
                except Exception:
                    pass
            return mid, {"revenue": 0, "budget": 0, "vote_count": 0, "popularity": float(m.get("popularity", 20.0))}

        print(f"Đang tải doanh thu phòng vé (Box Office Revenue) & độ phổ biến cho {len(movies_raw)} phim...")
        results = await asyncio.gather(*(fetch_one(m) for m in movies_raw))

    # Cập nhật vào SQLite
    conn = get_conn()
    updated_rev = 0
    for m, (mid, info) in zip(movies_raw, results):
        tmdb_id = int(m.get("tmdb_id") or 0)
        rev = int(info.get("revenue") or 0)
        bud = int(info.get("budget") or 0)
        vc = int(info.get("vote_count") or 0)
        pop = float(info.get("popularity") or m.get("popularity") or 20.0)
        year = int(m.get("year") or 2000)

        # Công thức Trending Score thực tế: kết hợp độ phổ biến TMDB hiện tại + thưởng phim đang trên bảng Trending tuần + trọng số độ mới
        recency_boost = max(0.0, (year - 1995) * 0.65)
        trending_boost = trending_tmdb_ids.get(tmdb_id, 0.0)
        trending_score = round(pop * 1.4 + recency_boost + trending_boost + min(30.0, vc / 800.0), 2)

        conn.execute(
            """
            UPDATE movies
            SET revenue = ?, budget = ?, vote_count = ?, popularity = ?, trending_score = ?
            WHERE id = ?
            """,
            (rev, bud, vc, pop, trending_score, int(mid)),
        )
        if rev > 0:
            updated_rev += 1

    conn.commit()
    top_rev = conn.execute(
        "SELECT title_vi, year, revenue FROM movies WHERE revenue > 0 ORDER BY revenue DESC LIMIT 5"
    ).fetchall()
    conn.close()

    REV_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=" * 65)
    print(f"HOÀN TẤT! Đã cập nhật doanh thu thật cho {updated_rev}/{len(movies_raw)} phim.")
    print("Top 5 doanh thu phòng vé cao nhất trong CSDL:")
    for r in top_rev:
        print(f"  - {r['title_vi']} ({r['year']}): ${r['revenue']:,}")
    print("=" * 65)


if __name__ == "__main__":
    asyncio.run(fetch_all_revenue())
