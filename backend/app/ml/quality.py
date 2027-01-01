"""Điểm chất lượng của một phim, cả hai mô hình cùng dùng. Chỉ phụ thuộc thông tin phim."""

import math

import numpy as np


def popularity_score(movie: dict) -> float:
    """
    Kết hợp đa nguồn chất lượng về thang [1.0, 5.0]:
    - Điểm khán giả (TMDB vote_average + popularity)
    - Điểm giới phê bình chuyên gia (Metacritic Metascore & Rotten Tomatoes)
    - Quy mô doanh thu phòng vé (Log10 Box Office Revenue)
    """
    va = float(movie.get("vote_average", 7.5))
    pop = float(movie.get("popularity", 50.0))
    crowd_score = float(np.clip(2.0 + (va - 6.0) * 0.65 + min(0.5, pop / 200.0), 1.0, 5.0))

    critic_vals = []
    if movie.get("metascore") is not None:
        critic_vals.append(float(movie["metascore"]) / 20.0)
    if movie.get("rotten_tomatoes") is not None:
        critic_vals.append(float(movie["rotten_tomatoes"]) / 20.0)

    rev = int(movie.get("revenue") or 0)
    rev_score = float(np.clip((math.log10(max(1, rev)) - 6.0) * 1.15, 0.0, 5.0)) if rev > 1_000_000 else 0.0

    if critic_vals and rev_score > 0:
        critic_score = float(np.mean(critic_vals))
        return float(np.clip(0.45 * crowd_score + 0.40 * critic_score + 0.15 * rev_score, 1.0, 5.0))
    if critic_vals:
        critic_score = float(np.mean(critic_vals))
        return float(np.clip(0.55 * crowd_score + 0.45 * critic_score, 1.0, 5.0))
    return crowd_score
