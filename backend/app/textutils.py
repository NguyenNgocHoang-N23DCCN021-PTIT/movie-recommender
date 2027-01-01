"""Hàm xử lý chữ thuần Python, dùng được ở service API (nơi không cài thư viện học máy)."""

import re
import unicodedata


def format_revenue_short(revenue: int) -> str:
    if not revenue or revenue <= 0:
        return ""
    if revenue >= 1_000_000_000:
        return f"${revenue / 1_000_000_000:.2f}B"
    if revenue >= 1_000_000:
        return f"${revenue / 1_000_000:.0f}M"
    return f"${revenue:,}"


def strip_accents(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def normalize_vi(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\sÀ-ỹ]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text
