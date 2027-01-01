"""Nhận ra câu tiếng Việt gõ không dấu để từ chối trả lời: bỏ dấu đi thì một câu có thể hiểu ra nhiều nghĩa.

Không chặn: câu có ít nhất một chữ có dấu, câu tiếng Anh, tên phim hay tên người viết không dấu, câu ngắn vốn không cần dấu ('phim Mai').
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, Iterable, List

from app.ml.language import _VI_NOACC, detect_language
from app.ml.query_understanding import COUNTRY_LEXICON, EN_COUNTRY_LEXICON, EN_GENRE_LEXICON, EN_MOOD_LEXICON, GENRE_LEXICON, MOOD_LEXICON, PhraseMatcher, has_diacritics, strip_accents, tidy_input, tokenize

SYLLABLES_CSV = Path(__file__).resolve().parent.parent.parent / "data" / "nlp" / "vietnamese_syllables.csv"  # tạo bằng scripts/build_vietnamese_syllables.py
# 'han quoc', 'hoat hinh', 'phim hai': từ khóa vốn có dấu nhưng người dùng gõ thiếu
_NEEDS_ACCENTS = PhraseMatcher({"accented": [w for lexicon in (GENRE_LEXICON, COUNTRY_LEXICON, MOOD_LEXICON) for words in lexicon.values() for w in words if has_diacritics(w)]})

# 'phim ma', 'rom com', 'netflix': từ khóa viết đúng mà không có dấu, hoặc từ tiếng Anh
_FINE_AS_TYPED = PhraseMatcher({"fine": [w for lexicon in (GENRE_LEXICON, COUNTRY_LEXICON, MOOD_LEXICON, EN_GENRE_LEXICON, EN_COUNTRY_LEXICON, EN_MOOD_LEXICON)
                                         for words in lexicon.values() for w in words if not has_diacritics(w)]})


def _load_syllables() -> Dict[str, str]:
    try:
        with open(SYLLABLES_CSV, encoding="utf-8") as f:
            return {r["syllable"]: r["kind"] for r in csv.DictReader(f)}
    except OSError as error:
        print(f"[missing_accents] Không đọc được {SYLLABLES_CSV.name}, chỉ dùng danh sách từ ngắn có sẵn: {error}")
        return {w: "accented" for w in _VI_NOACC if w in {"khong", "muon", "nao", "duoc", "nguoi", "thich", "biet", "tim", "goi", "kinh", "hanh", "hoat"}}


_KIND = _load_syllables()


def is_missing_accents(message: str, names: Iterable[str] = ()) -> bool:
    """`names`: tên phim trong kho, viết không dấu là chuyện bình thường ('Inception', 'Mai')."""
    text = tidy_input(message)
    if has_diacritics(text) or detect_language(text) == "en":
        return False
    for name in sorted((n for n in names if not has_diacritics(n)), key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " , ", text, flags=0 if len(name.split()) == 1 else re.IGNORECASE)
    tokens = _common_words(text)
    fine = {i for m in _FINE_AS_TYPED.find(tokens, False) for i in range(m.start, m.end)}
    tokens = ["," if i in fine else t for i, t in enumerate(tokens)]
    if any(_KIND.get(t) == "accented" for t in tokens):
        return True
    words = [t for t in tokens if t.isalpha()]
    if not words or any(t not in _KIND for t in words):  # còn chữ không phải âm tiết tiếng Việt: 'titanic', 'wizard school'
        return bool(words) and "phim" in words and bool(_NEEDS_ACCENTS.find(tokens, True))
    return len(words) + len(fine) > 1 and (any(_KIND[t] == "also_english" for t in words) or bool(_NEEDS_ACCENTS.find(tokens, True)))


def _common_words(text: str) -> List[str]:
    """Bỏ tên riêng viết hoa giữa câu ('phim Tran Thanh'), trừ khi cả câu viết hoa."""
    pieces = re.findall(r"\w+(?:-\w+)*|[,.;!?…:]", text)
    shouting = text.isupper()
    kept = []
    for i, piece in enumerate(pieces):
        starts = i == 0 or not re.match(r"\w", pieces[i - 1])
        next_is_capital = i + 1 < len(pieces) and pieces[i + 1][:1].isupper()
        if piece[:1].isupper() and not shouting and not (starts and not next_is_capital) and piece.lower() not in _COUNTRY_WORDS:
            kept.append(",")
        else:
            kept.append(piece.lower())
    return tokenize(" ".join(kept))


# 'phim Han Quoc', 'phim My': tên nước viết hoa vẫn là chữ thiếu dấu, không phải tên riêng để nguyên
_COUNTRY_WORDS = {strip_accents(t) for words in COUNTRY_LEXICON.values() for w in words if has_diacritics(w) for t in tokenize(w)}
