"""Tạo data/nlp/vietnamese_syllables.csv để chatbot nhận ra câu tiếng Việt gõ không dấu (app/ml/missing_accents.py).

Mỗi âm tiết viết ở dạng đã bỏ dấu, thuộc một trong ba loại:
  accented      hầu như luôn phải có dấu và không trùng tiếng Anh: 'khong', 'muon', 'duoc'
  also_english  phải có dấu nhưng trùng một từ tiếng Anh hay gặp: 'co', 'minh', 'the'
  plain         viết đúng chính tả vẫn có thể không dấu: 'phim', 'xem', 'hay'
Đếm từ bình luận phim ViMovieABSA và câu mẫu ý định. Cần `pip install wordfreq`. Chạy: python scripts/build_vietnamese_syllables.py
"""

from __future__ import annotations

import csv
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from wordfreq import zipf_frequency

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.ml.query_understanding import COUNTRY_LEXICON, GENRE_LEXICON, MOOD_LEXICON, NEGATION_CUES, has_diacritics, strip_accents, tokenize  # noqa: E402

NLP = ROOT / "data" / "nlp"
MIN_COUNT = 4
MIN_ACCENTED_SHARE = 0.9  # 'phim', 'xem', 'hay', 'cho' đúng chính tả là không dấu nên bị loại ở đây
COMMON_ENGLISH = 3.0  # thang Zipf của wordfreq: từ 3 trở lên là từ tiếng Anh gặp thường xuyên


def main() -> None:
    texts = [r["text"] for path in [NLP / "vimovieabsa_overall.csv", *sorted(NLP.glob("intent_train*.csv"))] for r in csv.DictReader(open(path, encoding="utf-8"))]
    texts += 3 * [w for lexicon in (GENRE_LEXICON, COUNTRY_LEXICON, MOOD_LEXICON) for words in lexicon.values() for w in words] + 3 * NEGATION_CUES
    accented: Counter = Counter()
    seen: Counter = Counter()
    for text in texts:
        text = unicodedata.normalize("NFC", text)
        if not has_diacritics(text):  # câu gõ không dấu sẽ làm sai tỉ lệ
            continue
        for token in tokenize(text):
            if token.isalpha():
                seen[strip_accents(token)] += 1
                accented[strip_accents(token)] += has_diacritics(token)
    rows = []
    for word in sorted(w for w, n in seen.items() if n >= MIN_COUNT and len(w) > 1 and w.isascii()):
        if accented[word] / seen[word] < MIN_ACCENTED_SHARE:
            kind = "plain"
        else:
            kind = "also_english" if zipf_frequency(word, "en") >= COMMON_ENGLISH else "accented"
        rows.append((word, kind))
    with open(NLP / "vietnamese_syllables.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([("syllable", "kind"), *rows])
    print(Counter(kind for _, kind in rows))



if __name__ == "__main__":
    main()
