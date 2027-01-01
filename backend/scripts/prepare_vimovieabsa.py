"""Chuyển ViMovieABSA (bình luận phim tiếng Việt thật, CC BY 4.0) thành nhãn cảm xúc cấp câu cho Model 1.

Nguồn: https://github.com/AlyThien/ViMovieABSA-A-Vietnamese-Aspect-Based-Sentiment-Dataset-for-Movie-Reviews-with-Reliability-Decompos
Quy tắc nhãn: có nhãn `overall` thì dùng nhãn đó; không có thì dùng nhãn khía cạnh nếu mọi khía cạnh
đồng ý; khía cạnh trái chiều hoặc không có khía cạnh nào -> bỏ (không đủ căn cứ để gán nhãn).
Bỏ câu trùng TRƯỚC khi chia train/val/test (80/10/10, phân tầng) để không rò rỉ.

Chạy: cd backend && python scripts/prepare_vimovieabsa.py <đường dẫn final_dataset.csv>
"""
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

OUT = Path(__file__).resolve().parent.parent / "data" / "nlp" / "vimovieabsa_overall.csv"
ASPECTS = ["plot", "acting", "director", "music", "visual"]
LAB = {"positive": "POS", "negative": "NEG", "negavitve": "NEG", "neutral": "NEU"}


def clean(text: str) -> str:
    text = re.sub(r":\s*[a-z]+(?:[_ -][a-z]+)*\s*:", " ", str(text))  # ': red_heart :' (emoji đã đổi thành chữ)
    text = text.replace("_", " ")  # bộ gốc đã tách từ bằng '_'
    text = re.sub(r"\s+([,.;!?…)])", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def label_of(row):
    if row["overall"] in LAB:
        return LAB[row["overall"]], "overall"
    got = {LAB[row[a]] for a in ASPECTS if row[a] in LAB}
    return (got.pop(), "aspect") if len(got) == 1 else (None, "")


def main(src: str):
    df = pd.read_csv(src)
    df["text"] = df["text"].map(clean)
    df[["label", "label_from"]] = df.apply(lambda r: pd.Series(label_of(r)), axis=1)
    df = df[df["label"].notna() & (df["text"].str.len() >= 3)]
    key = df["text"].str.lower().str.replace(r"\W+", "", regex=True)
    conflict = df.groupby(key)["label"].transform("nunique") > 1
    df = df[~conflict & ~key.duplicated()].reset_index(drop=True)
    strat = df["label"] + df["label_from"]
    tr, rest = train_test_split(df.index, test_size=0.2, random_state=7, stratify=strat)
    va, te = train_test_split(rest, test_size=0.5, random_state=7, stratify=strat[rest])
    df["split"] = "train"
    df.loc[va, "split"], df.loc[te, "split"] = "val", "test"
    df[["text", "label", "label_from", "split"]].to_csv(OUT, index=False, encoding="utf-8")
    print(pd.crosstab([df["split"], df["label_from"]], df["label"]))
    print("Đã lưu", OUT)


if __name__ == "__main__":
    main(sys.argv[1])
