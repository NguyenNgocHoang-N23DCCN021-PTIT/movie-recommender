"""
Model 1 · Phân tích cảm xúc bình luận PHIM v2 (thích nghi miền).

Vấn đề đã đo: mô hình cũ học trên UIT-VSFC (phản hồi sinh viên về giảng viên/môn học) nên với
bình luận phim sai 47% (đúng miền UIT chỉ sai 12%) — lệch miền dữ liệu (C1 phần 2: dữ liệu là
trung tâm; C3: dữ liệu phải phản ánh tương tác thật của bài toán).

Ba thay đổi:
1. Bộ luật ngữ nghĩa theo MỆNH ĐỀ: tách âm tiết, từ điển miền phim + tiếng lóng/teencode,
   phủ định có phạm vi ('không hề dở' -> khen, 'không có gì để chê' -> khen, 'không hay lắm' -> chê),
   liên từ tương phản ('A nhưng B' -> trọng tâm ở B), câu 'không X nhưng cũng không Y' -> trung lập,
   câu mô tả/câu hỏi không có từ đánh giá -> trung lập.
2. Mô hình học máy THÍCH NGHI MIỀN: TF-IDF + tổ hợp LogReg & SGD huấn luyện chính trên bình luận phim
   THẬT (ViMovieABSA), cộng UIT-VSFC và kho phim tự sinh (weak supervision) với trọng số thấp.
   Script: backend/scripts/train_movie_sentiment.py -> artifacts/vi_sentiment_movie.joblib
3. Trộn xác suất: luật có bằng chứng -> trộn phân phối của luật với mô hình học máy (trọng số RULE_WEIGHT
   chọn trên tập validation); luật không bắt được gì -> dùng xác suất của mô hình học máy.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

from app.ml.query_understanding import PhraseMatcher, has_diacritics, tokenize

POS_WORDS: Dict[str, float] = {
    # chuẩn
    "xuất sắc": 1.0, "tuyệt vời": 1.0, "tuyệt": 0.9, "kiệt tác": 1.0, "siêu phẩm": 1.0, "hoàn hảo": 1.0,
    "hay": 0.75, "rất hay": 0.95, "quá hay": 1.0, "cuốn": 0.85, "cuốn hút": 0.85, "lôi cuốn": 0.85,
    "hấp dẫn": 0.8, "cảm động": 0.8, "xúc động": 0.75, "ấm áp": 0.75, "nhân văn": 0.75, "sâu sắc": 0.8,
    "ý nghĩa": 0.75, "mãn nhãn": 0.85, "chỉn chu": 0.75, "đáng xem": 0.9, "đáng tiền": 0.9,
    "đáng đồng tiền": 0.9, "đáng tiền vé": 0.95, "thích": 0.7, "yêu thích": 0.85, "đẹp": 0.55,
    "thông minh": 0.7, "duyên": 0.7, "hài duyên": 0.8, "dễ thương": 0.65, "đáng yêu": 0.65,
    "truyền cảm hứng": 0.85, "tinh tế": 0.75, "ấn tượng": 0.75, "chặt chẽ": 0.75, "sống động": 0.6,
    "nổi da gà": 0.8, "chất": 0.75, "xịn": 0.8, "xịn sò": 0.85, "ổn": 0.45, "tốt": 0.6, "hài lòng": 0.8,
    "đạt": 0.6, "khen": 0.6, "xuất thần": 0.9, "mê hồn": 0.8, "đỉnh nóc": 1.0, "chất lượng": 0.6, "sáng tạo": 0.7, "tự nhiên": 0.5, "bất ngờ": 0.45, "giới thiệu": 0.5, "không rời mắt": 0.9,
    "rời mắt": 0.0, "chữa lành": 0.7, "mê": 0.8, "ưng": 0.7, "khóc": 0.35, "cười suốt": 0.7,
    # lóng / teencode
    "đỉnh": 0.95, "đỉnh của chóp": 1.0, "đỉnh cao": 0.95, "vãi": 0.0, "hay vl": 1.0, "hay xỉu": 1.0,
    "xỉu": 0.0, "slay": 0.9, "bá cháy": 0.95, "out trình": 0.95, "chất như nước cất": 1.0, "ngầu": 0.75,
    "phê": 0.85, "đã": 0.0, "quá đã": 0.9, "hay dã man": 1.0, "dã man": 0.0, "10 điểm": 0.95,
    "5 sao": 0.9, "10/10": 0.95, "cuốn vãi": 1.0, "xứng đáng": 0.8, "đáng": 0.4,
}
NEG_WORDS: Dict[str, float] = {
    "dở": 0.9, "dở tệ": 1.0, "dở ẹc": 1.0, "tệ": 0.95, "tệ hại": 1.0, "quá tệ": 1.0, "chán": 0.85,
    "chán ngắt": 1.0, "nhàm": 0.8, "nhàm chán": 0.9, "buồn ngủ": 0.85, "ngủ gật": 0.85, "lê thê": 0.8,
    "dài dòng": 0.7, "lan man": 0.75, "nhạt": 0.75, "nhạt nhẽo": 0.85, "nhạt toẹt": 0.95, "dễ đoán": 0.6,
    "thất vọng": 0.95, "phí thời gian": 1.0, "phí tiền": 0.95, "phí tiền vé": 1.0, "rác": 1.0,
    "kinh khủng": 0.75, "gượng": 0.7, "gượng gạo": 0.8, "đơ": 0.75, "sến": 0.55, "sến súa": 0.7,
    "lỏng lẻo": 0.75, "rời rạc": 0.75, "vô lý": 0.8, "vô nghĩa": 0.85, "vô hồn": 0.8, "ngớ ngẩn": 0.8,
    "thiếu logic": 0.8, "kém": 0.75, "xấu": 0.6, "giả": 0.6, "rẻ tiền": 0.75, "khó chịu": 0.7,
    "ức chế": 0.75, "hụt hẫng": 0.75, "lạm dụng": 0.6, "rỗng tuếch": 0.9, "rỗng": 0.6, "tối om": 0.5,
    "chê": 0.6, "bực mình": 0.75, "cũ rích": 0.8, "một màu": 0.65, "lãng phí": 0.85, "lộn xộn": 0.75,
    "không hiểu gì": 0.7, "chẳng hiểu gì": 0.7, "chẳng ra gì": 0.9, "giả trân": 0.85, "giả tạo": 0.75, "phí": 0.7,
    "chậm": 0.45, "thiếu trọng tâm": 0.75, "đầu voi đuôi chuột": 0.9, "bỏ về": 0.85, "tắt": 0.4,
    "đòi lại tiền": 1.0, "khó hiểu": 0.5,
    # lóng / teencode
    "như hạch": 1.0, "hạch": 0.8, "tào lao": 0.9, "tào lao bí đao": 1.0, "xàm": 0.9, "xàm xí": 0.95,
    "toang": 0.85, "non tay": 0.75, "cringe": 0.8, "lỏ": 0.85, "như cc": 1.0, "nhảm": 0.85, "hài nhảm": 0.85,
    "muốn ngủ": 0.85, "muốn xỉu": 0.6, "chả có gì": 0.75, "không có gì": 0.0,
}
INTENSIFIERS = {"rất": 1.3, "quá": 1.3, "cực": 1.4, "cực kỳ": 1.45, "siêu": 1.4, "thật sự": 1.2, "vô cùng": 1.4,
                "hơi": 0.6, "khá": 0.85, "lắm": 1.2, "vl": 1.4, "vãi": 1.4, "xỉu": 1.3, "dã man": 1.4, "luôn": 1.1}
NEGATORS = ["không hề", "chẳng hề", "chưa bao giờ", "không phải", "không", "chẳng", "chả", "chưa", "ko", "k", "khong", "đâu có"]
CONTRAST = {"nhưng", "tuy nhiên", "song", "nhưng mà", "có điều", "mỗi tội", "ai ngờ", "ai dè", "mà"}
# Từ ghép chứa âm tiết trùng từ cảm xúc nhưng KHÔNG mang cảm xúc ('khán giả' không phải 'giả')
NEUTRAL_COMPOUNDS = [
    "khán giả", "tác giả", "độc giả", "thính giả", "diễn giả", "học giả", "giả tưởng", "giả thuyết", "giả sử",
    "giả định", "giả vờ", "giả danh", "cuốn sách", "cuốn truyện", "cuốn tiểu thuyết", "cuốn hồi ký", "cuốn phim",
    "cuốn tự truyện", "tính chất", "bản chất", "vật chất", "thực chất", "hóa chất", "hay là", "hay không", "hay chưa",
    "tốt nghiệp", "đạt giải", "đạo cụ", "đẹp trai", "xinh đẹp", "kém tuổi", "tắt máy", "nhân vật xấu", "đáng lẽ",
    "bất ngờ là", "không những", "không chỉ", "chẳng những",
]
# Câu kể nguồn gốc phim ('chuyển thể từ cuốn tiểu thuyết...') là thông tin, không phải lời khen chê
SOURCE_FACT = re.compile(r"(?<!\w)(lấy cảm hứng|chuyển thể|phỏng theo|dựa trên|dựa theo)(?!\w).*(?<!\w)(cuốn|tiểu thuyết|truyện|hồi ký|tự truyện|vở kịch|câu chuyện có thật)(?!\w)")
# Câu mỉa: 'Tuyệt vời, lại thêm...' / 'Hay đấy, nếu bạn thích ngủ' -> luật mỉa mai đơn giản
SARCASM_PATTERNS = [r"(?<!\w)nếu bạn thích (ngủ|chán)", r"(?<!\w)lại thêm (một )?(phim|bộ)", r"\?\s*không,? không"]


@dataclass
class ClauseScore:
    pos: float = 0.0
    neg: float = 0.0
    hits: List[str] = field(default_factory=list)


class MovieSentimentRules:
    def __init__(self):
        lex = {"POS": [k for k, v in POS_WORDS.items() if v > 0], "NEG": [k for k, v in NEG_WORDS.items() if v > 0]}
        self.matcher = PhraseMatcher(lex)
        self.skip_matcher = PhraseMatcher({"SKIP": NEUTRAL_COMPOUNDS})
        self.neg_matcher = PhraseMatcher({"N": NEGATORS})
        self.int_matcher = PhraseMatcher({k: [k] for k in INTENSIFIERS})

    @staticmethod
    def split_clauses(tokens: List[str]) -> List[Tuple[List[str], bool]]:
        """Tách mệnh đề theo dấu câu & liên từ tương phản. Trả (tokens, đứng_sau_tương_phản)."""
        clauses: List[Tuple[List[str], bool]] = []
        cur: List[str] = []
        after_contrast = False
        i = 0
        while i < len(tokens):
            t = tokens[i]
            two = " ".join(tokens[i:i + 2])
            if two in CONTRAST or t in CONTRAST:
                if cur:
                    clauses.append((cur, after_contrast))
                cur, after_contrast = [], True
                i += 2 if two in CONTRAST else 1
                continue
            if t in {",", ";", ".", "!", "?", "…", ":"}:
                if cur:
                    clauses.append((cur, after_contrast))
                    cur = []
                i += 1
                continue
            cur.append(t)
            i += 1
        if cur:
            clauses.append((cur, after_contrast))
        return clauses

    def score_clause(self, toks: List[str], noacc: bool) -> ClauseScore:
        cs = ClauseScore()
        # âm tiết thuộc từ ghép trung tính bị khóa trước khi tìm từ phủ định và từ đánh giá
        skip: Set[int] = set()
        self.skip_matcher.find(toks, noacc, skip)
        negs = self.neg_matcher.find(toks, noacc, set(skip))
        ints = self.int_matcher.find(toks, noacc)
        for m in self.matcher.find(toks, noacc, set(skip)):
            phrase = m.keyword
            w = (POS_WORDS if m.label == "POS" else NEG_WORDS).get(phrase, 0.7)
            # phủ định trong 3 âm tiết phía trước (không vượt qua từ đánh giá khác)
            negated = any(0 <= m.start - n.end <= 3 for n in negs)
            mult = 1.0
            for it in ints:
                if 0 <= m.start - it.end <= 1 or 0 <= it.start - m.end <= 1:
                    mult = max(mult, INTENSIFIERS[it.label]) if INTENSIFIERS[it.label] > 1 else min(mult, INTENSIFIERS[it.label])
            # 'không hề dở', 'không tệ chút nào' là phủ định nhấn mạnh -> tính như khen trực tiếp
            emphatic = negated and ("hề" in toks[max(0, m.start - 3):m.start] or toks[m.end:m.end + 2] == ["chút", "nào"])
            hedged = negated and any(t in {"lắm", "mấy", "quá"} for t in toks[m.end:m.end + 2])
            if negated:
                if m.label == "POS":
                    cs.neg += w * (0.8 if hedged else 0.9)
                    cs.hits.append(f"không {phrase}")
                else:
                    # 'không dở', 'không có gì để chê' -> khen (nhẹ hơn khen trực tiếp)
                    cs.pos += w * (1.0 if emphatic else 0.7)
                    cs.hits.append(f"không {phrase}")
            elif m.label == "POS":
                cs.pos += w * mult
                cs.hits.append(phrase)
            else:
                cs.neg += w * mult
                cs.hits.append(phrase)
        low = " ".join(toks)
        # 'không có gì để chê / phàn nàn', 'không thể chê', 'không thể rời mắt', 'không khóc không phải người'
        if re.search(r"(không|chẳng|chả)( có)?( gì| chỗ nào| điểm nào)?( để| thể)? (chê|phàn nàn|bàn cãi)", low):
            cs.pos += 0.9
            cs.hits.append("không có gì để chê")
        if re.search(r"không thể rời mắt|không rời mắt", low):
            cs.pos += 0.9
            cs.hits.append("không rời mắt")
        # 'không cười nổi', 'cười không nổi' -> phim hài thất bại
        if re.search(r"(không|chẳng|chả)( ai| thể)? cười( nổi| được)|cười (không|chẳng|chả) nổi", low):
            cs.neg += 0.8
            cs.hits.append("không cười nổi")
        if re.search(r"không \w+ không phải (là )?người", low):
            cs.pos += 0.9
            cs.hits.append("không ... không phải người")
        return cs

    def analyze(self, text: str) -> Dict[str, object]:
        tokens = tokenize(text)
        noacc = not has_diacritics(" ".join(tokens))
        clauses = self.split_clauses(tokens)
        pos = neg = 0.0
        hits: List[str] = []
        per_clause = []
        for idx, (toks, after_contrast) in enumerate(clauses):
            cs = self.score_clause(toks, noacc)
            per_clause.append(cs)
            # trọng tâm câu tiếng Việt nằm sau liên từ tương phản; mệnh đề trước đó giảm trọng số
            has_contrast_after = any(c[1] for c in clauses[idx + 1:])
            w = 1.0 if after_contrast else (0.45 if has_contrast_after else 1.0)
            pos += cs.pos * w
            neg += cs.neg * w
            hits += cs.hits
        low = " ".join(tokens)
        balanced = bool(re.search(r"không (\w+ ){0,2}nhưng cũng không", low)) or bool(
            re.search(r"không có gì (đặc biệt|nổi bật)", low)) or bool(
            re.search(r"(không|chẳng|ko) (hay|xuất sắc|đặc sắc)( lắm)?,?( mà)?( cũng)? (không|chẳng|ko) (dở|tệ|chán)", low)) or bool(re.search(r"(bình thường|tạm được|xem cũng được)", low))
        sarcasm = any(re.search(p, low) for p in SARCASM_PATTERNS)
        # 'X là điểm sáng duy nhất' -> phần còn lại tệ
        if re.search(r"điểm sáng duy nhất|điểm cộng duy nhất", low):
            neg += 1.2
            hits.append("điểm sáng duy nhất")
        if sarcasm:
            pos, neg = 0.0, max(neg, 1.0) + pos
            hits.append("mỉa mai")
        total = pos + neg
        score = math.tanh((pos - neg) / 1.2) if total > 0 else 0.0
        return {"score": score, "pos": pos, "neg": neg, "hits": hits, "balanced": balanced and not sarcasm,
                "n_hits": len(hits), "is_question": text.strip().endswith("?"),
                "is_source_fact": bool(SOURCE_FACT.search(low))}


# --------------------------------------------------------------------------------------------
# Kho dữ liệu miền phim tự sinh (weak supervision) để huấn luyện mô hình học máy
# --------------------------------------------------------------------------------------------
ASPECTS = ["phim", "bộ phim", "kịch bản", "cốt truyện", "nội dung", "diễn xuất", "diễn viên", "nam chính", "nữ chính",
           "nhạc phim", "hình ảnh", "kỹ xảo", "cái kết", "mạch phim", "thoại", "đạo diễn", "phần mở đầu", "nhân vật"]
POS_PHRASES = ["hay", "rất hay", "xuất sắc", "tuyệt vời", "cuốn", "mãn nhãn", "chỉn chu", "ấn tượng", "cảm động",
               "sâu sắc", "đỉnh", "chất lượng", "đáng xem", "thông minh", "tinh tế", "lôi cuốn", "hấp dẫn", "đẹp",
               "xịn", "ổn áp", "bá đạo", "đáng tiền", "đỉnh của chóp", "cuốn vãi", "hay xỉu"]
NEG_PHRASES = ["dở", "tệ", "chán", "nhạt", "nhàm", "lê thê", "gượng gạo", "rời rạc", "vô lý", "lỏng lẻo", "thất vọng",
               "dễ đoán", "sến", "rẻ tiền", "xàm", "phí tiền", "tào lao", "như hạch", "non tay", "đơ", "dở tệ", "nhảm"]
NEU_TEMPLATES = ["{a} dài khoảng {n} phút.", "mình xem {a} này vào {t}.", "{a} được chiếu trên {p}.", "{a} ra mắt năm {y}.",
                 "{a} có phụ đề tiếng việt.", "đây là phần {n2} của loạt phim.", "{a} quay tại {l}.",
                 "{a} chuyển thể từ tiểu thuyết.", "có ai biết {a} này tên gì không?", "mình xem cùng {w}.",
                 "{a} thuộc thể loại {g}.", "{a} khởi chiếu {t}.", "diễn viên chính là người {c}.",
                 "{a} lấy bối cảnh {l}.", "không biết khi nào có phần tiếp theo?", "mình chưa xem phần trước.",
                 "{a} gắn nhãn {r}.", "{a} do hãng {h} phát hành.",
                 "{a} chiếu lúc {gio} ở {p}.", "mình mới xem {n1} phút đầu.", "{a} phù hợp khán giả trên {tuoi} tuổi.",
                 "{a} dài {n} phút, dành cho khán giả trên {tuoi} tuổi.", "{a} làm lại từ bản {c} năm {y}.",
                 "{a} này do ai đóng chính vậy", "mình xem {a} này hồi {t0}.", "{a} dựa trên {sach} của một tác giả người {c}.",
                 "{a} thuộc dòng {g}, có {n2} phần.", "{a} này xem ở đâu vậy mọi người", "{a} có {n1} diễn viên tham gia."]


def generate_movie_corpus(n_per_class: int = 1500, seed: int = 7) -> List[Tuple[str, str]]:
    rng = random.Random(seed)
    ints = ["", "", "rất ", "quá ", "cực kỳ ", "khá ", "thật sự "]
    out: List[Tuple[str, str]] = []

    def opin(label):
        return rng.choice(POS_PHRASES if label == "POS" else NEG_PHRASES)

    for _ in range(n_per_class):
        for label in ("POS", "NEG"):
            a = rng.choice(ASPECTS)
            other = "NEG" if label == "POS" else "POS"
            form = rng.random()
            if form < 0.45:
                s = f"{a} {rng.choice(ints)}{opin(label)}"
            elif form < 0.65:
                # phủ định đảo chiều: 'không hay' -> NEG ; 'không hề dở' -> POS
                s = f"{a} {rng.choice(['không', 'chẳng', 'không hề', 'không thấy', 'không hề thấy'])} {opin(other)}" + rng.choice(["", " chút nào", " lắm"])
            elif form < 0.85:
                # tương phản: trọng tâm ở mệnh đề sau
                s = f"{rng.choice(ASPECTS)} {opin(other)} nhưng {a} {opin(label)}"
            else:
                s = f"{a} {opin(label)}, {rng.choice(ASPECTS)} cũng {opin(label)}"
            if "không" in s and label == "POS" and "lắm" in s:
                continue
            out.append((s + rng.choice(["", ".", "!", " luôn", " thật sự"]), label))
    fill = {"a": ASPECTS[:2], "n": ["90", "120", "140"], "t": ["tối thứ sáu", "cuối tuần", "9 giờ tối"],
            "p": ["netflix", "hbo", "rạp cgv", "youtube"], "y": ["2019", "2021", "2024"], "n2": ["hai", "ba"],
            "l": ["đà lạt", "hà nội", "seoul", "những năm 1990"], "w": ["em gái", "bạn thân", "gia đình"],
            "g": ["tâm lý", "hành động", "hài"], "c": ["hàn", "mỹ", "việt"], "r": ["t16", "t18", "p"],
            "h": ["warner", "disney", "cj"],
            "gio": ["7 giờ tối", "10 giờ sáng", "3 giờ chiều"], "n1": ["mười", "hai mươi", "15"], "tuoi": ["13", "16"],
            "t0": ["cấp ba", "năm ngoái", "còn sinh viên"], "sach": ["cuốn hồi ký", "truyện ngắn", "vở kịch"]}
    for _ in range(n_per_class):
        t = rng.choice(NEU_TEMPLATES)
        out.append((t.format(**{k: rng.choice(v) for k, v in fill.items()}), "NEU"))
    rng.shuffle(out)
    return out


LABELS = ["NEG", "NEU", "POS"]



# Ba hằng số dưới được chọn trên tập validation bình luận thật + bộ câu phát triển (không dùng tập test)
RULE_WEIGHT = 0.4
NEGATION_RULE_WEIGHT = 0.75  # câu chỉ có từ đánh giá bị phủ định, 'không hề tệ': TF-IDF hiểu kém phủ định nên tin luật nhiều hơn
MIN_POLAR = 0.5  # không có từ đánh giá nào: mô hình phải chắc cỡ này mới được rời Trung lập


def combine(rule: Dict[str, object], ml_probs: Optional[Sequence[float]], rule_w: float = RULE_WEIGHT,
            neg_w: float = NEGATION_RULE_WEIGHT, min_polar: float = MIN_POLAR) -> Tuple[str, float, float]:
    """Trả (nhãn, điểm [-1,1], độ tin cậy). ml_probs theo thứ tự NEG, NEU, POS.

    Luật và mô hình học máy cùng đưa ra phân phối 3 lớp rồi trộn lại; luật chỉ có tiếng nói khi thực sự
    tìm thấy từ đánh giá, không có thì nhường hoàn toàn cho mô hình học máy."""
    if rule["balanced"]:
        return "NEU", 0.0, 0.7
    r = float(rule["score"])
    n_hits = int(rule["n_hits"])
    p_rule = (max(0.0, -r), 1.0 - abs(r), max(0.0, r))
    if ml_probs is None:
        probs = p_rule if n_hits else (0.0, 1.0, 0.0)
    elif n_hits == 0:
        probs = tuple(float(x) for x in ml_probs)
        # câu hỏi, câu kể nguồn gốc phim không có từ đánh giá: chỉ rời Trung lập khi mô hình đủ chắc
        if max(probs[0], probs[2]) < (0.75 if rule["is_question"] or rule.get("is_source_fact") else min_polar):
            return "NEU", 0.5 * (probs[2] - probs[0]), max(probs[1], 0.5)
    else:
        w = neg_w if all(h.startswith("không") for h in rule["hits"]) else rule_w
        probs = tuple(w * a + (1 - w) * float(b) for a, b in zip(p_rule, ml_probs))
    best = max(range(3), key=lambda i: probs[i])
    return LABELS[best], probs[2] - probs[0], min(0.97, probs[best])
