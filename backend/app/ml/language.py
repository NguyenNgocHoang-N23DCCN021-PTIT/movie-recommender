"""Nhận dạng ngôn ngữ câu người dùng (Việt / Anh) để chọn đúng phiên bản Model 1."""

from __future__ import annotations

import re
import unicodedata

_VI_CHARS = re.compile(r"[ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]")
ENGLISH_WORDS = set(
    "the a an and or but is are was were be been am i you he she it we they my your his her its our their this that "
    "these those of to in on at for with without from by about as not no dont doesnt didnt isnt wasnt cant wont "
    "what which who when where why how do does did have has had can could would should will just so very really too "
    "me something anything some any movie movies film films watch watching want like love hate good bad great best "
    "worst please recommend suggest suggestion tonight show give find funny scary hello hi hey morning afternoon evening thanks thank acting "
    "plot story ending boring amazing awesome terrible horror comedy romance romantic action thriller animated except "
    "underrated gems hidden classics flicks westerns documentary documentaries "
    "animation cartoon cartoons drama mystery fantasy crime adventure musical sci-fi scifi fiction japanese korean american vietnamese chinese "
    "indian thai british french".split()
)
# Từ tiếng Việt gõ không dấu hay gặp, không trùng từ tiếng Anh thông dụng
_VI_NOACC = set(
    "phim khong ko toi minh ban muon xem coi nao gi hay qua dep chan thich cho voi nhe nha di duoc hom nay dang "
    "nguoi cua va la mot nhung thi roi lam vay sao tim goi ngon cam on chao kinh di hai huoc tinh hanh dong hoat hinh "
    "viet nhat trung quoc nhu the biet nghe noi dung".split()
)


def detect_language(text: str) -> str:
    """Trả 'vi' hoặc 'en'. Không chắc thì trả 'vi' (ngôn ngữ mặc định của hệ thống)."""
    low = unicodedata.normalize("NFC", (text or "").lower())
    if _VI_CHARS.search(low):
        return "vi"
    words = re.findall(r"[a-z]+", low.replace("'", "").replace("’", ""))
    en = sum(w in ENGLISH_WORDS for w in words)
    vi = sum(w in _VI_NOACC for w in words)
    return "en" if en > vi else "vi"
