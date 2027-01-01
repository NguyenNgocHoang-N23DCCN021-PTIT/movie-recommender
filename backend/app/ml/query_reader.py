"""Đọc một câu hỏi tối đa 3 lần, mỗi lần một cách, lần nào hiểu thì dừng. Cả 3 lần không được mới nói là chưa hiểu.

  Lần 1: đọc câu gốc bằng bộ luật.
  Lần 2: sửa chữ gõ hỏng (dính chữ, dư phím dấu, lặp chữ) rồi đọc lại.
  Lần 3: tìm theo nghĩa trong nội dung kho phim; không ra thì nhờ Qwen đoán ý, nhưng đoán chỉ để hỏi lại chứ không dùng ngay.
Câu đọc được mà chỉ thiếu thông tin ('chán quá có phim gì hay không') không cần thử lại, chatbot hỏi thêm luôn.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Set

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from app.ml.language import ENGLISH_WORDS
from app.ml.query_understanding import (
    COUNTRY_LEXICON, EN_COUNTRY_LEXICON, EN_GENRE_LEXICON, EN_MOOD_LEXICON, GENRE_LEXICON, MOOD_LEXICON,
    QueryUnderstanding, _one_edit, has_diacritics, strip_accents, tidy_input, tokenize,
)

_LEXICONS = (GENRE_LEXICON, COUNTRY_LEXICON, MOOD_LEXICON, EN_GENRE_LEXICON, EN_COUNTRY_LEXICON, EN_MOOD_LEXICON)
MAX_PHRASE_WORDS = 4
GARBLED_SHARE = 0.5  # câu không có chữ 'phim' mà từ nửa số từ trở lên là từ lạ thì coi là đọc không ra, không phải lạc đề


@dataclass
class Reading:
    text: str  # câu dùng để tìm phim, đã sửa chữ nếu cần
    parsed: QueryUnderstanding
    intent: str
    attempt: int = 1
    understood: bool = True
    unread_words: List[str] = field(default_factory=list)
    guess: Dict[str, List[str]] = field(default_factory=dict)  # Qwen đoán ý, chỉ dùng để hỏi lại


def _skeleton(word: str) -> str:
    """'kinhj', 'kịnh', 'kinhh' về cùng một dạng: bỏ dấu, bỏ chữ lặp, bỏ phím dấu kiểu Telex còn sót ở cuối."""
    plain = re.sub(r"[^a-z0-9]", "", strip_accents(word.lower()).replace("w", ""))
    plain = re.sub(r"(.)\1+", r"\1", plain)
    if len(plain) > 2:
        plain = re.sub(r"[sfrxj]$", "", plain)
    return plain.replace("j", "i")


def _joined(words: Iterable[str]) -> str:
    return "".join(_skeleton(w) for w in words)


class QueryReader:
    def __init__(self, known_texts: Iterable[str]):
        """`known_texts`: câu mẫu và nội dung kho phim, dùng để biết từ nào là từ có thật."""
        phrases = [p for lexicon in _LEXICONS for words in (*lexicon.values(), lexicon.keys()) for p in words]
        self.vocabulary: Set[str] = {w for text in (*known_texts, *phrases) for t in tokenize(text) for w in (t, strip_accents(t))}
        self.vocabulary |= set(ENGLISH_STOP_WORDS) | ENGLISH_WORDS  # gồm lời chào 'hello', 'hey'
        self.phrases = {_joined(p.split()): p.lower() for p in reversed(phrases) if len(_joined(p.split())) >= 5}
        self.phrases |= {"phim": "phim", _skeleton("movie"): "movie"}

    def unread_words(self, message: str) -> List[str]:
        """Từ không có trong câu mẫu và kho phim. Từ có dấu và viết sạch ('mập', 'chuồng') là từ thật chưa gặp, không phải gõ hỏng;
        trừ khi viết rời ra thì trùng một cụm trong từ điển ('kinhdị', 'việtnam')."""
        return [t for t in tokenize(tidy_input(message)) if re.match(r"[^\W\d]", t) and len(t) > 1 and t not in self.vocabulary
                and (t == strip_accents(t) or _skeleton(t) != strip_accents(t) or " " in self.phrases.get(_skeleton(t), ""))]

    def is_garbled(self, message: str) -> bool:
        words = [t for t in tokenize(tidy_input(message)) if re.match(r"\w", t)]
        if words and all(len(w) == 1 for w in words) and re.search(r"[^\W\d_]", message):
            return True  # 'aaaaaaaa' còn lại đúng một chữ sau khi gỡ chữ lặp
        return bool(words) and len(self.unread_words(message)) / len(words) >= GARBLED_SHARE

    def _has_real_word(self, message: str) -> bool:
        return any(len(t) > 1 and re.match(r"[^\W\d]", t) and t in self.vocabulary and t not in {"phim", "movie", "movies", "film", "films"} for t in tokenize(message))

    def repair(self, message: str) -> str:
        """Thay cụm gõ hỏng bằng cụm trong từ điển: trước hết là cụm trùng khít sau khi bỏ dấu và chữ thừa, không có mới cho sai một chữ."""
        tokens = tokenize(tidy_input(message))
        unread = set(self.unread_words(message))
        if not unread:
            return " ".join(tokens)
        exact = self._replace(tokens, lambda window: unread & set(window) and self.phrases.get(_joined(window)))
        if exact != tokens:
            return " ".join(exact)
        # cho sai một chữ thì cả cụm phải là từ lạ, nếu không 'phim hàii' sẽ thành 'phim hàn'
        return " ".join(self._replace(tokens, lambda window: set(window) <= unread and self._one_letter_off(_joined(window))))

    @staticmethod
    def _replace(tokens: List[str], lookup: Callable[[List[str]], Optional[str]]) -> List[str]:
        accented = has_diacritics(" ".join(tokens))
        out: List[str] = []
        i = 0
        while i < len(tokens):
            for size in range(min(MAX_PHRASE_WORDS, len(tokens) - i), 0, -1):
                if phrase := lookup(tokens[i:i + size]):
                    out.append(phrase if accented else strip_accents(phrase))  # câu không dấu phải giữ không dấu để 'khong' vẫn là phủ định
                    i += size
                    break
            else:
                out.append(tokens[i])
                i += 1
        return out

    def _one_letter_off(self, joined: str) -> Optional[str]:
        if len(joined) < 7:  # cụm ngắn dễ trùng từ khác
            return None
        return next((phrase for key, phrase in self.phrases.items() if key[0] == joined[0] and len(key) >= 7 and _one_edit(joined, key)), None)

    async def read(self, message: str, parse: Callable[[str], QueryUnderstanding], classify: Callable[[str, QueryUnderstanding], str],
                   matches_a_plot: Callable[[str], bool], ask_llm: Callable) -> Reading:
        first = self._attempt(message, 1, parse, classify)
        repaired = self.repair(message)
        fixed_something = repaired != " ".join(tokenize(tidy_input(message)))
        # 'tìm phim hoathinh cho vui': đọc được chữ 'vui' nhưng còn chữ dính sửa được thì vẫn đọc lại
        if first.understood and not fixed_something:
            return first
        second = self._attempt(repaired, 2, parse, classify)
        if second.understood:
            return second
        if first.understood:
            return first
        if len(repaired) == 1:  # 'aaaaaaaa' chỉ còn một chữ, đọc ngôn ngữ và ý định theo câu gốc
            return Reading(message, first.parsed, first.intent, 3, False, [])
        third = Reading(repaired, second.parsed, second.intent, 3, False, second.unread_words)
        if matches_a_plot(repaired):
            third.intent, third.understood = "recommend_movie", True
        elif self._has_real_word(repaired):  # 'lkjsdf' không có gì để đoán, hỏi Qwen chỉ làm người dùng chờ
            third.guess = await ask_llm(second.parsed) or {}
        return third

    def _attempt(self, text: str, number: int, parse, classify) -> Reading:
        parsed = parse(text)
        intent = classify(text, parsed)
        unread = self.unread_words(text)
        has_request = bool(parsed.mentioned or parsed.moods or parsed.referenced_titles or parsed.for_child)
        if intent == "recommend_movie":
            understood = has_request or not self.is_garbled(text)
        else:
            understood = has_request or (not unread if intent == "clarify_movie" else not self.is_garbled(text))
        return Reading(text, parsed, intent, number, understood, unread)
