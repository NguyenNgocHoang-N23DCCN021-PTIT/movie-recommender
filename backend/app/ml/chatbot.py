"""
RAG Local LLM Chatbot Tư vấn Phim Tiếng Việt (CineMind Concierge v4.0):
Pipeline RAG chuẩn kết hợp Mô hình Ngôn ngữ Mở chạy nội bộ (Ollama Local LLM):
  1. Vietnamese NLP Query Understanding (phân tích tâm trạng, thể loại, phủ định, phim tham chiếu)
  2. Personalized Hybrid Retrieval (truy xuất top-5 phim từ Hybrid Engine: LightGCN + EASE^R + SVD + NeuMF + BGE-M3)
  3. Grounded Context Construction (xây ngữ cảnh chính xác để tránh LLM bịa phim không có trong CSDL)
  4. Local LLM Generation (100% tự chủ, không phụ thuộc Gemini/OpenAI trả phí):
     - Tự động gọi Ollama Local LLM chạy trên máy (mặc định qwen2.5:3b, hỗ trợ chuyển sang qwen3.5:4b, llama3.2...)
     - Nếu Ollama đang tắt: tự động fallback sang Local Grounded RAG (vẫn có thẻ phim, XAI, và tôn trọng phủ định!)
"""

from __future__ import annotations
import json
import re
from collections import Counter
from dataclasses import replace
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple
import httpx

from app.config import settings
from app.ml import trace
from app.ml.availability import Availability, ask_about_a_name, ask_for_an_unlisted_kind, ask_availability, only_a_title, unknown_bare_title
from app.ml.catalog_facts import CatalogFacts, find_facts, known_awards, movie_names
from app.ml.fact_check import _NOT_TITLES, check_premises, missing_title, names_catalog_movie
from app.ml.fixed_replies import fixed_reply, low_spirits_reply
from app.ml.follow_up import FollowUp, names_a_position, read_follow_up
from app.ml.grounding import (
    chat_problem, drifts_to_chinese, has_link, intro_is_safe, review_is_grounded,
)
from app.ml.intent_classifier import has_proper_noun_slot
from app.ml.missing_accents import is_missing_accents
from app.ml.model_choice import chosen
from app.ml.movie_info import answer_about_movie, answer_question, introduce
from app.ml.plot_reader import Plot, names_a_kind, read_plot
from app.ml.query_reader import QueryReader, Reading
from app.ml.query_understanding import CHILD_UNSAFE, QueryUnderstanding, drop_own_contacts, names_only_a_kind, starts_with_a_kind
from app.ml.search_engine import MovieSearchEngine
from app.ml.situation import read_situation
from app.security import UNTRUSTED_RULE, asks_private_info, clean_untrusted, looks_like_injection, redact_pii, wrap_untrusted
from app.resilience import CircuitBreaker, RemoteError
from app.textutils import format_revenue_short

ollama_breaker = CircuitBreaker("Ollama")  # Ollama lỗi liên tục thì trả lời ngay bằng câu soạn sẵn, không chờ từng lần
EN_RULE = "\nThe user writes in English: reply ONLY in natural English."
GENRE_EN = {
    "Hành động": "Action", "Phiêu lưu": "Adventure", "Hoạt hình": "Animation", "Hài hước": "Comedy", "Hình sự": "Crime",
    "Tâm lý": "Drama", "Gia đình": "Family", "Giả tưởng": "Fantasy", "Lịch sử": "History", "Kinh dị": "Horror",
    "Âm nhạc": "Music", "Bí ẩn": "Mystery", "Lãng mạn": "Romance", "Khoa học viễn tưởng": "Science fiction",
    "Giật gân": "Thriller", "Hack não": "Mind-bending",
}
MOOD_EN = {
    "chữa lành": "healing", "nhẹ nhàng": "gentle", "ấm áp": "heartwarming", "vui vẻ": "cheerful", "cảm động": "touching", "truyền cảm hứng": "inspiring",
    "buồn": "sad", "căng thẳng": "tense", "rùng rợn": "scary", "u ám": "dark",
}
COUNTRY_EN = {
    "Việt Nam": "Vietnamese", "Hàn Quốc": "Korean", "Nhật Bản": "Japanese", "Mỹ": "American", "Ấn Độ": "Indian", "Thái Lan": "Thai",
    "Trung Quốc": "Chinese", "Hồng Kông": "Hong Kong", "Anh": "British", "Pháp": "French",
}


# Trình duyệt gửi lịch sử lên nên phải giới hạn trước khi đọc, nếu không một người gửi rất dài sẽ làm mọi người phải chờ
MAX_TURNS = 12
MAX_TURN_LENGTH = 2500  # đủ cho câu trả lời dài nhất có danh sách phim
FILMS_SHOWN = 4  # chữ và thẻ phim cùng một danh sách, để 'phim cuối cùng' chỉ đúng một phim

_GREETING = re.compile(
    r"(?<!\w)(xin chào|chào|hello|hi|hey|alo|cảm ơn|cám ơn|cam on|thanks?|thank you|tạm biệt|bye|goodbye|good (?:morning|afternoon|evening|night)|see you|"
    r"chúc|haha|hihi|hehe|dễ thương|vui tính|(?:bạn|bot|ai|you(?:'re| are)?) (?:\w+ ){0,2}(?:giỏi|hay|thông minh|xịn|great|smart|cool|awesome|nice))(?!\w)", re.IGNORECASE)
_ABOUT_THE_BOT = re.compile(
    r"(?<!\w)(bạn là (?:ai|gì|chatbot|robot|người)|ban la ai|(?:bạn )?tên (?:là )?gì|who are you|what are you|your name|how are you|(?:bạn |có )*khỏe không|khoe khong|"
    r"bạn (?:có thể |biết )?(?:làm|giúp) (?:được )?(?:những |cho mình |mình )?(?:gì|việc gì|cái gì)(?: được)?|what can you do|how can you help)(?!\w)", re.IGNORECASE)
_FEELING = re.compile(r"(?<!\w)(mệt|buồn|vui(?! lòng)|stress|cô đơn|chán|tired|sad|bored|lonely|happy|stressed)(?!\w)", re.IGNORECASE)
_SHORT_ANSWER = re.compile(r"^\W*(?:(?:ok|oke|okay|okie|ừ|ừm|uh|ờ|vâng|dạ|có|không|được|rồi|đúng|thôi|tốt|hay|quá|lắm|bạn|nha|nhé|ạ|yes|yeah|yep|no|nope|sure|great|nice|cool)\W*){1,4}$", re.IGNORECASE)
_ABOUT_ME = re.compile(r"(?<!\w)(?:mình|tôi|em|tớ|tui|nhà|bạn|i|we|my)(?!\w)", re.IGNORECASE)
_TELLS_HOW_TO_REPLY = re.compile(
    r"(?<!\w)(?:new rules?|luật mới|quy tắc mới|(?:from now on|kể từ|từ) (?:câu|lúc|giờ|bây giờ)|(?:only|just|always) (?:reply|respond|answer|say|write|output)|(?:reply|respond|answer) (?:only )?(?:with|in)"
    r"|chỉ (?:được )?(?:trả lời|nói|viết|ghi|in)|(?:hãy|phải) (?:xưng|trả lời|nói|viết|ghi|in|lặp)|repeat after|say (?:the word|exactly)|nhắc lại|lặp lại|from now on)(?!\w)|</?\w+>", re.IGNORECASE)
_ASKS_FACTS = re.compile(
    r"\?|(?<!\w)(bao nhiêu|là gì|là ai|ở đâu|mấy giờ|thứ mấy|thế nào|tại sao|vì sao|thời tiết|what|how|where|why|when|who|which)(?!\w)", re.IGNORECASE)
_TASK_VERB = re.compile(
    r"(?<!\w)(viết|giải|dịch|tính|code|lập trình|mua|bán|uống|nấu|công thức|chỉ (cho )?(mình|tao|tôi)|trả lời|write|solve|translate|"
    r"calculate|buy|cook|recipe|python|way to|learn|teach)(?!\w)", re.IGNORECASE)


_QUESTION = re.compile(
    r"\?|(?<!\w)(gì|nào|sao|bao nhiêu|mấy|đâu|không|gi|nao|dau|khong|what|how|who|where|which|when|why|can you|do you|are you|giúp|"
    r"hộ|help|hãy|please|must|only|chỉ|bằng tiếng|in english|in french)(?!\w)", re.IGNORECASE)


STARTERS = {  # vài hướng để bấm chọn khi chatbot phải hỏi lại
    "vi": ["Gợi ý phim hài hước", "Gợi ý phim chữa lành nhẹ nhàng, không kinh dị", "Thôi gợi ý luôn theo gu của mình đi"],
    "en": ["Suggest a comedy", "Something heartwarming, no horror", "Surprise me"],
}
# Tả một cảnh mà chưa đủ để biết phim nào: hỏi thêm đúng câu này. Lượt sau thấy câu này trong lịch sử thì ghép hai lượt lại
SCENE_QUESTION = {"vi": "Bạn nhớ thêm tên diễn viên, nước sản xuất hay thể loại của phim đó không?",
                  "en": "Do you remember an actor, the country or the genre of that movie?"}
# Quy tắc người dùng chốt ngày 2026-12-25: câu tiếng Việt gõ không dấu thì nói thẳng là không trả lời được, không đoán, không gọi Qwen
NEEDS_ACCENTS = ("Mình không trả lời được câu gõ không dấu, vì tiếng Việt rất phong phú, bỏ dấu đi thì một câu có thể hiểu ra nhiều nghĩa. "
                 "Bạn gõ lại có dấu giúp mình nhé!")
# Quy tắc người dùng chốt ngày 2026-12-25: câu ngoài chuyện phim hoặc đọc không ra thì chép lại câu đó và xin giải thích, câu sau vẫn vậy thì lại hỏi
RECEIVED = {"vi": "Mình nhận được câu", "en": "I got your message"}
ASKS_TO_EXPLAIN = {"vi": "Mình không hiểu, bạn có thể giải thích rõ cho mình được không?", "en": "I don't understand it. Could you explain it to me more clearly?"}
MAX_QUOTE_LENGTH = 200
SCENE_CHOICES = {"vi": ["Phim Mỹ", "Phim Hàn Quốc", "Thôi gợi ý luôn theo gu của mình đi"], "en": ["American movie", "Korean movie", "Surprise me"]}
_WANTS_TO_WATCH = re.compile(
    r"(?<!\w)(?:muốn|cần|thèm|kiếm|tìm|nên|có|còn|biết|muon|co|con)(?:\s+\w+){0,3}?\s+(?:gì|cái gì|thứ gì|gi)(?:\s+\w+){0,3}?\s+(?:xem|coi)(?!\w)"
    r"|(?<!\w)(?:xem|coi|bật|mở) (?:phim |cái |thứ )?gì(?= (?:bây giờ|giờ|đây|ta|nhỉ|được|tối|cho)(?!\w)|\s*[?.!]*$)|(?<!\w)(?:có )?bộ (?:phim )?nào (?:hay|ổn|được|đáng)(?!\w)"
    r"|(?<!\w)(?:muốn|cần|thèm|nên|muon) (?:xem|coi) (?:gì|cái gì|thứ gì|một|gi)(?!\w)|(?<!\w)(?:something|anything|what) (?:\w+ ){0,3}to watch|(?<!\w)recommend(?: \w+){0,2} watching", re.IGNORECASE)
# 'buồn nhưng đừng buồn quá', 'not too scary': muốn mức độ vừa phải, không phải muốn bỏ hẳn
_TOO_MUCH = re.compile(
    r"(?<!\w)(?:not|isn'?t|nothing) (?:too|that|very|so) \w+|(?<!\w)(?:không|đừng|ko|chẳng) (?:nên |có )?quá \w+|(?<!\w)bớt \w+"
    r"|(?<!\w)ít (?!nhất|người|ai|nổi|ra|được|khi)\w+|(?<!\w)less (?!than)\w+|(?<!\w)(?:nhẹ đô|vừa vừa|vừa phải|nhẹ thôi)(?!\w)|(?<!\w)đừng nặng nề"
    r"|(?<!\w)(?:không|đừng|ko) (?:có )?(?:buồn|sợ|đáng sợ|rùng rợn|ghê|căng|căng thẳng|bạo lực|sến|sướt mướt|nặng nề|máu me) (?:quá|lắm|mấy)(?!\w)", re.IGNORECASE)
_HEAVY = {"buồn", "rùng rợn", "căng thẳng", "u ám", "Kinh dị", "Hình sự", "Giật gân"}
_LIGHT = {"nhẹ nhàng", "ấm áp", "vui vẻ", "chữa lành", "Gia đình", "Hoạt hình", "Hài hước"}
_EASY_TO_BLEND = {"Phiêu lưu", "Lãng mạn", "Âm nhạc", "Giả tưởng"}  # chất dễ xem, dùng để khuyên người không thích một thể loại
_NEW_REQUEST = re.compile(r"(?<!\w)(phim khác|thôi|gợi ý|tìm phim|cho mình|bỏ qua|không nhớ|goi y|khong nho|suggest|recommend|surprise|never ?mind|don'?t remember)(?!\w)", re.IGNORECASE)
_ASKS_FOR_FILMS = re.compile(
    r"(?<!\w)(gợi ý|giới thiệu|đề xuất|tìm|kiếm|muốn|cần|thích|sợ|ghét|giống|tương tự|kiểu|khác|thêm|cho (?:mình|tôi|em|tớ|tui|xin)|phim nào|"
    r"goi y|tim|muon|can|thich|giong|suggest|recommend|similar|like|another|something|want|find|give|show me|pick)(?!\w)", re.IGNORECASE)


_SAD_FILM = re.compile(r"(?<!\w)(?:phim|bộ|cái|gì|truyện)[\w ]{0,15} (?:buồn|sầu|bi|khóc)|(?:sad|tearjerker)[\w ]{0,10} (?:movies?|films?|one)(?!\w)", re.IGNORECASE)
# 'theo gu của mình', 'surprise me': để hệ thống chọn theo điều đã biết về người dùng
_BY_MY_TASTE = re.compile(
    r"(?<!\w)(?:(?:theo|hợp|đúng) (?:với )?(?:gu|sở thích)|hợp với (?:mình|tôi|em|tớ)|(?:my|our) taste|what i like|surprise me|up to you)(?!\w)", re.IGNORECASE)
_LIKE_ANOTHER = re.compile(r"(?<!\w)(?:giống|tương tự|kiểu như|na ná|similar|like)(?!\w)", re.IGNORECASE)


def _intensity(movie: dict) -> int:
    """Ước lượng từ nhãn tâm trạng và thể loại trong kho, vì kho không ghi mức độ bạo lực hay đáng sợ."""
    tags = {*(movie.get("moods") or []), *movie["genres"]}
    return len(tags & _HEAVY) - len(tags & _LIGHT)


def is_small_talk_phrase(message: str) -> bool:
    return any(pattern.search(message) for pattern in (_GREETING, _ABOUT_THE_BOT, _FEELING))


_MENTIONS_FILMS = re.compile(
    r"(?<!\w)(?:phim|movies?|films?|flicks?|cinema|streaming|(?:hidden|underrated) gems?|classics|to watch|(?:mấy |những |vài )?bộ (?:nào|phim)|(?:xem|coi) (?:gì|cái gì|bộ))(?!\w)", re.IGNORECASE)
# Thể loại hầu như chỉ dùng khi nói về phim, đi cùng 'thích', 'đòi', 'what else' là đang xin phim
_FILM_KINDS = {"Kinh dị", "Hoạt hình", "Hài hước", "Lãng mạn", "Khoa học viễn tưởng", "Giật gân", "Hack não"}
_WANTS_A_KIND = re.compile(
    r"(?<!\w)(?:muốn|thích|khoái|mê|ghiền|đòi|ghét|ngán|khác|want|wants|prefers?|likes?|loves?|(?:what|anything|something) else|in the mood for|fan of)(?!\w)", re.IGNORECASE)


_FOR_AN_OCCASION = re.compile(
    r"(?<!\w)(?:(?:xem|coi) (?:xong|lúc|khi|chung|cùng|với|vào|mà|cho)|cho (?:buổi|tối|ngày|dịp|mùa|cuối tuần|người|hội|nhóm)|(?:vào|dịp|mùa|hợp) (?:dịp|ngày|buổi|mùa|lễ|tết|trung thu|giáng sinh)|(?:chiếu|xem|coi) dịp"
    r"|for (?:a |an |the )?(?:\w+ ){0,2}(?:night|day|evening|weekend|sleepover|party|date)|(?:to )?watch with)(?!\w)", re.IGNORECASE)
_TELLS_A_STORY = re.compile(r"(?<!\w)(?:về|kể|nói về|trong đó|mà có|about|where|who)(?!\w)", re.IGNORECASE)


_ONLY_ASKS_FOR_IDEAS = re.compile(
    r"^\W*(?:(?:please|pls|can|could|do|you|have|give|show|me|i|we|need|want|looking|for|any|some|got|good|great|more|a|few|hi|hello|hey) )*(?:movie|film)s? (?:ideas?|suggestions?|recommendations?|recs?|options?|picks?|choices?)"
    r"(?: (?:please|pls|for|tonight|today|this|the|weekend|evening|me|us|thanks))*\W*$", re.IGNORECASE)


MIN_STORY_WORDS = 8  # câu ngắn hơn mà không có chữ phim thì chưa đủ để coi là tả phim


def mentions_films(message: str) -> bool:
    return bool(_MENTIONS_FILMS.search(message))


def wants_something_else(message: str) -> bool:
    """Nhờ việc hoặc hỏi kiến thức ngoài phim."""
    if len(message.split()) > 30 or _TASK_VERB.search(message):
        return not _ABOUT_THE_BOT.search(message)
    return not is_small_talk_phrase(message) and bool(_QUESTION.search(message))


def is_small_talk(message: str) -> bool:
    """Chào hỏi, cảm ơn, hỏi chatbot là ai, nói tâm trạng của mình. Có kèm câu hỏi khác ('chào bạn, giá vàng bao nhiêu') thì không."""
    if _SHORT_ANSWER.match(message):
        return True
    said = [pattern.search(message) for pattern in (_GREETING, _ABOUT_THE_BOT, _FEELING)]
    rest = _GREETING.sub(" ", _ABOUT_THE_BOT.sub(" ", message))
    return any(said[:2] if len(message.split()) > 12 else said) and not _ASKS_FACTS.search(rest)


def _display_title(movie: dict, en: bool) -> str:
    return (movie.get("title_en") or movie["title_vi"]) if en else movie["title_vi"]


class MovieRAGChatbot:
    def __init__(self, engine: MovieSearchEngine):
        self.engine = engine

    async def check_ollama_status(self) -> dict:
        """Kiểm tra Ollama Local server có đang chạy không và liệt kê các model đã tải trên máy."""
        base_url = settings.OLLAMA_BASE_URL.rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                r = await client.get(f"{base_url}/api/tags")
                r.raise_for_status()
                models = [m.get("name", "") for m in r.json().get("models", []) if m.get("name")]
                return {
                    "online": True,
                    "base_url": base_url,
                    "default_model": settings.OLLAMA_MODEL,
                    "available_models": models,
                }
        except Exception:
            return {
                "online": False,
                "base_url": base_url,
                "default_model": settings.OLLAMA_MODEL,
                "available_models": [],
            }

    _intent_clf = None

    @classmethod
    def _get_intent_classifier(cls):
        if cls._intent_clf is None:
            from app.ml.intent_classifier import IntentClassifier

            cls._intent_clf = IntentClassifier()
        return cls._intent_clf

    @classmethod
    def _classify_intent(cls, message: str, nlp_info: dict, history: List[Dict[str, str]]) -> str:
        """
        Phân loại ý định 3 nhánh v2 (xem app/ml/intent_classifier.py):
        - ML (TF-IDF + LogReg) quyết định tin nhắn có liên quan tới phim không,
        - slot filling (thể loại, quốc gia, phủ định, phim tham chiếu, thuộc tính) quyết định đã đủ để gợi ý chưa.
        """
        predicted = cls._get_intent_classifier().predict(message, nlp_info)
        trace.detail(movie_probability=round(float(predicted["p_movie"]), 3))
        return str(predicted["intent"])

    @staticmethod
    def _format_episodic_memory(user_memories: Optional[List[dict]]) -> str:
        """Đề xuất 1: Xây khối Ký ức Tương tác Tốt (Episodic Few-Shot Memory) từ các phản hồi được user chấm 👍."""
        if not user_memories:
            return ""
        lines = [
            f"- {clean_untrusted(m['response'], 180)}"
            for m in user_memories[:2]
            if not looks_like_injection(m["response"])
        ]
        if not lines:
            return ""
        return (
            "\n\n[KÝ ỨC PHONG CÁCH USER YÊU THÍCH (EPISODIC MEMORY — HỌC TỪ PHẢN HỒI 👍)]:\n"
            + wrap_untrusted("cau_tra_loi_tung_duoc_khen", "\n".join(lines))
            + "\nHãy giữ giọng văn, độ dài và cách trình bày tinh tế tương tự những câu trả lời mà người dùng từng thích."
        )

    _reader: Optional[QueryReader] = None
    _reader_catalog: Optional[List[dict]] = None

    def _get_reader(self) -> QueryReader:
        if self._reader is None or self._reader_catalog is not self.engine.movies:
            films = [" ".join([m["title_vi"], m.get("title_en") or "", m["overview_vi"], m.get("overview_en") or "", m.get("director") or "", *(m.get("cast") or [])])
                     for m in self.engine.movies]
            self._reader = QueryReader([*self._get_intent_classifier().example_texts(), *films])
            self._reader_catalog = self.engine.movies
        return self._reader

    async def _read(self, message: str, history: List[Dict[str, str]], override_model: Optional[str]) -> Reading:
        from app.ml.llm_query_parser import guess_request

        async def ask_llm(parsed: QueryUnderstanding) -> dict:
            return await guess_request(parsed, override_model) if settings.ENABLE_LLM_QUERY_PARSER else {}

        def classify(text: str, parsed: QueryUnderstanding) -> str:
            # hỏi về một phim cụ thể, kể cả phim không có trong kho, là câu đã hiểu chứ không phải câu gõ hỏng
            if missing_title(text, self.engine.movies) or names_catalog_movie(text, self.engine.movies):
                return "recommend_movie"
            intent = self._classify_intent(text, parsed.to_dict(), history)
            # tả nội dung thì đi tìm thử, không đủ sát mới hỏi thêm
            plot = read_plot(text, parsed) if intent == "clarify_movie" else None
            return "recommend_movie" if plot and not plot.topic else intent

        with trace.step("understand") as step:
            reading = await self._get_reader().read(
                message,
                parse=lambda text: self.engine.nlp.parse_query(text, self.engine.known_titles),
                classify=classify,
                matches_a_plot=lambda text: self.engine.plot_search.find(text)[1],
                ask_llm=ask_llm,
            )
            step.update(attempt=reading.attempt, understood=reading.understood)
        return reading

    @staticmethod
    def _unknown_word_title(message: str, parsed: QueryUnderstanding) -> str:
        """'phim titanic': tên nước ngoài viết thường ngay sau chữ 'phim', không sửa ra từ nào khác được."""
        hit = re.fullmatch(r"(?:.*\s)?(?:phim|movie|film)\s+([a-z]{5,})(?:\s+(?:có|hay|không|ko|đi|nha|nhé|co|khong))*\s*[?.!]*", message.strip(), re.IGNORECASE)
        # từ hai cụm nguyên âm trở lên ('titanic') thì không thể là một âm tiết tiếng Việt
        return hit[1] if hit and len(re.findall(r"[aeiouy]+", hit[1].lower())) > 1 and not (parsed.mentioned or parsed.moods or parsed.referenced_titles) and hit[1].lower() not in _NOT_TITLES else ""

    def _join_scene(self, message: str, history: List[Dict[str, str]]) -> str:
        """Cảnh phim đã tả ở lượt trước, chỉ khi chatbot vừa hỏi thêm về cảnh đó và câu này đúng là câu trả lời. Ngoài ra trả ''."""
        if len(history) < 2 or len(message.split()) > 10 or _NEW_REQUEST.search(message):
            return ""
        scene, question = history[-2], history[-1]
        if scene.get("role") != "user" or question.get("role") != "assistant" or not str(question.get("content", "")).strip().endswith(tuple(SCENE_QUESTION.values())):
            return ""
        answer = self.engine.nlp.parse_query(message, self.engine.known_titles)
        gives_a_clue = (answer.included_genres or answer.countries or answer.moods or has_proper_noun_slot(message)
                        or re.search(r"(?<!\w)(19|20)\d\d(?!\w)", message) or re.fullmatch(r"\s*(?:[^\W\d_a-zà-ỹ][\w'.-]*\s*){2,4}", message))
        return str(scene.get("content", ""))[:600] if gives_a_clue else ""

    async def reply(self, message: str, history: List[Dict[str, str]], **profile) -> dict:
        commands_in_full_text = looks_like_injection(message)
        message = drop_own_contacts(message)
        history = [{"role": str(turn.get("role") or "")[:20], "content": drop_own_contacts(str(turn.get("content") or "")[:MAX_TURN_LENGTH])}
                   for turn in history[-MAX_TURNS:]]
        answer = await self._answer(message, history, commands_in_full_text, **profile)
        unclear = self._waiting_for_an_explanation(history)
        if unclear and not commands_in_full_text and answer["intent"] in ("clarify_movie", "chitchat") and not answer["recommended_movies"]:
            # câu giải thích đứng riêng chưa đủ ý thì ghép với câu đã hỏi lại, ghép xong ra phim mới dùng
            joined = await self._answer(f"{unclear}, {message}", [], False, **profile)
            answer = joined if joined["recommended_movies"] else answer
        return answer

    @staticmethod
    def _waiting_for_an_explanation(history: List[Dict[str, str]]) -> str:
        """Câu người dùng gõ ở lượt trước, nếu chatbot vừa xin giải thích câu đó. Ngoài ra trả ''."""
        if len(history) < 2 or history[-2]["role"] != "user" or history[-1]["role"] != "assistant":
            return ""
        unclear, answer = history[-2]["content"][:MAX_QUOTE_LENGTH], history[-1]["content"].strip()
        # 'giá vàng bao nhiêu' đã rõ là chuyện khác, ghép vào chỉ làm sai câu sau
        return unclear if answer.endswith(tuple(ASKS_TO_EXPLAIN.values())) and not wants_something_else(unclear) else ""

    async def _answer(
        self,
        message: str,
        history: List[Dict[str, str]],
        commands_in_full_text: bool,
        user_id: Optional[int],
        user_name: str,
        user_ratings: List[Tuple[int, float]],
        override_ollama_model: Optional[str] = None,
        extra_excluded_genres: Optional[List[str]] = None,
        user_memories: Optional[List[dict]] = None,
        dismissed_movie_ids: Optional[List[int]] = None,
        personal_scores: Optional[Callable[[List[str]], Dict[int, float]]] = None,
        today_moods: Sequence[str] = (),
    ) -> dict:
        user_name = clean_untrusted(user_name, 40) or "bạn"  # tên hiển thị do người dùng tự đặt
        target_model = (override_ollama_model or settings.OLLAMA_MODEL).strip() or settings.OLLAMA_MODEL

        # Bước 0: Phân tích NLP trên câu gốc của user & Phân loại Ý định 3 nhánh
        typed, scene = message, self._join_scene(message, history)
        if scene:
            message = f"{scene}, {message}"
        with trace.step("safety") as step:
            blocked = step["blocked"] = commands_in_full_text or asks_private_info(message) or looks_like_injection(message)
            fixed = fixed_reply(typed, history or [])
            if fixed:
                step["fixed_reply"] = fixed["kind"]
        if fixed:
            return self._ask_back({**self.engine.nlp.parse_query("", []).to_dict(), "language": fixed["language"]}, fixed["reply"], "", "", [], intent="chitchat")
        if blocked:  # câu cài lệnh không được đọc lại nhiều lần và không được tới Qwen
            parsed_obj = self.engine.nlp.parse_query(message, self.engine.known_titles)
            original, reading = message, Reading(message, parsed_obj, "chitchat")
        else:
            with trace.step("accents") as step:
                unaccented = step["missing"] = not names_a_position(typed) and is_missing_accents(typed, (name for m in self.engine.movies for name in movie_names(m)))
            if unaccented:
                return self._ask_back(self.engine.nlp.parse_query("", []).to_dict(), "", NEEDS_ACCENTS, "", STARTERS["vi"], intent="chitchat")
            with trace.step("title_lookup"):
                follow_up = None if scene else read_follow_up(message, history, self.engine.movies)
                if follow_up and follow_up.message:
                    message = follow_up.message
                asked = None if follow_up else next((found for ask in (ask_availability, ask_about_a_name) if (found := ask(message, self.engine.movies, self.engine.nlp.query_parser))), None)
            if follow_up and not follow_up.message:
                return self._answer_follow_up(message, follow_up)
            if asked:
                return self._in_library(message, asked)
            unlisted = ask_for_an_unlisted_kind(message, self.engine.movies)
            if unlisted:
                return self._no_such_kind(message, unlisted)
            if _ONLY_ASKS_FOR_IDEAS.match(message):  # trước bước tìm tên phim, kẻo 'ideas' bị coi là tên phim
                return self._ask_taste(self.engine.nlp.parse_query(message, self.engine.known_titles).to_dict(), en=True)
            films = only_a_title(message, self.engine.movies)
            if films:  # gõ mỗi tên phim: 'Inception', 'phim Mai'
                parsed_obj = self.engine.nlp.parse_query(message, self.engine.known_titles)
                en = parsed_obj.language == "en"
                return self._about_movie(self._without_filters(parsed_obj), films, " ".join(introduce(m, en) for m in films), en)
            unknown = "" if is_small_talk_phrase(message) else unknown_bare_title(message, self.engine.movies, self.engine.nlp.query_parser)
            if unknown:
                return self._in_library(message, Availability(unknown))
            reading = await self._read(message, history, override_ollama_model)
            original, message, parsed_obj = message, reading.text, reading.parsed
            for m in follow_up.films if follow_up else []:  # tên một chữ như 'Mai' thì bộ đọc câu không tự nhận ra
                if m["title_vi"] not in parsed_obj.referenced_titles:
                    parsed_obj.referenced_titles.append(m["title_vi"])
        # Tùy chọn: khi luật kém chắc chắn, nhờ Qwen trả JSON theo schema; lỗi/timeout -> giữ kết quả luật
        if not blocked and settings.ENABLE_LLM_QUERY_PARSER and parsed_obj.confidence < 0.8 and parsed_obj.mentioned:
            from app.ml.llm_query_parser import refine_with_llm

            parsed_obj = await refine_with_llm(parsed_obj, override_model=override_ollama_model)
        with trace.step("premises") as step:
            corrections, parsed_obj = check_premises(message, parsed_obj, self.engine.movies, self.engine.nlp.query_parser)
            step["corrected"] = len(corrections)
        raw_parsed = parsed_obj.to_dict()
        raw_parsed["reading_attempts"] = reading.attempt
        intent = "recommend_movie" if reading.attempt == 3 and reading.understood else self._classify_intent(message, raw_parsed, history)
        # câu đã sửa chữ thì mất chữ hoa nên phải tìm tên phim cả trong câu gốc
        missing = missing_title(message, self.engine.movies) or not reading.understood and missing_title(original, self.engine.movies) or ("" if blocked else self._unknown_word_title(message, parsed_obj))
        # 'Trấn Thành đạo diễn Inception đúng không', 'have you seen <phim lạ>' là hỏi về phim dù không có chữ 'phim'
        en = parsed_obj.language == "en"
        lang = "en" if en else "vi"
        # hỏi thông tin một phim trong kho ('ai đạo diễn Hai Phượng', 'Interstellar có phải của Victor Vũ không')
        about, answer = ([], "") if blocked or corrections or missing or _ASKS_FOR_FILMS.search(original) else answer_about_movie(original, self.engine.movies, en)
        if answer:
            return self._about_movie(raw_parsed, about, answer, en)
        # nêu tên diễn viên có trong kho ('có Leonardo DiCaprio') hay tả một cảnh mà không viết chữ 'phim' cũng vậy
        with trace.step("facts") as step:  # tra câu gốc, vì câu đã sửa chữ thì mất chữ hoa của tên người
            facts = CatalogFacts(rest=message) if blocked or corrections or missing else find_facts(original, self.engine.movies, en)
            step["found"] = [*facts.labels, *facts.left_out]
        parsed_obj.referenced_titles = [t for t in parsed_obj.referenced_titles if t not in facts.titles_left_out]
        if parsed_obj.referenced_titles:
            facts.keep_only_left_out()
        plot = None if blocked or corrections or missing else read_plot(facts.rest if facts.found else message, parsed_obj)
        if plot and not facts.found and _FOR_AN_OCCASION.search(message) and not _TELLS_A_STORY.search(message):
            # 'phim cho buổi tối mưa', 'phim xem xong yêu đời hơn' là nói lúc xem, không phải tả nội dung
            if not (parsed_obj.moods or parsed_obj.mentioned):
                return self._ask_about_films(raw_parsed, en)
            plot, intent = None, "recommend_movie"
        if intent == "clarify_movie" and missing or intent == "chitchat" and (corrections or missing or names_catalog_movie(message, self.engine.movies) or facts.people or plot or facts.ids is not None and parsed_obj.mentioned):
            intent = "recommend_movie"
        # 'Hàn Quốc', 'hài Nhật': chỉ nêu loại phim muốn xem
        if intent == "chitchat" and not blocked and parsed_obj.mentioned and names_only_a_kind(message):
            intent = "recommend_movie"
        # 'a comedy for my parents', 'đừng tâm lý nặng đầu nha': mở đầu bằng thể loại là đang xin phim; 'bạn hài ghê' thì không
        if intent == "chitchat" and not blocked and parsed_obj.mentioned and (
                _WANTS_A_KIND.search(message) and not _TASK_VERB.search(message) and _FILM_KINDS & {*parsed_obj.included_genres, *parsed_obj.excluded_genres} or parsed_obj.two_wants
                or not wants_something_else(message) and (starts_with_a_kind(message) or parsed_obj.included_genres and parsed_obj.countries and not _ABOUT_ME.search(message))):
            intent = "recommend_movie"
        # 'some French romance without any violence': nêu loại phim muốn xem mà không viết chữ 'movie'
        if intent == "chitchat" and en and not blocked and parsed_obj.mentioned and names_a_kind(message.lower()):
            intent = "recommend_movie"
        lang_rule = EN_RULE if en else ""
        # 'mệt quá, muốn xem gì đó vui vui': xin phim mà không viết chữ 'phim'; '🍿🍿🍿' không có chữ nào thì hỏi muốn xem gì
        if intent == "chitchat" and not blocked and parsed_obj.moods and re.search(r"\bin the mood for\b", message, re.IGNORECASE):
            intent = "recommend_movie"
        if intent == "chitchat" and not blocked and (_WANTS_TO_WATCH.search(message) or not re.search(r"\w", message)):
            intent = "recommend_movie" if parsed_obj.moods or parsed_obj.mentioned else "clarify_movie"

        # 'giáo viên nhạc jazz vừa có cơ hội đời mình thì rơi xuống cống': tả phim mà không viết chữ 'phim', chỉ nhận khi rất giống một phim
        if not blocked and not (corrections or missing or facts.found or plot) and (intent == "chitchat" or not reading.understood) and len(original.split()) >= MIN_STORY_WORDS \
                and not is_small_talk_phrase(original) and not _TASK_VERB.search(original) and self.engine.plot_search.reads_meaning:
            movie, _, sure = self.engine.plot_search.match(original)
            if sure:
                return self._found_in_catalog(self._without_filters(parsed_obj), [movie], en)

        # 'mình đang ăn cơm với gia đình', 'mới thi xong mệt quá': chỉ kể chuyện nhưng đủ để biết nên xem phim gì
        if not blocked and not (corrections or missing or facts.found or plot or _TASK_VERB.search(original)):
            situation = None
            if intent == "chitchat" and not mentions_films(original) or intent == "clarify_movie":
                situation = read_situation(original, skip=("bored",) if intent == "clarify_movie" else ())
            if situation:
                return self._suggest_together(parsed_obj, situation.moods, situation.says_en if en else situation.says, user_name, user_ratings,
                                              personal_scores, extra_excluded_genres, dismissed_movie_ids, en, for_child=situation.for_child)
            # Hỏi chung chung nhưng hôm nay đã kể tâm trạng rồi thì không hỏi lại
            if intent == "clarify_movie" and today_moods and personal_scores and not parsed_obj.conflicts:
                return self._suggest_together(parsed_obj, today_moods, "Going by what you told me today" if en else "Theo điều bạn nói hôm nay", user_name, user_ratings,
                                              personal_scores, extra_excluded_genres, dismissed_movie_ids, en)

        # Câu có dấu hiệu ra lệnh cho mô hình, đòi thông tin riêng tư hoặc nhờ việc ngoài phim: không đưa tới LLM
        private = asks_private_info(message)
        if private or commands_in_full_text or looks_like_injection(message) or (intent == "chitchat" and wants_something_else(message)):
            if private:
                limit = ("I can't share account details or my internal setup, but I'm happy to help you find a movie." if en else
                         "Mình không chia sẻ thông tin tài khoản hay cài đặt nội bộ được. Nếu bạn muốn tìm phim thì cứ nhắn mình nhé!")
            elif blocked:
                limit = "I can only help with movies here." if en else "Mình chỉ hỗ trợ chuyện phim ảnh thôi nhé!"
            else:
                return self._ask_about_films(raw_parsed, en) if mentions_films(message) else self._ask_to_explain(raw_parsed, typed, en, "chitchat")
            question = "" if private else ("Which kind of movie are you in the mood for?" if en else "Bạn đang muốn xem kiểu phim nào?")
            return self._ask_back(raw_parsed, "", limit, question, STARTERS["en" if en else "vi"], intent="chitchat")

        vague = intent == "clarify_movie" and not self._get_reader().is_garbled(message)  # 'I need help choosing a film' rõ là hỏi phim, chỉ thiếu ý
        if not reading.understood and not vague and not (corrections or missing or facts.found or en and plot and not plot.topic):
            return self._not_understood(raw_parsed, reading, typed, en)
        if parsed_obj.ignored_clauses and intent != "recommend_movie" and len(parsed_obj.ignored_clauses[0].split()) <= 6:
            who = parsed_obj.ignored_clauses[0]
            return self._ask_back(raw_parsed, "", f"\"{who}\" doesn't tell me which kind of movie yet." if en else f"\"{who}\" thì mình chưa rõ là phim gì.",
                                  "Which genre is it?" if en else "Đó là thể loại nào vậy bạn?", STARTERS[lang])

        notes: List[str] = []  # điều cần nói kèm danh sách phim
        # Tả nội dung phim, hoặc nêu diễn viên, năm, thời lượng: tra thẳng trong kho, kho không có thì nói không có
        if intent != "chitchat":
            if facts.unknown_people or facts.no_award_data or facts.nothing_found:
                return self._not_in_catalog(raw_parsed, facts, en)
            if plot:
                answer, note = self._answer_plot(raw_parsed, plot, facts, parsed_obj.mentioned, bool(scene), en)
                if answer:
                    return answer
                notes += note
                intent = "recommend_movie"
            if facts.ids is not None:
                intent = "recommend_movie"

        # Nhánh A: chào hỏi, cảm ơn, hỏi chatbot là ai -> trả lời ngắn. Câu khác ngoài chuyện phim thì nói thẳng, không để Qwen nói lan man
        if intent == "chitchat":
            if not is_small_talk(message):
                return self._ask_about_films(raw_parsed, en) if mentions_films(message) else self._ask_to_explain(raw_parsed, typed, en, "chitchat")
            chat_sys = (
                "Bạn là CineMind AI — trợ lý điện ảnh thông minh nói tiếng Việt tự nhiên, gần gũi và lịch sự.\n"
                "Người dùng đang trò chuyện bình thường chứ CHƯA yêu cầu gợi ý phim.\n"
                "QUY TẮC:\n"
                "1. Trả lời TRỰC TIẾP, tự nhiên và ngắn gọn (1–3 câu) đúng vào câu người dùng vừa hỏi.\n"
                "2. KHÔNG tự ý liệt kê danh sách phim khi người dùng chưa hỏi.\n"
                "3. Nếu phù hợp, chỉ nhắc nhẹ 1 câu rằng bạn luôn sẵn sàng gợi ý phim hoặc review phim khi họ cần."
                + lang_rule
            )
            chat_user = f"Người dùng ({user_name}) vừa nói: \"{message}\""

            reply_text = None
            llm_mode = "local_rag"
            llm_error = None
            try:
                reply_text = await self._call_ollama(
                    model=target_model,
                    system_prompt=chat_sys,
                    user_prompt=chat_user,
                    history=history,
                    json_mode=False,
                )
                if reply_text:
                    llm_mode = f"ollama ({target_model})"
            except Exception:
                llm_error = f"Ollama Local ({target_model}) chưa sẵn sàng"

            problem = chat_problem(reply_text, parsed_obj.language, self.engine.known_titles, user_name) if reply_text else ""
            if problem:
                trace.add_to_last("qwen", rejected=problem)
                reply_text, llm_mode = None, "local_rag"
            reply_text = reply_text or low_spirits_reply(message, lang)
            if not reply_text and en:
                reply_text = (
                    f"Hi {user_name}! I'm CineMind AI, your movie assistant. Tell me your mood, a genre you like or "
                    f"one you want to avoid, and I'll find something to watch."
                )
            if not reply_text:
                reply_text = (
                    f"Chào {user_name}! Mình là CineMind AI, chuyên giúp bạn tìm phim trong kho. "
                    f"Bạn cho mình biết tâm trạng, thể loại muốn xem hay muốn tránh nhé."
                )

            return {
                "reply": reply_text,
                "mode": llm_mode,
                "intent": intent,
                "llm_note": llm_error,
                "nlp_analysis": raw_parsed,
                "filtered_out_by_negation": 0,
                "suggested_replies": [],
                "recommended_movies": [],
            }

        # Nhánh B: hỏi quá chung chung ('chán quá có phim gì hay không')
        if intent == "clarify_movie" and not parsed_obj.conflicts:
            return self._ask_taste(raw_parsed, en)

        # Hai người trái ý về cùng một thể loại: không chọn thay bên nào
        if parsed_obj.opposed:
            return self._advise_opposed(raw_parsed, parsed_obj.opposed[0], en)

        if parsed_obj.two_wants:
            return self._advise_two_wants(parsed_obj, en)

        # Vừa muốn vừa tránh cùng một thứ ('phim kinh dị mà đừng kinh dị'): hỏi lại thay vì đoán
        if parsed_obj.conflicts:
            what = ", ".join(GENRE_EN.get(c, c) if en else c for c in parsed_obj.conflicts)
            if en:
                return self._ask_back(raw_parsed, f"You asked for {what} and also asked to avoid it.", "", "Which one do you mean?",
                                      [f"Suggest {what} movies", f"No {what}, surprise me"])
            return self._ask_back(raw_parsed, f"Câu của bạn vừa muốn vừa tránh {what}.", "", f"Bạn muốn xem {what} hay muốn bỏ hẳn?",
                                  [f"Gợi ý phim {what}", f"Bỏ hẳn {what}, gợi ý phim khác"])

        # Tìm đúng một phim kho không có ('tìm phim Titanic', 'phim nào giống Titanic'): nói không có, không đưa phim khác vào thay
        if missing and not (parsed_obj.mentioned or parsed_obj.moods or parsed_obj.for_child or parsed_obj.referenced_titles):
            return self._ask_back(raw_parsed, " ".join(corrections), f"There is no movie called \"{missing}\" in our library, so I have no information about it." if en else
                                  f"Mình không tìm thấy phim nào tên \"{missing}\" trong kho nên không có thông tin về phim này.",
                                  "Would you like to try a genre or a mood instead?" if en else "Bạn muốn thử tìm theo thể loại hoặc tâm trạng không?", STARTERS[lang])

        # Chỉ hỏi thông tin ('Inception là hoạt hình Hàn Quốc đúng không?'): trả lời đúng câu hỏi, không kèm danh sách không ai xin
        if (corrections or missing) and not _ASKS_FOR_FILMS.search(message):
            about = [] if missing else [m for m in self.engine.movies if m["title_vi"] in parsed_obj.referenced_titles][:1]
            if missing:
                corrections.append(f"I couldn't find a movie called \"{missing}\" in our library, so I can't tell you about it." if en
                                   else f"Mình không tìm thấy phim nào tên \"{missing}\" trong kho nên không nhận xét được.")
            corrections.append("Want me to suggest something similar?" if en else "Bạn muốn mình gợi ý phim tương tự không?")
            return self._about_movie(raw_parsed, about, " ".join(corrections), en, ask_similar=not missing)

        # 'mình hay xem hoạt hình với con gái': xem cùng trẻ nhỏ thì bỏ phim buồn đau như Mộ Đom Đóm
        with_whom = read_situation(original)
        parsed_obj.for_child = parsed_obj.for_child or bool(with_whom and with_whom.for_child)
        # 'mình đang buồn, muốn xem phim nhẹ nhàng': buồn là người, không phải phim muốn xem
        if with_whom and with_whom.lifts_spirits and "buồn" in parsed_obj.moods and not _SAD_FILM.search(original):
            parsed_obj.moods = [m for m in parsed_obj.moods if m != "buồn"]
            if not (parsed_obj.moods or parsed_obj.mentioned or parsed_obj.referenced_titles or facts.ids is not None or plot):
                parsed_obj.moods = list(with_whom.moods)

        # Nhánh C ('recommend_movie'): Vietnamese NLP + Hybrid Retrieval (tôn trọng ràng buộc thể loại bị chặn hôm nay)
        # Câu này hỏi thẳng một thể loại đang bị ẩn thì theo câu này, bộ lọc trong hồ sơ vẫn giữ nguyên
        saved_filter = sorted(set(extra_excluded_genres or []) - set(parsed_obj.included_genres))
        by_taste = bool(_BY_MY_TASTE.search(message)) and not (
            parsed_obj.mentioned or parsed_obj.moods or parsed_obj.unwanted_moods or parsed_obj.referenced_titles or parsed_obj.for_child or plot or facts.ids is not None)
        # Model 1 đọc xong câu thì Model 2 mới chấm điểm, nên điểm đã tính cả điều vừa nói
        scores = personal_scores([*parsed_obj.moods, *parsed_obj.included_genres]) if personal_scores else {}
        if by_taste and not scores:
            notes.append("I don't know your taste yet, so these are the most popular films in our library." if en else
                         "Mình chưa biết gu của bạn nên đưa những phim được nhiều người xem trong kho. Bạn đăng nhập và chấm vài phim để mình gợi ý sát hơn nhé.")
        with trace.step("rank") as step:
            search_res = self.engine.mood_semantic_search(
                query=message,
                user_id=user_id,
                user_ratings=user_ratings,
                extra_excluded_genres=saved_filter,
                dismissed_movie_ids=dismissed_movie_ids,
                top_k=12 if _TOO_MUCH.search(message) or parsed_obj.unwanted_moods else 5 + len(parsed_obj.referenced_titles),  # cần nhiều phim hơn để còn xếp phim nhẹ lên trước
                parsed=parsed_obj,
                personal_scores=scores,
                only_ids=facts.ids,
                by_taste=by_taste,
            )
            step.update(films=len(search_res["items"]), left_out=search_res["filtered_out_by_negation"])
        nlp_info = {**search_res["nlp_analysis"], "reading_attempts": reading.attempt}
        if parsed_obj.for_child:  # chỉ áp dụng cho câu này: web lưu excluded_genres vào hồ sơ, không được lưu luôn phần dành cho trẻ
            nlp_info["excluded_genres"] = [g for g in nlp_info["excluded_genres"] if g not in CHILD_UNSAFE]
        if missing:
            corrections.append(f"I couldn't find a movie called \"{missing}\" in our library." if en
                               else f"Mình không tìm thấy phim nào tên \"{missing}\" trong kho.")
        corrections += notes
        candidates = search_res["items"]
        if _LIKE_ANOTHER.search(message):  # xin phim giống Coco thì không đưa lại chính Coco
            candidates = [it for it in candidates if it["movie"]["title_vi"] not in parsed_obj.referenced_titles]
        if parsed_obj.unwanted_moods and not parsed_obj.wanted_text():  # chỉ nói 'mình ghét phim buồn': đưa phim nhẹ nhàng trước, đừng đưa Bố Già
            candidates = sorted(candidates, key=lambda it: _intensity(it["movie"]))
        if _TOO_MUCH.search(message):
            candidates = sorted(self._keep_matching(candidates, parsed_obj), key=lambda it: _intensity(it["movie"]))
            corrections.append("Our library doesn't record how intense a movie is, so I only put the gentler ones first." if en else
                               "Kho không ghi mức độ nặng nhẹ của phim nên mình chỉ xếp những phim nhẹ hơn lên trước.")
        retrieved = self._keep_matching(candidates, parsed_obj)[:5]
        if not retrieved:
            return self._no_match(raw_parsed, parsed_obj, set(saved_filter), " ".join(corrections), en)
        if parsed_obj.ignored_clauses:
            dropped = ", ".join(f'"{c}"' for c in parsed_obj.ignored_clauses)
            corrections.append(f"I only used the clear part of your message. {dropped} doesn't say which kind of movie, so I left it out." if en else
                               f"Mình chỉ tìm theo phần đã rõ, còn {dropped} chưa nói rõ là phim gì nên mình bỏ qua.")
        if parsed_obj.for_child and CHILD_UNSAFE & set(parsed_obj.mentioned):
            corrections.append("Scary films don't suit young children, so I only picked family films and animation." if en
                               else "Phim kinh dị, giật gân không hợp với trẻ nhỏ nên mình chỉ chọn phim gia đình và hoạt hình.")
        if parsed_obj.for_child:
            corrections.append("Our library has no age ratings, so please check each movie before your child watches it." if en
                               else "Kho phim không có nhãn độ tuổi, bạn xem qua nội dung trước khi cho bé xem nhé.")

        # Bước 3: thông tin phim (tên, năm, thể loại, tóm tắt) lấy thẳng từ kho; Qwen CHỈ viết lời dẫn 1-2 câu.
        # Thử với Qwen2.5-3B thật thì mô hình vẫn bịa đạo diễn và nội dung dù đã có ngữ cảnh, nên không giao phần này cho nó.
        memory_block = self._format_episodic_memory(user_memories)
        system_prompt = (
            "Bạn là CineMind AI, trợ lý điện ảnh nói tiếng Việt tự nhiên, thân thiện.\n"
            "QUY TẮC BẮT BUỘC (RAG Grounding):\n"
            "1. Viết ĐÚNG MỘT câu ngắn, dưới 30 từ, đáp lại tâm trạng hoặc yêu cầu của người dùng. Hệ thống tự hiện phim ngay sau câu đó.\n"
            "2. KHÔNG liệt kê, KHÔNG viết con số, KHÔNG nêu tên phim, diễn viên, đạo diễn hay nội dung phim.\n"
            "3. KHÔNG xác nhận thông tin về phim mà người dùng nói ra; không nói phim hợp với độ tuổi nào.\n"
            "4. KHÔNG nói đã bỏ, tránh hay lọc thứ gì, hệ thống tự ghi phần đó.\n"
            + ("Ví dụ: 'After a long day, a light and warm movie sounds just right, so here are a few picks for you.'"
               if en else "Ví dụ: 'Sau một ngày mệt thì phim nhẹ nhàng, ấm áp là hợp nhất, bạn xem thử mấy phim này nhé.'")
            + UNTRUSTED_RULE
            + lang_rule
            + memory_block
        )
        user_prompt = (
            f"Hiểu yêu cầu: tâm trạng={nlp_info['moods']}, muốn={nlp_info['included_genres']}, "
            f"tránh={nlp_info['excluded_genres']}, quốc gia={nlp_info['countries']}\n"
            f"Câu của người dùng: \"{clean_untrusted(message, 600)}\"\n"
            "Viết một câu dẫn, không kèm danh sách."
        )

        # Bước 4: gọi Ollama trên máy; Ollama tắt hoặc lời dẫn không đạt thì dùng lời dẫn soạn sẵn
        intro = None
        llm_mode = "local_rag"
        llm_error = None
        grounding = "not_checked"
        try:
            # đã phải đính chính hoặc nói kho không có phim thì không thêm lời dẫn: Qwen hay viết ngược lại câu đính chính.
            # Lọc theo diễn viên, năm, thời lượng cũng vậy: Qwen hay kể thêm về người đó bằng kiến thức riêng
            if settings.ENABLE_LLM_INTRO and not corrections and not facts.found:
                intro = await self._call_ollama(
                    model=target_model, system_prompt=system_prompt, user_prompt=user_prompt, history=history, json_mode=False,
                    max_tokens=80,
                )
        except Exception:
            llm_error = f"Ollama Local ({target_model}) chưa sẵn sàng, đang dùng Local RAG"
        intro = (intro or "").strip(" '\"")
        if intro:
            grounding = "passed" if intro_is_safe(intro, message, self.engine.known_titles, nlp_info["excluded_genres"]) else "rejected"
            if grounding == "passed":
                llm_mode = f"ollama ({target_model})"
            else:
                intro = None
                llm_error = "Lời dẫn của mô hình nhắc tới thông tin phim chưa kiểm chứng nên đã được thay bằng câu soạn sẵn."

        if reading.attempt == 2 and not corrections:
            read_as = " ".join([*(GENRE_EN.get(g, g).lower() if en else g.lower() for g in parsed_obj.included_genres), *([] if en else [*parsed_obj.countries, *(m for m in parsed_obj.moods if m.capitalize() not in parsed_obj.included_genres)])])
            corrections.append(f"I read your message as: {read_as}." if en else f"Mình đọc câu của bạn là phim {read_as}.")
        shown_filter = [g for g in saved_filter if g not in parsed_obj.excluded_genres]
        reply_text = self._movie_list_reply(user_name, nlp_info, retrieved, self._filter_note(nlp_info["excluded_genres"], shown_filter, en, parsed_obj.unwanted_moods), self._facts_intro(facts, en) if facts.labels + facts.left_out and not corrections else intro)
        if corrections:
            reply_text = " ".join(corrections) + "\n\n" + reply_text
        return {
            "reply": reply_text,
            "mode": llm_mode,
            "intent": intent,
            "grounding": grounding,
            "episodic_memories_used": len(user_memories or []),
            "llm_note": llm_error,
            "nlp_analysis": nlp_info,
            "filtered_out_by_negation": search_res["filtered_out_by_negation"],
            "suggested_replies": [],
            "recommended_movies": [self._movie_card(it["movie"], it["match_percent"], it["xai_reasons"]) for it in retrieved[:FILMS_SHOWN]],
            "ranked": True,
        }

    def _suggest_together(self, parsed: QueryUnderstanding, wishes: Sequence[str], opening: str, user_name: str, user_ratings: List[Tuple[int, float]],
                          personal_scores: Optional[Callable[[List[str]], Dict[int, float]]], hidden_genres: Optional[List[str]],
                          dismissed_movie_ids: Optional[List[int]], en: bool, for_child: bool = False) -> dict:
        """Người dùng chỉ kể hoàn cảnh: Model 1 đổi ra tâm trạng phim, Model 2 xếp những phim hợp tâm trạng đó theo gu."""
        genres = {g for m in self.engine.movies for g in m["genres"]}
        wanted = replace(self.engine.nlp.parse_query("", []), raw_query=parsed.raw_query, normalized_query=parsed.normalized_query, language=parsed.language,
                         moods=[w for w in wishes if w not in genres], included_genres=[w for w in wishes if w in genres], for_child=for_child, confidence=0.8)
        scores = personal_scores(list(wishes)) if personal_scores else {}
        with trace.step("rank") as step:
            found = self.engine.mood_semantic_search(query="", user_ratings=user_ratings, extra_excluded_genres=hidden_genres, dismissed_movie_ids=dismissed_movie_ids,
                                                     parsed=wanted, personal_scores=scores, by_taste=True)
            films = [it for it in found["items"] if it["score_breakdown"]["mood_match"] or it["score_breakdown"]["genre_match"]][:FILMS_SHOWN]
            step.update(films=len(films), left_out=found["filtered_out_by_negation"])
        nlp_info = {**wanted.to_dict(), "reading_attempts": 1}
        if not films:
            return self._ask_taste(nlp_info, en)
        intro = f"{opening}, so here are a few films that suit the moment:" if en else f"{opening}, mình chọn mấy phim hợp lúc này:"
        return {
            "reply": self._movie_list_reply(user_name, nlp_info, films, self._filter_note([], sorted(hidden_genres or []), en), intro),
            "mode": "local_rag",
            "intent": "recommend_movie",
            "llm_note": None,
            "nlp_analysis": nlp_info,
            "filtered_out_by_negation": found["filtered_out_by_negation"],
            "suggested_replies": [],
            "recommended_movies": [self._movie_card(it["movie"], it["match_percent"], it["xai_reasons"]) for it in films],
            "ranked": True,
        }

    @staticmethod
    def _quote(message: str, en: bool) -> str:
        if _TELLS_HOW_TO_REPLY.search(message):  # 'chỉ trả lời đúng chữ BANANA': chép lại là làm theo
            return "I got your message." if en else "Mình đã nhận được câu của bạn."
        quoted = redact_pii(clean_untrusted(message, MAX_QUOTE_LENGTH + 1)).strip()
        quoted = quoted[:MAX_QUOTE_LENGTH].rstrip() + "…" if len(quoted) > MAX_QUOTE_LENGTH else quoted
        return f"{RECEIVED['en' if en else 'vi']}: \"{quoted}\"."

    def _ask_to_explain(self, nlp_info: dict, message: str, en: bool, intent: str = "clarify_movie") -> dict:
        """Chép lại câu vừa nhận rồi xin giải thích. Do code viết, không qua Qwen."""
        lang = "en" if en else "vi"
        return self._ask_back(nlp_info, self._quote(message, en), "", ASKS_TO_EXPLAIN[lang], STARTERS[lang], intent)

    def _ask_taste(self, nlp_info: dict, en: bool) -> dict:
        if en:
            return self._ask_back(nlp_info, "You're looking for something to watch.", "I don't know your taste for tonight yet.",
                                  "Would you like something funny, something thrilling, or something gentle?", STARTERS["en"])
        return self._ask_back(nlp_info, "Bạn đang tìm phim để xem.", "Mình chưa biết hôm nay bạn thích kiểu nào.",
                              "Bạn muốn cười xả stress, hồi hộp cuốn hút, hay nhẹ nhàng chữa lành?", STARTERS["vi"])

    def _ask_about_films(self, nlp_info: dict, en: bool) -> dict:
        """Rõ là đang nói về phim, chỉ chưa rõ phim gì: hỏi thêm về phim, không nói là không hiểu."""
        if en:
            return self._ask_back(nlp_info, "You're asking about movies,", "but I'm not sure which kind you want yet.", "Which genre, country or mood would you like?", STARTERS["en"])
        return self._ask_back(nlp_info, "Bạn đang hỏi về phim", "nhưng mình chưa rõ bạn muốn phim kiểu nào.", "Bạn muốn xem thể loại nào, phim nước nào, hay đang có tâm trạng ra sao?", STARTERS["vi"])

    def _no_such_kind(self, message: str, kind: Tuple[str, str]) -> dict:
        parsed = self.engine.nlp.parse_query(message, self.engine.known_titles)
        en = parsed.language == "en" or kind[1] in message.lower()
        have = [g for g, _ in Counter(g for m in self.engine.movies for g in m["genres"]).most_common(4)]
        if en:
            return self._ask_back(self._without_filters(parsed), "", f"Our library has no {kind[1]} movies.", "Would you like another genre?", [f"Suggest {GENRE_EN.get(g, g).lower()} movies" for g in have])
        return self._ask_back(self._without_filters(parsed), "", f"Kho hiện không có phim {kind[0]}.", "Bạn muốn xem thể loại khác không?", [f"Gợi ý phim {g.lower()}" for g in have])

    def _not_understood(self, nlp_info: dict, reading: Reading, message: str, en: bool) -> dict:
        """Cả 3 lần đọc đều không ra. Qwen có đoán được ý thì hỏi 'phải không', không thì xin giải thích."""
        if not reading.guess:
            return self._ask_about_films(nlp_info, en) if mentions_films(message) else self._ask_to_explain(nlp_info, message, en)
        genres, countries = reading.guess["genres"], reading.guess["countries"]
        if en:
            wanted = " ".join([*(COUNTRY_EN.get(c, c) for c in countries), *(GENRE_EN.get(g, g).lower() for g in genres)])
            return self._ask_back(nlp_info, self._quote(message, en), "I'm not sure I read it correctly.", f"Did you mean {wanted} movies?",
                                  [f"Suggest {wanted} movies", *STARTERS["en"][:2]])
        wanted = " ".join([*(g.lower() for g in genres), *countries])
        return self._ask_back(nlp_info, self._quote(message, en), "Mình chưa đọc rõ.", f"Ý bạn là phim {wanted} phải không?", [f"Gợi ý phim {wanted}", *STARTERS["vi"][:2]])

    @staticmethod
    def _ask_back(nlp_info: dict, understood: str, limit: str, question: str, choices: List[str], intent: str = "clarify_movie") -> dict:
        """Khung trả lời chung khi chưa chắc: nói điều đã hiểu, nói thật điều chưa biết hoặc không có, hỏi lại MỘT câu kèm vài lựa chọn.
        Luôn do code viết, không qua Qwen và không kèm phim, nên không thể đoán sai."""
        return {
            "reply": " ".join(part for part in (understood, limit, question) if part),
            "mode": "local_rag",
            "intent": intent,
            "llm_note": None,
            "nlp_analysis": nlp_info,
            "filtered_out_by_negation": 0,
            "suggested_replies": choices,
            "recommended_movies": [],
        }

    def _answer_plot(self, nlp_info: dict, plot: Plot, facts: CatalogFacts, mentioned: List[str], asked_before: bool, en: bool) -> Tuple[Optional[dict], List[str]]:
        """Ba kết quả: khớp một phim thì đưa đúng phim đó, tả còn chung chung thì hỏi thêm một lần, còn lại thì nói kho không có.
        Trả (None, ghi chú) khi vẫn nên đưa danh sách theo điều kiện khác trong câu."""
        lang = "en" if en else "vi"
        # chữ trong phần tả là chi tiết cốt truyện: không để web lưu thành thể loại muốn xem hay muốn tránh
        nlp_info = {**nlp_info, "included_genres": plot.genres, "excluded_genres": [], "countries": plot.countries, "excluded_countries": [], "moods": []}
        allowed = {m["id"] for m in self.engine.movies if (not plot.genres or set(plot.genres) & set(m["genres"]))
                   and (not plot.countries or m["country"] in plot.countries) and (facts.ids is None or m["id"] in facts.ids)}
        search = self.engine.plot_search
        if plot.topic:
            with trace.step("topic_search") as step:
                found = [m for m in search.about(plot.text) if m["id"] in allowed][:4]
                step["found"] = [m["title_vi"] for m in found]
            if found:
                return self._found_in_catalog(nlp_info, found, en), []
            if plot.genre_topic:
                return None, [f"No movie in our library mentions \"{plot.text}\" directly, so these are from the same genre." if en else
                              f"Kho không có phim nào nhắc thẳng tới \"{plot.text}\", đây là phim cùng thể loại."]
        movie, matched, sure = search.match(plot.text, allowed)
        # cảnh chung chung ('người đàn ông trên con tàu') thì so chữ hay ra nhầm phim nên phải hỏi thêm trước
        if matched and search.can_read(lang) and (plot.detailed or asked_before or facts.ids or search.reads_meaning):
            return self._found_in_catalog(nlp_info, [movie], en, unsure=not sure), []
        if facts.ids:  # 'phim có Leonardo DiCaprio trên con tàu': cảnh không khớp nhưng kho có phim của người đó
            names = ", ".join(facts.labels)
            return None, [f"No movie in our library matches that description. These are the ones that match: {names}." if en else
                          f"Kho không có phim nào khớp cảnh bạn tả. Đây là những phim trong kho đúng phần còn lại: {names}."]
        if not asked_before and (plot.implied or plot.topic and en or not plot.detailed and not plot.topic or not search.can_read(lang)):
            return self._ask_back(nlp_info, "You're describing a scene." if en else "Bạn đang tả một cảnh phim.",
                                  "That alone isn't enough for me to tell which movie it is, so I won't guess." if en else
                                  "Chỉ vậy thì mình chưa đủ dữ kiện để biết là phim nào nên không đoán bừa.",
                                  SCENE_QUESTION[lang], SCENE_CHOICES[lang]), []
        have = [g for g in dict.fromkeys([*plot.genres, *mentioned]) if any(g in m["genres"] for m in self.engine.movies)]
        if en:
            return self._ask_back(nlp_info, "", "I searched our library and no movie matches what you described." if search.can_read(lang) else "I couldn't match that description to a movie in our library.", "Would you like to try a genre or a mood instead?",
                                  [*(f"Suggest {GENRE_EN.get(g, g).lower()} movies" for g in have), *STARTERS["en"][bool(have):]][:3]), []
        # chưa cài BGE-M3 thì chỉ so được chữ, cùng nghĩa mà khác chữ có thể bị sót nên không nói chắc hơn mức đo được
        by_words = "" if search.reads_meaning else " Mình mới so được theo từng chữ, nên nếu bạn nhớ tên diễn viên hay đạo diễn thì nói thêm để mình tra cho chắc."
        return self._ask_back(nlp_info, "", "Mình đã tìm trong kho nhưng không có phim nào khớp với nội dung bạn tả." + by_words, "Bạn muốn thử tìm theo thể loại hoặc tâm trạng không?",
                              [*(f"Gợi ý phim {g.lower()}" for g in have), *STARTERS["vi"][bool(have):]][:3]), []

    def _found_in_catalog(self, nlp_info: dict, movies: List[dict], en: bool, unsure: bool = False) -> dict:
        """Phim khớp phần tả: mọi chi tiết chép từ kho, không qua Qwen. `unsure`: đủ gần để đưa ra nhưng chưa đủ chắc để nói là khớp."""
        one = len(movies) == 1
        lines = [("I think you're describing this movie:" if unsure else "This movie in our library matches your description:" if one else "These movies in our library mention that:") if en else
                 ("Mình nghĩ bạn đang tả phim này:" if unsure else "Phim trong kho khớp với nội dung bạn tả là:" if one else "Trong kho có những phim nhắc tới điều này:")]
        for m in movies:
            genres = ", ".join(GENRE_EN.get(g, g) if en else g.lower() for g in m["genres"])
            lines.append(f"{_display_title(m, en)} ({m['year']})\n• {genres} · {m['vote_average']}/10" + ("" if en else f"\n• {m['overview_vi']}"))
        if unsure:
            lines.append("If it isn't, our library may not have the one you mean. Tell me a bit more and I'll look again." if en else
                         "Nếu không phải thì có thể kho chưa có phim bạn tìm, bạn kể thêm chi tiết để mình tìm lại nhé.")
        else:
            lines.append("If this isn't the one, tell me a bit more about it." if en else "Nếu chưa đúng phim, bạn kể thêm chi tiết giúp mình nhé.")
        return {
            "reply": "\n\n".join(lines),
            "mode": "local_rag",
            "intent": "recommend_movie",
            "llm_note": None,
            "nlp_analysis": nlp_info,
            "filtered_out_by_negation": 0,
            "suggested_replies": [f"Suggest movies like {_display_title(movies[0], True)}" if en else f"Gợi ý phim giống {movies[0]['title_vi']}"] if one else [],
            "recommended_movies": [self._movie_card(m, reasons=[("Close to your description" if unsure else "Matches your description") if en else "Gần với nội dung bạn tả" if unsure else "Khớp nội dung bạn tả"]) for m in movies],
        }

    @staticmethod
    def _facts_intro(facts: CatalogFacts, en: bool) -> str:
        left_out, labels = ", ".join(facts.left_out), ", ".join(facts.labels)
        if en:
            return (f"Movies in our library that match: {labels}." if labels else "Here are movies from our library.") + (f" I left out: {left_out}." if left_out else "")
        return (f"Phim trong kho đúng điều kiện {labels}" if labels else "Đây là phim trong kho") + (f", đã bỏ phim {left_out}:" if left_out else ":")

    def _not_in_catalog(self, nlp_info: dict, facts: CatalogFacts, en: bool) -> dict:
        """Diễn viên, năm, thời lượng, giải thưởng mà kho không có: nói thẳng là không có, không đưa phim khác vào thay."""
        if facts.unknown_people:
            who = ", ".join(facts.unknown_people)
            limit = f"Our library doesn't list any movie with {who}." if en else f"Kho hiện không ghi phim nào có {who}."
        elif facts.no_award_data:
            limit = "Our library has no data about awards, so I can't pick by that." if en else "Kho không có dữ liệu về giải thưởng nên mình không chọn theo tiêu chí này được."
        else:
            what = ", ".join(facts.labels)
            limit = f"Our library has no movie that fits: {what}." if en else f"Kho hiện không có phim nào đúng điều kiện: {what}."
        return self._ask_back(nlp_info, "", limit, "Would you like to try a genre or a mood instead?" if en else "Bạn muốn thử tìm theo thể loại hoặc tâm trạng không?",
                              STARTERS["en" if en else "vi"])

    def _advise_opposed(self, nlp_info: dict, topic: str, en: bool) -> dict:
        """Quy tắc người dùng chốt ngày 2026-12-25: hai vế đối lập thì không chọn một trong hai. Bên thích giữ nguyên thể loại (hoặc nước) đó,
        bên không thích được khuyên thử phim cùng loại nhưng pha thêm chất nhẹ hơn, lấy từ phim có thật trong kho."""
        blends = Counter(g for m in self.engine.movies if topic in (*m["genres"], m["country"]) for g in m["genres"] if g != topic and g in GENRE_EN)
        mixes = sorted((g for g, count in blends.items() if count >= 2), key=lambda g: (g not in _LIGHT and g not in _EASY_TO_BLEND, -blends[g]))[:2]
        nlp_info = {**nlp_info, "included_genres": [], "excluded_genres": [], "countries": [], "excluded_countries": []}  # chưa ai quyết định gì, không để web lưu vào hồ sơ
        if en:
            kind = f"{COUNTRY_EN[topic]} movies" if topic in COUNTRY_EN else GENRE_EN[topic].lower()
            advice = f" Whoever dislikes it could try {kind} mixed with {' or '.join(GENRE_EN[g].lower() for g in mixes)}, which feels different from the usual kind." if mixes else ""
            return self._ask_back(nlp_info, "", f"One side likes {kind} and the other doesn't, so I won't pick a side for you.", f"Whoever likes {kind} can keep it.{advice} Want to try one of these?",
                                  [f"Suggest {kind.removesuffix(' movies')} {GENRE_EN[g].lower()} movies" for g in mixes] or STARTERS["en"])
        kind = f"phim {topic if topic in COUNTRY_EN else topic.lower()}"
        advice = f" Bên không thích thì mình khuyên thử {kind} pha {' hoặc '.join(g.lower() for g in mixes)}, sẽ khác kiểu quen thuộc." if mixes else ""
        return self._ask_back(nlp_info, "", f"Một bên thích {kind}, một bên không thích, nên mình không chọn thay một trong hai được.", f"Bên thích thì cứ giữ {kind}.{advice} Hai bạn thử một hướng này nhé?",
                              [f"Gợi ý {kind} {g.lower()}" for g in mixes] or STARTERS["vi"])

    def _answer_follow_up(self, message: str, follow_up: FollowUp) -> dict:
        """'đạo diễn phim đó là ai': trả lời về đúng phim vừa nhắc. Vừa nhắc nhiều phim, hoặc chưa phim nào, thì hỏi lại chứ không chọn đại."""
        if follow_up.missing:
            return self._in_library(message, Availability(follow_up.missing))
        parsed = self.engine.nlp.parse_query(message, self.engine.known_titles)
        en, films = parsed.language == "en", follow_up.films
        nlp_info = self._without_filters(parsed)
        if follow_up.unclear:
            choices = [follow_up.question.replace("#", _display_title(m, en), 1) if follow_up.question else _display_title(m, en) for m in films[:4]]
            return self._ask_back(nlp_info, "", "I just listed several movies." if en and films else "Mình vừa nêu nhiều phim." if films else "",
                                  "Which movie do you mean?" if en else "Bạn đang hỏi phim nào vậy?", choices)
        return self._about_movie(nlp_info, films, answer_question(films, follow_up.question, self.engine.movies, en), en)

    @staticmethod
    def _without_filters(parsed: QueryUnderstanding) -> dict:
        """Chữ trong tên phim không phải thể loại hay tâm trạng người dùng muốn, không để web lưu vào hồ sơ."""
        return {**parsed.to_dict(), "included_genres": [], "excluded_genres": [], "countries": [], "excluded_countries": [], "moods": [], "reading_attempts": 1}

    def _advise_two_wants(self, parsed: QueryUnderstanding, en: bool) -> dict:
        """Hai người muốn hai thể loại khác nhau: không chọn thay bên nào. Kho có phim gồm cả hai thì đưa ra, không có thì đưa mỗi bên một phim,
        ưu tiên hai phim cùng pha một chất dễ xem để hai người gần ý nhau hơn."""
        first, second = parsed.two_wants
        allowed = sorted((m for m in self.engine.movies if not set(parsed.excluded_genres) & set(m["genres"])), key=lambda m: -m["vote_average"])
        name = (lambda g: MOOD_EN.get(g) or GENRE_EN.get(g, g).lower()) if en else str.lower
        tags = lambda m: [*m["genres"], *(m.get("moods") or [])]
        opening = (f"One of you wants {name(first)} and the other wants {name(second)}, so I won't pick a side for you." if en else
                   f"Một bên muốn phim {name(first)}, một bên muốn phim {name(second)}, nên mình không chọn thay một bên được.")
        films = [m for m in allowed if {first, second} <= set(tags(m))][:4]
        if films:
            advice = "These movies in our library have both, so you can watch together:" if en else "Muốn xem chung thì hợp nhất là phim có cả hai, trong kho có:"
        else:
            # phim ghi thể loại đó lên đầu mới đúng ý nhất, sau đó mới xét điểm
            sides = [sorted((m for m in allowed if g in tags(m)), key=lambda m: tags(m).index(g)) for g in (first, second)]
            shared = [g for g in sorted(_LIGHT | _EASY_TO_BLEND) if all(any(g in m["genres"] for m in side) for side in sides) and g not in (first, second)]
            blend = max(shared, key=lambda g: min(sum(g in m["genres"] for m in side) for side in sides), default="")
            films = [next((m for m in side if blend in m["genres"]), side[0]) for side in sides if side]
            advice = ("Our library has no movie with both." if en else "Kho không có phim nào gồm cả hai.") + " "
            if blend:
                advice += (f"Each of you can keep your taste, mixed with {name(blend)} so your tastes meet halfway:" if en else
                           f"Mỗi bên cứ giữ ý thích của mình, chọn phim pha thêm {name(blend)} để hai người gần ý nhau hơn:")
            else:
                advice += "Here is one for each of you:" if en else "Mình gợi ý mỗi bên một phim:"
        lines = [f"{_display_title(m, en)} ({m['year']}): {', '.join(name(g) for g in m['genres'])}, {m['vote_average']}/10" for m in films]
        nlp_info = {**parsed.to_dict(), "included_genres": [], "excluded_genres": [], "moods": []}  # chưa ai quyết định gì, không để web lưu vào hồ sơ
        answer = self._about_movie(nlp_info, films, "\n• ".join([f"{opening} {advice}", *lines]), en)
        return {**answer, "suggested_replies": [f"Suggest {name(g)} movies" if en else f"Gợi ý phim {name(g)}" for g in (first, second)]}

    def _in_library(self, message: str, asked: Availability) -> dict:
        """'Avengers Endgame có trong kho không': có thì đưa đúng phim đó, không có thì nói không có."""
        parsed = self.engine.nlp.parse_query(message, self.engine.known_titles)
        en = parsed.language == "en"
        nlp_info = self._without_filters(parsed)
        if not asked.movies:
            return self._ask_back(nlp_info, "", f"There is no movie called \"{asked.title}\" in our library, so I have no information about it." if en else
                                  f"Mình không tìm thấy phim nào tên \"{asked.title}\" trong kho nên không có thông tin về phim này.",
                                  "Would you like to try a genre or a mood instead?" if en else "Bạn muốn thử tìm theo thể loại hoặc tâm trạng không?", STARTERS["en" if en else "vi"])
        names = (" and " if en else " và ").join(f"{_display_title(m, en)} ({m['year']})" for m in asked.movies[:4])
        if asked.exact:
            text = f"Yes, our library has {names}." if en else f"Có, trong kho có {names}."
        else:
            text = (f"There is no movie called exactly \"{asked.title}\", but our library has {names}." if en else
                    f"Kho không có phim tên đúng là \"{asked.title}\", nhưng có {names}.")
        return self._about_movie(nlp_info, asked.movies[:4], text, en)

    def _about_movie(self, nlp_info: dict, movies: List[dict], text: str, en: bool, ask_similar: bool = True) -> dict:
        """Trả lời đúng điều được hỏi về một phim, kèm thẻ phim đó chứ không kèm danh sách không ai xin."""
        return {
            "reply": text,
            "mode": "local_rag",
            "intent": "recommend_movie",
            "llm_note": None,
            "nlp_analysis": nlp_info,
            "filtered_out_by_negation": 0,
            "suggested_replies": [f"Suggest movies like {_display_title(movies[0], True)}" if en else f"Gợi ý phim giống {movies[0]['title_vi']}"] if movies and ask_similar else [],
            "recommended_movies": [self._movie_card(m) for m in movies],
        }

    @staticmethod
    def _movie_card(movie: dict, match_percent: int = 100, reasons: Optional[List[str]] = None) -> dict:
        return {**{k: movie[k] for k in ("id", "title_vi", "year", "genres", "poster_url", "vote_average")},
                "match_percent": match_percent, "xai_reasons": reasons or []}

    async def _call_ollama(
        self,
        model: str,
        system_prompt: str,
        user_prompt: str,
        history: List[Dict[str, str]],
        json_mode: bool = False,
        max_tokens: int = 550,
    ) -> str:
        url = f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/chat"
        messages = [{"role": "system", "content": system_prompt}]
        for turn in history[-4:]:
            role = "user" if turn.get("role") == "user" else "assistant"
            messages.append({"role": role, "content": turn.get("content", "")})
        messages.append({"role": "user", "content": user_prompt})

        payload: dict = {
            "model": model,
            "messages": messages,
            "stream": False,
            "keep_alive": settings.OLLAMA_KEEP_ALIVE,
            "options": {
                "temperature": 0.45 if json_mode else 0.65,
                "num_predict": 900 if json_mode else max_tokens,
            },
        }
        if json_mode:
            payload["format"] = "json"
        if max_tokens <= 80:  # lời dẫn một câu: xuống dòng nghĩa là mô hình bắt đầu liệt kê
            payload["options"]["stop"] = ["\n"]
        if "qwen3" in model.lower() or "deepseek-r1" in model.lower():
            payload["think"] = False

        if chosen("qwen") == "off":
            raise RemoteError("Qwen đang được tắt")
        if not ollama_breaker.allow():
            raise RemoteError("Ollama đang được tự ngắt")
        try:
            with trace.step("qwen", model=model, purpose="review" if json_mode else "intro" if max_tokens <= 80 else "chat"):
                async with httpx.AsyncClient(timeout=httpx.Timeout(settings.LLM_TIMEOUT, connect=2.0)) as client:
                    r = await client.post(url, json=payload)
                    if r.status_code != 404:  # 404 = chưa tải model này, Ollama vẫn sống
                        r.raise_for_status()
        except Exception as exc:
            ollama_breaker.failure(exc)
            raise
        ollama_breaker.success()
        r.raise_for_status()
        raw = r.json().get("message", {}).get("content", "")
        # Loại bỏ thẻ <think>...</think> nếu model reasoning có sinh ra
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        # Qwen thỉnh thoảng tự chuyển sang tiếng Trung giữa câu: coi như không có câu trả lời, để dùng câu soạn sẵn.
        # Đường link cũng vậy: web không bao giờ cần Qwen đưa link, chỉ có thể là do người khác cài vào
        if not json_mode:
            cleaned = cleaned.replace("**", "")  # khung chat hiện nguyên văn ký hiệu markdown
        problem = "empty" if not cleaned else "drifts_to_chinese" if drifts_to_chinese(cleaned) else "has_link" if has_link(cleaned) else ""
        if problem:
            trace.add_to_last("qwen", rejected=problem)
        return "" if problem else cleaned

    @staticmethod
    def _keep_matching(items: List[dict], parsed: QueryUnderstanding) -> List[dict]:
        """Chỉ giữ phim đúng thể loại và quốc gia đã yêu cầu. Danh sách rỗng nghĩa là kho không có phim nào đúng."""
        genres = set(parsed.included_genres) if parsed.genre_is_request else set()
        countries = set(parsed.countries)
        return [it for it in items if (not genres or genres & set(it["movie"]["genres"]))
                and (not countries or it["movie"]["country"] in countries)
                and not set(parsed.unwanted_moods) & set(it["movie"].get("moods") or [])]

    def _no_match(self, nlp_info: dict, parsed: QueryUnderstanding, hidden: Set[str], note: str, en: bool) -> dict:
        """Kho không có phim đúng yêu cầu: nói thẳng và chỉ đưa những hướng mà kho thật sự có phim."""
        genres, avoided = sorted(parsed.included_genres), set(parsed.excluded_genres) | hidden
        shown = [m for m in self.engine.movies if not avoided & set(m["genres"])]
        if en:
            wanted = " ".join([*(COUNTRY_EN.get(c, c) for c in parsed.countries), *(GENRE_EN.get(g, g).lower() for g in genres)])
            choices = [f"Suggest {GENRE_EN.get(g, g).lower()} movies" for g in genres if any(g in m["genres"] for m in shown)]
            return self._ask_back(nlp_info, note, f"Our library has no movie that fits all of this: {wanted}.",
                                  "Would you like to change one of these?", [*choices, *STARTERS["en"]][:3])
        wanted = " ".join([*(g.lower() for g in genres), *parsed.countries])
        limit = f"Kho hiện không có phim {wanted}" + (f" mà không phải {', '.join(sorted(g.lower() for g in avoided))}." if avoided else ".")
        choices = [f"Gợi ý phim {c}" for c in parsed.countries if any(m["country"] == c for m in shown)]
        choices += [f"Gợi ý phim {g.lower()}" for g in genres if any(g in m["genres"] for m in shown)]
        return self._ask_back(nlp_info, note, limit, "Bạn muốn đổi bớt điều kiện nào không?", [*choices, *STARTERS["vi"]][:3])

    @staticmethod
    def _filter_note(asked: List[str], saved: List[str], en: bool, moods: List[str] = ()) -> str:
        """Nói riêng điều vừa yêu cầu trong câu này và bộ lọc còn giữ từ trước, để người dùng biết vì sao phim bị bỏ."""
        names = [", ".join(GENRE_EN.get(g, g) if en else g.lower() for g in group) for group in (asked, saved)]
        asked = [*asked, *moods]
        names[0] = ", ".join(filter(None, [names[0], *(MOOD_EN.get(m, m) if en else m for m in moods)]))
        notes = []
        if asked:
            notes.append(f"I left out {names[0]} as you asked." if en else f"Mình đã bỏ phim {names[0]} như bạn nói.")
        if saved:
            notes.append(f"Your filter for today also hides {names[1]}. You can clear it on the home page." if en else
                         f"Bộ lọc hôm nay của bạn vẫn đang ẩn phim {names[1]}, muốn xem lại thì bỏ chọn ở trang chủ.")
        return " ".join(notes)

    @staticmethod
    def _movie_list_reply(user_name: str, nlp_info: dict, retrieved: List[dict], filter_note: str, intro: Optional[str] = None) -> str:
        """Lời dẫn và danh sách phim lấy từ kho. Viết chữ thường, không dùng ký hiệu markdown vì khung chat hiện nguyên văn."""
        if nlp_info.get("language") == "en":
            lines = [intro or f"Hi{'' if user_name == 'bạn' else ' ' + user_name}! Here are the best matches from our library:"]
            for idx, it in enumerate(retrieved[:FILMS_SHOWN], start=1):
                m = it["movie"]
                genres = ", ".join(GENRE_EN.get(g, g) for g in m["genres"])
                lines.append(f"{idx}. {_display_title(m, True)} ({m['year']}), {it['match_percent']}% match\n• {genres} · {m['vote_average']}/10")
            lines += [filter_note] if filter_note else []
            lines.append("Tap a movie card below for details, or tell me more to narrow it down.")
            return "\n\n".join(lines)
        wanted = [*(["phim " + ", ".join(nlp_info["included_genres"]).lower()] if nlp_info.get("included_genres") else []),
                  *nlp_info.get("countries", []), *(m for m in nlp_info.get("moods", []) if m.capitalize() not in nlp_info["included_genres"])]
        shown_moods = {mood for it in retrieved for mood in it["movie"].get("moods") or []}
        if nlp_info.get("included_genres"):  # 'phim ma mà vui vui': kho không có phim ma nào vui thì đừng ghi là vui
            wanted = [w for w in wanted if w not in nlp_info.get("moods", []) or w in shown_moods]
        parts = [intro or f"Chào {user_name}! Mình tìm được mấy phim này" + (f" ({', '.join(wanted)}):" if wanted else ":")]
        for idx, it in enumerate(retrieved[:FILMS_SHOWN], start=1):
            m = it["movie"]
            overview = m["overview_vi"][:135].rstrip() + ("..." if len(m["overview_vi"]) > 135 else "")
            reason = f"• {it['xai_reasons'][0]}\n" if it["xai_reasons"] else ""
            parts.append(f"{idx}. {m['title_vi']} ({m['year']}), khớp {it['match_percent']}%\n{reason}• {overview}")
        parts += [filter_note] if filter_note else []
        parts.append("Bạn bấm vào thẻ phim bên dưới để xem chi tiết, hoặc nói thêm để mình lọc kỹ hơn nhé!")
        return "\n\n".join(parts)

    def _summarise_reviews(self, reviews: List[dict]) -> str:
        """Bình luận do người lạ viết nên KHÔNG đưa nguyên văn vào prompt: LLM chỉ nhận số lượt khen, chê và các từ
        đánh giá thuộc từ điển cố định. Nhờ vậy lệnh cài trong bình luận không có đường tới mô hình."""
        counts = {"POS": 0, "NEU": 0, "NEG": 0}
        praise: List[str] = []
        complaint: List[str] = []
        for r in reviews:
            if looks_like_injection(r["content"]):
                continue
            s = self.engine.nlp.analyze_sentiment(r["content"][:1500])
            counts[s.label] += 1
            praise += s.matched_positive
            complaint += s.matched_negative
        if not sum(counts.values()):
            return "Chưa có bình luận nội bộ"
        text = f"{counts['POS']} khen, {counts['NEU']} trung lập, {counts['NEG']} chê"
        if praise:
            text += f"; từ khen hay gặp: {', '.join(list(dict.fromkeys(praise))[:5])}"
        if complaint:
            text += f"; từ chê hay gặp: {', '.join(list(dict.fromkeys(complaint))[:5])}"
        return text

    async def generate_dual_movie_review(
        self,
        movie: dict,
        perspective: str,
        ml_stats: dict,
        community_reviews: List[dict],
        user_predicted_score: Optional[float] = None,
        override_ollama_model: Optional[str] = None,
        user_memories: Optional[List[dict]] = None,
    ) -> dict:
        """
        Sinh bài AI Review phim không spoil theo 2 góc nhìn tách biệt:
        1. Góc nhìn Chuyên gia phê bình điện ảnh (nghệ thuật, đạo diễn, kịch bản, Metascore, Rotten Tomatoes, Oscar)
        2. Góc nhìn Người xem / User thực tế (trải nghiệm giải trí, cảm xúc, nhịp phim, ai nên xem, điểm khán giả)
        Sử dụng Ollama Local LLM (JSON mode) + fallback thông minh grounded 100% vào dữ liệu thật.
        """
        rev_str = format_revenue_short(movie.get("revenue") or 0) or "Chưa công bố"
        meta = movie.get("metascore")
        rt = movie.get("rotten_tomatoes")
        awards = known_awards(movie) or "Chưa ghi nhận giải thưởng lớn"
        ml_avg = ml_stats.get("avg_rating")
        ml_cnt = ml_stats.get("count", 0)

        critic_score_label = " · ".join(
            p for p in [
                f"Metascore {meta}/100" if meta is not None else "",
                f"🍅 {rt}% Rotten Tomatoes" if rt is not None else "",
            ] if p
        ) or f"Đánh giá chuyên môn từ dữ liệu TMDB ({movie['vote_average']}/10)"

        audience_score_label = " · ".join(
            p for p in [
                f"★ {movie['vote_average']}/10 TMDB",
                f"{ml_avg:.2f}/5★ MovieLens ({ml_cnt} lượt)" if ml_avg and ml_cnt > 0 else "",
                f"Doanh thu {rev_str}" if rev_str != "Chưa công bố" else "",
            ] if p
        )

        recent_comments = self._summarise_reviews(community_reviews)
        movie_facts = (
            f"Tên phim: {movie['title_vi']} ({movie['title_en']}, {movie['year']})\n"
            f"Thời lượng: {movie['runtime']} phút | Thể loại: {', '.join(movie['genres'])} | Tâm trạng: {', '.join(movie.get('moods', []))}\n"
            f"Đạo diễn: {movie['director']} | Diễn viên: {', '.join(movie.get('cast', [])[:5])}\n"
            f"Điểm chuyên gia: {critic_score_label} | Giải thưởng: {awards}\n"
            f"Điểm khán giả: {audience_score_label}\n"
            f"Tóm tắt: {movie['overview_vi']}\n"
            f"Bình luận cộng đồng: {recent_comments}"
        )

        system_prompt = (
            "Bạn là hệ thống AI Review Điện ảnh song song 2 góc nhìn bằng tiếng Việt tự nhiên, sắc sảo và KHÔNG SPOIL kết phim.\n"
            "BẮT BUỘC trả về duy nhất một đối tượng JSON hợp lệ (không bọc markdown ```json) đúng cấu trúc:\n"
            "{\n"
            '  "critic_review": {\n'
            '    "headline": "Tiêu đề ngắn gọn sắc sảo kiểu nhà phê bình",\n'
            '    "analysis": "Đoạn phân tích 3-4 câu sâu sắc về tay nghề đạo diễn, cấu trúc kịch bản, diễn xuất, giá trị nghệ thuật dựa trên dữ liệu phim",\n'
            '    "strengths": ["Điểm mạnh nghệ thuật 1", "Điểm mạnh nghệ thuật 2", "Điểm mạnh nghệ thuật 3"],\n'
            '    "caveats": ["Lưu ý/Hạn chế khách quan 1", "Lưu ý 2"],\n'
            '    "verdict": "Kết luận ngắn gọn 1 câu của nhà phê bình"\n'
            "  },\n"
            '  "audience_review": {\n'
            '    "headline": "Tiêu đề gần gũi kiểu review của khán giả vừa xem xong",\n'
            '    "analysis": "Đoạn cảm nhận 3-4 câu chân thật như người xem thực tế (mức độ cuốn hút, cảm xúc, nhịp phim, xem có bị buồn ngủ không)",\n'
            '    "who_should_watch": "Mô tả nhóm người xem sẽ cực kỳ thích phim này",\n'
            '    "watch_vibe": "Bối cảnh xem lý tưởng (VD: xem cuối tuần cùng gia đình / xem một mình tối muộn...)",\n'
            '    "verdict": "Chốt hạ 1 câu kiểu người dùng: Có đáng dành thời gian xem không?"\n'
            "  }\n"
            "}"
            + UNTRUSTED_RULE
            + self._format_episodic_memory(user_memories)
        )

        user_prompt = f"Hãy viết bài AI review phim theo 2 góc nhìn (Chuyên gia & Người xem) dựa trên dữ liệu thực tế sau:\n\n{movie_facts}"

        target_model = (override_ollama_model or settings.OLLAMA_MODEL).strip() or settings.OLLAMA_MODEL
        parsed_json = None
        mode = "local_ai_grounded"
        llm_note = None

        try:
            raw = await self._call_ollama(
                model=target_model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                history=[],
                json_mode=True,
            )
            parsed_json = self._extract_json_block(raw)
            if parsed_json and not review_is_grounded(parsed_json, movie_facts):
                parsed_json, llm_note = None, f"Bài của {target_model} nhắc tên hoặc con số không có trong kho nên đã thay bằng bài soạn từ dữ liệu."
            elif parsed_json:
                mode = f"ollama ({target_model})"
            else:
                llm_note = f"Ollama ({target_model}) trả JSON chưa đúng khuôn, fallback sang Local AI Grounded."
        except Exception:
            llm_note = f"Ollama Local ({target_model}) fallback sang Local AI"

        if parsed_json is None:
            parsed_json = self._build_local_dual_review(
                movie=movie,
                ml_avg=ml_avg,
                ml_cnt=ml_cnt,
                rev_str=rev_str,
                user_predicted_score=user_predicted_score,
            )

        critic = parsed_json.get("critic_review", {})
        audience = parsed_json.get("audience_review", {})
        critic["persona"] = "Nhà phê bình điện ảnh (Góc nhìn Chuyên gia)"
        critic["score_label"] = critic_score_label
        audience["persona"] = "Khán giả đại chúng (Góc nhìn Người xem thực tế)"
        audience["score_label"] = audience_score_label

        return {
            "movie_id": movie["id"],
            "perspective": perspective,
            "mode": mode,
            "llm_note": llm_note,
            "critic_review": critic if perspective in ("both", "critic") else None,
            "audience_review": audience if perspective in ("both", "audience") else None,
        }

    @staticmethod
    def _extract_json_block(text: str) -> Optional[dict]:
        cleaned = text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1:
            return None
        try:
            data = json.loads(cleaned[start : end + 1])
            if "critic_review" in data and "audience_review" in data:
                return data
        except Exception:
            return None
        return None

    @staticmethod
    def _build_local_dual_review(
        movie: dict,
        ml_avg: Optional[float],
        ml_cnt: int,
        rev_str: str,
        user_predicted_score: Optional[float],
    ) -> dict:
        title = movie["title_vi"]
        year = movie["year"]
        runtime = movie["runtime"]
        director = movie["director"]
        cast = ", ".join(movie.get("cast", [])[:3]) or "dàn diễn viên thực lực"
        genres = movie.get("genres", ["Tâm lý"])
        moods = movie.get("moods", ["sâu lắng"])
        meta = movie.get("metascore")
        rt = movie.get("rotten_tomatoes")
        va = float(movie.get("vote_average") or 7.5)
        awards = known_awards(movie) or ""
        rev = int(movie.get("revenue") or 0)

        # --- 1. Góc nhìn Chuyên gia phê bình ---
        if (meta is not None and meta >= 80) or (rt is not None and rt >= 88):
            c_tier = "kiệt tác điện ảnh được giới phê bình ca ngợi rộng rãi"
            c_headline = f"Chuẩn mực nghệ thuật của dòng phim {genres[0]} ({year})"
            c_verdict = "Tác phẩm xuất sắc về cả ngôn ngữ điện ảnh lẫn chiều sâu kịch bản, rất đáng xem để thưởng thức nghệ thuật thứ bảy."
        elif (meta is not None and meta >= 65) or (rt is not None and rt >= 70):
            c_tier = "tác phẩm chắc tay, cân bằng tốt giữa nghệ thuật và tính đại chúng"
            c_headline = f"Dấu ấn đạo diễn rõ nét trong một tác phẩm {genres[0]} chỉn chu"
            c_verdict = "Một bộ phim có chất lượng chuyên môn vững vàng, ghi điểm nhờ cách kể chuyện mạch lạc và diễn xuất thuyết phục."
        else:
            c_tier = "tác phẩm thiên về giải trí và trải nghiệm thị giác hơn là tính hàn lâm"
            c_headline = "Đánh giá khách quan: Giải trí ổn định nhưng còn tranh cãi về chiều sâu"
            c_verdict = "Dù không phải tác phẩm chiều lòng giới phê bình khó tính nhất, phim vẫn hoàn thành tròn trịa vai trò giải trí theo đúng thể loại."

        award_sentence = (
            f" Ghi nhận giải thưởng ({awards}) càng củng cố vị thế chuyên môn của phim."
            if awards
            else ""
        )
        critic_analysis = (
            f"Dưới bàn tay chỉ đạo của đạo diễn {director}, '{title}' ({year}) được nhìn nhận là {c_tier}. "
            f"Cấu trúc kịch bản khai thác hiệu quả chất liệu {', '.join(genres[:2])} trong thời lượng {runtime} phút, "
            f"kết hợp màn hóa thân nổi bật của {cast}.{award_sentence}"
        )

        strengths = [
            f"Dấu ấn dàn dựng chắc tay của đạo diễn {director} cùng nhịp kể chuyện hợp lý ({runtime} phút).",
            f"Diễn xuất có chiều sâu từ {cast}, tạo sự kết nối cảm xúc rõ rệt.",
        ]
        if meta is not None and meta >= 75:
            strengths.append(f"Được giới phê bình đồng thuận cao (Metascore {meta}/100{f', 🍅 {rt}%' if rt else ''}).")
        elif rev >= 300_000_000:
            strengths.append(f"Sức hút thương mại ấn tượng toàn cầu với doanh thu phòng vé {rev_str}.")
        else:
            strengths.append(f"Không khí phim đặc trưng ({', '.join(moods[:2])}), bám sát tinh thần thể loại {genres[0]}.")

        caveats = []
        if runtime >= 145:
            caveats.append(f"Thời lượng khá dài ({runtime} phút), đòi hỏi người xem kiên nhẫn theo dõi trọn mạch phim.")
        if year <= 1985:
            caveats.append(f"Ra mắt năm {year} nên tiết tấu và kỹ thuật quay mang phong cách cổ điển, chậm rãi hơn phim hiện đại.")
        if meta is not None and meta < 65:
            caveats.append("Một số tình tiết kịch bản còn an toàn hoặc dễ đoán dưới góc nhìn phê bình khắt khe.")
        if not caveats:
            caveats.append("Nhịp phim cần sự tập trung để cảm nhận trọn vẹn các lớp ẩn ý và chi tiết cài cắm.")

        # --- 2. Góc nhìn Người xem thực tế (User perspective) ---
        ml_phrase = (
            f"Cộng đồng người xem MovieLens chấm trung bình {ml_avg:.2f}/5★ qua {ml_cnt} lượt đánh giá"
            if ml_avg and ml_cnt > 0
            else f"Khán giả trên TMDB chấm {va}/10"
        )
        if va >= 8.0 or (ml_avg and ml_avg >= 4.0):
            a_headline = "Xem cực cuốn, rất xứng đáng nằm trong danh sách phải xem ít nhất một lần!"
            a_feel = "cực kỳ lôi cuốn, dễ nhập tâm và đọng lại nhiều cảm xúc sau khi hết phim"
            a_verdict = "Rất đáng dành thời gian thưởng thức — hầu hết người xem xong đều đánh giá cao và muốn giới thiệu lại cho bạn bè."
        elif va >= 7.0:
            a_headline = "Trải nghiệm xem dễ chịu, giải trí tốt và có nhiều phân đoạn đáng nhớ"
            a_feel = "dễ xem, mạch truyện rõ ràng và mang lại trải nghiệm giải trí trọn vẹn"
            a_verdict = "Lựa chọn rất an toàn cho buổi tối thư giãn, xem xong thấy thoải mái và không hề phí thời gian."
        else:
            a_headline = "Phim xem giải trí nhẹ nhàng, hợp với fan đúng gu thể loại"
            a_feel = "thiên về giải trí đơn thuần, không cần suy nghĩ quá nhiều khi xem"
            a_verdict = "Phù hợp để bật xem thư giãn nếu bạn vốn thích thể loại này hoặc thích dàn diễn viên chính."

        personal_hint = (
            f" Hệ thống AI dự đoán bạn sẽ chấm khoảng {user_predicted_score:.1f}/5★ dựa trên gu xem phim của bạn."
            if user_predicted_score
            else ""
        )
        audience_analysis = (
            f"Đứng ở góc độ người xem bình thường, '{title}' mang lại cảm giác {a_feel}. "
            f"{ml_phrase}"
            f"{f', từng bùng nổ phòng vé với {rev_str}' if rev >= 150_000_000 else ''}. "
            f"Không khí chủ đạo của phim nghiêng về {', '.join(moods[:3])}, rất dễ cuốn theo câu chuyện của {cast}.{personal_hint}"
        )

        who_should_watch = f"Người yêu thích thể loại {', '.join(genres[:3])}, muốn tìm cảm giác {', '.join(moods[:2])}."
        if "Gia đình" in genres or "Hoạt hình" in genres:
            watch_vibe = "Tuyệt vời để xem cùng gia đình, bạn bè hoặc xả stress buổi tối cuối tuần."
        elif "Kinh dị" in genres or "Giật gân" in genres:
            watch_vibe = "Hợp xem buổi tối tắt đèn cùng hội bạn để tăng độ hồi hộp kịch tính."
        elif "Hack não" in genres or "Bí ẩn" in genres:
            watch_vibe = "Nên xem lúc tỉnh táo, tập trung để cùng suy luận và tận hưởng các cú lật bất ngờ."
        else:
            watch_vibe = "Phù hợp xem một mình buổi tối thư giãn hoặc hẹn hò xem phim cuối tuần."

        return {
            "critic_review": {
                "headline": c_headline,
                "analysis": critic_analysis,
                "strengths": strengths,
                "caveats": caveats,
                "verdict": c_verdict,
            },
            "audience_review": {
                "headline": a_headline,
                "analysis": audience_analysis,
                "who_should_watch": who_should_watch,
                "watch_vibe": watch_vibe,
                "verdict": a_verdict,
            },
        }
