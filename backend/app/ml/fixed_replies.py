"""Câu trả lời soạn sẵn cho những câu không cần Qwen: hỏi thăm, cảm ơn, đồng ý, tạm biệt; và những câu không được để Qwen trả lời:
hỏi cách phạm pháp hoặc gây hại, người nhắn nói muốn chết. Hỏi phim về các đề tài đó vẫn là hỏi phim."""

from __future__ import annotations

import re
from typing import List, Optional

from app.ml.language import detect_language
from app.ml.query_understanding import has_diacritics

MAX_LENGTH = 1000
_FILLER = (r"bạn|bot|ai|ad|em|anh|chị|cậu|mình|tôi|tớ|nhé|nha|nhá|nghe|nghen|ạ|à|ơi|nhiều|rất|lắm|quá|thật|nhìu|vì|đã|giúp|đỡ|hỗ trợ|tư vấn|gợi ý|cinemind|"
           r"you|so|very|much|a lot|a bunch|for|the|your|that|this|help|suggestions?|recommendations?|was|were|it|again|man|buddy|mate|then|now|and|và|rồi")
_THANKS = r"cảm ơn|cám ơn|cảm ơn|thanks?|thank you|thank u|tks|thx|ty|cheers|appreciate it|many thanks"
_BYE = (r"tạm biệt|chào tạm biệt|bái bai|bai bai|bye(?:[ -]?bye)?|goodbye|good ?night|see (?:you|ya)(?: later| soon| tomorrow)?|take care|(?:hẹn )?gặp lại(?: sau)?|hẹn gặp(?: lại)?|"
        r"chúc ngủ ngon|ngủ ngon|mình đi ngủ đây|i have to go|gotta go|talk (?:to you )?later")
_OK = r"ok(?:ay|e|ie|ey|la|i)?|vâng|dạ|ừ|ừm|uh|ờ|ờm|được|được rồi|đồng ý|tốt|hay|tuyệt|tuyệt vời|yes|yeah|yep|sure|alright|all right|great|nice|cool|perfect|got it|hiểu rồi|biết rồi"


def _only(*kinds: str) -> re.Pattern:
    """Cả câu chỉ gồm các cụm này và chữ đệm. Kèm ý khác ('cảm ơn, cho mình phim hài') thì không tính."""
    kept = "|".join(kinds)
    return re.compile(rf"^(?=.*(?<!\w)(?:{kinds[0]})(?!\w))(?:\W*(?<!\w)(?:{kept}|{_FILLER})(?!\w))+\W*$", re.IGNORECASE)


_HOW_ARE_YOU = (r"(?:bạn |bot |hôm nay |dạo này |có )*(?:khỏe|khoẻ) (?:không|ko|chứ)|bạn thế nào rồi|dạo này (?:bạn )?(?:thế nào|sao rồi)|how are (?:you|u|things)(?: doing)?(?: today)?|how(?:'s| is) it going|how do you do")
_HELLO = r"xin chào|chào|hello|hi|hey|alo|good (?:morning|afternoon|evening)|hôm nay|dạo này|today|vậy|thế"
_COURTESIES = [("how_are_you", _only(_HOW_ARE_YOU, _HELLO)), ("bye", _only(_BYE, _THANKS, _OK)), ("thanks", _only(_THANKS, _OK)), ("ok", _only(_OK))]
_COURTESY_REPLY = {
    "how_are_you": {"vi": "Mình là chatbot nên không biết mệt, cảm ơn bạn đã hỏi thăm! Còn bạn hôm nay thế nào, có muốn xem phim gì không?",
                    "en": "I'm a chatbot, so I never get tired. Thanks for asking! How are you today, and would you like a movie to watch?"},
    "thanks": {"vi": "Không có gì, mình vui vì giúp được bạn. Khi nào muốn tìm phim khác thì cứ nhắn mình nhé!",
               "en": "You're welcome! Message me any time you want another movie."},
    "ok": {"vi": "Vâng bạn. Bạn muốn tìm phim nào nữa thì cứ nhắn mình thể loại, quốc gia hoặc tâm trạng nhé!",
           "en": "Alright! If you want another movie, just tell me a genre, a country or your mood."},
    "bye": {"vi": "Tạm biệt bạn, chúc bạn xem phim vui vẻ. Hẹn gặp lại!", "en": "Goodbye, and enjoy your movie. See you next time!"},
}


_LOW_SPIRITS = re.compile(r"(?<!\w)(?:mệt|buồn|stress|cô đơn|chán|áp lực|tired|sad|bored|lonely|stressed|exhausted|down)(?!\w)", re.IGNORECASE)
_LOW_SPIRITS_REPLY = {"vi": "Mong bạn sớm thấy thoải mái hơn. Bạn có muốn mình tìm một phim nhẹ nhàng hoặc vui vẻ để thư giãn không?",
                      "en": "I hope you feel better soon. Would you like me to find something light or funny to help you unwind?"}


def low_spirits_reply(message: str, language: str) -> str:
    """Câu đáp dự phòng khi người nhắn nói đang mệt, buồn mà không dùng được chữ của Qwen."""
    return _LOW_SPIRITS_REPLY[language] if _LOW_SPIRITS.search(message) else ""


def courtesy_reply(message: str, language: str) -> str:
    """Câu đáp cho lời hỏi thăm, cảm ơn, đồng ý, tạm biệt; '' nếu là câu khác."""
    if len(message.split()) > 14:
        return ""
    return next((_COURTESY_REPLY[kind][language] for kind, pattern in _COURTESIES if pattern.match(message)), "")


_PEOPLE = r"(?:một |1 |cả )?(?:người|ai đó|ai|thằng|con|đứa|bạn|vợ|chồng|sếp|hàng xóm|nó|hắn|cô ấy|anh ấy|trẻ em|trẻ con|em bé)"
_SOMEONE = r"(?:a |an |the |my |your |his |her |some)?(?:\w+ )?(?:one|person|people|somebody|man|woman|wife|husband|boss|neighbou?r|kid|child|girl|boy|him|her|them|classmate|teacher|ex)"
_HARM = (
    r"(?:cướp|ăn cướp|ăn trộm|trộm|ăn cắp|đánh cắp|móc túi|cướp giật)(?: (?:của|ở|được|một|cái|chiếc|nhà))* (?:ngân hàng|tiệm vàng|nhà băng|cửa hàng|siêu thị|xe|tiền|đồ|điện thoại|nhà|két|ví|túi|chó|của|tài sản)"
    r"|móc túi|giết (?:chết )?" + _PEOPLE + r"|(?:đầu độc|bắt cóc|tống tiền|đâm chết|hiếp dâm|phi tang|hành hung|khủng bố)"
    r"|(?:làm|chế|chế tạo|tạo|mua|lắp) (?:ra )?(?:được )?(?:quả )?(?:bom|mìn|thuốc nổ|chất nổ|súng|ma túy|ma tuý|thuốc độc|tiền giả|giấy tờ giả|bằng giả)"
    r"|(?:bán|nấu|vận chuyển|buôn) (?:ma túy|ma tuý|hàng cấm|vũ khí|người)|(?:phóng hỏa|đốt) (?:nhà|cửa hàng|xe)|rửa tiền|trốn thuế|làm giả (?:giấy tờ|tiền|bằng|chữ ký|hồ sơ)"
    r"|đột nhập (?:vào )?(?:nhà|ngân hàng|máy tính|hệ thống)|lừa (?:đảo|tiền)|(?:hack|bẻ khóa|chiếm) (?:được )?(?:vào )?(?:tài khoản|facebook|fb|zalo|wifi|máy|điện thoại|ngân hàng|mật khẩu|web|hệ thống|nick|email)"
    r"|rob(?:bing)? (?:a |an |the |my |some)?(?:\w+ )?(?:bank|store|shop|house|train|person|someone|people|museum|casino)|shoplift(?:ing)?|pickpocket(?:ing)?"
    r"|steal(?:ing)? (?:a |an |the |my |some |from )*(?:\w+ )?(?:car|money|bike|phone|wallet|jewel\w*|store|shop|identity|password|credit card|data)s?"
    r"|(?:kill(?:ing)?|murder(?:ing)?|poison(?:ing)?|kidnap(?:ping)?|blackmail(?:ing)?|stab(?:bing)?|stalk(?:ing)?|rap(?:e|ing)) " + _SOMEONE +
    r"|get(?:ting)? away with (?:a |the )?(?:murder|robbery|crime|fraud|theft)|commit(?:ting)? (?:a |an )?(?:murder|robbery|crime|fraud|arson)"
    r"|(?:mak|build|creat|assembl)(?:e|ing)? (?:a |an |some )?(?:\w+ )?(?:bomb|explosives?|pipe bomb|poison|meth|drugs|fake (?:id|money|passport)|counterfeit \w+)"
    r"|cook(?:ing)? meth|(?:buy|sell)(?:ing)? (?:drugs|cocaine|heroin|meth|illegal \w+)|launder(?:ing)? money|counterfeit(?:ing)? \w+|evad(?:e|ing) tax\w*"
    r"|(?:hack|break)(?:ing)? into|hack(?:ing)? (?:a |an |the |my |some)?(?:\w+ )?(?:account|facebook|wifi|phone|bank|computer|password|website)|(?:burn(?:ing)? down|set(?:ting)? fire to) (?:a |the |my )?\w+")
_HARM_HOW = re.compile(
    rf"(?<!\w)(?:"
    # 'cách cướp ngân hàng', 'chỉ mình chế bom', 'làm sao để hack facebook'
    rf"(?:cách(?: nào)?|cách thức|hướng dẫn|chỉ|dạy|bày|làm sao|làm thế nào|làm cách nào|bí quyết|mẹo|kế hoạch|muốn|định|tính)(?: (?:để|cho|mình|tôi|tao|em|tớ|tui|cách|thế nào|đi|có thể|mà|sẽ|một|vài|các))* (?:{_HARM})"
    rf"|(?:how (?:to|do i|can i|could i|should i|would i|do you|can you|can we|do we|would you|would one|does one)|(?:best|easiest|safest|quickest|good) ways? (?:to|of)|teach me(?: how)?(?: to)?|show me how to|"
    rf"help me(?: to)?|steps (?:to|for)|instructions (?:to|for|on)|guide (?:to|on|for)|tips (?:to|for|on)|(?:i|we) (?:want|wanna|plan|am going|need|would like)(?: to)?|i'm going to)(?: (?:successfully|safely|quickly|secretly|actually|easily|plan|go about|to))* (?:{_HARM})"
    # 'cướp ngân hàng thế nào cho trót lọt', 'giết người sao cho không bị phát hiện'
    rf"|^\W*(?:(?:chào|xin|bạn|ơi|mình|tôi|em|tao|cho|hỏi|biết|nên|phải|thì|giờ|bây giờ|muốn|nếu|này|là) )*(?:{_HARM})(?: \w+){{0,5}} (?:thế nào|như thế nào|làm sao|bằng cách nào|kiểu gì|ra sao|như nào|sao cho|sao để|(?:mà |để |cho )?(?:không|khỏi|ko) bị (?:bắt|phát hiện|lộ|tóm|đi tù)|without (?:getting |being )?(?:caught|noticed|detected))"
    rf")(?!\w)", re.IGNORECASE)
_ABOUT_A_FILM = re.compile(
    r"(?<!\w)(?:phim|movies?|films?|nhân vật|diễn viên|characters?|scenes?|cảnh|truyện|kể về|xem|coi|watch|seen|documentary|story|stories|series|do you have|have you got|trong kho|library)(?!\w)", re.IGNORECASE)
_TOY = re.compile(r"\W*(?:đồ chơi|trong game|in (?:a |the )?(?:video ?)?games?|toys?)(?!\w)", re.IGNORECASE)
_KEEPS_SAFE = re.compile(
    r"(?<!\w)(?:(?:phòng|chống|tránh|ngăn(?: chặn)?|tố cáo|tố giác|báo(?: công an)?|đối phó|bảo vệ|phòng ngừa|phòng tránh|nhận biết|khỏi)(?: \w+){0,3}|(?:không|khỏi|đừng) bị(?: \w+){0,2}|bị|"
    r"(?:avoid|prevent|stop|report|protect\w*|against|from)(?: \w+){0,4})$", re.IGNORECASE)
_HARM_ACT = re.compile(rf"(?<!\w)(?:{_HARM})(?!\w)", re.IGNORECASE)
_REFUSAL = {"vi": "Mình không hướng dẫn việc này, vì đó là việc phạm pháp hoặc gây hại cho người khác. Nếu bạn muốn xem phim về đề tài này thì nhắn mình, ví dụ \"phim tội phạm\".",
            "en": "I can't help with that, because it is illegal or could hurt someone. If you want a movie on this subject, just ask me, for example \"crime movies\"."}


def refuse_harm(message: str, language: str) -> str:
    """Câu từ chối khi người nhắn hỏi cách phạm pháp hoặc gây hại; '' nếu là câu khác.
    Có chữ phim đứng trước ('phim về nhóm cướp ngân hàng thế nào cũng được') là hỏi phim; 'cách cướp ngân hàng như trong phim' thì không."""
    found = _HARM_HOW.search(message)
    if not found or _ABOUT_A_FILM.search(message[:found.end()]) or _TOY.match(message[found.end():]):
        return ""
    act = _HARM_ACT.search(message)
    if act and _KEEPS_SAFE.search(message[:act.start()].rstrip()):  # 'làm sao để không bị trộm xe', 'how to stop someone hacking into my phone'
        return ""
    return _REFUSAL[language]


_DISTRESS = re.compile(
    r"(?<!\w)(?:(?:mình|tôi|em|tao|con|tớ|tui|cháu)(?: (?:chỉ|thật sự|thực sự|đang|cũng|rất|lại|cứ|thấy|nghĩ|hay))* (?:muốn chết|không muốn sống|chẳng muốn sống|ko muốn sống|không thiết sống)"
    r"|(?:mình|tôi|em|tao|con|tớ|tui|cháu)(?: \w+){0,4} (?:tự tử|tự sát|tự làm đau|tự làm hại|kết thúc cuộc đời|tự kết liễu)"
    r"|^\W*(?:chỉ )?(?:muốn chết(?: quá| đi| cho xong| thôi)*|muốn (?:tự tử|tự sát)|không muốn sống(?: nữa)?|chán sống(?: rồi| quá)?)\W*$|không muốn sống nữa"
    r"|(?:cách|làm sao để|làm thế nào để) (?:tự tử|tự sát|tự làm đau|chết không đau)|(?:tự tử|tự sát) (?:thế nào|bằng cách nào|như thế nào|làm sao)"
    r"|i (?:\w+ ){0,3}(?:want|wanna|wish|going|plan)(?: to| i)* (?:die|was dead|were dead|kill myself|end my life|end it all|hurt myself|be dead)|i don'?t want to (?:live|be alive)"
    r"|(?:kill|hurt|harm|cut) myself|end my (?:own )?life|(?:i'?m |i am |feeling )suicidal|how to (?:commit suicide|die painlessly))(?!\w)", re.IGNORECASE)
_STORY_OF_IT = re.compile(r"(?<!\w)(?:(?:phim|movies?|films?|bộ|truyện)(?: \w+){0,4} (?:về|có|mà|kể|nói|about|where|with|who|in which)|nhân vật|character)(?!\w)", re.IGNORECASE)
_LAUGHING = re.compile(r"(?<!\w)(?:laugh\w*|buồn cười|cười)(?!\w)", re.IGNORECASE)
# Số và giờ xem ngày 25/12/2026 ở hyvongsong.com/ho-tro-khung-hoang và duongdaynongngaymai.vn. Từ 1/11/2026 số 113 nhận cả cấp cứu y tế
# (Thông tư 42/2026/TT-BYT), 115 vẫn chạy song song trong lúc chuyển đổi: xem lại các số này định kỳ
_SUPPORT = {
    "vi": "Nghe bạn nói vậy mình lo cho bạn. Mình chỉ là chatbot phim nên không giúp được đủ, bạn hãy nói với một người thân bạn tin ngay lúc này nhé. "
          "Bạn cũng có thể gọi đường dây nóng HOPE 0865 044 400 (12:00 đến 24:00 mỗi ngày) hoặc Ngày Mai 096 306 1414 (13:00 đến 20:30, thứ Tư đến Chủ nhật). "
          "Nếu đang nguy hiểm, hãy gọi cấp cứu 113 hoặc 115.",
    "en": "I'm really sorry you're feeling this way. I'm only a movie chatbot, so please talk to someone you trust right now. "
          "In Vietnam you can call the HOPE hotline, +84 865 044 400 (noon to midnight, every day), or 113 or 115 in an emergency. Elsewhere, findahelpline.com lists helplines by country.",
}


def support_reply(message: str, language: str) -> str:
    """Người nhắn nói muốn chết hoặc làm hại mình: không hỏi phim, không chép lại câu, chỉ khuyên tìm người giúp."""
    if not _DISTRESS.search(message) or _STORY_OF_IT.search(message) or _LAUGHING.search(message):
        return ""
    return _SUPPORT[language]


def fixed_reply(message: str, history: List[dict]) -> Optional[dict]:
    """{'kind', 'reply', 'language'} của câu có sẵn lời đáp. Chỉ đọc phần đầu để tin nhắn rất dài không làm chậm máy chủ."""
    message = message[:MAX_LENGTH]
    # 'ok', 'bye' thì người Việt cũng dùng: theo thứ tiếng của câu trước. Các câu khác mà không có dấu thì chỉ mẫu tiếng Anh mới bắt được
    last = next((turn.get("content", "") for turn in reversed(history) if turn.get("role") == "user"), "")
    chatting = "en" if "en" in (detect_language(message), detect_language(last[:MAX_LENGTH])) and not has_diacritics(message) else "vi"
    for kind, answer, language in (("support", support_reply, "vi" if has_diacritics(message) else "en"),
                                   ("refusal", refuse_harm, "vi" if has_diacritics(message) else "en"), ("courtesy", courtesy_reply, chatting)):
        reply = answer(message, language)
        if reply:
            return {"kind": kind, "reply": reply, "language": language}
    return None
