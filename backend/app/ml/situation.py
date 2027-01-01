"""
Đọc hoàn cảnh từ câu kể không xin phim: 'mình đang ăn cơm với gia đình', 'mới thi xong mệt quá'.

Chỉ nhận những hoàn cảnh có trong bảng dưới. Câu kể khác ('mình đang sửa xe') không suy ra được gì về phim nên chatbot vẫn hỏi lại.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

MAX_WORDS = 25


@dataclass(frozen=True)
class Situation:
    name: str
    moods: Tuple[str, ...]  # nhãn tâm trạng có thật trong kho phim
    says: str
    says_en: str
    for_child: bool = False

    @property
    def lifts_spirits(self) -> bool:
        return self.name in {"sad", "breakup", "quarrel", "tired", "cosy", "sleepless"}


_FAMILY = r"(?:gia đình|cả nhà|(?:bố|ba|cha|má|mẹ|ông|bà)(?: (?:bố|ba|cha|má|mẹ|ông|bà))?|anh chị em|(?:my |the )?(?:family|parents|mom|dad))"
_PARTNER = r"(?:người yêu|bạn gái|bạn trai|bồ|crush|vợ|chồng|(?:girl|boy)friend|wife|husband|fianc[eé]e?)"
_FRIENDS = r"(?:bạn bè|(?:đám|hội|nhóm|mấy|lũ|mấy đứa) bạn(?: thân)?|friends|buddies)"
_CHILD = r"(?:con nhỏ|bé(?: nhà mình)?|các con|tụi nhỏ|mấy đứa nhỏ|cháu(?: nhỏ)?|em bé|con (?:gái|trai)(?: nhỏ)?|(?:my |the )?(?:kids?|toddlers?|little (?:son|daughter|one)))"
_TOGETHER = r"(?:ăn|xem|ngồi|ở|nghỉ|chơi|nằm|quây quần|tụ tập|đi|về|dinner|lunch|breakfast|eating|sitting|staying|home|hanging out|chilling|relaxing)"
_COMES = r"(?:qua|đến|tới|sang|ghé|về (?:nhà|chơi|thăm|ăn)|(?:is|are) (?:coming|here|visiting)|(?:coming|came) over)"

# Xếp theo thứ tự ưu tiên: hoàn cảnh nêu trước quyết định khi một câu khớp nhiều dòng
_SITUATIONS: List[Tuple[Situation, str]] = [
    (Situation("child", ("gia đình", "vui vẻ", "ấm áp"), "Bạn đang ở cùng trẻ nhỏ", "You're with little ones", for_child=True),
     rf"(?:trông|giữ|dỗ|chăm) (?:\w+ )?{_CHILD}|trông con|giữ con|{_TOGETHER}[\w ]{{0,20}} (?:với|cùng|with) {_CHILD}|babysitting|(?:watching|looking after) {_CHILD}"),
    (Situation("breakup", ("chữa lành", "truyền cảm hứng", "ấm áp"), "Bạn vừa trải qua chuyện buồn trong tình cảm", "You're getting over a breakup"),
     r"(?:mới|vừa|vừa mới|bị|đã)? ?(?:chia tay|thất tình|bị (?:đá|bỏ|cắm sừng))|broke up|break ?up|got dumped|heartbroken"),
    (Situation("quarrel", ("chữa lành", "vui vẻ", "ấm áp"), "Bạn vừa có chuyện không vui", "You've just had a fight"),
     r"(?:mới|vừa|vừa mới|bị) (?:cãi nhau|cãi lộn|bị (?:la|mắng|chửi)|la|mắng)|had a fight|got yelled at"),
    (Situation("couple", ("lãng mạn", "ấm áp", "nhẹ nhàng"), "Bạn đang có buổi hẹn với người thương", "You're spending time with your partner"),
     rf"{_PARTNER}[\w ]{{0,12}} {_COMES}|{_TOGETHER}[\w ]{{0,20}} (?:với|cùng|with) (?:my )?{_PARTNER}|đang hẹn hò|(?:tối nay|hôm nay|cuối tuần)[\w ]{{0,12}} hẹn hò|date night|on a date"),
    (Situation("family", ("gia đình", "ấm áp", "vui vẻ"), "Bạn đang ở cùng gia đình", "You're with your family"),
     rf"{_TOGETHER}[\w ]{{0,20}} (?:với|cùng|bên|with) (?:cả )?{_FAMILY}|cả nhà (?:mình |tôi )?(?:đang|vừa|sắp|cùng|quây quần|tụ tập)|{_FAMILY} {_COMES}"),
    (Situation("friends", ("vui vẻ", "mãn nhãn", "kịch tính"), "Bạn đang tụ tập cùng bạn bè", "You're hanging out with friends"),
     rf"{_FRIENDS}[\w ]{{0,12}} {_COMES}|{_TOGETHER}[\w ]{{0,20}} (?:với|cùng|with) (?:my )?{_FRIENDS}"),
    (Situation("sleepless", ("nhẹ nhàng", "bình yên", "chữa lành"), "Bạn đang khó ngủ", "You can't sleep"),
     r"không (?:sao )?ngủ (?:được|nổi)|(?:bị )?mất ngủ|khó ngủ|trằn trọc|can'?t (?:fall a)?sleep|insomnia"),
    (Situation("exam_done", ("vui vẻ", "nhẹ nhàng", "chữa lành"), "Bạn vừa thi xong, đến lúc xả hơi", "You've just finished your exams, time to unwind"),
     r"(?:mới|vừa|vừa mới) (?:thi|kiểm tra|bảo vệ|nộp)[\w ]{0,20} xong|thi xong|(?:finished|done with)[\w ]{0,12} (?:exams?|finals|tests?)"),
    (Situation("tired", ("nhẹ nhàng", "vui vẻ", "chữa lành"), "Mong bạn sớm thấy thoải mái hơn. Bạn đang mệt", "I hope you feel better soon. You sound tired"),
     r"mệt(?: mỏi)?|kiệt sức|đuối|căng thẳng|stress(?:ed)?|áp lực|(?:mới|vừa) (?:đi làm|tan làm|tăng ca|đi học)|tired|exhausted|burn(?:ed|t) out|worn out"),
    (Situation("sad", ("chữa lành", "ấm áp", "truyền cảm hứng"), "Mong bạn sớm thấy thoải mái hơn. Bạn đang không vui", "I hope you feel better soon. You're feeling down"),
     r"buồn(?! ngủ| cười| nôn)|cô đơn|chán nản|tủi thân|thất vọng|bị điểm kém|thi (?:trượt|rớt)|(?:trượt|rớt) môn|sad|lonely|feeling down|failed my"),
    (Situation("cosy", ("nhẹ nhàng", "ấm áp", "chữa lành"), "Lúc thong thả ở nhà thế này", "For a quiet time at home"),
     r"(?:trời|ngoài trời|ngoài kia|đang) (?:đang )?mưa|(?:ở|nằm) nhà (?:có )?một mình|it'?s raining|rainy|home alone"),
    (Situation("working", ("truyền cảm hứng", "nhẹ nhàng", "vui vẻ"), "Bạn đang bận học, bận làm", "You're busy studying or working"),
     r"(?:đang|còn|phải|ngồi) (?:ngồi )?(?:học bài|ôn thi|ôn bài|làm bài|làm đồ án|làm việc|viết code|code|chạy deadline|tăng ca)|(?:i'?m|am) (?:still )?(?:studying|working|coding)"),
    (Situation("eating", ("nhẹ nhàng", "vui vẻ", "ấm áp"), "Bạn đang ăn", "You're having a meal"),
     r"đang (?:ngồi )?(?:ăn|uống|nhậu)(?! kiêng)|(?:i'?m|am) (?:having|eating)[\w ]{0,20}"),
    (Situation("happy", ("vui vẻ", "truyền cảm hứng", "mãn nhãn"), "Bạn đang vui", "You're in a good mood"),
     r"(?:đang|hôm nay|thấy|mình|tôi|em) (?:mình |tôi |em |rất |thấy )*(?:vui|phấn khởi|hào hứng)(?! lòng| tính)|(?:so |very |really )happy|feeling great"),
    (Situation("bored", ("vui vẻ", "kịch tính", "mãn nhãn"), "Bạn đang chán", "You're bored"),
     r"chán(?! nản)|rảnh(?: rỗi)?|không có gì làm|bored|nothing to do"),
]
_PATTERNS = [(situation, re.compile(rf"(?<!\w)(?:{pattern})(?!\w)", re.IGNORECASE)) for situation, pattern in _SITUATIONS]

# Câu hỏi, nói về chatbot, hay phủ định thì không phải đang kể hoàn cảnh của mình
_NOT_A_STATEMENT = re.compile(
    r"\?|(?<!\w)(?:sao|thế nào|như thế nào|là gì|bao nhiêu|mấy giờ|tại sao|vì sao|làm gì|ở đâu|bạn (?:có|đang|bị|thấy)|how|what|why|when|where|are you|do you)(?!\w)", re.IGNORECASE)
_NEGATED = re.compile(r"(?<!\w)(?:không(?: hề| còn| bị| thấy)?|chẳng|chả|hết|đỡ|đâu có|not|no longer|never)\s+(?:\w+\s+)?$", re.IGNORECASE)


def read_situation(message: str, skip: Tuple[str, ...] = ()) -> Optional[Situation]:
    if len(message.split()) > MAX_WORDS or _NOT_A_STATEMENT.search(message):
        return None
    for situation, pattern in _PATTERNS:
        found = pattern.search(message)
        if found and situation.name not in skip and not _NEGATED.search(message[:found.start()]):
            return situation
    return None
