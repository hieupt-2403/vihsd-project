"""Các hàm tiền xử lý văn bản tiếng Việt cho bài toán UIT-ViHSD."""

from functools import lru_cache
import json
import math
from pathlib import Path
import re
import unicodedata

# Đọc từ điển teencode từ file JSON cùng thư mục
_TEENCODE_PATH = Path(__file__).parent / "teencode.json"
with _TEENCODE_PATH.open("r", encoding="utf-8") as f:
    TEEN = json.load(f)

_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
# Khớp tiếng cười "kk", "kkk", "kkkk"... ở ranh giới từ để không ảnh hưởng từ thường (vd: "tiktok")
_LAUGH_RE = re.compile(r"\bk{2,}\b", flags=re.IGNORECASE)
# Rút gọn ký tự lặp từ 3 lần trở lên còn 1, bỏ qua chữ số và khoảng trắng
_REPEAT_RE = re.compile(r"([^\d\s])\1{2,}")
_WORD_RE = re.compile(r"\w+")
_SPACE_RE = re.compile(r"\s+")


def _replace_teencode(match):
    """Tra cứu từ điển không phân biệt hoa/thường để hỗ trợ cả khi lowercase=False."""
    word = match.group(0)
    return TEEN.get(word.lower(), word)


def clean(text, teen=True, lowercase=True, collapse=True):
    """Làm sạch bình luận tiếng Việt theo thứ tự cố định."""
    # 1. Xử lý None / NaN và chuẩn hóa Unicode NFC
    if text is None:
        return ""
    if isinstance(text, float) and math.isnan(text):
        return ""
    text = unicodedata.normalize("NFC", str(text))

    # 2. Xóa URL
    text = _URL_RE.sub(" ", text)

    # 3. Đổi tiếng cười "kk", "kkkk"... thành "haha" TRƯỚC khi rút gọn ký tự lặp
    text = _LAUGH_RE.sub("haha", text)

    # 4. Viết thường
    if lowercase:
        text = text.lower()

    # 5. Rút gọn ký tự lặp (>= 3 lần -> 1), không áp dụng cho chữ số
    if collapse:
        text = _REPEAT_RE.sub(r"\1", text)

    # 6. Thay thế teencode theo ranh giới từ (\w+) nên "ko,", "dc!" vẫn khớp
    if teen:
        text = _WORD_RE.sub(_replace_teencode, text)

    # 7. Gộp khoảng trắng thừa
    return _SPACE_RE.sub(" ", text).strip()


@lru_cache(maxsize=None)
def segment(text):
    """Tách từ tiếng Việt bằng underthesea (format='text'), có cache kết quả."""
    if not text:
        return ""
    # Import bên trong hàm để clean() vẫn dùng được khi chưa cài underthesea
    from underthesea import word_tokenize

    return word_tokenize(text, format="text")
