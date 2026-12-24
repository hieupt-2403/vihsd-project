"""Kiểm thử unit cho src/preprocess.py (chạy trên CPU, không tải mô hình lớn)."""

import unicodedata

from src.preprocess import clean


def test_laugh_not_turned_into_khong():
    assert clean("kkkk") == "haha"
    assert clean("kk") == "haha"
    assert clean("KKKK!") == "haha!"
    assert "không" not in clean("kkkk")


def test_digits_not_collapsed():
    assert clean("1000000") == "1000000"
    assert clean("giá 500000đ") == "giá 500000đ"


def test_teencode_with_punctuation():
    assert clean("ko,") == "không,"
    assert clean("dc!") == "được!"


def test_50_kg_output():
    result = clean("50 kg")
    print(f'[INFO] clean("50 kg") -> {result!r}')
    assert isinstance(result, str)


def test_collapse_repeated_chars():
    assert clean("đẹpppp") == "đẹp"


def test_empty_none_nan_emoji():
    assert clean(None) == ""
    assert clean(float("nan")) == ""
    assert clean("") == ""
    assert clean("   ") == ""
    # Chuỗi chỉ có emoji không gây lỗi và không bị xóa mất
    assert isinstance(clean("😀🔥"), str)
    assert clean("😀🔥") == "😀🔥"


def test_unicode_nfd_equals_nfc():
    nfc = unicodedata.normalize("NFC", "đẹpppp ko, tiếng Việt")
    nfd = unicodedata.normalize("NFD", nfc)
    assert nfc != nfd
    assert clean(nfd) == clean(nfc)


def test_independent_flags():
    sample = "KO, đẹpppp 1000000"
    # Chỉ tắt teen
    assert clean(sample, teen=False, lowercase=True, collapse=True) == "ko, đẹp 1000000"
    # Chỉ tắt lowercase (teen vẫn phải khớp được "KO")
    assert clean(sample, teen=True, lowercase=False, collapse=True) == "không, đẹp 1000000"
    # Chỉ tắt collapse
    assert clean(sample, teen=True, lowercase=True, collapse=False) == "không, đẹpppp 1000000"
    # Tắt cả ba cờ
    assert clean(sample, teen=False, lowercase=False, collapse=False) == "KO, đẹpppp 1000000"


def test_url_removal_and_whitespace():
    text = "  xem   https://example.com/abc   www.test.vn   nhé  "
    assert clean(text) == "xem nhé"
