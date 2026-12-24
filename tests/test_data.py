"""Kiểm thử unit cho src/data.py bằng dữ liệu giả nhỏ trên CPU."""

import pandas as pd
import pytest

from src.data import get_teencode_flags, inspect_splits, validate_split


def test_validate_split_valid():
    df = pd.DataFrame({"free_text": ["xin chào", "tệ quá", "cút đi"], "label_id": [0, 1, 2]})
    validate_split(df, "train")


def test_validate_split_missing_column():
    df = pd.DataFrame({"text": ["xin chào"], "label_id": [0]})
    with pytest.raises(ValueError, match="thiếu cột bắt buộc"):
        validate_split(df, "train")


def test_validate_split_invalid_label():
    df = pd.DataFrame({"free_text": ["xin chào", "lạ"], "label_id": [0, 3]})
    with pytest.raises(ValueError, match="nhãn không hợp lệ"):
        validate_split(df, "validation")


def test_validate_split_nan_label():
    df = pd.DataFrame({"free_text": ["xin chào", "thiếu nhãn"], "label_id": [0, None]})
    with pytest.raises(ValueError, match="NaN"):
        validate_split(df, "test")


def test_get_teencode_flags():
    texts = ["ko hiểu", "bình thường", "dc rồi"]
    flags = get_teencode_flags(texts)
    assert flags.tolist() == [True, False, True]


def test_inspect_splits_reports_without_mutating():
    train_df = pd.DataFrame(
        {
            "free_text": ["ko thích", "ko thích", "", "chào bạn"],
            "label_id": [1, 1, 0, 0],
        }
    )
    dev_df = pd.DataFrame({"free_text": ["bình thường", "dc lắm"], "label_id": [0, 0]})
    test_df = pd.DataFrame({"free_text": ["chào bạn", "ghét ghê"], "label_id": [0, 2]})

    # Lưu bản sao để chắc chắn inspect_splits không sửa/xóa dữ liệu gốc
    train_len, dev_len, test_len = len(train_df), len(dev_df), len(test_df)
    stats = inspect_splits(train_df, dev_df, test_df)

    assert len(train_df) == train_len
    assert len(dev_df) == dev_len
    assert len(test_df) == test_len

    assert stats["train"]["n_samples"] == 4
    assert stats["train"]["n_empty"] == 1
    assert stats["train"]["n_duplicates_in_train"] == 1
    assert stats["train"]["n_teencode_changed"] == 2
    assert stats["validation"]["n_teencode_changed"] == 1
    assert stats["test"]["n_overlap_with_train"] == 1
    assert stats["test"]["n_teencode_changed"] == 0
