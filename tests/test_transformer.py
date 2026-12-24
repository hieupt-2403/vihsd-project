"""Kiểm thử unit cho focal_loss, oversample_train và resolve_seg trong src/train_transformer.py."""

import pandas as pd
import pytest

from src.train_transformer import focal_loss, oversample_train, resolve_seg


def test_resolve_seg_defaults():
    assert resolve_seg("vinai/phobert-base-v2", None) is True
    assert resolve_seg("uitnlp/visobert", None) is False
    # Ghi đè tường minh phải thắng mặc định
    assert resolve_seg("vinai/phobert-base-v2", False) is False
    assert resolve_seg("uitnlp/visobert", True) is True


def test_oversample_train_balances_without_mutating_input():
    df = pd.DataFrame(
        {
            "free_text": [f"câu {i}" for i in range(10)],
            "label_id": [0, 0, 0, 0, 0, 0, 1, 1, 2, 2],
        }
    )
    original_counts = df["label_id"].value_counts().to_dict()

    balanced = oversample_train(df, seed=42)
    balanced_again = oversample_train(df, seed=42)

    # Không sửa DataFrame gốc
    assert len(df) == 10
    assert df["label_id"].value_counts().to_dict() == original_counts

    # Mọi lớp trong train đều bằng số lượng lớp đông nhất (6)
    counts = balanced["label_id"].value_counts().to_dict()
    assert counts == {0: 6, 1: 6, 2: 6}

    # Giữ nguyên mọi câu gốc của từng lớp thiểu số
    for label in (1, 2):
        orig_texts = set(df.loc[df["label_id"] == label, "free_text"])
        bal_texts = set(balanced.loc[balanced["label_id"] == label, "free_text"])
        assert orig_texts.issubset(bal_texts)

    # Tái lập được theo seed
    assert balanced.equals(balanced_again)


def test_focal_loss_gamma_zero_equals_cross_entropy():
    torch = pytest.importorskip("torch")
    F = torch.nn.functional

    torch.manual_seed(42)
    logits = torch.randn(16, 3, requires_grad=True)
    targets = torch.randint(0, 3, (16,))

    fl0 = focal_loss(logits, targets, gamma=0.0)
    ce = F.cross_entropy(logits, targets)

    assert torch.allclose(fl0, ce, atol=1e-6)


def test_focal_loss_gamma_two_positive_and_le_ce():
    torch = pytest.importorskip("torch")
    F = torch.nn.functional

    torch.manual_seed(42)
    logits = torch.randn(16, 3)
    targets = torch.randint(0, 3, (16,))

    fl2 = focal_loss(logits, targets, gamma=2.0)
    ce = F.cross_entropy(logits, targets)

    assert torch.isfinite(fl2)
    assert fl2.item() > 0.0
    # Với gamma > 0, hệ số (1 - pt)^gamma <= 1 nên focal loss <= CE
    assert fl2.item() <= ce.item() + 1e-6
