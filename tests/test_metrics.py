"""Kiểm thử unit cho src/metrics.py bằng dữ liệu giả nhỏ trên CPU."""

import json

import pandas as pd
import pytest

from src.data import get_teencode_flags
from src.metrics import compute_metrics, save_run


def test_compute_metrics_basic():
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]

    m = compute_metrics(y_true, y_pred)

    assert m["accuracy"] == pytest.approx(4 / 6)
    assert set(m["per_class"].keys()) == {"CLEAN", "OFFENSIVE", "HATE"}
    # Lớp 0: TP=1, FP=1, FN=1 -> P=0.5, R=0.5, F1=0.5
    assert m["per_class"]["CLEAN"]["precision"] == pytest.approx(0.5)
    assert m["per_class"]["CLEAN"]["recall"] == pytest.approx(0.5)
    assert m["per_class"]["CLEAN"]["f1"] == pytest.approx(0.5)
    assert m["confusion_matrix"] == [
        [1, 1, 0],
        [0, 2, 0],
        [1, 0, 1],
    ]
    assert 0.0 <= m["f1_macro"] <= 1.0


def test_compute_metrics_teencode_groups():
    texts = ["ko hay", "dc thôi", "tuyệt vời", "tệ quá"]
    flags = get_teencode_flags(texts)
    assert flags.tolist() == [True, True, False, False]

    y_true = [1, 2, 0, 1]
    y_pred = [1, 2, 0, 2]

    m = compute_metrics(y_true, y_pred, teencode_flags=flags)

    assert m["n_teencode"] == 2
    assert m["n_no_teencode"] == 2
    # Nhóm có teencode (chỉ gồm lớp 1 và 2, đoán đúng cả 2; average='macro' trên 3 nhãn -> (0+1+1)/3)
    assert m["f1_macro_teencode"] == pytest.approx(2 / 3)
    # Nhóm không teencode (lớp 0 đúng, lớp 1 đoán nhầm 2 -> (1+0+0)/3)
    assert m["f1_macro_no_teencode"] == pytest.approx(1 / 3)


def test_compute_metrics_empty_teencode_group():
    m = compute_metrics([0, 1, 2], [0, 1, 2], teencode_flags=[False, False, False])
    assert m["n_teencode"] == 0
    assert m["f1_macro_teencode"] is None
    assert m["n_no_teencode"] == 3
    assert m["f1_macro_no_teencode"] == pytest.approx(1.0)


def test_save_run_creates_json_and_csv(tmp_path):
    dev_df = pd.DataFrame({"free_text": ["ổn", "tệ"], "label_id": [0, 1]})
    test_df = pd.DataFrame({"free_text": ["ko tốt", "cút"], "label_id": [1, 2]})
    dev_pred = [0, 1]
    test_pred = [1, 0]
    flags_test = get_teencode_flags(test_df["free_text"])

    dev_m = compute_metrics(dev_df["label_id"], dev_pred)
    test_m = compute_metrics(test_df["label_id"], test_pred, teencode_flags=flags_test)

    json_path, csv_path = save_run(
        exp_name="dummy_model",
        seed=42,
        dev_metrics=dev_m,
        test_metrics=test_m,
        dev_df=dev_df,
        test_df=test_df,
        dev_pred=dev_pred,
        test_pred=test_pred,
        output_dir=tmp_path,
        teencode_flags_test=flags_test,
    )

    assert json_path.name == "dummy_model_seed42.json"
    assert csv_path.name == "dummy_model_seed42_preds.csv"
    assert json_path.exists()
    assert csv_path.exists()

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["experiment"] == "dummy_model"
    assert data["seed"] == 42
    assert data["dev"]["accuracy"] == pytest.approx(1.0)
    assert data["test"]["n_teencode"] == 1

    saved_df = pd.read_csv(csv_path, encoding="utf-8-sig")
    assert len(saved_df) == 4
    assert list(saved_df["split"]) == ["validation", "validation", "test", "test"]
    assert list(saved_df["pred_id"]) == [0, 1, 1, 0]
