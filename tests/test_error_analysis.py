"""Kiểm thử unit cho src/error_analysis.py (chạy CPU bằng dữ liệu giả)."""

import json

import pandas as pd
import pytest

from src.error_analysis import export_error_sample, select_best_experiment


def _write_dummy_run(results_dir, exp_name, seed, dev_f1, test_f1, preds_rows):
    payload = {
        "experiment": exp_name,
        "seed": seed,
        "dev": {"f1_macro": dev_f1},
        "test": {"f1_macro": test_f1},
    }
    (results_dir / f"{exp_name}_seed{seed}.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    pd.DataFrame(preds_rows).to_csv(
        results_dir / f"{exp_name}_seed{seed}_preds.csv",
        index=False,
        encoding="utf-8-sig",
    )


def test_select_best_experiment_uses_dev_not_test(tmp_path):
    dummy_preds = [
        {"split": "validation", "free_text": "ổn", "label_id": 0, "pred_id": 0},
        {"split": "test", "free_text": "ko hay", "label_id": 1, "pred_id": 0},
    ]
    # model_a có test cao hơn nhưng dev thấp hơn
    _write_dummy_run(tmp_path, "model_a", 42, dev_f1=0.60, test_f1=0.99, preds_rows=dummy_preds)
    # model_b có dev cao hơn -> phải được chọn
    _write_dummy_run(tmp_path, "model_b", 42, dev_f1=0.72, test_f1=0.65, preds_rows=dummy_preds)
    _write_dummy_run(tmp_path, "model_b", 43, dev_f1=0.74, test_f1=0.66, preds_rows=dummy_preds)

    best_exp, chosen_seed, preds_csv, mean_dev_f1 = select_best_experiment(tmp_path, preferred_seed=42)

    assert best_exp == "model_b"
    assert chosen_seed == 42
    assert preds_csv.name == "model_b_seed42_preds.csv"
    assert mean_dev_f1 == pytest.approx(0.73)


def test_export_error_sample_columns_and_blank_fields(tmp_path):
    rows = [
        {"split": "validation", "free_text": "đừng lấy dev", "label_id": 1, "pred_id": 0},
        {"split": "test", "free_text": "đúng rồi", "label_id": 0, "pred_id": 0},
        {"split": "test", "free_text": "ko thích lắm", "label_id": 1, "pred_id": 0},
        {"split": "test", "free_text": "cút đi", "label_id": 2, "pred_id": 1},
    ]
    _write_dummy_run(tmp_path, "best_model", 42, dev_f1=0.75, test_f1=0.68, preds_rows=rows)

    out_csv = tmp_path / "errors_100.csv"
    export_error_sample(tmp_path, output_csv=out_csv, n=100, seed=42)

    assert out_csv.exists()
    df = pd.read_csv(out_csv, encoding="utf-8-sig", keep_default_na=False)
    assert list(df.columns) == ["free_text", "that", "doan", "goi_y", "nhom_loi", "giai_thich"]
    # Chỉ lấy câu test đoán sai (2 câu)
    assert len(df) == 2
    assert (df["nhom_loi"] == "").all()
    assert (df["giai_thich"] == "").all()
    hints = dict(zip(df["free_text"], df["goi_y"]))
    assert hints["ko thích lắm"] == "teencode/viết tắt"
    assert hints["cút đi"] == "thiếu ngữ cảnh"
