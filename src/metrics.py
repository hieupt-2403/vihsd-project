"""Tính các chỉ số đánh giá và lưu kết quả thực nghiệm (JSON + CSV)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from src.data import LABEL_COL, LABEL_NAMES, TEXT_COL

LABELS = [0, 1, 2]


def compute_metrics(y_true, y_pred, teencode_flags=None):
    """Tính accuracy, F1-macro, precision/recall/F1 từng lớp và confusion matrix.

    Nếu truyền `teencode_flags` (mảng bool cùng độ dài với y_true), tính thêm
    F1-macro riêng cho nhóm câu có teencode và nhóm không có teencode.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Độ dài y_true ({len(y_true)}) khác y_pred ({len(y_pred)})."
        )

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    per_class = {
        name: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
        }
        for i, name in enumerate(LABEL_NAMES)
    }

    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }

    if teencode_flags is not None:
        flags = np.asarray(teencode_flags, dtype=bool)
        if len(flags) != len(y_true):
            raise ValueError(
                f"Độ dài teencode_flags ({len(flags)}) khác y_true ({len(y_true)})."
            )

        for key, mask in (("teencode", flags), ("no_teencode", ~flags)):
            n_group = int(mask.sum())
            result[f"n_{key}"] = n_group
            if n_group == 0:
                result[f"f1_macro_{key}"] = None
            else:
                result[f"f1_macro_{key}"] = float(
                    f1_score(
                        y_true[mask],
                        y_pred[mask],
                        labels=LABELS,
                        average="macro",
                        zero_division=0,
                    )
                )

    return result


def save_run(
    exp_name,
    seed,
    dev_metrics,
    test_metrics,
    dev_df,
    test_df,
    dev_pred,
    test_pred,
    output_dir="results",
    teencode_flags_test=None,
    extra=None,
):
    """Lưu kết quả một lần chạy ra JSON và CSV dự đoán (cả dev và test)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = f"{exp_name}_seed{seed}"
    json_path = out_dir / f"{stem}.json"
    csv_path = out_dir / f"{stem}_preds.csv"

    payload = {
        "experiment": exp_name,
        "seed": int(seed),
        "labels": LABEL_NAMES,
        "dev": dev_metrics,
        "test": test_metrics,
    }
    if extra is not None:
        payload["extra"] = extra

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    dev_rows = pd.DataFrame(
        {
            "split": "validation",
            TEXT_COL: dev_df[TEXT_COL].tolist(),
            LABEL_COL: dev_df[LABEL_COL].astype(int).tolist(),
            "pred_id": np.asarray(dev_pred, dtype=int).tolist(),
            "has_teencode": None,
        }
    )
    test_flags = (
        np.asarray(teencode_flags_test, dtype=bool).tolist()
        if teencode_flags_test is not None
        else None
    )
    test_rows = pd.DataFrame(
        {
            "split": "test",
            TEXT_COL: test_df[TEXT_COL].tolist(),
            LABEL_COL: test_df[LABEL_COL].astype(int).tolist(),
            "pred_id": np.asarray(test_pred, dtype=int).tolist(),
            "has_teencode": test_flags,
        }
    )

    preds_df = pd.concat([dev_rows, test_rows], ignore_index=True)
    preds_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    return json_path, csv_path
