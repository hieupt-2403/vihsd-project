"""Chạy toàn bộ thí nghiệm so sánh, mất cân bằng, ablation và tổng hợp bảng kết quả."""

import argparse
from datetime import datetime
import gc
import json
from pathlib import Path
import traceback

import numpy as np
import pandas as pd

from src.data import TEXT_COL, get_teencode_flags, load_vihsd

PHOBERT = "vinai/phobert-base-v2"
VISOBERT = "uitnlp/visobert"

# Danh sách 11 thí nghiệm duy nhất (phobert_full được dùng chung cho cả 3 bảng)
EXPERIMENTS = [
    # So sánh mô hình
    {
        "name": "svm",
        "kind": "svm",
        "groups": ["compare"],
        "params": {"teen": True, "seg": True, "C": 0.5},
    },
    {
        "name": "bilstm",
        "kind": "bilstm",
        "groups": ["compare"],
        "params": {"teen": True, "seg": True, "weighted": True, "epochs": 8},
    },
    {
        "name": "phobert_full",
        "kind": "transformer",
        "groups": ["compare", "imbalance", "ablation"],
        "save_model": True,
        "params": {
            "model_name": PHOBERT,
            "imbalance": "weighted",
            "teen": True,
            "seg": True,
            "lowercase": True,
            "collapse": True,
        },
    },
    {
        "name": "visobert_full",
        "kind": "transformer",
        "groups": ["compare"],
        "params": {
            "model_name": VISOBERT,
            "imbalance": "weighted",
            "teen": True,
            "seg": False,
            "lowercase": True,
            "collapse": True,
        },
    },
    # Xử lý mất cân bằng (PhoBERT)
    {
        "name": "phobert_imb_none",
        "kind": "transformer",
        "groups": ["imbalance"],
        "params": {
            "model_name": PHOBERT,
            "imbalance": "none",
            "teen": True,
            "seg": True,
            "lowercase": True,
            "collapse": True,
        },
    },
    {
        "name": "phobert_imb_focal",
        "kind": "transformer",
        "groups": ["imbalance"],
        "params": {
            "model_name": PHOBERT,
            "imbalance": "focal",
            "teen": True,
            "seg": True,
            "lowercase": True,
            "collapse": True,
        },
    },
    {
        "name": "phobert_imb_oversample",
        "kind": "transformer",
        "groups": ["imbalance"],
        "params": {
            "model_name": PHOBERT,
            "imbalance": "oversample",
            "teen": True,
            "seg": True,
            "lowercase": True,
            "collapse": True,
        },
    },
    # Ablation (PhoBERT, mỗi lần bỏ đúng 1 bước)
    {
        "name": "phobert_no_seg",
        "kind": "transformer",
        "groups": ["ablation"],
        "params": {
            "model_name": PHOBERT,
            "imbalance": "weighted",
            "teen": True,
            "seg": False,
            "lowercase": True,
            "collapse": True,
        },
    },
    {
        "name": "phobert_no_teen",
        "kind": "transformer",
        "groups": ["ablation"],
        "params": {
            "model_name": PHOBERT,
            "imbalance": "weighted",
            "teen": False,
            "seg": True,
            "lowercase": True,
            "collapse": True,
        },
    },
    {
        "name": "phobert_no_lowercase",
        "kind": "transformer",
        "groups": ["ablation"],
        "params": {
            "model_name": PHOBERT,
            "imbalance": "weighted",
            "teen": True,
            "seg": True,
            "lowercase": False,
            "collapse": True,
        },
    },
    {
        "name": "phobert_no_collapse",
        "kind": "transformer",
        "groups": ["ablation"],
        "params": {
            "model_name": PHOBERT,
            "imbalance": "weighted",
            "teen": True,
            "seg": True,
            "lowercase": True,
            "collapse": False,
        },
    },
    # Thí nghiệm bổ sung
    {
        "name": "visobert_no_teen",
        "kind": "transformer",
        "groups": ["extra"],
        "params": {
            "model_name": VISOBERT,
            "imbalance": "weighted",
            "teen": False,
            "seg": False,
            "lowercase": True,
            "collapse": True,
        },
    },
]


def free_memory():
    """Giải phóng RAM và bộ nhớ GPU sau mỗi thí nghiệm."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _log_error(log_path, exp_name, seed, err):
    """Ghi lỗi của một thí nghiệm vào file log để các thí nghiệm sau vẫn chạy tiếp."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with Path(log_path).open("a", encoding="utf-8") as f:
        f.write(f"\n[{timestamp}] LỖI ở {exp_name} (seed={seed}): {err}\n")
        f.write(traceback.format_exc())
        f.write("\n")


def _extract_row_metrics(payload):
    dev = payload["dev"]
    test = payload["test"]
    per_class = test["per_class"]
    return {
        "dev_f1_macro": dev["f1_macro"],
        "test_acc": test["accuracy"],
        "test_f1_macro": test["f1_macro"],
        "f1_CLEAN": per_class["CLEAN"]["f1"],
        "f1_OFFENSIVE": per_class["OFFENSIVE"]["f1"],
        "f1_HATE": per_class["HATE"]["f1"],
        "f1_teencode": test.get("f1_macro_teencode"),
        "f1_no_teencode": test.get("f1_macro_no_teencode"),
    }


def _format_mean_std(values):
    clean_vals = [v for v in values if v is not None]
    if not clean_vals:
        return "N/A"
    if len(clean_vals) == 1:
        return f"{clean_vals[0]:.4f} (1 seed)"
    arr = np.asarray(clean_vals, dtype=float)
    return f"{arr.mean():.4f} ± {arr.std(ddof=1):.4f}"


def summarize_results(output_dir):
    """Gộp các file JSON trong output_dir thành bảng mean ± std (lưu summary.csv)."""
    out_dir = Path(output_dir)
    json_files = sorted(out_dir.glob("*_seed*.json"))
    if not json_files:
        print(f"Chưa tìm thấy file kết quả JSON nào trong: {out_dir}")
        return pd.DataFrame()

    grouped = {}
    for path in json_files:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        exp_name = payload["experiment"]
        grouped.setdefault(exp_name, []).append(payload)

    metric_keys = [
        "dev_f1_macro",
        "test_acc",
        "test_f1_macro",
        "f1_CLEAN",
        "f1_OFFENSIVE",
        "f1_HATE",
        "f1_teencode",
        "f1_no_teencode",
    ]

    rows = []
    for exp_name, payloads in grouped.items():
        seeds = sorted(p["seed"] for p in payloads)
        metrics_list = [_extract_row_metrics(p) for p in payloads]
        row = {
            "experiment": exp_name,
            "n_seeds": len(payloads),
            "seeds": ",".join(str(s) for s in seeds),
        }
        for key in metric_keys:
            row[key] = _format_mean_std([m[key] for m in metrics_list])
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_path = out_dir / "summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print(f"\n=== BẢNG TỔNG HỢP ({summary_path}) ===")
    if (summary_df["n_seeds"] == 1).all():
        print("Lưu ý: Tất cả thí nghiệm hiện chỉ có 1 seed nên chưa tính độ lệch chuẩn (std).")
    print(summary_df.to_string(index=False))
    return summary_df


def run_all(
    seeds,
    output_dir="results",
    save_model_dir=None,
    smoke=False,
    only=None,
    trainer_output_dir="out_transformer",
):
    """Chạy lần lượt các thí nghiệm, tự bỏ qua file đã tồn tại để resume."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "errors.log"

    selected = EXPERIMENTS
    if only:
        only_set = set(only)
        selected = [e for e in EXPERIMENTS if e["name"] in only_set]
        if not selected:
            raise ValueError(f"Không tìm thấy thí nghiệm nào khớp --only: {only}")

    train_df, dev_df, test_df = load_vihsd()
    if smoke:
        train_df = train_df.head(500).reset_index(drop=True)
        dev_df = dev_df.head(500).reset_index(drop=True)
        test_df = test_df.head(500).reset_index(drop=True)
        print(f"[SMOKE] train={len(train_df)}, dev={len(dev_df)}, test={len(test_df)}, epochs=1")

    # Tính cờ teencode MỘT lần trên tập test để dùng chung cho mọi mô hình
    teencode_flags_test = get_teencode_flags(test_df[TEXT_COL])

    for exp in selected:
        base_name = exp["name"]
        exp_name = f"{base_name}_smoke" if smoke else base_name
        kind = exp["kind"]
        params = dict(exp["params"])

        for seed in seeds:
            result_json = out_dir / f"{exp_name}_seed{seed}.json"
            if result_json.exists():
                print(f"[SKIP] Đã có kết quả: {result_json}")
                continue

            print(f"\n========== CHẠY: {exp_name} | seed={seed} ==========")
            try:
                if kind == "svm":
                    from src.train_svm import run_svm

                    run_svm(
                        train_df=train_df,
                        dev_df=dev_df,
                        test_df=test_df,
                        seed=seed,
                        exp_name=exp_name,
                        output_dir=out_dir,
                        teencode_flags_test=teencode_flags_test,
                        **params,
                    )
                elif kind == "bilstm":
                    from src.train_bilstm import run_bilstm

                    if smoke:
                        params["epochs"] = 1
                    run_bilstm(
                        train_df=train_df,
                        dev_df=dev_df,
                        test_df=test_df,
                        seed=seed,
                        exp_name=exp_name,
                        output_dir=out_dir,
                        teencode_flags_test=teencode_flags_test,
                        **params,
                    )
                elif kind == "transformer":
                    from src.train_transformer import run_transformer

                    epochs = 1 if smoke else 4
                    model, tokenizer, _, _ = run_transformer(
                        train_df=train_df,
                        dev_df=dev_df,
                        test_df=test_df,
                        epochs=epochs,
                        seed=seed,
                        exp_name=exp_name,
                        output_dir=out_dir,
                        trainer_output_dir=trainer_output_dir,
                        teencode_flags_test=teencode_flags_test,
                        **params,
                    )
                    if exp.get("save_model") and save_model_dir and not smoke:
                        model_out = Path(save_model_dir) / f"{base_name}_seed{seed}"
                        model_out.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(model_out)
                        tokenizer.save_pretrained(model_out)
                        print(f"[SAVED MODEL] {model_out}")
                    del model, tokenizer
                else:
                    raise ValueError(f"Không hỗ trợ loại thí nghiệm: {kind}")
            except Exception as err:
                print(f"[ERROR] {exp_name} (seed={seed}): {err}. Đã ghi log: {log_path}")
                _log_error(log_path, exp_name, seed, err)
            finally:
                free_memory()

    return summarize_results(out_dir)


def parse_args():
    parser = argparse.ArgumentParser(description="Chạy hàng loạt thí nghiệm UIT-ViHSD.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Danh sách seed (mặc định: 42).")
    parser.add_argument("--output-dir", type=str, default="results", help="Thư mục lưu JSON/CSV/summary.")
    parser.add_argument("--save-model-dir", type=str, default=None, help="Thư mục lưu mô hình PhoBERT đầy đủ.")
    parser.add_argument("--trainer-output-dir", type=str, default="out_transformer")
    parser.add_argument("--smoke", action="store_true", help="Chạy thử nhanh 500 mẫu/split, 1 epoch.")
    parser.add_argument("--only", type=str, nargs="*", default=None, help="Chỉ chạy các thí nghiệm được nêu tên.")
    parser.add_argument("--summarize-only", action="store_true", help="Chỉ tổng hợp bảng từ JSON đã có.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.summarize_only:
        summarize_results(args.output_dir)
        return

    run_all(
        seeds=args.seeds,
        output_dir=args.output_dir,
        save_model_dir=args.save_model_dir,
        smoke=args.smoke,
        only=args.only,
        trainer_output_dir=args.trainer_output_dir,
    )


if __name__ == "__main__":
    main()
