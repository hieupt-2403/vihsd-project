"""Chọn mô hình tốt nhất theo dev F1-macro, xuất mẫu lỗi và vẽ biểu đồ phân bố nhóm lỗi."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import LABEL_COL, LABEL_NAMES, TEXT_COL
from src.preprocess import TEEN, clean


def select_best_experiment(results_dir, preferred_seed=42):
    """Chọn thí nghiệm có trung bình dev F1-macro cao nhất (KHÔNG dùng tập test).

    Trả về: (best_exp_name, chosen_seed, preds_csv_path, mean_dev_f1)
    """
    res_dir = Path(results_dir)
    json_files = sorted(res_dir.glob("*_seed*.json"))
    if not json_files:
        raise FileNotFoundError(f"Không tìm thấy file *_seed*.json nào trong: {res_dir}")

    grouped = {}
    for path in json_files:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        exp_name = payload["experiment"]
        seed = int(payload["seed"])
        dev_f1 = float(payload["dev"]["f1_macro"])
        preds_csv = res_dir / f"{exp_name}_seed{seed}_preds.csv"
        grouped.setdefault(exp_name, []).append((seed, dev_f1, preds_csv))

    best_exp = None
    best_mean = -1.0
    for exp_name, entries in grouped.items():
        mean_dev_f1 = float(np.mean([e[1] for e in entries]))
        if mean_dev_f1 > best_mean:
            best_mean = mean_dev_f1
            best_exp = exp_name

    # Ưu tiên preferred_seed nếu có file dự đoán; nếu không thì lấy seed có dev F1 cao nhất
    candidates = grouped[best_exp]
    preferred = [e for e in candidates if e[0] == preferred_seed and e[2].exists()]
    if preferred:
        chosen_seed, _, preds_csv = preferred[0]
    else:
        existing = [e for e in candidates if e[2].exists()]
        if not existing:
            raise FileNotFoundError(f"Không tìm thấy file *_preds.csv cho mô hình tốt nhất: {best_exp}")
        chosen_seed, _, preds_csv = max(existing, key=lambda e: e[1])

    return best_exp, chosen_seed, preds_csv, best_mean


def _make_hint(text, true_label, pred_label):
    """Gợi ý sơ bộ bằng luật đơn giản; người đọc vẫn cần tự gán nhom_loi và giai_thich."""
    raw = str(text) if text is not None else ""
    words = clean(raw, teen=False).split()
    if any(w in TEEN for w in words):
        return "teencode/viết tắt"
    if len(words) <= 4:
        return "thiếu ngữ cảnh"
    if {true_label, pred_label} == {"OFFENSIVE", "HATE"}:
        return "ranh giới OFFENSIVE/HATE"
    return ""


def export_error_sample(results_dir, output_csv="errors_100.csv", n=100, seed=42):
    """Lấy tối đa n câu test đoán sai từ mô hình tốt nhất theo dev và xuất CSV utf-8-sig."""
    best_exp, chosen_seed, preds_csv, mean_dev_f1 = select_best_experiment(
        results_dir, preferred_seed=seed
    )
    print(
        f"Mô hình tốt nhất trên dev: {best_exp} (mean_dev_f1={mean_dev_f1:.4f}) "
        f"| dùng file: {preds_csv.name} (seed={chosen_seed})"
    )

    df = pd.read_csv(preds_csv, encoding="utf-8-sig")
    test_df = df[df["split"] == "test"].copy()
    err_df = test_df[test_df[LABEL_COL].astype(int) != test_df["pred_id"].astype(int)].copy()

    if len(err_df) == 0:
        print("Không có câu test nào đoán sai.")
        out = pd.DataFrame(columns=["free_text", "that", "doan", "goi_y", "nhom_loi", "giai_thich"])
    else:
        sample = err_df.sample(n=min(n, len(err_df)), random_state=seed)
        that_names = [LABEL_NAMES[int(i)] for i in sample[LABEL_COL]]
        doan_names = [LABEL_NAMES[int(i)] for i in sample["pred_id"]]
        hints = [
            _make_hint(t, y, p)
            for t, y, p in zip(sample[TEXT_COL], that_names, doan_names)
        ]
        out = pd.DataFrame(
            {
                "free_text": sample[TEXT_COL].fillna("").tolist(),
                "that": that_names,
                "doan": doan_names,
                "goi_y": hints,
                "nhom_loi": "",
                "giai_thich": "",
            }
        )

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"Đã xuất {len(out)} câu lỗi (trong tổng số {len(err_df)} câu sai) -> {out_path}")
    return out_path, out


def plot_error_distribution(filled_csv, output_png="error_distribution.png"):
    """Đọc file errors_100.csv đã tự điền nhom_loi và vẽ biểu đồ phân bố nhóm lỗi."""
    import matplotlib.pyplot as plt

    df = pd.read_csv(filled_csv, encoding="utf-8-sig")
    df["nhom_loi"] = df["nhom_loi"].fillna("").astype(str).str.strip()
    done = df[df["nhom_loi"] != ""].copy()

    if done.empty:
        raise ValueError("Chưa có dòng nào được điền cột 'nhom_loi'.")

    counts = done["nhom_loi"].value_counts().sort_values(ascending=True)
    total = int(counts.sum())
    print(f"\n=== PHÂN BỐ NHÓM LỖI ({total} câu đã gán nhãn) ===")
    for group, cnt in counts.sort_values(ascending=False).items():
        print(f"  {group}: {cnt} ({cnt / total * 100:.1f}%)")
        examples = done[done["nhom_loi"] == group].head(3)
        for _, row in examples.iterrows():
            print(f"    - [{row['that']} -> {row['doan']}] {row['free_text']}")

    fig, ax = plt.subplots(figsize=(8, max(4, len(counts) * 0.55)))
    counts.plot.barh(ax=ax, color="#4C78A8")
    ax.set_title("Phân bố nhóm lỗi (UIT-ViHSD)")
    ax.set_xlabel("Số lượng câu")
    ax.set_ylabel("Nhóm lỗi")
    for i, val in enumerate(counts.values):
        ax.text(val + max(counts.values) * 0.01, i, str(val), va="center")

    fig.tight_layout()
    out_path = Path(output_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Đã lưu biểu đồ: {out_path}")
    return counts, out_path


def parse_args():
    parser = argparse.ArgumentParser(description="Phân tích lỗi cho UIT-ViHSD.")
    parser.add_argument("--results-dir", type=str, default="results", help="Thư mục chứa *_seed*.json và *_preds.csv.")
    parser.add_argument("--output-csv", type=str, default="errors_100.csv")
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot-csv", type=str, default=None, help="Đường dẫn file CSV đã điền nhom_loi để vẽ biểu đồ.")
    parser.add_argument("--output-png", type=str, default="error_distribution.png")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.plot_csv:
        plot_error_distribution(args.plot_csv, output_png=args.output_png)
    else:
        export_error_sample(
            results_dir=args.results_dir,
            output_csv=args.output_csv,
            n=args.n,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
