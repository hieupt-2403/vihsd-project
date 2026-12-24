"""Tải, kiểm tra và thống kê dữ liệu UIT-ViHSD (chỉ báo cáo, không sửa dữ liệu)."""

import numpy as np

from src.preprocess import clean

DATASET_NAME = "sonlam1102/vihsd"
SPLITS = ("train", "validation", "test")
TEXT_COL = "free_text"
LABEL_COL = "label_id"
LABEL_NAMES = ["CLEAN", "OFFENSIVE", "HATE"]
VALID_LABELS = {0, 1, 2}


def validate_split(df, split_name):
    """Kiểm tra tên cột và giá trị nhãn; sai thì báo lỗi rõ ràng."""
    missing_cols = [c for c in (TEXT_COL, LABEL_COL) if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Split '{split_name}' thiếu cột bắt buộc: {missing_cols}. "
            f"Các cột hiện có: {list(df.columns)}"
        )

    if df[LABEL_COL].isna().any():
        n_na = int(df[LABEL_COL].isna().sum())
        raise ValueError(f"Split '{split_name}' có {n_na} giá trị NaN ở cột '{LABEL_COL}'.")

    # Kiểm tra từng nhãn phải là số nguyên nằm trong {0, 1, 2}
    raw_labels = df[LABEL_COL].unique().tolist()
    invalid = []
    for val in raw_labels:
        try:
            int_val = int(val)
            if float(val) != int_val or int_val not in VALID_LABELS:
                invalid.append(val)
        except (TypeError, ValueError):
            invalid.append(val)

    if invalid:
        raise ValueError(
            f"Split '{split_name}' có nhãn không hợp lệ ở cột '{LABEL_COL}': {invalid}. "
            f"Chỉ chấp nhận {sorted(VALID_LABELS)} (0=CLEAN, 1=OFFENSIVE, 2=HATE)."
        )


def load_vihsd(dataset_name=DATASET_NAME):
    """Tải bộ dữ liệu UIT-ViHSD (3 split: train, validation, test) và kiểm tra hợp lệ."""
    # Import bên trong hàm để các test không cần cài/tải Hugging Face datasets
    from datasets import load_dataset

    ds = load_dataset(dataset_name)
    missing_splits = [s for s in SPLITS if s not in ds]
    if missing_splits:
        raise ValueError(
            f"Dataset '{dataset_name}' thiếu split: {missing_splits}. "
            f"Các split hiện có: {list(ds.keys())}"
        )

    train_df, dev_df, test_df = [ds[s].to_pandas() for s in SPLITS]
    validate_split(train_df, "train")
    validate_split(dev_df, "validation")
    validate_split(test_df, "test")
    return train_df, dev_df, test_df


def get_teencode_flags(texts):
    """Đánh dấu True cho các câu bị từ điển teencode làm thay đổi.

    Tính một lần cho tập test để dùng chung giữa mọi mô hình.
    """
    return np.array(
        [clean(t, teen=True) != clean(t, teen=False) for t in texts],
        dtype=bool,
    )


def inspect_splits(train_df, dev_df, test_df):
    """In và trả về báo cáo chất lượng dữ liệu. Không xóa hay sửa dữ liệu gốc."""
    splits = [("train", train_df), ("validation", dev_df), ("test", test_df)]
    stats = {}

    # Chuẩn hóa không dùng teencode để so khớp trùng lặp ổn định hơn với NFC/khoảng trắng
    norm_train = [clean(t, teen=False) for t in train_df[TEXT_COL]]
    non_empty_train = [t for t in norm_train if t != ""]
    train_unique = set(non_empty_train)
    train_dups = len(non_empty_train) - len(train_unique)

    norm_test = [clean(t, teen=False) for t in test_df[TEXT_COL]]
    test_in_train = sum(1 for t in norm_test if t != "" and t in train_unique)

    for name, df in splits:
        n_total = len(df)
        labels = df[LABEL_COL].astype(int).to_numpy()
        counts = np.bincount(labels, minlength=len(LABEL_NAMES))
        ratios = {
            LABEL_NAMES[i]: round(float(counts[i] / n_total), 4) if n_total else 0.0
            for i in range(len(LABEL_NAMES))
        }

        norm_texts = [clean(t, teen=False) for t in df[TEXT_COL]]
        n_empty = sum(1 for t in norm_texts if t == "")
        n_teencode = int(get_teencode_flags(df[TEXT_COL]).sum())

        info = {
            "n_samples": n_total,
            "class_counts": {LABEL_NAMES[i]: int(counts[i]) for i in range(len(LABEL_NAMES))},
            "class_ratios": ratios,
            "n_empty": n_empty,
            "n_teencode_changed": n_teencode,
        }
        if name == "train":
            info["n_duplicates_in_train"] = train_dups
        if name == "test":
            info["n_overlap_with_train"] = test_in_train
        stats[name] = info

        print(f"=== Split: {name} ===")
        print(f"  Số mẫu: {n_total}")
        print(f"  Tỉ lệ lớp: {ratios} (số lượng: {info['class_counts']})")
        print(f"  Số câu rỗng: {n_empty}")
        print(f"  Số câu bị từ điển teencode làm thay đổi: {n_teencode}")
        if name == "train":
            print(f"  Số câu trùng trong train (không tính câu rỗng): {train_dups}")
        if name == "test":
            print(f"  Số câu test trùng với train (không tính câu rỗng): {test_in_train}")

    return stats
