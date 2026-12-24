"""Huấn luyện và đánh giá mô hình baseline TF-IDF + LinearSVC cho UIT-ViHSD."""

import argparse

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from src.data import LABEL_COL, TEXT_COL, get_teencode_flags, load_vihsd
from src.metrics import compute_metrics, save_run
from src.preprocess import clean, segment


def prepare_texts(texts, teen=True, seg=True):
    """Làm sạch và tùy chọn tách từ tiếng Việt."""
    cleaned = [clean(t, teen=teen) for t in texts]
    if seg:
        return [segment(t) for t in cleaned]
    return cleaned


def build_svm_pipeline(C=0.5, seed=42):
    """Tạo pipeline TF-IDF (1,2)-gram từ + LinearSVC cân bằng lớp."""
    return make_pipeline(
        TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True,
            token_pattern=r"\S+",
        ),
        LinearSVC(C=C, class_weight="balanced", random_state=seed),
    )


def run_svm(
    train_df,
    dev_df,
    test_df,
    teen=True,
    seg=True,
    C=0.5,
    seed=42,
    exp_name="svm",
    output_dir="results",
    teencode_flags_test=None,
):
    """Huấn luyện SVM trên train, đánh giá trên dev/test và lưu kết quả."""
    X_train = prepare_texts(train_df[TEXT_COL], teen=teen, seg=seg)
    X_dev = prepare_texts(dev_df[TEXT_COL], teen=teen, seg=seg)
    X_test = prepare_texts(test_df[TEXT_COL], teen=teen, seg=seg)

    y_train = train_df[LABEL_COL].astype(int).to_numpy()
    y_dev = dev_df[LABEL_COL].astype(int).to_numpy()
    y_test = test_df[LABEL_COL].astype(int).to_numpy()

    # Tính cờ teencode một lần trên tập test để dùng chung giữa mọi mô hình
    if teencode_flags_test is None:
        teencode_flags_test = get_teencode_flags(test_df[TEXT_COL])

    model = build_svm_pipeline(C=C, seed=seed)
    model.fit(X_train, y_train)

    dev_pred = model.predict(X_dev)
    test_pred = model.predict(X_test)

    dev_metrics = compute_metrics(y_dev, dev_pred)
    test_metrics = compute_metrics(y_test, test_pred, teencode_flags=teencode_flags_test)

    json_path, csv_path = save_run(
        exp_name=exp_name,
        seed=seed,
        dev_metrics=dev_metrics,
        test_metrics=test_metrics,
        dev_df=dev_df,
        test_df=test_df,
        dev_pred=dev_pred,
        test_pred=test_pred,
        output_dir=output_dir,
        teencode_flags_test=teencode_flags_test,
        extra={"model": "TF-IDF+LinearSVC", "C": C, "teen": teen, "seg": seg},
    )

    print(f"[{exp_name} | seed={seed}] dev_f1_macro={dev_metrics['f1_macro']:.4f} "
          f"| test_acc={test_metrics['accuracy']:.4f} "
          f"| test_f1_macro={test_metrics['f1_macro']:.4f} "
          f"| teencode_f1={test_metrics['f1_macro_teencode']} "
          f"| no_teencode_f1={test_metrics['f1_macro_no_teencode']}")
    print(f"Đã lưu: {json_path} và {csv_path}")
    return model, dev_metrics, test_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện TF-IDF + LinearSVC trên UIT-ViHSD.")
    parser.add_argument("--smoke", action="store_true", help="Chạy thử nhanh với 500 mẫu mỗi split.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--C", type=float, default=0.5)
    parser.add_argument("--no-teen", action="store_true", help="Tắt chuẩn hóa teencode.")
    parser.add_argument("--no-seg", action="store_true", help="Tắt tách từ underthesea.")
    parser.add_argument("--exp-name", type=str, default="svm")
    parser.add_argument("--output-dir", type=str, default="results")
    return parser.parse_args()


def main():
    args = parse_args()
    train_df, dev_df, test_df = load_vihsd()

    if args.smoke:
        train_df = train_df.head(500).reset_index(drop=True)
        dev_df = dev_df.head(500).reset_index(drop=True)
        test_df = test_df.head(500).reset_index(drop=True)
        print(f"[SMOKE] train={len(train_df)}, dev={len(dev_df)}, test={len(test_df)}")

    exp_name = f"{args.exp_name}_smoke" if args.smoke and not args.exp_name.endswith("_smoke") else args.exp_name
    run_svm(
        train_df=train_df,
        dev_df=dev_df,
        test_df=test_df,
        teen=not args.no_teen,
        seg=not args.no_seg,
        C=args.C,
        seed=args.seed,
        exp_name=exp_name,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
