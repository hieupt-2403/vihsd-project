"""Fine-tune và đánh giá mô hình Transformer (PhoBERT, ViSoBERT) bằng Hugging Face Trainer."""

import argparse
import inspect
import random

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.data import LABEL_COL, LABEL_NAMES, TEXT_COL, get_teencode_flags, load_vihsd
from src.metrics import compute_metrics, save_run
from src.preprocess import clean, segment

MODEL_DEFAULT_SEG = {
    "vinai/phobert-base-v2": True,
    "uitnlp/visobert": False,
}
IMBALANCE_MODES = ("none", "weighted", "focal", "oversample")


def resolve_seg(model_name, seg_arg):
    """Xác định có tách từ hay không theo mặc định của model nếu user không chỉ định."""
    if seg_arg is not None:
        return seg_arg
    return MODEL_DEFAULT_SEG.get(model_name, True)


def prepare_texts(texts, teen=True, seg=True, lowercase=True, collapse=True):
    """Làm sạch theo các cờ bật/tắt độc lập và tùy chọn tách từ."""
    cleaned = [
        clean(t, teen=teen, lowercase=lowercase, collapse=collapse)
        for t in texts
    ]
    if seg:
        return [segment(t) for t in cleaned]
    return cleaned


def compute_class_weights(y_train, num_classes=len(LABEL_NAMES)):
    """Tính trọng số lớp giống BiLSTM: sqrt(N / (3 * số mẫu từng lớp))."""
    counts = np.bincount(np.asarray(y_train, dtype=int), minlength=num_classes)
    safe_counts = np.maximum(counts, 1)
    return np.sqrt(counts.sum() / (num_classes * safe_counts)).astype(np.float32)


def focal_loss(logits, targets, gamma=2.0):
    """Focal loss không kèm trọng số lớp. Khi gamma=0 cho kết quả bằng cross entropy."""
    import torch
    import torch.nn.functional as F

    ce = F.cross_entropy(logits, targets, reduction="none")
    pt = torch.exp(-ce)
    return (((1.0 - pt) ** gamma) * ce).mean()


def oversample_train(train_df, seed=42):
    """Nhân mẫu các lớp thiểu số CHỈ trong tập train để cân bằng với lớp đông nhất.

    Không thay đổi DataFrame gốc và không đụng tới dev/test.
    """
    counts = train_df[LABEL_COL].value_counts()
    max_count = int(counts.max())

    parts = []
    for label, group in train_df.groupby(LABEL_COL, sort=True):
        parts.append(group)
        needed = max_count - len(group)
        if needed > 0:
            extra = group.sample(n=needed, replace=True, random_state=seed + int(label))
            parts.append(extra)

    return (
        pd.concat(parts, ignore_index=True)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )


def build_training_args(
    output_dir,
    epochs=4,
    lr=2e-5,
    weight_decay=0.01,
    batch_size=32,
    seed=42,
    use_fp16=False,
):
    """Tạo TrainingArguments tương thích nhiều phiên bản transformers."""
    from transformers import TrainingArguments

    params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"

    kwargs = {
        "output_dir": str(output_dir),
        "num_train_epochs": epochs,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": max(batch_size * 2, 32),
        eval_key: "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 1,
        "load_best_model_at_end": True,
        "metric_for_best_model": "f1_macro",
        "greater_is_better": True,
        "fp16": use_fp16,
        "report_to": "none",
        "seed": seed,
    }
    return TrainingArguments(**kwargs)


def run_transformer(
    train_df,
    dev_df,
    test_df,
    model_name="vinai/phobert-base-v2",
    imbalance="none",
    teen=True,
    seg=None,
    lowercase=True,
    collapse=True,
    epochs=4,
    lr=2e-5,
    weight_decay=0.01,
    batch_size=32,
    max_length=128,
    focal_gamma=2.0,
    seed=42,
    exp_name=None,
    output_dir="results",
    trainer_output_dir="out_transformer",
    teencode_flags_test=None,
):
    """Fine-tune Transformer trên train, chọn epoch theo dev F1-macro, lưu kết quả."""
    if imbalance not in IMBALANCE_MODES:
        raise ValueError(f"imbalance phải thuộc {IMBALANCE_MODES}, nhận được: {imbalance!r}")

    import torch
    import torch.nn.functional as F
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        DataCollatorWithPadding,
        Trainer,
        set_seed,
    )

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    set_seed(seed)

    use_seg = resolve_seg(model_name, seg)
    if exp_name is None:
        short = model_name.split("/")[-1]
        exp_name = f"{short}_{imbalance}"

    # Chỉ nhân mẫu trên train khi chọn oversample; không kèm trọng số lớp
    fit_train_df = oversample_train(train_df, seed=seed) if imbalance == "oversample" else train_df

    y_train = fit_train_df[LABEL_COL].astype(int).to_numpy()
    y_dev = dev_df[LABEL_COL].astype(int).to_numpy()
    y_test = test_df[LABEL_COL].astype(int).to_numpy()

    if teencode_flags_test is None:
        teencode_flags_test = get_teencode_flags(test_df[TEXT_COL])

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def make_dataset(df, labels):
        texts = prepare_texts(
            df[TEXT_COL],
            teen=teen,
            seg=use_seg,
            lowercase=lowercase,
            collapse=collapse,
        )
        ds = Dataset.from_dict({"text": texts, "label": labels.tolist()})
        return ds.map(
            lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
            batched=True,
            remove_columns=["text"],
        )

    train_ds = make_dataset(fit_train_df, y_train)
    dev_ds = make_dataset(dev_df, y_dev)
    test_ds = make_dataset(test_df, y_test)

    class_weights = None
    if imbalance == "weighted":
        class_weights = torch.tensor(compute_class_weights(y_train), dtype=torch.float32)

    class CustomTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            if imbalance == "weighted" and class_weights is not None:
                loss = F.cross_entropy(logits, labels, weight=class_weights.to(logits.device))
            elif imbalance == "focal":
                loss = focal_loss(logits, labels, gamma=focal_gamma)
            else:
                # Chế độ "none" hoặc "oversample" đều dùng cross entropy chuẩn
                loss = F.cross_entropy(logits, labels)
            return (loss, outputs) if return_outputs else loss

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL_NAMES),
    )

    training_args = build_training_args(
        output_dir=trainer_output_dir,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        batch_size=batch_size,
        seed=seed,
        use_fp16=torch.cuda.is_available(),
    )

    def hf_compute_metrics(eval_pred):
        preds = eval_pred.predictions.argmax(axis=-1)
        return {
            "f1_macro": float(
                f1_score(eval_pred.label_ids, preds, labels=[0, 1, 2], average="macro", zero_division=0)
            )
        }

    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=dev_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=hf_compute_metrics,
    )

    trainer.train()

    dev_pred = trainer.predict(dev_ds).predictions.argmax(axis=-1)
    test_pred = trainer.predict(test_ds).predictions.argmax(axis=-1)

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
        extra={
            "model": model_name,
            "imbalance": imbalance,
            "focal_gamma": focal_gamma if imbalance == "focal" else None,
            "teen": teen,
            "seg": use_seg,
            "lowercase": lowercase,
            "collapse": collapse,
            "epochs": epochs,
            "lr": lr,
            "weight_decay": weight_decay,
            "batch_size": batch_size,
            "max_length": max_length,
            "n_train_used": len(fit_train_df),
        },
    )

    print(
        f"[{exp_name} | seed={seed}] dev_f1_macro={dev_metrics['f1_macro']:.4f} "
        f"| test_acc={test_metrics['accuracy']:.4f} "
        f"| test_f1_macro={test_metrics['f1_macro']:.4f} "
        f"| teencode_f1={test_metrics['f1_macro_teencode']} "
        f"| no_teencode_f1={test_metrics['f1_macro_no_teencode']}"
    )
    print(f"Đã lưu: {json_path} và {csv_path}")
    return model, tokenizer, dev_metrics, test_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune Transformer (PhoBERT/ViSoBERT) trên UIT-ViHSD.")
    parser.add_argument("--model", type=str, default="vinai/phobert-base-v2")
    parser.add_argument("--imbalance", choices=IMBALANCE_MODES, default="none")
    parser.add_argument("--teen", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seg", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--lowercase", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--collapse", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--smoke", action="store_true", help="Chạy thử nhanh: 500 mẫu/split, 1 epoch.")
    parser.add_argument("--exp-name", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--trainer-output-dir", type=str, default="out_transformer")
    return parser.parse_args()


def main():
    args = parse_args()
    train_df, dev_df, test_df = load_vihsd()

    epochs = args.epochs
    if args.smoke:
        train_df = train_df.head(500).reset_index(drop=True)
        dev_df = dev_df.head(500).reset_index(drop=True)
        test_df = test_df.head(500).reset_index(drop=True)
        epochs = 1
        print(f"[SMOKE] train={len(train_df)}, dev={len(dev_df)}, test={len(test_df)}, epochs={epochs}")

    exp_name = args.exp_name
    if args.smoke and exp_name is not None and not exp_name.endswith("_smoke"):
        exp_name = f"{exp_name}_smoke"

    run_transformer(
        train_df=train_df,
        dev_df=dev_df,
        test_df=test_df,
        model_name=args.model,
        imbalance=args.imbalance,
        teen=args.teen,
        seg=args.seg,
        lowercase=args.lowercase,
        collapse=args.collapse,
        epochs=epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        max_length=args.max_length,
        seed=args.seed,
        exp_name=exp_name,
        output_dir=args.output_dir,
        trainer_output_dir=args.trainer_output_dir,
    )


if __name__ == "__main__":
    main()
