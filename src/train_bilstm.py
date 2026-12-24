"""Huấn luyện và đánh giá mô hình BiLSTM cho UIT-ViHSD."""

import argparse
from collections import Counter
import random

import numpy as np
from sklearn.metrics import f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import LABEL_COL, LABEL_NAMES, TEXT_COL, get_teencode_flags, load_vihsd
from src.metrics import compute_metrics, save_run
from src.preprocess import clean, segment


def set_seed(seed):
    """Đặt seed cho random, numpy và torch để tái lập kết quả."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_texts(texts, teen=True, seg=True):
    """Làm sạch và tùy chọn tách từ tiếng Việt."""
    cleaned = [clean(t, teen=teen) for t in texts]
    if seg:
        return [segment(t) for t in cleaned]
    return cleaned


def build_vocab(train_texts, min_freq=2):
    """Xây từ vựng CHỈ từ tập train: 0=<pad>, 1=<unk>."""
    freq = Counter(word for text in train_texts for word in text.split())
    words = [word for word, count in freq.items() if count >= min_freq]
    return {word: idx + 2 for idx, word in enumerate(words)}


def encode_texts(texts, vocab, max_len=100):
    """Chuyển danh sách câu sang tensor ID có padding về max_len."""
    out = torch.zeros(len(texts), max_len, dtype=torch.long)
    for i, text in enumerate(texts):
        # Nếu câu rỗng thì đặt [<unk>] để tránh mask toàn bộ hàng khi max pooling
        ids = [vocab.get(w, 1) for w in text.split()][:max_len] or [1]
        out[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    return out


def compute_class_weights(y_train, num_classes=len(LABEL_NAMES)):
    """Tính trọng số lớp: sqrt(N / (3 * số mẫu từng lớp))."""
    counts = np.bincount(y_train, minlength=num_classes)
    safe_counts = np.maximum(counts, 1)
    weights = np.sqrt(counts.sum() / (num_classes * safe_counts))
    return torch.tensor(weights, dtype=torch.float32)


class BiLSTMClassifier(nn.Module):
    """BiLSTM 2 chiều + max pooling có mask padding."""

    def __init__(self, vocab_size, emb_dim=200, hidden_dim=128, dropout=0.4, num_classes=3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        h, _ = self.lstm(self.emb(x))
        # Gán giá trị rất nhỏ tại vị trí padding (id=0) để max pooling bỏ qua padding
        mask = (x == 0).unsqueeze(-1)
        h = h.masked_fill(mask, -1e9).max(dim=1).values
        return self.fc(self.drop(h))


def predict_bilstm(model, x_tensor, device, batch_size=256):
    """Dự đoán nhãn cho tensor đầu vào theo batch."""
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in x_tensor.split(batch_size):
            logits = model(batch.to(device))
            preds.append(logits.argmax(dim=-1).cpu())
    return torch.cat(preds).numpy()


def run_bilstm(
    train_df,
    dev_df,
    test_df,
    teen=True,
    seg=True,
    weighted=True,
    epochs=8,
    batch_size=64,
    lr=1e-3,
    max_len=100,
    seed=42,
    exp_name="bilstm",
    output_dir="results",
    teencode_flags_test=None,
):
    """Huấn luyện BiLSTM, giữ epoch có F1-macro dev cao nhất và lưu kết quả."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_train_text = prepare_texts(train_df[TEXT_COL], teen=teen, seg=seg)
    X_dev_text = prepare_texts(dev_df[TEXT_COL], teen=teen, seg=seg)
    X_test_text = prepare_texts(test_df[TEXT_COL], teen=teen, seg=seg)

    y_train = train_df[LABEL_COL].astype(int).to_numpy()
    y_dev = dev_df[LABEL_COL].astype(int).to_numpy()
    y_test = test_df[LABEL_COL].astype(int).to_numpy()

    # Tính cờ teencode một lần trên tập test để dùng chung giữa mọi mô hình
    if teencode_flags_test is None:
        teencode_flags_test = get_teencode_flags(test_df[TEXT_COL])

    # Xây từ vựng và trọng số lớp CHỈ từ train
    vocab = build_vocab(X_train_text, min_freq=2)
    X_train = encode_texts(X_train_text, vocab, max_len=max_len)
    X_dev = encode_texts(X_dev_text, vocab, max_len=max_len)
    X_test = encode_texts(X_test_text, vocab, max_len=max_len)

    class_weights = compute_class_weights(y_train).to(device) if weighted else None
    loss_fn = nn.CrossEntropyLoss(weight=class_weights)

    model = BiLSTMClassifier(
        vocab_size=len(vocab) + 2,
        emb_dim=200,
        hidden_dim=128,
        dropout=0.4,
        num_classes=len(LABEL_NAMES),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(X_train, torch.tensor(y_train, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )

    best_f1 = -1.0
    best_epoch = 0
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            logits = model(bx.to(device))
            loss = loss_fn(logits, by.to(device))
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)

        avg_loss = total_loss / max(len(X_train), 1)
        dev_pred = predict_bilstm(model, X_dev, device)
        dev_f1 = float(f1_score(y_dev, dev_pred, labels=[0, 1, 2], average="macro", zero_division=0))
        print(f"Epoch {epoch}/{epochs} | train_loss={avg_loss:.4f} | dev_f1_macro={dev_f1:.4f}")

        if dev_f1 > best_f1:
            best_f1 = dev_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    dev_pred = predict_bilstm(model, X_dev, device)
    test_pred = predict_bilstm(model, X_test, device)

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
            "model": "BiLSTM",
            "teen": teen,
            "seg": seg,
            "weighted": weighted,
            "epochs": epochs,
            "best_epoch": best_epoch,
            "vocab_size": len(vocab) + 2,
            "max_len": max_len,
            "batch_size": batch_size,
            "lr": lr,
            "device": str(device),
        },
    )

    print(
        f"[{exp_name} | seed={seed}] best_epoch={best_epoch} "
        f"| dev_f1_macro={dev_metrics['f1_macro']:.4f} "
        f"| test_acc={test_metrics['accuracy']:.4f} "
        f"| test_f1_macro={test_metrics['f1_macro']:.4f} "
        f"| teencode_f1={test_metrics['f1_macro_teencode']} "
        f"| no_teencode_f1={test_metrics['f1_macro_no_teencode']}"
    )
    print(f"Đã lưu: {json_path} và {csv_path}")
    return model, vocab, dev_metrics, test_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện BiLSTM trên UIT-ViHSD.")
    parser.add_argument("--smoke", action="store_true", help="Chạy thử nhanh: 500 mẫu/split, 1 epoch.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-len", type=int, default=100)
    parser.add_argument("--no-teen", action="store_true", help="Tắt chuẩn hóa teencode.")
    parser.add_argument("--no-seg", action="store_true", help="Tắt tách từ underthesea.")
    parser.add_argument("--no-weighted", action="store_true", help="Tắt trọng số lớp.")
    parser.add_argument("--exp-name", type=str, default="bilstm")
    parser.add_argument("--output-dir", type=str, default="results")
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

    exp_name = f"{args.exp_name}_smoke" if args.smoke and not args.exp_name.endswith("_smoke") else args.exp_name
    run_bilstm(
        train_df=train_df,
        dev_df=dev_df,
        test_df=test_df,
        teen=not args.no_teen,
        seg=not args.no_seg,
        weighted=not args.no_weighted,
        epochs=epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_len=args.max_len,
        seed=args.seed,
        exp_name=exp_name,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
