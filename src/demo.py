"""Giao diện Gradio nạp mô hình đã lưu (không train lại) và dự đoán bình luận độc hại."""

import argparse

from src.data import LABEL_NAMES
from src.preprocess import clean, segment


def preprocess_for_inference(text, teen=True, seg=True, lowercase=True, collapse=True):
    """Tiền xử lý văn bản đầu vào giống hệt lúc huấn luyện."""
    normalized = clean(text, teen=teen, lowercase=lowercase, collapse=collapse)
    if seg:
        return segment(normalized)
    return normalized


def load_saved_model(model_dir):
    """Nạp tokenizer và mô hình đã lưu từ đĩa (không huấn luyện lại)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device).eval()
    return model, tokenizer, device


def build_predictor(model_dir, teen=True, seg=True, lowercase=True, collapse=True, max_length=128):
    """Tạo hàm dự đoán trả về (văn bản sau chuẩn hóa, dict xác suất 3 lớp)."""
    import torch

    model, tokenizer, device = load_saved_model(model_dir)

    def predict(text):
        processed = preprocess_for_inference(
            text, teen=teen, seg=seg, lowercase=lowercase, collapse=collapse
        )
        if not processed:
            return "", {name: 0.0 for name in LABEL_NAMES}

        encoded = tokenizer(
            processed,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        ).to(device)

        with torch.no_grad():
            probs = model(**encoded).logits.softmax(dim=-1)[0].cpu().tolist()

        return processed, {name: float(p) for name, p in zip(LABEL_NAMES, probs)}

    return predict


def launch_demo(
    model_dir,
    teen=True,
    seg=True,
    lowercase=True,
    collapse=True,
    max_length=128,
    share=False,
):
    """Khởi chạy giao diện Gradio."""
    import gradio as gr

    predict = build_predictor(
        model_dir=model_dir,
        teen=teen,
        seg=seg,
        lowercase=lowercase,
        collapse=collapse,
        max_length=max_length,
    )

    demo = gr.Interface(
        fn=predict,
        inputs=gr.Textbox(label="Bình luận tiếng Việt", lines=3, placeholder="Nhập bình luận cần kiểm tra..."),
        outputs=[
            gr.Textbox(label="Văn bản sau chuẩn hóa"),
            gr.Label(num_top_classes=len(LABEL_NAMES), label="Xác suất dự đoán 3 lớp"),
        ],
        title="Phát hiện bình luận độc hại tiếng Việt (UIT-ViHSD)",
        description=f"Mô hình đã lưu: {model_dir} | teen={teen}, seg={seg}, lowercase={lowercase}, collapse={collapse}",
    )
    demo.launch(share=share)


def parse_args():
    parser = argparse.ArgumentParser(description="Chạy demo Gradio từ mô hình đã lưu.")
    parser.add_argument("--model-dir", type=str, required=True, help="Thư mục mô hình đã lưu (vd: models/phobert_full_seed42).")
    parser.add_argument("--teen", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seg", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lowercase", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--collapse", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--share", action="store_true", help="Tạo link chia sẻ tạm thời (hữu ích trên Colab).")
    return parser.parse_args()


def main():
    args = parse_args()
    launch_demo(
        model_dir=args.model_dir,
        teen=args.teen,
        seg=args.seg,
        lowercase=args.lowercase,
        collapse=args.collapse,
        max_length=args.max_length,
        share=args.share,
    )


if __name__ == "__main__":
    main()
