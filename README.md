# Phát hiện bình luận độc hại tiếng Việt (UIT-ViHSD)

Đồ án nghiên cứu bài toán **phát hiện bình luận độc hại tiếng Việt**, tập trung vào hai thách thức chính:
- Xử lý **teencode, từ viết tắt** trên mạng xã hội.
- Xử lý **dữ liệu mất cân bằng** giữa các nhãn.

## Dữ liệu
- Bộ dữ liệu: **UIT-ViHSD** (`sonlam1102/vihsd` trên Hugging Face).
- Gồm 3 nhãn: `CLEAN`, `OFFENSIVE`, `HATE`.

## Cấu trúc dự án
```text
vihsd-project/
├── src/
│   ├── __init__.py
│   ├── preprocess.py          # Tiền xử lý văn bản, chuẩn hóa teencode, tách từ
│   ├── data.py                # Tải và chuẩn bị dữ liệu UIT-ViHSD
│   ├── metrics.py             # Hàm đánh giá và lưu kết quả thực nghiệm
│   ├── train_svm.py           # Mô hình baseline TF-IDF + SVM
│   ├── train_bilstm.py        # Mô hình BiLSTM
│   ├── train_transformer.py   # Fine-tune mô hình Transformer (PhoBERT, ViSoBERT, ...)
│   ├── run_experiments.py     # Chạy thực nghiệm so sánh & ablation
│   ├── error_analysis.py      # Xuất mẫu lỗi và thống kê phân tích lỗi
│   └── demo.py                # Giao diện demo (Gradio)
├── tests/                     # Kiểm thử unit chạy trên CPU, không tải mô hình lớn
├── colab/
│   └── run_colab.ipynb        # Notebook chạy huấn luyện trên Google Colab (GPU)
├── reference/                 # Bản nháp tham khảo (không chạy trực tiếp)
├── requirements.txt
└── README.md
```

## Nguyên tắc thực nghiệm
- **Không rò rỉ dữ liệu test**: chỉ dùng tập `train` và `validation` (`dev`) để xây từ điển teencode, chọn siêu tham số và chọn mô hình tốt nhất.
- **Kiểm thử local**: chạy bằng `pytest` trên CPU, không yêu cầu GPU và không tải mô hình lớn.
- **Huấn luyện**: thực hiện trên Google Colab (GPU) thông qua notebook trong thư mục `colab/`.

## Cài đặt nhanh
```bash
pip install -r requirements.txt
```

## Kiểm thử
```bash
pytest
```
