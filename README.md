# Phát hiện bình luận độc hại tiếng Việt (UIT-ViHSD)

Đồ án nghiên cứu bài toán **phát hiện bình luận độc hại tiếng Việt**, tập trung vào:
- Tiền xử lý **teencode, từ viết tắt**, tiếng cười, ký tự lặp và Unicode NFD/NFC.
- So sánh các phương pháp xử lý **dữ liệu mất cân bằng** giữa 3 nhãn (`CLEAN`, `OFFENSIVE`, `HATE`).

## Dữ liệu
- Bộ dữ liệu: **UIT-ViHSD** (`sonlam1102/vihsd` trên Hugging Face).
- Gồm 3 split: `train`, `validation` (`dev`), `test`.
- Cột văn bản: `free_text`; cột nhãn: `label_id` (`0=CLEAN`, `1=OFFENSIVE`, `2=HATE`).

## Cấu trúc dự án
```text
vihsd-project/
├── src/
│   ├── __init__.py
│   ├── teencode.json          # Từ điển 20 mục teencode (chưa tối ưu, có mục mơ hồ như kg/k/vs/r)
│   ├── preprocess.py          # clean(text, teen, lowercase, collapse) và segment(text)
│   ├── data.py                # Tải/kiểm tra dữ liệu, gắn cờ teencode, báo cáo chất lượng
│   ├── metrics.py             # Accuracy, F1-macro, P/R/F1 từng lớp, F1 theo nhóm teencode, lưu JSON/CSV
│   ├── train_svm.py           # Baseline TF-IDF (1,2)-gram + LinearSVC (class_weight="balanced")
│   ├── train_bilstm.py        # BiLSTM 2 chiều + max pooling có mask padding + class weight sqrt
│   ├── train_transformer.py   # Fine-tune PhoBERT / ViSoBERT (none, weighted, focal, oversample)
│   ├── run_experiments.py     # Chạy lô thí nghiệm, resume theo file JSON, tổng hợp summary.csv
│   ├── error_analysis.py      # Chọn mô hình tốt nhất theo dev, xuất errors_100.csv, vẽ biểu đồ lỗi
│   └── demo.py                # Giao diện Gradio nạp mô hình đã lưu (không train lại)
├── tests/                     # Unit test chạy trên CPU (không tải mô hình lớn)
├── colab/
│   └── run_colab.ipynb        # Notebook chạy toàn bộ thực nghiệm trên Google Colab GPU
├── colabResult/               # Kết quả thật kéo về từ Colab (summary.csv, errors_100_filled.csv, ...)
├── reference/                 # Bản nháp tham khảo (không chạy trực tiếp)
├── requirements.txt
└── README.md
```

## Kết quả thực nghiệm thật (`colabResult/summary.csv`)

Nguồn số liệu: [summary.csv](colabResult/summary.csv). Các thí nghiệm 3 seed chạy với `seed=42,43,44`.

| Thí nghiệm | Số seed | `dev_f1_macro` | `test_acc` | `test_f1_macro` | `f1_CLEAN` | `f1_OFFENSIVE` | `f1_HATE` | `f1_teencode` | `f1_no_teencode` |
|---|---:|---|---|---|---|---|---|---|---|
| `svm` | 3 | `0.6143 ± 0.0000` | `0.8606 ± 0.0000` | `0.6208 ± 0.0000` | `0.9315 ± 0.0000` | `0.3812 ± 0.0000` | `0.5498 ± 0.0000` | `0.5738 ± 0.0000` | `0.6296 ± 0.0000` |
| `bilstm` | 3 | `0.6426 ± 0.0114` | `0.8505 ± 0.0032` | `0.6141 ± 0.0114` | `0.9246 ± 0.0015` | `0.3796 ± 0.0114` | `0.5381 ± 0.0236` | `0.5905 ± 0.0177` | `0.6174 ± 0.0098` |
| `visobert_full` | 3 | `0.6947 ± 0.0159` | `0.8718 ± 0.0029` | `0.6643 ± 0.0067` | `0.9378 ± 0.0015` | `0.4528 ± 0.0203` | `0.6022 ± 0.0022` | `0.6533 ± 0.0104` | `0.6644 ± 0.0062` |
| `phobert_full` (weighted) | 3 | `0.7156 ± 0.0008` | `0.8725 ± 0.0024` | `0.6806 ± 0.0038` | `0.9383 ± 0.0014` | `0.4591 ± 0.0108` | `0.6445 ± 0.0016` | `0.6416 ± 0.0089` | `0.6854 ± 0.0030` |
| `phobert_imb_none` | 3 | `0.7184 ± 0.0071` | `0.8809 ± 0.0011` | `0.6808 ± 0.0022` | `0.9422 ± 0.0005` | `0.4556 ± 0.0111` | `0.6445 ± 0.0049` | `0.6459 ± 0.0085` | `0.6854 ± 0.0030` |
| `phobert_imb_focal` | 3 | `0.7153 ± 0.0112` | `0.8803 ± 0.0021` | `0.6781 ± 0.0065` | `0.9424 ± 0.0008` | `0.4386 ± 0.0193` | `0.6533 ± 0.0006` | `0.6580 ± 0.0058` | `0.6801 ± 0.0072` |
| `phobert_imb_oversample` | 3 | `0.7194 ± 0.0112` | `0.8750 ± 0.0011` | `0.6758 ± 0.0019` | `0.9388 ± 0.0005` | `0.4483 ± 0.0018` | `0.6404 ± 0.0048` | `0.6535 ± 0.0136` | `0.6776 ± 0.0027` |
| `phobert_no_seg` | 3 | `0.7119 ± 0.0028` | `0.8625 ± 0.0134` | `0.6705 ± 0.0100` | `0.9321 ± 0.0075` | `0.4620 ± 0.0033` | `0.6175 ± 0.0239` | `0.6464 ± 0.0177` | `0.6722 ± 0.0090` |
| `phobert_no_teen` | 1 | `0.7095 (1 seed)` | `0.8689 (1 seed)` | `0.6793 (1 seed)` | `0.9353 (1 seed)` | `0.4611 (1 seed)` | `0.6416 (1 seed)` | `0.6524 (1 seed)` | `0.6818 (1 seed)` |

### Các thí nghiệm chưa có đủ trong `colabResult/summary.csv`
- `phobert_no_teen`: mới chạy **1 seed** (`42`), chưa đủ 3 seed.
- `phobert_no_lowercase`, `phobert_no_collapse`, `visobert_no_teen`: **chưa có kết quả** trong `colabResult/summary.csv`.

### Nhận xét thận trọng theo độ lệch giữa các seed
- **Kết luận được (chênh lệch lớn hơn hẳn `std`)**:
  - `phobert_full` vượt rõ rệt `visobert_full` (`+0.0163` F1-macro test, `max std = 0.0067`), `svm` (`+0.0598`), và `bilstm` (`+0.0665`).
- **Không đủ cơ sở kết luận (chênh lệch nhỏ hơn hoặc xấp xỉ `std`)**:
  - `svm` vs `bilstm` trên `test_f1_macro` (`0.6208` vs `0.6141 ± 0.0114`, chênh `0.0067 < 0.0114`).
  - Trong nhóm xử lý mất cân bằng trên PhoBERT (`none`, `weighted`, `focal`, `oversample`), trên `dev_f1_macro` chênh lệch lớn nhất chỉ `0.0041` (nhỏ hơn `std = 0.0112` của `focal`/`oversample`). Trên `test_f1_macro`, `phobert_full` (`0.6806`) và `phobert_imb_none` (`0.6808`) gần như bằng nhau.
  - `phobert_full` vs `phobert_no_teen` trên `test_f1_macro` (`0.6806 ± 0.0038` vs `0.6793`, chênh `0.0013` và `no_teen` chỉ có 1 seed).
  - `phobert_full` vs `phobert_no_seg` trên `test_f1_macro` (`0.6806 ± 0.0038` vs `0.6705 ± 0.0100`, chênh `0.0101` xấp xỉ `std = 0.0100`).

## Phân tích lỗi thủ công (100 câu test đoán sai)

Nguồn: [errors_100_filled.csv](colabResult/errors_100_filled.csv) và biểu đồ [error_distribution.png](colabResult/error_distribution.png).

| Nhóm lỗi (`nhom_loi`) | Số câu | Tỉ lệ |
|---|---:|---:|
| `teencode_chinh_ta` | 29 | 29% |
| `thieu_ngu_canh` | 18 | 18% |
| `mia_mai_an_du` | 17 | 17% |
| `ranh_gioi_OFF_HATE` | 11 | 11% |
| `chinh_tri_xa_hoi_nhay_cam` | 10 | 10% |
| `tu_tuc_ngu_canh_hai` | 8 | 8% |
| `nghi_ngo_nhan` | 7 | 7% |
| **Tổng** | **100** | **100%** |

## Nguyên tắc thực nghiệm
- **Không rò rỉ dữ liệu test**: từ vựng BiLSTM, TF-IDF, trọng số lớp, `oversample`, chọn epoch tốt nhất và chọn mô hình tốt nhất đều chỉ dùng `train`/`validation`.
- **Kiểm thử local**: chạy bằng `pytest` trên CPU, không tải mô hình lớn.
- **Huấn luyện**: thực hiện trên Google Colab (T4 GPU) qua `colab/run_colab.ipynb`.

## Cách chạy lại

### 1. Kiểm thử trên máy local (CPU)
```bash
pip install numpy pandas scikit-learn pytest
python -m pytest -v
```
*(2 test `focal_loss` trong `tests/test_transformer.py` sẽ tự `SKIP` nếu máy chưa cài `torch`.)*

### 2. Chạy thực nghiệm trên Google Colab (GPU)
1. Nén dự án (từ `d:\NLP\vihsd-project`):
   ```powershell
   Compress-Archive -Path src, tests, colab, requirements.txt, README.md -DestinationPath ..\project.zip -Force
   ```
2. Tải `project.zip` lên Google Drive tại `My Drive/vihsd-project/project.zip`.
3. Mở `colab/run_colab.ipynb` trên Colab, chọn **Runtime → T4 GPU**, chạy lần lượt từng ô (mount Drive → giải nén → cài `requirements.txt` → kiểm tra GPU → `pytest -v` → `--smoke` → chạy thật).
   - Chạy nhiều seed:
     ```bash
     python -m src.run_experiments --seeds 42 43 44 --output-dir "/content/drive/MyDrive/vihsd-project/results" --save-model-dir "/content/drive/MyDrive/vihsd-project/models"
     ```
   - Chạy tiếp nếu mất phiên: chạy lại đúng lệnh trên, các thí nghiệm đã có file `*_seed*.json` sẽ tự động bỏ qua.

### 3. Phân tích lỗi
```bash
# Xuất 100 câu test đoán sai từ mô hình có dev_f1_macro cao nhất
python -m src.error_analysis --results-dir "/content/drive/MyDrive/vihsd-project/results" --output-csv errors_100.csv

# Vẽ biểu đồ sau khi tự điền nhom_loi
python -m src.error_analysis --plot-csv errors_100_filled.csv --output-png error_distribution.png
```

### 4. Demo Gradio (nạp mô hình đã lưu, không train lại)
```bash
python -m src.demo --model-dir "/content/drive/MyDrive/vihsd-project/models/phobert_full_seed42" --share
```

## Hạn chế hiện tại
- Từ điển `src/teencode.json` (20 mục) còn thô và có mục mơ hồ (`kg` biến `"50 kg"` thành `"50 không"`, `k`, `vs`, `r`, `ng`, `nx`). Trong dữ liệu hiện có, `phobert_full` có `f1_teencode` thấp hơn `phobert_no_teen` (`0.6416 ± 0.0089` vs `0.6524` với 1 seed).
- Thiếu 3 thí nghiệm ablation/bổ sung (`phobert_no_lowercase`, `phobert_no_collapse`, `visobert_no_teen`) và `phobert_no_teen` mới có 1 seed.
- Trong workspace hiện chưa có thư mục `results/` chứa các file JSON/CSV gốc từng seed, chỉ có bảng tổng hợp `colabResult/summary.csv`.
- `src/data.py` chỉ báo cáo số câu rỗng và số câu trùng giữa `train`/`test`, chưa thực hiện thí nghiệm đối chứng loại bỏ trùng lặp.
- `src/run_experiments.py` chỉ lưu trọng số của `phobert_full`; `src/demo.py` mặc định `seg=True` (nếu nạp `visobert_full` phải truyền `--no-seg`).
- Lớp `OFFENSIVE` vẫn là điểm yếu nhất của mọi mô hình (`f1_OFFENSIVE` chỉ khoảng `0.38`–`0.46`).
