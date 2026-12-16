# YOLOv3 Baseline Scratch (Pure PyTorch) — Tích hợp trong `Nhan-Dien-Bien-So-Xe/det/`

Pipeline huấn luyện & chẩn đoán **YOLOv3 chuẩn (Darknet-53 + FPN 3 scale + 9 Anchor gốc Redmon 2018)** code thuần PyTorch từ đầu (*chưa custom, `pretrained=False`*) trên đúng tập dữ liệu sạch của nhóm **`archive_clean/`** (`3,389 train / 1,142 val`, **100% zero vehicle leakage**).

## Tối ưu tốc độ (chạy gọn ~2.5 – 3.5 giờ cho 150 epochs trên Kaggle `GPU T4 x2`)
- **True Multi-GPU DDP (`torchrun --standalone --nproc_per_node=2 -m src.train_ddp`):** dùng NCCL DistributedDataParallel thật (`batch = 16 × 2 = 32`), loại bỏ hoàn toàn bottleneck copy 246 MB trọng số qua PCIe mỗi batch của `DataParallel`!
- **Mở khóa cuDNN nhanh tối đa (`cudnn.deterministic = False`, `cudnn.benchmark = True`):** mở khóa nhân TensorCore/Winograd trên T4 (~2× nhanh hơn).
- **RAM Cache (`cache_ram="auto"`):** nạp & resize sẵn toàn bộ ảnh vào RAM → **0 đọc đĩa / 0 giải nén PNG** trong suốt quá trình train.
- **Giảm 5× I/O đĩa (`save_last_every = 5`)** + **`VAL_EVERY_N_EPOCHS = 5`** *(tự về `1` ở 15 epoch cuối `close_mosaic`)* + slim `best.pt` (`246 MB`).
- **Đọc trực tiếp nhãn polygon 4 góc `archive_clean/`** và tự động đo đồng thời cả:
  - **Full `archive_clean/val`** (`1,142` ảnh — khớp bảng điểm toàn nhóm), và
  - **E2E-Clean `val`** (`1,063` ảnh, đã loại 79 ảnh trùng tập train OCR trong `e2e_eval_exclude.csv`).

## Cấu trúc thư mục theo thí nghiệm (`<EXP_NAME>` — hỗ trợ đa seed & bản Custom)
```text
det/yolov3/
├── configs/
│   └── yolov3_control_setup.yaml               # Baseline gốc (experiment.name = yolov3_archive_clean_scratch)
├── src/                                        # Mã nguồn dùng chung (model, loss, dataset, metrics, stability, train_ddp, utils)
├── checkpoints/<EXP_NAME>/                     # (.gitignore chặn) best.pt, last.pt, results.csv
└── results/<EXP_NAME>/                         # (Đẩy lên GitHub) toàn bộ kết quả & báo cáo của từng thí nghiệm
    ├── results.csv, checkpoint_info.json
    ├── yolov3_scratch_report.md, yolov3_scratch_metrics.{csv,json}
    ├── training_curves.png, sample_val_predictions.png
    └── stability_and_errors/                   # Toàn bộ kết quả 3 PP ổn định & ảnh lỗi từ Notebook 06
```
> **Khi chạy seed mới hoặc YOLOv3 custom:** tạo 1 file YAML mới trong `configs/` với `experiment.name` mới (ví dụ `yolov3_baseline_s123`, `yolov3_custom_v1_ciou`) và gán vào `CONFIG_OVERRIDE` trong Notebook `05` / `06` — toàn bộ `checkpoints/<EXP_NAME>/` và `results/<EXP_NAME>/` sẽ tự tách riêng, không ghi đè mốc baseline cũ.

## Danh sách Notebook (đánh số tiếp từ `det/03_eda.ipynb` theo quy ước nhóm)
1. `det/04_yolov3_control_setup.ipynb` — Xác minh `archive_clean/` (`train/val`), khóa mã SHA-256 & chẩn đoán độ khớp 9 anchor gốc YOLOv3.
2. `det/05_yolov3_baseline_scratch.ipynb` — Huấn luyện YOLOv3 thuần PyTorch (Kaggle `2×T4` true NCCL DDP + RAM cache, 150 epochs) & đánh giá đủ 7 chỉ số nền (*tự chạy độc lập được luôn trên Kaggle Commit mà không cần chạy `04` trước!*).
3. `det/06_yolov3_error_analysis.ipynb` — Đánh giá độ ổn định mô hình cho thí nghiệm 1 seed bằng **3 phương pháp chuẩn** (**Bootstrap 95% CI** `B = 1,000` trên Full Val & E2E-Clean Val, **Tail-Epoch Stability** 15 epoch cuối từ `results.csv`, **Subgroup Consistency** theo camera `Tgmt/Dieu/Hung` + lớp + kích thước & **F1–Confidence Plateau**) kết hợp phân tích độ rơi 10 ngưỡng IoU và xuất ảnh **FP / FN / Location Error** + zoom-in cận cảnh.

## Hướng dẫn chạy trên Kaggle `GPU T4 x2` (Khuyên dùng — chạy nền, tắt máy đi ngủ!)
1. Nén thư mục `Nhan-Dien-Bien-So-Xe/archive_clean/` thành 1 Kaggle Dataset (ví dụ `biensoxe-archive-clean`).
2. Tạo Notebook mới trên Kaggle → **File → Import Notebook** chọn `det/05_yolov3_baseline_scratch.ipynb` (đã tự đóng gói toàn bộ `src/*.py` & config bên trong, **không cần upload code rời**!).
3. Bên phải Kaggle:
   - **Accelerator:** chọn **`GPU T4 x2`**
   - **Add Input:** gắn Dataset `biensoxe-archive-clean` vừa tạo
   - **Persistence:** bật `Variables and Files` (tùy chọn)
4. Bấm **Save Version → Save & Run All (Commit)** → Kaggle tự chạy nền toàn bộ 150 epochs (~2.5–3.5 giờ) và lưu sẵn `best.pt`, `last.pt`, `results.csv`, `yolov3_scratch_metrics.{json,csv,md}` vào **Output** của phiên!
5. Sau khi xong, tạo notebook Import `det/06_yolov3_error_analysis.ipynb`, **Add Input** thêm chính **Output của Notebook 05** + `biensoxe-archive-clean` rồi bấm Run (chạy chỉ ~2–3 phút trên GPU T4 để xuất đủ báo cáo 3 phương pháp ổn định + ảnh lỗi)!
