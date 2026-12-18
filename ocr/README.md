# OCR biển số (`ocr/`)

Đọc chuỗi ký tự trên ảnh biển số đã cắt, dữ liệu `lp_ocr_dataset_vi_clean/`.

## Cấu trúc
| Thư mục / notebook | Nội dung |
|---|---|
| `01_analyze.ipynb` | phân tích các vấn đề của dữ liệu gốc |
| `02_clean.ipynb` | làm sạch dữ liệu, ghi ra `lp_ocr_dataset_vi_clean/` (dùng `manual_review.json`) |
| `03_eda.ipynb` | phân phối dữ liệu, so sánh train ↔ val |
| `04_split_train_val.ipynb` | chia `train_sub` / `val_sub` / `test` (split chung của nhóm) |
| `05_compare_models.ipynb` | so sánh Mô hình 1 và Mô hình 2 trên test |
| `crnn_baseline/` | **Mô hình 1**: CRNN (CNN thường + BiLSTM 2 tầng + CTC) |
| `resattn/` | **Mô hình 2**: ResNet + BiLSTM 2 tầng + self-attention + CTC (xem `resattn/README.md`) |

## Quy ước chung của nhóm
- **Split** (`lp_ocr_dataset_vi_clean/labels/`): `train_sub` 4.220 ảnh (huấn luyện), `val_sub` 746 ảnh (chọn siêu tham số, chọn checkpoint), `test` 1.302 ảnh (đóng băng, chỉ chấm 1 lần cuối).
- **6 KPI:** Strict EM · No-Space EM · CER · 1-NED · 2-Line EM · Params (M) / Latency (ms).
- Hai mô hình dùng **chung mã** tiền xử lý (cắt ghép biển 2 dòng theo tỉ lệ khung < 2,2 → 48×192), tăng cường và lấy mẫu lại ký tự hiếm (`crnn_baseline/dataset.py`), cùng 120 epoch; chỉ khác kiến trúc và siêu tham số.

## So sánh Mô hình 1 và Mô hình 2 (`05_compare_models.ipynb`)
Commit `364bcfe`, Tesla T4. Chạy lại **cả hai mô hình trên cùng tập test** (1.302 ảnh, cùng tensor đầu vào). Kết quả chấm lại khớp hoàn toàn với kết quả chính thức: Mô hình 1 có 0/1.302 dự đoán khác `crnn_baseline/outputs/test_predictions.csv`; Strict EM của 3 seed Mô hình 2 trùng số ở `resattn/03_train_resattn.ipynb`.

Chạy trên Kaggle: Import notebook → **GPU T4**, **Internet On** → **Add Input → Notebook Output** của lần chạy `resattn/03_train_resattn` → Save & Run All. Checkpoint của Mô hình 1 có sẵn trong `crnn_baseline/outputs/deploy/`, của Mô hình 2 trong `resattn/outputs/`.

### 6 KPI trên test

| | Strict EM | No-Space EM | CER | 1-NED | 2-Line EM | Params (M) |
|---|---|---|---|---|---|---|
| Mô hình 1 · CRNN (1 seed) | 70,05 | 70,05 | 7,26 | 92,55 | 66,33 | 8,463 |
| **Mô hình 2 · ResNet + BiLSTM + SA** (3 seed) | **71,79 ± 0,40** | **71,79 ± 0,40** | **6,66 ± 0,25** | **93,19 ± 0,26** | **67,76 ± 0,52** | 9,009 |
| Chênh (2 − 1) | +1,74 | +1,74 | −0,60 | +0,64 | +1,43 | +0,55 |

Cả 3 seed của Mô hình 2 (Strict EM 71,58 / 71,43 / 72,35) đều hơn Mô hình 1 ở cả 5 chỉ số độ chính xác.

### Tốc độ và kích thước, đo cùng một cách
Cùng hàm đo, Tesla T4, batch 1, fp32, trung vị sau 50 lần khởi động.

| | Mô hình 1 | Mô hình 2 | 2 / 1 |
|---|---|---|---|
| Params · kích thước fp32 | 8,46M · 33,9 MB | 9,01M · 36,0 MB | × 1,06 |
| GPU · chỉ forward | 3,15 ms | 4,57 ms | × 1,45 |
| GPU · forward + giải mã CTC | 3,40 ms | 5,01 ms | × 1,47 |
| GPU · thông lượng lô 256 | 1.512 ảnh/s | 1.296 ảnh/s | × 0,86 |
| CPU (4 luồng) · forward + giải mã CTC | 29,9 ms | 29,2 ms | × 0,98 |

### Mức hơn có ý nghĩa thống kê không
So từng ảnh trên cùng 1.302 ảnh test:

| Seed Mô hình 2 | Cả hai đúng | Chỉ Mô hình 1 đúng | Chỉ Mô hình 2 đúng | Cả hai sai | Chênh | p McNemar |
|---|---|---|---|---|---|---|
| 42 | 854 | 58 | 78 | 312 | +20 ảnh | 0,103 |
| 123 | 847 | 65 | 83 | 307 | +18 ảnh | 0,162 |
| 2026 | 848 | 64 | 94 | 296 | +30 ảnh | 0,021 |

Bootstrap ghép cặp (10.000 lần lấy mẫu lại ảnh test, Mô hình 2 lấy trung bình 3 seed): chênh Strict EM **+1,74 điểm, KTC 95% [+0,18; +3,28]**; chênh CER **−0,60 điểm, KTC 95% [−0,97; −0,24]**.

### Strict EM theo nhóm ảnh
Mô hình 2 lấy trung bình 3 seed.

| Nhóm | n | Mô hình 1 | Mô hình 2 | Chênh |
|---|---|---|---|---|
| Biển 1 dòng (tỉ lệ khung) | 325 | 81,23 | 83,90 | +2,67 |
| Biển 2 dòng (tỉ lệ khung) | 977 | 66,33 | 67,76 | +1,43 |
| 1 dòng · bị cắt đôi (gán tay) | 141 | 19,86 | 22,70 | +2,84 |
| Ảnh cao < 20 px | 273 | 60,44 | 60,44 | 0,00 |
| Ảnh cao 20–29 px | 326 | 76,99 | 76,48 | −0,51 |
| Ảnh cao 30–44 px | 335 | 69,25 | 72,84 | +3,58 |
| Ảnh cao ≥ 45 px | 368 | 71,74 | 75,09 | +3,35 |
| `mb` | 126 | 84,13 | 92,86 | +8,73 |
| `type2` | 195 | 44,62 | 48,38 | +3,76 |
| `type1` · `car` · `type5` | 188 · 106 · 112 | 80,85 · 82,08 · 52,68 | 82,98 · 83,33 · 54,46 | +2,13 · +1,26 · +1,79 |
| `type3` · `type4` · `type7` | 161 · 219 · 180 | 81,37 · 71,23 · 71,67 | 80,75 · 71,08 · 70,19 | −0,62 · −0,15 · −1,48 |

### Dạng lỗi

| | Mô hình 1 | Mô hình 2 |
|---|---|---|
| Số ảnh sai | 390 | 367,3 |
| Tổng lỗi ký tự | 859 | 787,7 |
| Đọc nhầm · bỏ sót · thêm (% lỗi ký tự) | 88,5 · 8,4 · 3,1 | 92,6 · 4,4 · 3,1 |
| Đọc đúng chữ cái hiếm: X · N · V · R | 50,0 · 54,2 · 66,7 · 0,0 | 72,2 · 68,1 · 76,4 · 16,7 |

Các cặp nhầm nhiều nhất giống nhau ở hai mô hình: 8→6, 8→0, 6→5, 6→0, 8→9 (mỗi cặp 14–27 lần).

### Quá trình học
Strict EM trên val_sub: Mô hình 2 đạt 60% ở epoch 18 (Mô hình 1: epoch 25), tốt nhất 72,3% ở epoch 117 (Mô hình 1: 68,4% ở epoch 92). Mô hình 2 dùng batch 16 nên mỗi epoch cập nhật trọng số nhiều hơn khoảng 4 lần so với Mô hình 1 (batch 64).

### Nhận xét
- **Độ chính xác:** Mô hình 2 tốt hơn ở cả 5 chỉ số độ chính xác. Mức hơn ở CER chắc chắn (khoảng tin cậy 95% nằm hẳn dưới 0). Mức hơn ở Strict EM có ý nghĩa khi lấy trung bình 3 seed (khoảng tin cậy không chứa 0), nhưng xét riêng từng seed chỉ seed 2026 có p < 0,05. Mô hình 1 chỉ có 1 seed nên chưa tính được dao động do seed huấn luyện của Mô hình 1.
- **Chi phí:** Mô hình 2 nhiều hơn 6% tham số; trên GPU chậm hơn 1,47 lần khi chạy từng ảnh (5,0 ms so với 3,4 ms) và thông lượng giảm 14%; trên CPU tốc độ ngang nhau.
- **Mô hình 2 hơn ở đâu:** ảnh đủ lớn (cao ≥ 30 px: +3,4 đến +3,6 điểm), biển xe máy `mb` (+8,7), `type2` (+3,8); ít bỏ sót ký tự hơn khoảng một nửa và đọc chữ cái hiếm tốt hơn. Ảnh nhỏ (< 30 px) thì hai mô hình ngang nhau, và các cặp chữ số hay nhầm giống nhau: phần lỗi này do độ phân giải ảnh chứ không do kiến trúc.
- **Hạn chế chung của tiền xử lý:** so với số dòng gán tay (`resattn/annotations/`), ngưỡng tỉ lệ khung 2,2 **cắt đôi 141 biển 1 dòng** trên test và bỏ sót 1 biển 2 dòng. Ở nhóm bị cắt đôi, Mô hình 1 chỉ đọc đúng 19,9% và Mô hình 2 22,7%, so với 81,2% và 84,2% ở biển 1 dòng được xử lý đúng. Nếu nhóm này đạt như biển 1 dòng bình thường thì Strict EM của cả hai mô hình tăng khoảng 6–7 điểm; đây là hướng cải thiện lớn nhất, nhưng cần sửa tiền xử lý và huấn luyện lại cả hai mô hình.
