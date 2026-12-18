# Mô hình 2: ResNet + attention + CTC (OCR biển số)

Mô hình OCR **viết từ đầu bằng PyTorch thuần** (`pretrained = False`), huấn luyện trên `lp_ocr_dataset_vi_clean/`.

- **Thống nhất với nhóm:** cách chia dữ liệu (`lp_ocr_dataset_vi_clean/labels/train_sub|val_sub|test.txt`) và **6 KPI đánh giá** (`src/metrics.py`).
- **Giống hệt Mô hình 1 (để so sánh công bằng):** tiền xử lý, tăng cường, lấy mẫu ký tự hiếm, 120 epoch (dùng chung mã `ocr/crnn_baseline/dataset.py`).
- **Thiết kế riêng của Mô hình 2:** kiến trúc (khối residual + attention, chọn qua 2 notebook khảo sát), lịch lr theo bước (warmup + cosine), dò siêu tham số riêng (`configs/resnet_bilstm_sa.yaml`).

Thứ tự notebook: **01–02 khảo sát để chọn mô hình** → **03 huấn luyện mô hình được chọn (L)**. Chạy lần lượt; mỗi notebook dùng kết quả của notebook trước.

| Notebook | Nội dung |
|---|---|
| `01_survey_models_resattn.ipynb` | khảo sát cấu hình ResNet + BiLSTM dự tính ban đầu (EMA, khởi tạo LSTM, zero-init nhánh residual) cạnh CRNN của Mô hình 1; 6 biến thể × 3 seed × 40 epoch (~1 giờ 15 phút T4) |
| `02_survey_attention_resattn.ipynb` | khảo sát attention trên cấu hình nền của 01: SE, CBAM, Transformer encoder, BiLSTM + self-attention; 5 biến thể × 3 seed × 40 epoch (~1 giờ 15 phút T4) → chọn 1 mô hình (L) |
| `03_train_resattn.ipynb` | huấn luyện mô hình L: A · dò siêu tham số → B · huấn luyện cuối 3 seed → C · chấm test 1 lần cuối (~4–4,5 giờ T4) |

## Cấu trúc
```text
ocr/resattn/
├── 01_survey_models_resattn.ipynb    # khảo sát cấu hình: EMA / khởi tạo / zero-init, CRNN tham chiếu (chỉ train_sub, val_sub)
├── 02_survey_attention_resattn.ipynb # khảo sát attention: SE / CBAM / Transformer / self-attention (chỉ train_sub, val_sub)
├── 03_train_resattn.ipynb            # mô hình L: A · HPO → B · huấn luyện cuối 3 seed → C · chấm test (Kaggle T4)
├── configs/
│   └── resnet_bilstm_sa.yaml    # config đầy đủ của mô hình L: dữ liệu, đầu vào, tăng cường, kiến trúc, huấn luyện, HPO, đánh giá
├── annotations/             # nhãn bổ sung KHÔNG có trong dataset
│   ├── test_lines.csv       # số dòng (1/2) gán tay cho 1.302 ảnh test → xem riêng biển bị cắt sai (dùng ở ocr/05_compare_models.ipynb)
│   └── val_sub_lines.csv    # số dòng (1/2) gán tay cho 746 ảnh val_sub
├── src/
│   ├── utils.py             # tìm dataset, đọc config, đọc & kiểm tra split của nhóm, seed
│   ├── charset.py           # 36 ký tự + CTC blank, giải mã greedy
│   ├── preprocess.py        # import tiền xử lý, tăng cường, bộ lấy mẫu ký tự hiếm của Mô hình 1 (ocr/crnn_baseline)
│   ├── dataset.py           # Dataset PyTorch (nạp ảnh vào RAM), collate CTC
│   ├── metrics.py           # 6 KPI của nhóm + đo số tham số & độ trễ + căn chỉnh lỗi (edit_ops)
│   ├── train.py             # train_one(): vòng huấn luyện · evaluate_checkpoint(): chấm 1 checkpoint
│   ├── hpo.py               # dò siêu tham số bằng Optuna
│   └── models/
│       ├── __init__.py      # giao diện build()
│       ├── resattn.py       # ResNet + SE/CBAM → BiLSTM/BiGRU/Transformer (+ self-attention) → CTC
│       └── crnn_m1.py       # tham chiếu: CRNN của Mô hình 1 trong vòng huấn luyện này (chỉ notebook 01)
├── outputs/                 # kết quả lần chạy 03 trên Kaggle (tải về): resnet_bilstm_sa_scratch__3013a05e/ với hpo/, seed_*/ (best.pt, results.csv, summary.json),
│                            #   KPI & dự đoán trên test, bảng tổng hợp; MANIFEST.csv = SHA-256 từng file
└── results/<EXP>__<mã config>/   # chạy trên máy: hpo/, seed_*/ (best.pt, results.csv, summary.json), bảng tổng hợp
```

## Dữ liệu & cách chia (theo nhóm)
```
train gốc (4.966) ── StratifiedGroupKFold ──► train_sub.txt (4.220) : huấn luyện
                     nhóm = biển số           val_sub.txt   (746)   : dò siêu tham số, chọn best.pt
                     phân tầng = type
val gốc (1.302)   ──────────────────────────► test.txt      (1.302) : ĐÓNG BĂNG, chỉ chấm 1 lần cuối
```
Mỗi lần huấn luyện đều chạy `verify_split()`: train_sub ∪ val_sub = train, test = val, không biển số nào nằm ở hai tập, mọi ảnh tồn tại. SHA-256 của 3 file split được ghi vào `summary.json` để biết kết quả chạy trên phiên bản split nào.

## Dữ liệu vào mô hình: dùng chung mã với Mô hình 1
Để so sánh công bằng với Mô hình 1 (CRNN baseline), `src/preprocess.py` **import trực tiếp** pipeline của Mô hình 1 (`ocr/crnn_baseline/dataset.py`), không chép lại, nên hai mô hình chỉ khác phần kiến trúc:

| Phần | Giống hệt Mô hình 1 |
|---|---|
| Tiền xử lý (`preprocess_plate`) | biển có w/h < 2,2 → cắt nửa trên/dưới (chồng lấn 5%) → ghép ngang 1 dải → 48×192, chuẩn hoá [-1, 1] |
| Tăng cường (`augment_plate`) | xoay ±4° · thu nhỏ-phóng lại hoặc mờ · nén JPEG · sáng/tương phản · nhiễu; cố định, không dò |
| Lấy mẫu ký tự hiếm (`build_rare_char_sampler`) | trọng số (trung vị tần suất / tần suất ký tự hiếm nhất)^0,35, chặn ở 4 |
| Số epoch bản cuối | 120 |

Đã kiểm tra: tensor đầu vào của 746 ảnh val_sub, ảnh tăng cường (cùng bộ sinh ngẫu nhiên) và trọng số lấy mẫu **trùng khớp tuyệt đối** với Mô hình 1.

Vẫn khác Mô hình 1 ngoài kiến trúc: lr đổi theo từng bước (warmup + cosine; Mô hình 1 đổi theo epoch), HPO 30 lần thử (Mô hình 1: lưới 6 cấu hình), 3 seed (Mô hình 1: 1 seed), latency tính cả giải mã CTC. Mô hình 2 không dùng EMA và khởi tạo LSTM/Linear giống Mô hình 1 (chọn ở notebook 01).

## Kiến trúc
```
ảnh 3×48×192 (biển 2 dòng đã cắt ghép) ─► ResNet (7 khối residual): 48×192 → 256 × 1 hàng × 48   (backbone)
                                       ─► chuỗi T = 48 ─► đầu chuỗi ─► CTC (37 lớp)
   resnet_bilstm_sa.yaml : đầu chuỗi = BiLSTM 2 tầng + 1 lớp self-attention (4 đầu, residual + LayerNorm)   9,01M tham số
```
Mô hình 1: 8,46M tham số. Self-attention cho mỗi bước của chuỗi nhìn toàn bộ 48 bước, vd nối hàng trên ↔ hàng dưới của biển 2 dòng đã cắt ghép. Khởi tạo: conv kaiming, LSTM/Linear xavier + orthogonal (như Mô hình 1), không zero-init nhánh residual.

```python
forward(x: Tensor[B, 3, 48, 192]) -> logits: Tensor[T=48, B, 37]      # chưa softmax, lớp 0 = blank
```

## Quy trình
**Khảo sát** (notebook 01, 02): mọi biến thể dùng chung siêu tham số tốt nhất của Mô hình 1, 3 seed × 40 epoch, so từng cặp cùng seed với mốc; "khác biệt rõ" = |Δ Strict EM trung bình| ≥ 2 điểm và cùng chiều ở cả 3 seed. Chỉ dùng train_sub và val_sub.

**Huấn luyện** (notebook 03, mô hình L chọn ở notebook 02):

| Giai đoạn | Nội dung | Dữ liệu |
|---|---|---|
| A · HPO | Optuna TPE, **30 lần thử × 50 epoch**, cắt sớm (MedianPruner, từ epoch 35), seed 42 | train_sub → val_sub |
| B · Huấn luyện cuối | bộ siêu tham số tốt nhất × **3 seed × 120 epoch** | train_sub, chọn best.pt trên val_sub |
| C · Chấm test | **1 lần duy nhất**, sau khi chốt mô hình và siêu tham số theo val_sub | test |

Không gian tìm kiếm (`hpo.space`): `lr`, `weight_decay`, `batch_size`, `warmup_epochs`, `model.dropout`. HPO lưu tiến độ vào `hpo/study.db`, bị ngắt thì chạy lại sẽ tiếp tục. Thư mục kết quả có dạng `<EXP>__<mã config>`: đổi config thì tự sang thư mục mới.

## 6 KPI (theo thống nhất của nhóm; chấm trên test, mean ± std qua 3 seed)
**Strict EM (%) · No-Space EM (%) · CER (%) · 1-NED (%) · 2-Line EM (%) · Params (M) / Latency (ms)**

Định nghĩa chi tiết ở đầu `src/metrics.py`. 2-Line EM xác định biển 2 dòng **theo tỉ lệ khung w/h < 2.2**, lấy trực tiếp từ mã Mô hình 1 (`load_split_dataframe`), nên KPI này so được trực tiếp với Mô hình 1. Tỉ lệ khung xếp sai số dòng ở 10,9% ảnh test so với nhãn gán tay (`annotations/`); sai lệch này như nhau cho cả hai mô hình. Nhãn gán tay chỉ dùng trong notebook so sánh (`ocr/05_compare_models.ipynb`) để xem riêng các biển bị cắt sai.

## Chạy trên Kaggle (`GPU T4`)
Mọi notebook tự `git clone` repo (đã gồm dataset, split của nhóm và mã Mô hình 1 dùng chung cho tiền xử lý).
1. Khảo sát: Import `ocr/resattn/01_survey_models_resattn.ipynb` → **GPU T4**, **Internet On** → **Save & Run All**. Xong thì làm tương tự với `02_survey_attention_resattn.ipynb`.
2. Huấn luyện: Import `ocr/resattn/03_train_resattn.ipynb` → **GPU T4**, **Internet On** → **Save & Run All** (~4–4,5 giờ).
3. Chấm test lần cuối: Add Input → Notebook Output của lần chạy trước, đặt `RUN_FINAL_TEST = True` → notebook bỏ qua HPO/seed đã xong, chỉ chấm test.

Khi chạy trên máy Windows: nếu DataLoader báo `libiomp5md.dll already initialized` (NumPy của Anaconda trộn PyTorch cài bằng pip), đặt `workers = 0`.

## Kết quả

### 01 · Khảo sát cấu hình
Commit `dc90368`, Tesla T4, 3 seed (42 / 123 / 2026) × 40 epoch, siêu tham số của Mô hình 1, chấm trên val_sub.

| Mã | Biến thể | Tham số (M) | Strict EM | CER | 1-NED | Epoch đạt EM ≥ 10% |
|---|---|---|---|---|---|---|
| A | CRNN của Mô hình 1 (tham chiếu) | 8,46 | **64,92 ± 0,15** | 9,29 ± 0,16 | 90,58 ± 0,19 | 7,0 |
| B | ResNet + BiLSTM, cấu hình ban đầu: EMA, khởi tạo mặc định, zero-init | 7,96 | 15,10 ± 10,82 | 29,60 ± 5,11 | 70,10 ± 5,08 | 37,0 |
| C | B, bỏ EMA | 7,96 | 39,32 ± 7,23 | 18,15 ± 2,52 | 81,77 ± 2,45 | 21,7 |
| D | C, khởi tạo như Mô hình 1 | 7,96 | 55,99 ± 1,70 | 12,50 ± 0,51 | 87,34 ± 0,55 | 12,0 |
| E | C, bỏ zero-init | 7,96 | 60,14 ± 2,79 | 10,93 ± 1,11 | 88,94 ± 1,06 | 13,3 |
| **F** | **C, khởi tạo như Mô hình 1, bỏ zero-init** | 7,96 | **64,12 ± 1,12** | 9,85 ± 0,35 | 89,96 ± 0,34 | 8,3 |

So sánh theo từng seed (Δ Strict EM, seed 42 / 123 / 2026):

| So sánh | Δ từng seed | Δ trung bình | Kết luận |
|---|---|---|---|
| C so với B (bỏ EMA) | +20,1 / +25,6 / +26,9 | +24,2 | tốt hơn rõ |
| F so với D | +8,2 / +8,7 / +7,5 | +8,1 | tốt hơn rõ |
| F so với E | +2,3 / +1,2 / +8,5 | +4,0 | tốt hơn rõ |
| F so với A (CRNN) | −1,2 / −1,6 / +0,4 | −0,8 | không rõ |

Nhận xét:
- **EMA:** train loss của B và C trùng khít, nên EMA không làm mô hình học kém đi; bộ trọng số EMA (decay 0,999, trễ khoảng 1.000 bước ≈ 15 epoch) được chấm điểm và đi chậm sau mô hình. Không thấy lợi ích nên config chính tắt EMA.
- **Khởi tạo:** khởi tạo LSTM như Mô hình 1 (xavier/orthogonal) và bỏ zero-init đều có ích; dùng cả hai (F) cho kết quả cao nhất, ổn định nhất và đạt EM ≥ 10% nhanh nhất.
- **So với CRNN:** F ngang Mô hình 1 (đường loss gần như chồng lên nhau) với ít tham số hơn. Để vượt Mô hình 1 cần phần đầu chuỗi tốt hơn, là nội dung của notebook 02.

**Chọn F** làm nền: `seq_init: xavier_orthogonal`, `zero_init_residual: false`, `ema: false`. F cũng là mốc R của notebook 02.

### 02 · Khảo sát attention
Commit `277d844`, Tesla T4, 3 seed (42 / 123 / 2026) × 40 epoch, siêu tham số của Mô hình 1, nền là F của notebook 01, chấm trên val_sub.

| Mã | Biến thể | Tham số (M) | Strict EM | CER | 1-NED | Epoch đạt EM ≥ 10% | s/epoch |
|---|---|---|---|---|---|---|---|
| R | ResNet + BiLSTM (mốc, = F của notebook 01) | 7,96 | 63,67 ± 0,75 | 9,94 ± 0,14 | 89,88 ± 0,11 | 8,3 | 4,84 |
| S | ResNet + SE + BiLSTM | 8,00 | 64,97 ± 0,54 | 9,63 ± 0,42 | 90,18 ± 0,42 | 8,0 | 5,18 |
| C | ResNet + CBAM + BiLSTM | 8,00 | 62,11 ± 1,21 | 10,59 ± 0,22 | 89,27 ± 0,21 | 10,0 | 6,34 |
| **T** | **ResNet + Transformer encoder 4 lớp** | 7,49 | **66,71 ± 1,02** | **9,10 ± 0,21** | **90,84 ± 0,18** | 7,3 | 5,02 |
| **L** | **ResNet + BiLSTM + 1 lớp self-attention** | 9,01 | **67,96 ± 0,84** | 9,12 ± 0,32 | 90,73 ± 0,31 | **5,3** | 5,03 |

So sánh theo từng seed (Δ Strict EM, seed 42 / 123 / 2026):

| So sánh | Δ từng seed | Δ trung bình | Kết luận |
|---|---|---|---|
| S so với R | +2,6 / +1,3 / 0,0 | +1,3 | không rõ |
| C so với R | −0,8 / −0,3 / −3,6 | −1,6 | không rõ (chậm hơn 31%) |
| T so với R | +2,8 / +3,0 / +3,4 | +3,0 | tốt hơn rõ |
| L so với R | +4,0 / +4,7 / +4,2 | +4,3 | tốt hơn rõ |
| L so với T | +1,2 / +1,7 / +0,8 | +1,3 | không rõ (L thắng 3/3 nhưng < 2 điểm) |
| L so với CRNN (A, notebook 01) | +2,3 / +3,2 / +3,6 | +3,0 | tốt hơn (so giữa hai lần chạy) |
| T so với CRNN (A, notebook 01) | +1,1 / +1,5 / +2,8 | +1,8 | nhỉnh hơn (so giữa hai lần chạy) |

Nhận xét:
- **Attention trên chuỗi có ích, attention trên kênh thì không:** SE chỉ nhỉnh hơn mốc và không đều giữa các seed; CBAM kém hơn và chậm hơn. Transformer (T) và self-attention sau BiLSTM (L) vượt mốc ở mọi seed.
- **Vượt CRNN của Mô hình 1:** với cùng siêu tham số và 40 epoch, L hơn CRNN khoảng 3 điểm, T hơn khoảng 1,8 điểm (A rất ổn định, ± 0,15, nên so giữa hai lần chạy vẫn đáng tin).
- **Nhiễu giữa các lần chạy:** R ở đây và F ở notebook 01 cùng cấu hình (hash `5fa669d6`) nhưng lệch 0,1–0,9 điểm mỗi seed, nên ngưỡng 2 điểm là hợp lý.
- **L so với T:** L có EM cao hơn ở cả 3 seed (+1,3, chưa đủ ngưỡng 2 điểm) và học nhanh nhất; T nhẹ hơn (7,49M so với 9,01M).

**Chọn 1 mô hình là L** (Strict EM trung bình cao nhất, tốt hơn rõ R, thắng T ở cả 3 seed, đạt EM ≥ 10% sớm nhất) để huấn luyện đầy đủ ở notebook 03: `configs/resnet_bilstm_sa.yaml`. T là phương án nhẹ hơn, không huấn luyện đầy đủ trong phạm vi này.

### 03 · Huấn luyện mô hình L
Commit `f1d022c`, Tesla T4, `configs/resnet_bilstm_sa.yaml` (9,01M tham số).

**A · Dò siêu tham số** (Optuna TPE, 30 lần thử × 50 epoch, seed 42, chấm trên val_sub): 3,06 giờ, 9 lần thử hoàn tất, 21 bị cắt sớm. Lần thử tốt nhất #26 đạt Strict EM 70,64 với lr 1,17e-3 · weight decay 8,3e-5 · batch 16 · warmup 5 · dropout 0,19. Batch 16 nhỏ hơn Mô hình 1 (64).

**B · Huấn luyện cuối** (3 seed × 120 epoch với bộ siêu tham số tốt nhất, chấm trên val_sub):

| | Tham số (M) | Strict EM | No-Space EM | CER | 1-NED | Strict EM từng seed (42 / 123 / 2026) |
|---|---|---|---|---|---|---|
| **Mô hình 2 · L** | 9,01 | **72,48 ± 0,41** | **72,48 ± 0,41** | **7,15 ± 0,10** | **92,73 ± 0,10** | 73,06 / 72,12 / 72,25 |
| Mô hình 1 · CRNN (1 seed) | 8,46 | 68,36 | 68,36 | 8,17 | 91,72 | |

Đường học ổn định giữa 3 seed, gần như đi ngang từ khoảng epoch 90–100, epoch tốt nhất trong khoảng 101–118; không thấy quá khớp.

**C · Chấm test** (1.302 ảnh, 6 KPI của nhóm, trung bình 3 seed):

| | Strict EM | No-Space EM | CER | 1-NED | 2-Line EM | Params (M) | Latency (ms) |
|---|---|---|---|---|---|---|---|
| **Mô hình 2 · L** | **71,79 ± 0,40** | **71,79 ± 0,40** | **6,66 ± 0,25** | **93,19 ± 0,26** | **67,76 ± 0,52** | 9,009 | 5,54 ± 0,17 ¹ |
| Mô hình 1 · CRNN (1 seed) | 70,05 | 70,05 | 7,26 | 92,55 | 66,33 | 8,463 | 3,21 ² |

¹ forward + giải mã CTC greedy, batch 1, T4. ² không gồm giải mã CTC, nên cột Latency **chưa so sánh trực tiếp được** với Mô hình 2; số đo lại cùng một cách cho cả hai mô hình ở `ocr/README.md`.

Nhận xét:
- **So với Mô hình 1 trên test:** L hơn ở mọi chỉ số độ chính xác (Strict EM +1,7 ≈ thêm 23 biển đúng, CER −0,6, 1-NED +0,6, 2-Line EM +1,4), đổi lại nhiều hơn khoảng 0,5M tham số. Mô hình 1 chỉ có 1 seed nên chưa biết độ dao động của nó.
- **Mức hơn trên test nhỏ hơn trên val_sub** (+1,7 so với +4,1): Mô hình 2 dò siêu tham số và chọn epoch tốt nhất trên val_sub nên số val_sub hơi lạc quan (L giảm 0,7 điểm từ val_sub sang test, Mô hình 1 tăng 1,7). Số dùng để báo cáo là số trên test.
