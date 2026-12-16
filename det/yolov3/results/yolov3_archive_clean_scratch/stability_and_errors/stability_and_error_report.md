# Báo cáo Đánh giá Độ ổn định Mô hình (1 Seed) & Phân tích Lỗi — YOLOv3 Scratch (`archive_clean/val`)

- **Thời điểm đánh giá:** `2026-12-06T17:42:00`
- **Checkpoint:** `best.pt` (`seed=42`, `pretrained=False`, YOLOv3 chuẩn Darknet-53 chưa custom)
- **Tập đánh giá:** `archive_clean/val` (`1142` ảnh, `1310` biển số — 0% rò rỉ xe)

---

## 1. Phương pháp 1 — Bootstrap Confidence Interval 95% (`B = 1000` lần lấy mẫu có hoàn lại)

| Chỉ số (Full Val, n=1142) | Điểm gốc | Bootstrap Mean ± Std | 95% Confidence Interval | Bán kính CI (±) |
| :--- | :---: | :---: | :---: | :---: |
| **Precision** | **0.9655** | 0.9639 ± 0.0082 | `[0.9428 – 0.9770]` | ±0.0171 |
| **Recall** | **0.9511** | 0.9535 ± 0.0078 | `[0.9370 – 0.9691]` | ±0.0160 |
| **mAP@50** | **0.9734** | 0.9731 ± 0.0058 | **`[0.9608 – 0.9835]`** | **±0.0113** |
| **mAP@50-95** | **0.6916** | 0.6935 ± 0.0072 | **`[0.6795 – 0.7069]`** | **±0.0137** |

- **E2E-Clean Val (`n=1063`, loại 79 ảnh trùng OCR):** `mAP@50 = 0.9724 [95% CI: 0.9614 – 0.9850]`, `mAP@50-95 = 0.6873 [95% CI: 0.6762 – 0.7040]`

> **Kết luận PP1:** Khoảng tin cậy 95% hẹp (`mAP@50 ±0.0113`, `mAP@50-95 ±0.0137`) chứng minh hiệu năng mô hình ổn định cao trước biến động lấy mẫu dữ liệu.

---

## 2. Phương pháp 2 — Độ ổn định Hội tụ Giai đoạn cuối (Tail-Epoch Stability)

*(Phân tích 15 epoch cuối: Ep 136 → 150, Best Epoch = 115)*

| Metric | Mean ± Std | CV (%) | [Min, Max] | Trend Slope/ep | Best Epoch (Δ vs Mean) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Val mAP@50 | 0.9896 ± 0.0005 | 0.05% | [0.9890, 0.9905] | -0.000050 | 0.9896 (-0.0000) |
| Val mAP@50-95 | 0.7136 ± 0.0022 | 0.30% | [0.7108, 0.7178] | +0.000354 | 0.7208 (+0.0072) |
| Val Precision | 0.9716 ± 0.0046 | 0.47% | [0.9647, 0.9755] | +0.000703 | 0.9793 (+0.0077) |
| Val Recall | 0.9691 ± 0.0060 | 0.62% | [0.9643, 0.9774] | -0.001026 | 0.9611 (-0.0080) |
| Val box_loss | 2.0460 ± 0.0002 | 0.01% | [2.0457, 2.0463] | -0.000044 | 2.0473 (+0.0012) |
| Val obj_loss | 0.0658 ± 0.0002 | 0.27% | [0.0655, 0.0662] | -0.000034 | 0.0658 (+0.0000) |
| Val total_loss | 2.1128 ± 0.0004 | 0.02% | [2.1122, 2.1134] | -0.000082 | 2.1143 (+0.0015) |

---

## 3. Phương pháp 3 — Độ ổn định theo Phân nhóm & Đường cong F1–Confidence

### 3A. Theo Nguồn Camera *(gồm cụm không bias `Tgmt + Dieu + Hung`)*
| Nguồn | Ảnh | GT Boxes | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dieu | 128 | 210 | 0.9238 | 0.9845 | **0.9837** | **0.6707** |
| Hung | 107 | 193 | 0.9192 | 0.8946 | **0.9069** | **0.6395** |
| Tgmt | 219 | 219 | 0.9350 | 0.9134 | **0.9395** | **0.6269** |
| carlong | 264 | 264 | 0.9901 | 0.9904 | **0.9893** | **0.7520** |
| greenpack | 424 | 424 | 1.0000 | 1.0000 | **0.9967** | **0.8268** |
| UNBIASED (Tgmt+Dieu+Hung) | 454 | 622 | 0.9298 | 0.9007 | **0.9374** | **0.6324** |

### 3B. Theo Kích thước Biển số
| Kích thước | GT Boxes | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Small (<0.5% img) | 130 | 0.8783 | 0.9487 | **0.9468** | **0.6529** |
| Medium (0.5%-2.5%) | 369 | 0.9688 | 0.9654 | **0.9767** | **0.6403** |
| Large (>=2.5% img) | 811 | 0.9733 | 0.9634 | **0.9819** | **0.7541** |

### 3C. Độ nhạy Ngưỡng Confidence (F1–Confidence Curve)
- **Peak F1 (@IoU=0.50):** **`0.9611`** tại `conf* = 0.99`
- **Vùng đỉnh phẳng (`F1 >= Peak - 0.02`):** `conf ∈ [0.78, 0.99]` (**độ rộng = `0.21`**)
- Vùng đỉnh phẳng rộng cho thấy mô hình phân tách rõ biển số với nền và không bị nhạy cảm quá mức khi đổi ngưỡng cắt.

---

## 4. Tóm tắt Chẩn đoán Lỗi (`conf >= 0.25`)
- **Khớp đúng (`IoU >= 0.50`):** `1307/1310` (99.77%), trong đó **Khớp chặt (`IoU >= 0.85`):** `860` và **Location Error (`0.50..0.85`):** `447` (34.12%).
- **False Positive (FP):** `322` ca | **False Negative (FN):** `3` ca.
