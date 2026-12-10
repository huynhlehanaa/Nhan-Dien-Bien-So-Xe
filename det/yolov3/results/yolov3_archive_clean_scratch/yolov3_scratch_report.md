# Báo cáo Mốc Chuẩn — YOLOv3 Scratch (Pure PyTorch) trên `archive_clean/`

- **Thời điểm đánh giá:** `2026-12-06T03:04:33`
- **Tập đánh giá:** `archive_clean/val` (`1142` ảnh, `1310` biển số — 0% rò rỉ xe; `SHA-256: 50b60f8c2e5ab4cf...`)
- **Cấu hình:** `YOLOv3 chuẩn (Darknet-53 + FPN 3 scale + 9 Vanilla Anchors)`, `pretrained=False`, `imgsz=640`, `batch=32`, `epochs=150`, `SGD`, `flipud=0.0`, `fliplr=0.0`
- **Phần cứng đo FPS:** `Tesla T4` (`channels_last=False`, `AMP=True`, batch=1, benchmark=200 ảnh)

## 1. Bộ 7 chỉ số nền (Full `archive_clean/val`)

| Precision | Recall | mAP@50 | mAP@50-95 | Params (M) | GFLOPs | FPS (Inference) | FPS (End-to-End) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.9722** | **0.9540** | **0.9781** | **0.7043** | **61.529M** (61,529,119) | **154.55** | **47.72** | **14.33** |

## 2. Chi tiết theo từng lớp (`BSD` / `BSV`)

| Lớp | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | :---: | :---: | :---: | :---: |
| BSD | 0.9626 | 0.9550 | 0.9703 | 0.6562 |
| BSV | 0.9818 | 0.9530 | 0.9859 | 0.7525 |

## 3. Kết quả trên tập E2E-Clean Val (loại 79 ảnh trùng train OCR → 1063 ảnh, 1231 biển số)
- **Precision:** `0.9745` | **Recall:** `0.9526` | **mAP@50:** `0.9796` | **mAP@50-95:** `0.7032`

## 4. Phân rã độ trễ (ms / ảnh)
- Preprocess: `47.506 ms` | Inference: `20.957 ms` | Postprocess: `1.308 ms` | **Tổng:** `69.770 ms`
