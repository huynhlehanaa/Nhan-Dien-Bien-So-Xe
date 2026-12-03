# BienSoXe: nhận dạng biển số xe Việt Nam

Pipeline gồm 2 bước, mỗi bước dùng một dataset riêng:

```
ảnh toàn cảnh ─► detector (archive) ─► cắt & nắn biển ─► OCR (lp_ocr_dataset_vi) ─► "51F 590.11"
```

## Cấu trúc
```
BienSoXe/
├── ocr/                        bài toán OCR
│   ├── 01_analyze.ipynb          phân tích các vấn đề của dữ liệu gốc
│   ├── 02_clean.ipynb            quy trình làm sạch: từng bước có trực quan hoá, cuối cùng ghi lp_ocr_dataset_vi_clean/
│   ├── 03_eda.ipynb              phân phối dữ liệu, so sánh train ↔ val
│   └── manual_review.json        quyết định từ việc duyệt bằng mắt (02_clean dùng file này)
├── det/                        bài toán phát hiện biển số, cấu trúc giống ocr/
├── utils/
│   ├── lp_utils.py               đọc nhãn, tính số đo ảnh, vẽ lưới ảnh, style biểu đồ
│   └── det_utils.py              xử lý polygon 4 góc: sắp thứ tự góc, cắt & nắn biển, vẽ box
├── lp_ocr_dataset_vi/          dữ liệu OCR gốc, không chỉnh sửa
├── lp_ocr_dataset_vi_clean/    dữ liệu OCR đã làm sạch (README + reports/)
├── archive/                    dữ liệu detection gốc, không chỉnh sửa
└── archive_clean/              dữ liệu detection đã làm sạch (README + reports/ + dataset.yaml)
```

Các notebook huấn luyện sau này đặt trong `ocr/` và `det/`, đánh số tiếp từ `04_…`.
Notebook chạy được ở mọi thư mục con: thư mục gốc dự án được xác định bằng cách tìm `utils/lp_utils.py`.

## Thứ tự chạy
`ocr/01` → `ocr/02` → `ocr/03`, rồi `det/01` → `det/02` → `det/03`.
Chỉ `02_clean` ghi dữ liệu ra đĩa, và chỉ khi đặt `WRITE_OUTPUT = True`.
`det/02_clean` cần chạy **sau** `ocr/02_clean`. Lý do: hai dataset dùng chung ảnh gốc, nên `det/02_clean` ghép biển với `lp_ocr_dataset_vi_clean` để lấy chữ trên biển, rồi dùng chữ đó để gom các ảnh cùng xe vào cùng split. Nó cũng tạo danh sách ảnh cần loại khi đánh giá end-to-end (`archive_clean/reports/e2e_eval_exclude.csv`).

## Môi trường
Dùng kernel **Anaconda** (`D:\Anaconda3`), môi trường này đã có `opencv`, `numpy`, `pandas`, `matplotlib`, `pillow`, `ipykernel`.
