# archive_clean

Bản đã làm sạch của `archive/archive`, dataset **phát hiện biển số** (YOLO, polygon 4 góc). Dữ liệu gốc không bị sửa.
Tạo lại bằng notebook `det/02_clean.ipynb` (đặt `WRITE_OUTPUT = True`). Các quyết định duyệt thủ công nằm trong `det/manual_review.json`.

## Định dạng
- `images/{train,val}/*.png` và `labels/{train,val}/*.txt`, mỗi dòng có dạng `cls x1 y1 x2 y2 x3 y3 x4 y4` (toạ độ đã chuẩn hoá về [0,1])
- Lớp: `0 = BSD` (biển dài 1 dòng), `1 = BSV` (biển vuông 2 dòng)
- **4 góc luôn theo thứ tự `TL, TR, BR, BL`** (theo chiều kim đồng hồ, bắt đầu từ góc trên-trái của biển). Có thể dùng trực tiếp `warpPerspective` để nắn biển cho OCR.
- `dataset.yaml` đã sửa lại để dùng đường dẫn tương đối và bỏ tập `test` không tồn tại.

## Số lượng
| | Gốc | Sạch |
|---|---|---|
| Ảnh train / val | 3.433 / 1.145 | 3.389 / 1.142 |
| Box | 5.200 | 5.153 |

## Đã xử lý gì
| Vấn đề | Số lượng | Cách xử lý |
|---|---|---|
| Thứ tự 4 góc không theo chuẩn (88% thuộc nguồn `Tgmt`) | 410 box | Sắp lại theo thứ tự TL, TR, BR, BL |
| Polygon có 5–6 điểm (góc bị vát hoặc điểm bị trùng) | 57 box | Khôi phục tứ giác bằng cách kéo dài 2 cạnh kề tới giao điểm |
| Toạ độ nằm ngoài [0,1] | 4 box | Kẹp về [0,1] |
| Gán nhầm lớp BSD/BSV (đã xác minh bằng mắt) | 6 box | Sửa lớp |
| Box chỉ bao dòng trên của biển 2 dòng | 2 ảnh | Loại ảnh |
| Biển rõ nhưng không được gán nhãn | 1 ảnh | Loại ảnh |
| Ảnh trùng tuyệt đối (MD5); đã kiểm tra nhãn của các bản trùng khớp nhau | 44 ảnh | Giữ 1 bản |
| Rò rỉ train↔val do cùng một xe xuất hiện ở nhiều khung hình | 57 nhóm / 126 ảnh | Gom mỗi nhóm vào cùng một split |

Các nhóm cùng xe được xác định từ 3 nguồn: dhash ≤ 12, các cặp có dhash 13–24 đã duyệt bằng mắt, và các biển **có cùng chữ** (chữ lấy từ `lp_ocr_dataset_vi` qua các ảnh trùng giữa hai dataset).

## Giới hạn còn lại
- Rò rỉ theo xe chỉ được khử triệt để với các biển đã biết chữ. Với các biển còn lại, cùng một xe vẫn có thể nằm ở cả train và val. Sau khi có mô hình OCR, nên đọc chữ trên toàn bộ biển rồi gom nhóm lại.
- Biển ở xa hoặc rất nhỏ thường không được gán nhãn (quy ước của bộ dữ liệu gốc).
- **Lớp gắn chặt với nguồn ảnh**: `greenpack` 100% là BSV, `carlong` 100% là BSD. Nên đánh giá riêng trên các nguồn `Tgmt`, `Dieu`, `Hung`.
- Dataset này **dùng chung ảnh gốc với `lp_ocr_dataset_vi`**. `det/02_clean` (bước 6a) ghép được 432 biển với ảnh của `lp_ocr_dataset_vi_clean`, xem `reports/ocr_matches.csv`; các biển này có sẵn chữ. Khi đánh giá end-to-end (detector + OCR), cần loại 79 ảnh val liệt kê trong `reports/e2e_eval_exclude.csv`, vì biển trong các ảnh này đã có trong tập train của OCR. Danh sách được tạo lại mỗi lần ghi dữ liệu.

## reports/ (do `det/02_clean` tạo)
`removed_images.csv` · `box_fixes.csv` · `split_moves.csv` · `ocr_matches.csv` · `e2e_eval_exclude.csv` · `summary.json`
