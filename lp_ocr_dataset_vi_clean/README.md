# lp_ocr_dataset_vi_clean

Bản đã làm sạch của `lp_ocr_dataset_vi` (OCR biển số xe Việt Nam). Dữ liệu gốc không bị sửa.
Tạo lại bằng notebook `ocr/02_clean.ipynb` (đặt `WRITE_OUTPUT = True`). Các quyết định duyệt thủ công nằm trong `ocr/manual_review.json`.

## Định dạng (giữ nguyên như bản gốc)
- `imgs/{train,val}/*.jpg`: ảnh biển số đã crop
- `labels/{train,val}.txt`: mỗi dòng là `đường_dẫn<TAB>nhãn`, UTF-8 không BOM, xuống dòng LF
- Nhãn có dạng `ĐẦU SỐ`, một khoảng trắng duy nhất, không có `-` hay `.`, ví dụ `30A 12345`, `59Y1 73281`, `60MĐ1 01835`, `KP 4423`, `62 037ME`
- Bộ ký tự: ` 0123456789ABCDEFGHIJKLMNPQRSTUVXYZĐ`

## Số lượng
| | Gốc | Sạch |
|---|---|---|
| train | 5.314 | 4.966 |
| val | 1.329 | 1.302 |
| **Tổng** | **6.643** | **6.268** |

## Đã xử lý gì
| Vấn đề | Số ảnh | Cách xử lý |
|---|---|---|
| Crop sai, ảnh không có biển (mặt đường, thân xe, lá cây, logo, sticker số điện thoại) | 88 | Loại |
| Có biển nhưng không thể đọc (cháy sáng, quá tối, nhòe hoàn toàn) | 100 | Loại |
| Ảnh quá nhỏ: dưới 30 px² trên mỗi ký tự | 80 | Loại |
| Trùng lặp tuyệt đối (cùng MD5) | 89 | Giữ 1 bản |
| Biển bị cắt, nhãn chứa ký tự không có trong ảnh | 13 | Loại |
| Chữ trên ảnh mâu thuẫn với nhãn | 5 | Loại |
| Nhãn gõ sai, đã xác minh bằng ảnh (`car_352`, `car_390`, `car_522`) | 3 | Sửa |
| Khoảng trắng thừa trong nhãn (`mb_110`, `mb_246`) | 2 | Chuẩn hóa |
| Rò rỉ train/val: cùng một biển số xuất hiện ở cả hai tập | 136 ảnh được chuyển | Gộp mỗi biển số vào một tập (tập chiếm đa số; nếu hòa thì vào val) |

Kết quả: không còn biển số nào xuất hiện ở cả train lẫn val, nên điểm trên val phản ánh đúng khả năng tổng quát hóa.

## Phương pháp
1. Kiểm tra tự động: file thiếu hoặc hỏng, mã hóa, khoảng trắng, định dạng nhãn theo từng loại biển, MD5, độ sáng và độ tương phản.
2. Xếp hạng rủi ro bằng hai chỉ số: độ sắc nét đã chuẩn hóa theo tương phản và số thành phần liên thông có hình dạng giống ký tự.
3. Duyệt bằng mắt toàn bộ 6.643 ảnh theo thứ tự rủi ro, sau đó phóng to 263 ảnh nghi vấn kèm nhãn để quyết định từng ảnh.
4. Kiểm tra ngẫu nhiên 54 ảnh đủ nét: không có nhãn sai. Các cặp ảnh liền kề có nhãn lệch 1 ký tự đều là biển số liên tiếp thật, không phải lỗi gõ.

## Lưu ý khi dùng
- Các định dạng hiếm vẫn được giữ vì đã kiểm tra là đúng: biển quân đội `AA 9999` (452 ảnh) và biển xe máy kiểu cũ `99 999AA` (53 ảnh, có chứa ký tự `I`/`J`).
- Các ký tự rất hiếm: `I` (1), `J` (2), `R`, `Y`, `Z` (dưới 40 lần mỗi ký tự). Nên cân nhắc tăng cường dữ liệu hoặc oversampling.
- Một biển số có thể xuất hiện nhiều lần trong cùng một tập (các khung hình khác nhau của cùng một xe). Điều này hợp lệ, nhưng làm tăng trọng số của biển đó.
- Muốn đổi ngưỡng ảnh nhỏ thì sửa biến `MIN_PPC` trong `ocr/02_clean.ipynb`. `reports/metadata.csv` có số đo của mọi ảnh để lọc lại.

## reports/
- `removed.csv`: ảnh bị loại, kèm lý do và chi tiết
- `label_fixes.csv`: nhãn đã sửa (cũ → mới, nguồn sửa)
- `split_moves.csv`: ảnh được chuyển giữa train và val để chống rò rỉ
- `metadata.csv`: số đo và trạng thái của từng ảnh gốc
- `summary.json`: số liệu tổng hợp
