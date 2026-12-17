# Kết quả thực nghiệm Braille và chữ viết tay

## 1. Nhận diện ảnh Braille (`evaluation.benchmark`)

Dùng bộ ảnh mẫu sẵn có hoặc bộ ảnh 26 chữ cái mới sinh để chạy benchmark:

```powershell
.\.venv\Scripts\python.exe -m evaluation.benchmark data/synthetic/labels.csv --split test
.\.venv\Scripts\python.exe -m scripts.generate_samples
.\.venv\Scripts\python.exe -m evaluation.benchmark data/synthetic/generated/labels.csv --split test
```

Benchmark so sánh `global`, `adaptive`, `otsu` (không khử nhiễu) và `otsu` (có Gaussian blur). CSV chi tiết, CSV tổng hợp và biểu đồ CER nằm mặc định trong `outputs/experiments/braille/`.

| Bộ dữ liệu Braille | Quy mô | CER | Cell Accuracy | Ghi chú |
| --- | --- | --- | --- | --- |
| Tổng hợp cũ (`data/synthetic/labels.csv`) | 64 dev / 16 test | **0,0000** (4 cấu hình) | **100%** | Biến thể nhẹ, chưa phủ đủ 26 chữ |
| Tổng hợp mới đa dạng (`data/synthetic/generated/labels.csv`, `test`) | 120 dev / 30 test | `global`: **0,1970** · `adaptive`: **0,1515** · `otsu`: **0,0556–0,0606** | 80,30% – 87,37% | Phủ đủ `a–z`, gồm thiếu sáng, bóng lệch ±95, tương phản thấp, nhiễu nặng & đa scale |
| DSBI (`Ordinary Printed Document`, cắt theo dòng) | 3 trang / 1.251 ô | 0,8769 | 6,08% | Giấy dập nổi có bóng sáng-tối |
| DSBI (`Fundamentals of Massage`, cắt theo dòng) | 3 trang / 1.023 ô | 1,0215 | 2,93% | Giấy 2 mặt, có chấm mặt sau |
| Angelina (`books` / `uploaded`, cắt theo dòng) | 10 trang / 1.599 ô | 0,6912 / 0,6836 | 12,53% / 13,70% | Ảnh chụp giấy dập nổi thực tế |

Kết quả trên DSBI và Angelina xác nhận giới hạn phạm vi: pipeline hiện tại xử lý tốt ảnh chấm tối phẳng trên nền sáng, còn giấy dập nổi thật cần bộ tiền xử lý tách bóng nổi/mặt sau riêng.

## 2. Nhận diện một ký tự viết tay (`CNN` trên EMNIST Letters)

| CNN ký tự | Validation (12.480) | Official Test (20.800) | Macro-F1 | Top-3 Accuracy |
| --- | --- | --- | --- | --- |
| Baseline | 92,47% | **92,06%** | 0,9205 | 99,00% |
| Học bổ sung | 92,92% | **92,67%** | 0,9265 | 99,03% |

Chi tiết cấu hình nằm trong [tài liệu CNN ký tự](HANDWRITTEN_LETTERS.md). Kết quả gốc lưu tại `outputs/experiments/handwriting_letters_training/` và `outputs/experiments/handwriting_letters_personal/`.

## 3. Nhận diện một từ / dòng viết tay (`TrOCR Small` trên `IAM-line`)

Đánh giá trên **30 ảnh** tách từ `Teklia/IAM-line` (`data/raw/iam_samples/eval_batch/`):

- **Mean CER (có phân biệt hoa/thường):** `0,0676` (~93,24% độ chính xác ký tự)
- **Mean CER (đưa về chữ thường — khớp đầu vào Braille):** `0,0661`
- **Khớp chính xác 100% cả dòng:** 8/30 dòng (tổng thời gian suy luận 39,8s trên CPU)

## 4. Kiểm thử tự động (`pytest`)

- Toàn bộ **182 pytest vượt qua** (gồm unit test xử lý ảnh, căn lưới, giải mã, đánh giá, CLI và integration test giao diện 3 tab Streamlit).
