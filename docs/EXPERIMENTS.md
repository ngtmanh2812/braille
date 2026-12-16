# Kết quả thực nghiệm Braille và chữ viết tay

Dùng bộ ảnh mẫu sẵn có để chạy benchmark nhận diện Braille.

```powershell
python -m evaluation.benchmark data/synthetic/labels.csv --split test
```

Benchmark so sánh Global, Adaptive và Otsu có hoặc không khử nhiễu. CSV chi tiết, CSV tổng hợp và biểu đồ CER nằm mặc định trong `outputs/experiments/braille/`. Bộ dữ liệu cũ gồm 64 ảnh development và 16 ảnh test. Lần đánh giá đã lưu cho bộ này có CER bằng 0 ở bốn cấu hình. Các ca chẩn đoán nằm trong `outputs/experiments/review_2026-11-11/` và cho thấy lưới ước lượng vẫn có thể nhầm khi ảnh ít chấm hoặc đổi kích thước.

| CNN ký tự | Accuracy trên 20.800 ảnh test EMNIST |
| --- | --- |
| Baseline | 92,06% |
| Học bổ sung | 92,67% |

Chi tiết cấu hình, validation và test nằm trong [tài liệu CNN ký tự](HANDWRITTEN_LETTERS.md). Kết quả gốc nằm dưới `outputs/experiments/handwriting_letters_training/` và `outputs/experiments/handwriting_letters_personal/`. Mẫu `h` là ảnh đã dùng để học bổ sung. TrOCR được thử chức năng trên ảnh IAM mẫu theo [tài liệu chữ viết tay](HANDWRITING.md).
