# Kiến trúc Braille

Các lệnh chạy từ thư mục dự án sau khi cài package bằng `python -m pip install -e ".[test]"`.

| Thành phần | Trách nhiệm |
| --- | --- |
| `src/braille/recognition/` | Chuyển ảnh thành mặt nạ nhị phân, tìm tâm chấm, căn lưới 2×3 và giải mã |
| `src/braille/translation/` | Tra bảng 6 bit, mã hóa Unicode Braille và tạo ảnh chấm |
| `src/braille/handwriting/` | Chuẩn hóa ảnh ký tự, nạp CNN hoặc TrOCR và lưu mẫu đã gán nhãn |
| `apps/views/` | Ba tab Streamlit, kiểm tra đầu vào và hiển thị kết quả |
| `apps/components/` | Bảng viết tay HTML Canvas và cầu nối ảnh PNG |
| `training/` | Đọc EMNIST, tăng cường ảnh train và chọn checkpoint theo validation |
| `evaluation/` | Tính CER, cell accuracy, precision/recall của chấm và xuất kết quả |

CLI dùng `python -m braille.cli`. Giao diện dùng `python -m streamlit run apps/streamlit_app.py`. Hai điểm vào ở thư mục gốc `app.py` và `main.py` vẫn gọi cùng mã đã đóng gói.

`configs/recognition.yaml` chứa tham số mặc định của CLI và giao diện. Dùng `--config` để nạp một tệp YAML khác trong CLI. `configs/training.yaml` chứa tham số mặc định của huấn luyện CNN và học bổ sung. Các tham số dòng lệnh tương ứng có thể ghi đè những giá trị đó.

Mã Python nằm trong các package có `__init__.py`. Các thư mục chứa dữ liệu, mô hình, YAML hoặc HTML được đọc dưới dạng tài nguyên.

| Tài nguyên | Vị trí |
| --- | --- |
| Dữ liệu EMNIST IDX đã tải | `data/raw/emnist_letters/` |
| Ảnh IAM mẫu | `data/raw/iam_samples/` |
| Bộ ảnh Braille tổng hợp có nhãn | `data/synthetic/` |
| Dữ liệu đã xử lý có thể tái sử dụng | `data/processed/` |
| Ảnh chữ của người dùng và nhãn huấn luyện | `data/personal/` |
| Hai bộ weights CNN và thông tin từng bản | `models/cnn/baseline.pt`, `models/cnn/personalized.pt`, `models/cnn/metadata.json` |
| TrOCR và tokenizer | `models/trocr/` |
| Ảnh dự đoán, hình xuất cho báo cáo và kết quả chạy | `outputs/predictions/`, `outputs/figures/`, `outputs/experiments/` |
