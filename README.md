# Nhận diện ký tự Braille và chuyển đổi chữ viết tay Latin sang Braille

Bài tập lớn môn **Nhập môn Trí tuệ nhân tạo**. Ứng dụng Streamlit đọc ảnh một dòng Braille, chuyển chữ Latin thành Braille và đọc chữ viết tay từ ảnh hoặc bảng vẽ. Phần nhận diện ảnh Braille dùng OpenCV và luật hình học. Phần chữ viết tay dùng CNN tự huấn luyện cho từng ký tự và TrOCR Small có sẵn cho từ hoặc dòng.

| Chức năng | Đầu vào | Đầu ra |
| --- | --- | --- |
| **Ảnh Braille → Chữ** | JPG/PNG chứa một dòng chấm đen trên nền sáng | Chữ Latin, Unicode Braille, ảnh nhị phân, ảnh đánh dấu chấm và tệp TXT |
| **Chữ → Braille** | Chữ thường a–z, tối đa 100 ký tự | Unicode Braille, ảnh chấm PNG và tệp TXT |
| **Chữ viết tay → Braille** | Ảnh JPG/PNG hoặc nét vẽ của một ký tự, một từ hay một dòng Latin | Văn bản dự đoán để kiểm tra và sửa, sau đó xuất Braille, PNG hoặc TXT |

## Chạy nhanh trên Windows

Mở PowerShell tại thư mục dự án. Nếu đã có môi trường ảo `.venv`, chạy lệnh cuối để mở ứng dụng. Khi cài lần đầu, dùng Python 3.10 trở lên. Ví dụ dưới đây dùng Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test]"
.\.venv\Scripts\python.exe -m streamlit run apps/streamlit_app.py
```

Mở địa chỉ Streamlit hiển thị trong Terminal, thường là [http://localhost:8501](http://localhost:8501). Giữ Terminal mở trong lúc dùng và nhấn **Ctrl+C** để dừng.

### Thử ba tab

1. **Ảnh Braille → Chữ.** Tải [ảnh mẫu abc](data/synthetic/test/000_abc_00.png), chọn `otsu` và xem kết quả `abc`. Có thể đổi sang `global` hoặc `adaptive` để so sánh ảnh nhị phân.
2. **Chữ → Braille.** Nhập `abc` để nhận `⠁⠃⠉`. Tải PNG và đưa ảnh đó vào tab đầu để thử nhận diện lại.
3. **Chữ viết tay → Braille.** Chọn **Một ký tự a–z** khi chỉ có một chữ hoặc **Một từ / dòng** cho chữ viết liền. Tải ảnh hoặc chọn **Viết trực tiếp**, nhấn **Nhận diện chữ viết tay**, kiểm tra văn bản rồi **Xác nhận văn bản và tạo Braille**.

Hai tab đầu dùng các thư viện cơ bản. Tab chữ viết tay cần PyTorch và mô hình tương ứng. Nếu thiếu mô hình, giao diện hiển thị hướng dẫn cài đặt. Xem [cài TrOCR cho một từ hoặc dòng](docs/HANDWRITING.md) và [huấn luyện CNN cho một ký tự](docs/HANDWRITTEN_LETTERS.md).

## Nhận diện từ dòng lệnh

```powershell
.\.venv\Scripts\python.exe -m braille.cli data/synthetic/test/000_abc_00.png --threshold otsu --save-debug outputs/predictions/abc.png
```

Tham số mặc định nằm trong [configs/recognition.yaml](configs/recognition.yaml). Dùng `--config` để nạp YAML khác, `--threshold-value` để đặt ngưỡng Global hoặc `--no-denoise` để tắt làm mờ Gaussian. Các lệnh qua `app.py` và `main.py` cũng gọi các điểm vào mới.

## Phương pháp

- **Nhận diện Braille.** Chuyển ảnh sang mức xám, làm mờ nếu cần rồi phân ngưỡng. Tìm các thành phần liên thông có hình dạng giống chấm, lấy tọa độ tâm và gán vào lưới 2×3. Các vị trí chấm đi theo thứ tự 1–2–3 ở cột trái và 4–5–6 ở cột phải. Mỗi ô tạo một mẫu 6 bit để tra bảng chữ cái. Ví dụ `110000` là `b` hay `⠃`.
- **Chuyển chữ thành Braille.** Tra bảng ánh xạ, mã hóa Unicode và vẽ các chấm tương ứng ra ảnh.
- **Nhận diện một chữ viết tay.** Cắt vùng nét chữ, giữ tỷ lệ và đặt nét trắng vào giữa ảnh 28×28 nền đen. CNN gồm hai khối tích chập, sau đó dự đoán một trong 26 lớp a–z. Ứng dụng hiển thị ba gợi ý để người dùng đối chiếu.
- **Nhận diện một từ hoặc một dòng viết tay.** TrOCR Small dự đoán chuỗi văn bản từ ảnh. Người dùng có thể sửa kết quả hoặc xem gợi ý khác trước khi xác nhận chuyển sang Braille.

## Dữ liệu và kết quả

Ảnh, nhãn và tham số mô hình được lưu cục bộ bằng tệp. Nhãn Braille tổng hợp và mẫu cá nhân nằm trong CSV, thông tin mô hình nằm trong JSON, còn tham số CNN nằm trong tệp `.pt`.

| Dữ liệu | Mục đích và quy mô |
| --- | --- |
| Braille tổng hợp | 80 ảnh trong `data/synthetic/`, gồm 64 ảnh development và 16 ảnh test. Các biến thể của cùng một chuỗi nằm trong cùng tập. |
| EMNIST Letters | CNN học từ 112.320 ảnh, chọn checkpoint bằng 12.480 ảnh validation và đánh giá trên 20.800 ảnh test. |
| Mẫu chữ cá nhân | Một ảnh chữ `h` có nhãn xác nhận, được lấy lặp khi học bổ sung. Mẫu lưu tại `data/personal/`. |
| IAM | Nguồn dữ liệu được nhà phát hành dùng để tinh chỉnh TrOCR Small. Dự án dùng ảnh IAM mẫu để thử luồng nhận diện. |

CNN ban đầu đạt **92,06%** và bản học bổ sung đạt **92,67%** trên cùng 20.800 ảnh test EMNIST. Mẫu `h` được đọc đúng sau khi đã đưa chính ảnh này vào huấn luyện. Benchmark Braille ghi nhận **CER = 0** với bốn cấu hình trên bộ ảnh tổng hợp hiện có. Phạm vi và các ca nhận diện sai được ghi trong [kết quả thực nghiệm](docs/EXPERIMENTS.md).

### Tái lập huấn luyện và đánh giá

Huấn luyện CNN từ đầu sau khi cài PyTorch CPU theo [hướng dẫn CNN](docs/HANDWRITTEN_LETTERS.md).

```powershell
.\.venv\Scripts\python.exe -m scripts.download_emnist
.\.venv\Scripts\python.exe -m training.train_cnn --batch-size 256 --epochs 8
```

Để học thêm kiểu chữ cá nhân, chọn chế độ **Một ký tự a–z**, sửa dự đoán thành nhãn đúng rồi chọn **Lưu mẫu chữ đã sửa**. Khi đã có mẫu, chạy `.\.venv\Scripts\python.exe -m training.adapt_cnn` và khởi động lại Streamlit để nạp mô hình. Cấu hình huấn luyện mặc định nằm trong [configs/training.yaml](configs/training.yaml).

```powershell
.\.venv\Scripts\python.exe -m scripts.generate_samples
.\.venv\Scripts\python.exe -m evaluation.benchmark data/synthetic/labels.csv --split test
.\.venv\Scripts\python.exe -m pytest -q
```

Lệnh đầu sinh ảnh vào `data/synthetic/generated/` (150 ảnh, 6 mức biến thể đa dạng cho đủ 26 chữ cái). Lệnh đánh giá trên dùng bộ mẫu đi kèm (`CER = 0,0000`); thay đường dẫn nhãn bằng `data/synthetic/generated/labels.csv` để xem so sánh phân tách giữa `global` (`0,1970`), `adaptive` (`0,1515`) và `otsu` (`0,0556–0,0606`). CSV và biểu đồ CER nằm trong `outputs/experiments/braille/`. Lần kiểm thử gần nhất ghi nhận **182 test vượt qua**.

## Cấu trúc dự án

```text
src/braille/          Package lõi, CLI và cấu hình đường dẫn
├── recognition/      Tiền xử lý, phát hiện chấm, căn lưới và pipeline
├── translation/      Bảng ký tự, Unicode và vẽ Braille
└── handwriting/      CNN, TrOCR, chuẩn hóa ảnh và lưu mẫu
apps/                 Streamlit, ba view và bảng viết tay
training/             Dữ liệu EMNIST, huấn luyện và học bổ sung CNN
evaluation/           Chỉ số, benchmark và biểu đồ
configs/              Cấu hình YAML
scripts/              Sinh ảnh Braille, tải EMNIST và TrOCR
data/                 raw/, processed/, synthetic/ và personal/
models/               cnn/ và trocr/
outputs/              predictions/, figures/ và experiments/
tests/                unit/, integration/ và fixtures/
docs/                 Kiến trúc, hướng dẫn và thực nghiệm
.github/workflows/    Kiểm thử tự động
pyproject.toml        Đóng gói Python và cấu hình pytest
```

Các package Python có `__init__.py`. Xem [bản đồ kiến trúc](docs/ARCHITECTURE.md) để tìm từng tệp và vị trí của checkpoint đã huấn luyện.

## Phạm vi sử dụng

Nhánh Braille đọc một dòng chấm tối trên nền sáng. Lưới tự ước lượng có thể nhầm khi chữ có ít chấm, ảnh thay đổi tỷ lệ lớn hoặc xuất hiện chấm nhiễu. Giấy dập nổi thật cần bộ ảnh và phép đánh giá riêng.

Nhánh chữ viết tay chuyển chữ hoa về chữ thường và giữ dấu cách cùng ba dấu câu `,`, `.`, `'`. Tiếng Việt có dấu, chữ số và hệ quy tắc Braille đầy đủ nằm ngoài phạm vi hiện tại. Kết quả EMNIST đo khả năng phân loại ký tự trên bộ dữ liệu này. Chữ viết bằng chuột và ảnh tự chụp cần được đánh giá riêng.
