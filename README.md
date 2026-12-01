# Dóng hàng dữ liệu song song Hán Nôm – Quốc ngữ

Đồ án xây dựng **bộ dữ liệu song song Hán Nôm – Quốc ngữ hiện đại** từ sách scan, theo tài liệu _Hướng dẫn xây dựng dữ liệu song song Hán Nôm và Quốc ngữ_ (phiên bản v2.6, 24/11/2026).

## 1. Giới thiệu

Nguồn dữ liệu chính là các tài liệu lịch sử được scan dưới dạng PDF, chứa văn bản Hán Nôm và bản dịch Quốc ngữ tương ứng. Do tài liệu cũ thường bị xuống cấp, nhiễu scan, thấm mực mặt sau, bố cục phức tạp và kiểu chữ đặc thù, dự án xây dựng một pipeline OCR và dóng hàng bán tự động:

- **Luồng Quốc ngữ:** tách trang, nhận dạng bằng Tesseract OCR và VLM qwen3-vl:2b-instruct.
- **Luồng Hán Nôm:** tách trang, nhận dạng bằng API Hán Nôm của nền tảng HCMUS CLC kimhannom.
- **Kiểm tra thủ công & dóng hàng:** các box văn bản được kiểm tra, sửa lỗi, hậu xử lý rồi dóng hàng ở mức câu/đoạn.

## 2. Thông tin đề tài

| Mục                           | Nội dung                                              |
| ----------------------------- | ----------------------------------------------------- |
| Tên sách                      | Sách Truyện Các Thánh                                 |
| Mã đề tài / phạm vi được giao | Tháng 1, Tháng 2, Tháng 3                             |
| Loại sách                     | **T1**: Quốc ngữ ở đầu file, Nôm ở cuối file          |
| Dạng nguồn                    | Scan cả hai bản (ảnh Nôm và ảnh Quốc ngữ)             |
| Kiểu dịch                     | Dịch âm 1–1                                           |
| Nhóm                          | Phạm Phúc An Khang, 20120303; Chung Tín Đạt, 23122024 |

## 3. Cài đặt & yêu cầu hệ thống

### Yêu cầu

1. **Python:** `>= 3.12, < 3.14`
2. **Tesseract OCR:** cần cho `pytesseract` để nhận dạng Quốc ngữ và Hán Nôm (với Hán Nôm chủ yếu để nhận dạng hướng văn bản).
   - **Ubuntu/Debian:**
     ```bash
     sudo apt update
     sudo apt install -y tesseract-ocr tesseract-ocr-vie tesseract-ocr-tra_sim tesseract-ocr-tra_tra
     ```
   - **Arch:**
     ```bash
     sudo pacman -S tesseract tesseract-data-vie tesseract-data-chi_sim tesseract-data-chi_tra
     ```
   - **Windows:** tải bộ cài từ [UB-Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki), chọn gói dữ liệu tiếng Việt (`vie.traineddata`) và thêm Tesseract vào `PATH`.

### Thiết lập môi trường

1. **Clone repository:**

   ```bash
   git clone https://github.com/ChungDat/-26-27-NLP-Viet-SinoNom-Sentence-Alignment.git
   cd -26-27-NLP-Viet-SinoNom-Sentence-Alignment
   ```

2. **Cài thư viện Python bằng `uv`:**

   ```bash
   uv sync
   ```

3. **Cấu hình biến môi trường (`.env`):**
   Module OCR Hán Nôm kết nối tới nền tảng HCMUS Sino-Nom (`https://kimhannom.fit.hcmus.edu.vn/`) và cần Bearer token xác thực.

   Tạo file `.env` ở thư mục gốc:

   ```bash
   touch .env
   ```

   Thêm token vào `.env`:

   ```env
   TOKEN="your_kimhannom_jwt_token_here"
   ```

---

## 4. Chạy ứng dụng

Chạy giao diện Streamlit để thực hiện và kiểm tra các bước tách trang, tiền xử lý và OCR:

```bash
uv run streamlit run src/gui.py
```

Giao diện cho phép:

- Tải tài liệu lên và tách trang (hỗ trợ `vi`, `ch` lần lượt cho nội dung Quốc ngữ, Hán Nôm cần dóng hàng, `extra` cho những nội dung khác, người dùng cần tự chia thủ công thành các thư mục như `missing`, `misc`,...)
- Chỉnh tham số hình thái học theo thời gian thực để tăng cường chất lượng (không dùng trong quy trình hiện tại)
- Chạy OCR và duyệt văn bản, bounding box đã trích xuất đối với Quốc ngữ. Loại bỏ bounding box dư thừa từ kết quả kimhannom đối với Hán Nôm.
  - Bounding box và text trích xuất trang tài liệu thực của Quốc ngữ cần giữ nguyên, không xoá, hệ thống sẽ tự động xoá và ghi chú lại.
  - Text trích xuất trang tài liệu thực của Hán Nôm được ghi nhận tự động nhưng cần kiểm tra lại.
- Ghép các trang tài liệu đã chỉnh sửa thành tài liệu mới (hỗ trợ `vi`, `ch`, `extra`)
- Chuyển đổi nội dung từ Label.txt để dóng hàng thủ công trước khi đưa qua script kiểm tra.

## 5. Pipeline

Pipeline gồm các giai đoạn theo mô-đun cho cả hai luồng tài liệu:

```mermaid
flowchart TD
    subgraph Input["1. Nguồn"]
        PDF_VN["PDF scan Quốc ngữ (đầu file)"]
        PDF_SN["PDF scan Hán Nôm (cuối file)"]
    end

    subgraph Extraction["2. Tách ảnh & tiền xử lý"]
        EXT["Tách trang, xoay hướng, phân vào thư mục (PyMuPDF + PyTesseract)"]
    end

    subgraph Recognition["3. OCR"]
        OCR_VN["OCR Quốc ngữ<br/>(PyTesseract + VLM)"]
        OCR_SN["OCR Hán Nôm<br/>(API kimhannom.fit.hcmus.edu.vn)"]
    end

    subgraph Review["4. Hậu xử lý & kiểm tra"]
        BOX_MERGE["Chuẩn hóa box, gộp box thành câu"]
        SPELL_CHK["Làm sạch văn bản,<br/>kiểm tra chính tả Quốc ngữ"]
        HUMAN_REV["Kiểm tra thủ công<br/>(GUI Streamlit)"]
    end

    subgraph Output["5. Dóng hàng & xuất"]
        MAP["Dò đối ứng trang ch ↔ vi (image_map)"]
        ALIGN["Ghép câu ngắt trang, tách câu,<br/>dóng hàng Quốc ngữ ↔ Hán Nôm"]
        SAVE["Xuất CSV + XLSX"]
    end

    PDF_VN --> EXT
    PDF_SN --> EXT
    EXT --> CLS
    CLS --> OCR_VN --> BOX_MERGE
    CLS --> OCR_SN --> BOX_MERGE
    BOX_MERGE --> SPELL_CHK --> HUMAN_REV
    HUMAN_REV --> MAP --> ALIGN --> SAVE
```

### Các bước chi tiết

1. Chạy giao diện streamlit

```bash
uv run streamlit run src/gui.py
```

2. Thực hiện lựa chọn khoảng trang cần trích xuất và loại nội dung cần trích xuất ở page `Extract images`.
3. Khi thực hiện thao tác chỉnh sửa ảnh (như xoay ảnh, tăng cường chất lượng, loại bỏ trang trùng, sai vị trí,...), có thể sử dụng page `Merge PDF` để ghép các ảnh thành file PDF mới với tên `<Tên_sách>_updated.pdf`.
4. Thực hiện trích xuất hình ảnh lại trên `<Tên_sách>_updated.pdf` để cập nhật lại tên ảnh.
5. Đối với luồng Quốc ngữ, điều chỉnh các thông số cài đặt, kiểm tra và điều chỉnh kết quả của Final text dựa vào hình ảnh, khu vực báo missing và cảnh báo lệch so với VLM.
6. Đối với luồng Hán Nôm, kết quả gọi api được lưu tại `<Tên_sách>_api_result/`, lựa chọn bounding box cần xoá và chọn vùng để hệ thống nhận diện trang tài liệu thực.
7. Sau khi đã lưu trang tài liệu thực, sử dụng script `src/image_mapping.py` để tạo file `.json` ánh xạ Quốc Ngữ và Hán Nôm.

```bash
uv run python scripts/image_mapping.py <Tên_sách>
```

8. Page `Label to CSV` được dùng để dóng hàng thủ công trước khi đưa qua công cụ kiểm tra. Page cho phép chọn trang bắt đầu (câu đầu tiên trong trang này được đánh id là 1 dù có thể là câu không hoàn chỉnh). Quy trình dóng hàng chủ yếu dựa vào số tiếng khi đọc phần Quốc ngữ để thay đổi chiều dài của phần Hán Nôm tương ứng.
9. Khi hoàn thành dóng hàng, sử dụng script `prepare_and_align.py` để kiểm tra file `.csv` đầu ra

```bash
uv run python prepare_and_align.py --config "configs/alignment_configs/<Tên_sách>.yaml"
```

10. Sau khi có kết quả kiểm tra, sử dụng script `highlight_diff.py` để tạo file kết quả `.xlsx`

```bash
uv run python highlight_diff.py --config "configs/alignment_configs/<Tên_sách>.yaml"
```

Để chạy script upload và OCR Hán Nôm từ kimhannom, chạy

```bash
uv run python scripts/kim_api/scheduler.py --output-dir <Tên_sách> --input-dir <Tên_sách>/ch --output-dir <Tên_sách>/api_result [--token <TOKEN>]
```

tham khảo [Scheduler](scripts/kim_api/README.md)

11. Tạo file `.csv` từ kết quả `.xlsx`, chạy

```bash
uv run python scripts/xlsx_to_csv.py <Tên_sách>/<Tên_sách>.xlsx
```

## 6. Cấu trúc dự án

```text
.
├── pyproject.toml               # khai báo dự án uv và thư viện
├── uv.lock                      # khóa phiên bản thư viện để cài đặt tái lập được
├── README.md                    # tài liệu dự án
├── USER_GUIDE.md                # hướng dẫn chạy pipeline từ đầu đến cuối trên máy mới
├── .env                         # token API (không commit)
├── .gitignore
├── .streamlit                   # cấu hình streamlit
├── configs/                     # cấu hình công cụ kiểm tra dóng hàng
├── dict/                        # từ điển của công cụ kiểm tra dóng hàng
├── fonts/                       # font Hán Nôm
├── scripts/                     # script chạy một số quy trình không cần người dùng kiểm tra như lên lịch chạy api, chuyển đổi các kiểu dữ liệu
├── src/                         # mã nguồn luồng hoạt động chính của quy trình
├── T1_Sách Truyện Các Thánh (Tháng 1)
├── T1_Sách Truyện Các Thánh (Tháng 2)
├── T1_Sách Truyện Các Thánh (Tháng 3)
├── align_texts.py               # công cụ kiểm tra dóng hàng
├── prepare_and_align.py/        # wrapper công cụ để chuẩn hoá đầu vào và chạy `align_texts.py`
└── highlight_diff.py            # script chuyển đổi dữ liệu dóng hàng thành định dạng cuối .xlsx với 5 cột (`image_id`, `sentence_id`, `ch_txt`, `vi_txt`, `text_diff`)
```

## 7. Tài liệu tham khảo

- Hướng dẫn xây dựng dữ liệu song song Hán Nôm và Quốc ngữ, v2.6 (24/11/2026) (Tài liệu do trưởng nhóm CV19 cung cấp).
- Hướng dẫn Dóng hàng - Dịch âm (Nôm-QN hay Hán-ÂmHV) (Tài liệu do thầy cung cấp)
- Công cụ chuyển tự và OCR Hán Nôm: https://kimhannom.fit.hcmus.edu.vn/
- PPOCRLabel (công cụ đánh nhãn bounding box).
- Tesseract (UB-Mannheim build cho Windows): https://github.com/UB-Mannheim/tesseract/wiki
