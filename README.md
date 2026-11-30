# Dóng hàng dữ liệu song song Hán Nôm – Quốc ngữ

Đồ án xây dựng **bộ dữ liệu song song Hán Nôm – Quốc ngữ hiện đại** từ sách scan, theo tài liệu _Hướng dẫn xây dựng dữ liệu song song Hán Nôm và Quốc ngữ_ (phiên bản v2.3, 13/11/2026).

## 1. Giới thiệu

Nguồn dữ liệu chính là các tài liệu lịch sử được scan dưới dạng PDF, chứa văn bản Hán Nôm và bản dịch Quốc ngữ tương ứng. Do tài liệu cũ thường bị xuống cấp, nhiễu scan, thấm mực mặt sau, bố cục phức tạp và kiểu chữ đặc thù, dự án xây dựng một pipeline OCR và dóng hàng bán tự động từ đầu đến cuối:

- **Luồng Quốc ngữ:** tách trang, tiền xử lý hình thái học, nhận dạng bằng Tesseract OCR.
- **Luồng Hán Nôm:** tách trang, nhận dạng bằng API Hán Nôm của nền tảng HCMUS CLC Sino-Nom.
- **Kiểm tra thủ công & dóng hàng:** các box văn bản được kiểm tra, sửa lỗi, hậu xử lý (có kế hoạch dùng AI kiểm tra chính tả) rồi dóng hàng ở mức câu/đoạn.

## 2. Thông tin đề tài

| Mục                                    | Nội dung                                             |
| -------------------------------------- | ---------------------------------------------------- |
| Tên sách (đúng như file PDF được giao) | Sách Truyện Các Thánh                                |
| Mã đề tài / phạm vi được giao          | toàn bộ chương được giao (Tháng 1, Tháng 2, Tháng 3) |
| Loại sách                              | **T1**: Quốc ngữ ở đầu file, Nôm ở cuối file         |
| Nôm in hay viết tay                    | `TODO` (T1 hay T1w)                                  |
| Dạng nguồn                             | Scan cả hai bản (ảnh Nôm và ảnh Quốc ngữ)            |
| Kiểu dịch                              | **Dịch nghĩa** (không phải dịch âm 1–1)              |
| Nhóm                                   | `TODO`: họ tên, MSSV, email sinh viên                |

### Hệ quả của việc sách là T1 và dịch nghĩa

- **Thứ tự đọc:** Quốc ngữ đọc xuôi (trang tăng dần). Nôm đọc **ngược từ cuối sách**, nên số trang trong tên file **giảm dần** theo thứ tự đọc. Ví dụ: trang 001 Quốc ngữ ↔ trang 010 Nôm, trang 002 ↔ trang 009. Có thể 1 trang Quốc ngữ ứng với 2 trang Nôm.
- **Bản chụp 2 trang:** Nôm–Nôm thì trang **phải** đọc trước. Quốc ngữ–Quốc ngữ thì trang **trái** đọc trước.
- **Cột `text_diff` của mọi hàng luôn là `null`** (đúng bốn chữ `null`, không để trống, không ghi `[]`).
- **Không tô màu** trong file `.xlsx` (đỏ, vàng, đen chỉ dùng cho dịch âm).
- Công thức độ tương đồng ≥ 95% **không áp dụng**; tiêu chí đánh giá do các thầy điều chỉnh cho sách này.
- Dóng hàng dựa trên **quan hệ ngữ nghĩa** (tên riêng, con số, nội dung), không dựa trên số chữ.

## 3. Cài đặt & yêu cầu hệ thống

### Yêu cầu

1. **Python:** `>= 3.12, < 3.14`
2. **Tesseract OCR:** cần cho `pytesseract` để nhận dạng Quốc ngữ.
   - **Ubuntu/Debian:**
     ```bash
     sudo apt update
     sudo apt install -y tesseract-ocr tesseract-ocr-vie
     ```
   - **Arch:**
     ```bash
     sudo pacman -S tesseract tesseract-data-vie
     ```
   - **macOS (Homebrew):**
     ```bash
     brew install tesseract tesseract-lang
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

Giao diện cho phép tải tài liệu lên, chỉnh tham số hình thái học theo thời gian thực, xem bounding box, chạy OCR và duyệt văn bản đã trích xuất.

---

## 5. Pipeline

Pipeline gồm các giai đoạn theo mô-đun cho cả hai luồng tài liệu:

```mermaid
flowchart TD
    subgraph Input["1. Nguồn"]
        PDF_VN["PDF scan Quốc ngữ (đầu file)"]
        PDF_SN["PDF scan Hán Nôm (cuối file)"]
    end

    subgraph Extraction["2. Tách ảnh & tiền xử lý"]
        EXT_VN["Tách trang (PyMuPDF, 300 DPI)"]
        EXT_SN["Tách trang (PyMuPDF, 300 DPI)"]
        CLS["Đặt tên, xoay đúng hướng,<br/>phân thư mục ch / vi / blank / misc / missing"]
        PRE_VN["Tiền xử lý hình thái học<br/>(khử nhiễu, nhị phân hóa, dilation/erosion)"]
        PRE_SN["Chuẩn bị ảnh / cắt (nếu cần)"]
    end

    subgraph Recognition["3. OCR"]
        OCR_VN["OCR Quốc ngữ<br/>(PyTesseract - vie)"]
        OCR_SN["OCR Hán Nôm<br/>(API kimhannom.fit.hcmus.edu.vn)"]
    end

    subgraph Review["4. Hậu xử lý & kiểm tra"]
        BOX_MERGE["Chuẩn hóa box, gộp box thành câu"]
        SPELL_CHK["Làm sạch văn bản,<br/>kiểm tra chính tả Quốc ngữ (AI / từ điển)"]
        HUMAN_REV["Kiểm tra thủ công<br/>(GUI Streamlit)"]
    end

    subgraph Output["5. Dóng hàng & xuất"]
        MAP["Dò đối ứng trang ch ↔ vi (image_map)"]
        ALIGN["Ghép câu ngắt trang, tách câu,<br/>dóng hàng Quốc ngữ ↔ Hán Nôm"]
        SAVE["Xuất CSV + XLSX,<br/>Label.txt, fileState.txt"]
    end

    PDF_VN --> EXT_VN --> CLS
    PDF_SN --> EXT_SN --> CLS
    CLS --> PRE_VN --> OCR_VN --> BOX_MERGE
    CLS --> PRE_SN --> OCR_SN --> BOX_MERGE
    BOX_MERGE --> SPELL_CHK --> HUMAN_REV
    HUMAN_REV --> MAP --> ALIGN --> SAVE
```

### Các bước chi tiết

#### Bước 1. Xác nhận phạm vi và kiểm tra nguồn

- Xác nhận tên sách, phạm vi được giao, nguồn Nôm và Quốc ngữ. Chưa chắc hai bản cùng phạm vi thì chưa OCR hàng loạt.
- Nếu hơn 20% trang Nôm rách hoặc mờ thì báo người giao tài liệu trước khi làm.

#### Bước 2. Tách PDF thành ảnh và phân loại

- Dùng `src/extraction.py` (PyMuPDF), mặc định 300 DPI, **giữ độ phân giải gốc càng cao càng tốt**.
- Tên ảnh: `<Tên sách>.<Số trang>[_<Số ảnh>].jpg`
  - Số trang có ít nhất 3 chữ số (001, 011, 111), đánh từ 1 theo thứ tự trong file PDF đang dùng (`_updated.pdf` nếu có, không thì PDF gốc). Từ 1000 trở lên không thêm số 0.
  - Bản chụp 2 trang tính là 1 ảnh, 1 số trang.
  - `_<Số ảnh>` chỉ thêm khi một trang có hơn 1 ảnh Nôm hoặc Quốc ngữ, đánh theo **thứ tự đọc**.
  - Chỉ dùng định dạng JPG.
- Kiểm tra và xoay đúng hướng toàn bộ ảnh (kể cả trang trắng và bìa).
- Phân vào thư mục: `ch`, `vi`, `intro`, `ref`, `toc`, `blank`, `misc`, `missing/ch`, `missing/vi`.
- Nếu có chỉnh ảnh (sáng, nét, xoay) thì phải ghép lại thành `<Tên sách>_updated.pdf` và báo người giao sách.

#### Bước 3. Phát hiện trang mất do scan

Dựa vào **số trang in sẵn** trên sách (không dựa vào số trang trong PDF):

| Tình huống                                                                        | Xử lý                                                                                                                  |
| --------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Bản Nôm gốc vốn thiếu trang (bản dịch cũng không có, hoặc dịch giả ghi chú thiếu) | Không xử lý gì                                                                                                         |
| Mất trang Nôm, còn bản dịch Quốc ngữ                                              | Chuyển ảnh Quốc ngữ sang `missing/vi`, không OCR, không đưa vào dóng hàng                                              |
| Mất bản dịch, còn trang Nôm                                                       | Ảnh Nôm lưu ở cả `ch` và `missing/ch`, vẫn OCR. Với sách dịch nghĩa, việc tổng hợp bản dịch dự đoán cần hỏi thầy trước |

Mọi trang mất do scan đều ghi vào `image_map`.

#### Bước 4. Tiền xử lý ảnh (tùy chọn)

- `src/preprocess.py`: khử nhiễu nền, làm mượt nét chữ, nhị phân hóa, giãn và co hình thái (dilation/erosion) để tách chữ khỏi nền tốt hơn. Tham số lưu ở `src/preprocess_settings.json`.
- Chỉ dùng khi cải thiện kết quả OCR. Nhớ quy định về `_updated.pdf` ở Bước 2.

#### Bước 5. OCR

- **Quốc ngữ:** `src/ocr_viet.py` (PyTesseract, ngôn ngữ `vie`).
  - Quy định yêu cầu Quốc ngữ **chính xác tuyệt đối**. Sách T1 thường là bản dịch cũ (dấu thanh cũ, từ cổ, in mờ) nên Tesseract có thể chưa đủ. Nên thử thêm OCR đa năng (Qwen-VL, PaddleOCR-VL, Vintern…) và voting 2–3 mô hình. _(chưa làm)_
- **Hán Nôm:** `src/ocr_sino_nom.py` gọi REST API `https://kimhannom.fit.hcmus.edu.vn/` theo chuỗi `image-upload → structure-classification → image-ocr` (endpoint OCR: `/api/web/clc-sinonom/image-ocr`).
  - Giới hạn: 25 lượt/phút, 50/giờ, 200/ngày, 600/tuần. Mỗi ảnh cần ít nhất 2 lượt nên phải lập kế hoạch và đặt độ trễ giữa các request.
  - Nếu bounding box từ `image-ocr` không hợp lệ: chỉnh lại box, cắt từng dòng rồi dùng `image-rec`.
- Nên thử trên vài ảnh mẫu trước khi chạy cả sách.

#### Bước 6. Bounding box, gộp câu và làm sạch

Gộp các box mức chữ/dòng thành đơn vị đoạn hoặc câu dựa trên tọa độ không gian (`BOX_MERGE`).

**Bounding box (định dạng PPOCRLabel):**

- **Mỗi box đúng 4 điểm.** Tọa độ tính trên đúng ảnh được nộp; nếu ảnh bị xoay, ghép hoặc đổi kích thước thì phải quy đổi lại.
- Nôm: đánh theo từng cột dọc, thứ tự **phải sang trái**, trên xuống dưới. Chú thích chữ nhỏ hai cột thì đánh 2 box.
- Quốc ngữ: theo hàng hoặc đoạn (hoặc 1 box cho cả trang), thứ tự trái sang phải, trên xuống dưới.
- Bỏ: số trang, tên sách, tiêu đề hoặc chân trang, dấu thư viện, ghi chú ngoài khung, tranh ảnh. Giữ tiêu đề chương mục thuộc nội dung chính nếu có bản dịch. Bảng biểu vẫn OCR.
- Trang rách: chỉ đánh tới ranh giới rách. Trang mờ nhưng đọc được: đánh bình thường.

**Làm sạch văn bản và kiểm tra chính tả:**

- Chung: loại dòng trùng do OCR lặp vùng; bỏ chú thích chân trang, chỉ mục như `[1]`, `(1)`, ghi chú dịch giả chèn giữa bản dịch; sửa ký tự rác và khoảng trắng bất thường; giữ nguyên tên riêng, niên hiệu, con số.
- Nôm: viết liền, không tự thêm dấu câu. Chữ chưa có trong Unicode hoặc font thì ghi `〓` (U+3013), mỗi `〓` thay đúng một chữ, và liệt kê trong báo cáo.
- Quốc ngữ: giữ nguyên cách viết gốc (từ cổ, dấu cũ như _Sài-Gòn_, _kỹ-sư_), chỉ sửa lỗi OCR. Từ ngắt bằng gạch ngang cuối dòng thì ghép lại và bỏ gạch (trừ tên riêng hoặc từ vốn có gạch nối như _A-ve_). Các dòng nối bằng 1 khoảng trắng.
- Kiểm tra chính tả Quốc ngữ bằng từ điển và/hoặc mô hình AI _(đang lên kế hoạch)_, nhưng không sửa từ cổ và cách viết gốc.
- **Không có ký tự xuống dòng trong ô CSV/XLSX** (cả Nôm lẫn Quốc ngữ).
- Chữ Nôm lem, nhòe không thấy: dùng `[MASK]`. Quy định gốc viết cho dịch âm, nên cần hỏi thầy trước khi áp dụng cho sách dịch nghĩa.

#### Bước 7. Kiểm tra thủ công (human-in-the-loop)

- Giao diện `src/gui.py` cho phép đối chiếu box nhận dạng với ảnh gốc, sửa lỗi và lưu các file trung gian đã kiểm tra.

#### Bước 8. Dò đối ứng trang và tạo `image_map`

- Hai bản không theo thứ tự 1–1 theo số trang, nên phải dò đối ứng bằng nội dung (tên riêng, con số, tiêu đề).
- File `<Tên sách>_image_map.json` (không bắt buộc nhưng nên làm):
  ```json
  {
    "pairs": [
      { "ch": ["Sách.010.jpg"], "vi": ["Sách.001.jpg"] },
      { "ch": ["Sách.009.jpg"], "vi": ["Sách.002.jpg"] },
      { "ch": ["Sách.008.jpg", "Sách.007.jpg"], "vi": ["Sách.003.jpg"] },
      {
        "ch": ["Sách.020.jpg"],
        "vi": [],
        "note": "Trang Quốc ngữ tương ứng bị mất khi scan"
      }
    ]
  }
  ```
- Các cặp sắp theo thứ tự đọc của bản Quốc ngữ. Trong vế `ch`, ảnh Nôm theo thứ tự đọc (số trang giảm dần). Hai vế không được cùng rỗng; một vế rỗng nghĩa là trang mất do scan.

#### Bước 9. Ghép câu, tách câu, dóng hàng

- **Ghép câu bị ngắt do chuyển trang trước khi tách câu.** Với phần Nôm T1, câu ngắt ở cuối ảnh N tiếp tục ở đầu ảnh N−1. Câu ghép lấy `img_id` của ảnh chứa phần đầu câu; ảnh kế tiếp bắt đầu đánh số từ câu đầu tiên sau phần được nối.
- Dấu gợi ý (không tuyệt đối): Nôm `。！？；：`, Quốc ngữ `.?!;:` kết hợp ngữ nghĩa (chú ý chữ viết tắt, số thứ tự, tên riêng có dấu chấm). Không tách câu quá ngắn (dưới khoảng 1–3 chữ).
- Kiểu dóng hàng: **1–1** (ưu tiên), **1–n**, **n–1**, **n–m** (chỉ khi bản dịch tái cấu trúc mạnh). Với n–1 và n–m, `sentence_id` là của câu Nôm đầu tiên được gộp. Ưu tiên đơn vị nhỏ nhất vẫn đủ nghĩa.
- Một cặp đúng khi: cùng nội dung; không mất ý quan trọng; không thêm nội dung của câu khác; tên riêng, chức danh, địa danh, thời gian, niên hiệu, con số tương ứng; ranh giới hợp lý; không ghép nhầm tiêu đề, số trang hay rác OCR.
- Mọi thứ (ghép câu, `sentence_id`, sắp xếp hàng) theo **thứ tự đọc của sách**.
- Luôn dóng hàng các trang có bản dịch, kể cả bìa và mục lục.
- Module: `src/aligning.py`.

#### Bước 10. Xuất file dóng hàng

File `<Tên sách>.csv` (UTF-8 **có BOM**) và `<Tên sách>.xlsx`, cùng 5 cột:

| Cột           | Nội dung                                                                             |
| ------------- | ------------------------------------------------------------------------------------ |
| `img_id`      | Tên ảnh, không có thư mục                                                            |
| `sentence_id` | `<img_id bỏ .jpg>.<n>`, n là số thứ tự câu Nôm trên trang, từ 1 (ví dụ `Sách.024.1`) |
| `ch_txt`      | Văn bản Hán Nôm                                                                      |
| `vi_txt`      | Văn bản Quốc ngữ                                                                     |
| `text_diff`   | Luôn là `null` (dịch nghĩa)                                                          |

- Ghi bằng thư viện `csv` hoặc `pandas`, không tự ghép chuỗi.
- Chuẩn hóa Unicode **NFC** cho cả hai vế.
- `.xlsx` không tô màu.
- Ngoài ra xuất `Label.txt` và `fileState.txt` (định dạng PPOCRLabel) cho từng thư mục ảnh.

---

## 6. Kiểm tra tự động trước khi nộp

- [ ] **Ảnh:** tên đúng cú pháp, đúng hướng, không trùng, chỉ JPG.
- [ ] **`Label.txt`, `fileState.txt`:** mở được bằng PPOCRLabel, mỗi box đúng 4 điểm, mọi dòng `fileState.txt` là `1`, mọi ảnh trong thư mục có dòng trong `Label.txt`.
- [ ] Văn bản `Label.txt` (nối theo thứ tự đọc) khớp với file dóng hàng, trừ các câu ghép do ngắt trang.
- [ ] **CSV/XLSX:** mở được bằng Excel hoặc Google Sheets, không lỗi font, không lệch cột.
- [ ] Mọi `text_diff` = `null` (không có `[]`).
- [ ] Không có ký tự xuống dòng trong ô; không có hàng nào hai vế cùng rỗng; không lẫn số trang, tiêu đề hay rác OCR.
- [ ] `sentence_id` đúng định dạng và theo thứ tự đọc.
- [ ] **`image_map`:** JSON hợp lệ; mọi tên ảnh tồn tại (`ch` hoặc `missing/ch`, `vi` hoặc `missing/vi`); không trùng trong cùng vế; không cặp nào hai vế rỗng; thư mục `missing` khớp với các cặp có một vế rỗng.
- [ ] Quốc ngữ đã kiểm tra chính tả (không sửa từ cổ và cách viết gốc).

## 7. Cấu trúc thư mục nộp

```text
<MSSV1_MSSV2_MSSV3_MSSV4>.zip
├── <Tên sách>/                      # tên y hệt tên file PDF được giao
│   ├── ch/                          # ảnh Nôm + Label.txt + fileState.txt
│   ├── vi/                          # ảnh Quốc ngữ + Label.txt + fileState.txt
│   ├── intro/, ref/, toc/           # tùy chọn; nếu nộp phải có Label.txt + fileState.txt
│   ├── blank/                       # trang trắng, không có chữ cần OCR
│   ├── misc/                        # bìa, trang không liên quan
│   ├── missing/ch/, missing/vi/     # trang mất do scan (không có Label/fileState)
│   ├── <Tên sách>.pdf               # bắt buộc
│   ├── <Tên sách>_updated.pdf       # nếu có chỉnh ảnh
│   ├── <Tên sách>_image_map.json    # nên làm
│   ├── <Tên sách>.xlsx              # bắt buộc
│   └── <Tên sách>.csv               # bắt buộc
├── <MSSV1_MSSV2_MSSV3_MSSV4>_report.pdf
├── source.zip                       # mã nguồn
└── extras.zip                       # tùy chọn, phải nêu trong báo cáo
```

Lưu ý: nếu trong quá trình xử lý tên sách bị mã hóa (ví dụ `Lorem%20ipsum`) thì khi nộp phải trả về đúng `Lorem ipsum`.

## 8. Báo cáo

File PDF, tên theo tên file zip, gồm:

- Họ tên, MSSV, email sinh viên của từng thành viên.
- Mô tả công việc đã làm (mô hình, quy trình).
- Tổng số cặp dịch nghĩa và tỷ lệ trên tổng số cặp.
- Tỷ lệ chữ tô vàng (bằng 0 vì không có dịch âm) và tỷ lệ hàng `null`.
- Danh sách các chữ `〓` (vị trí, mô tả cấu tạo).
- Trích dẫn (nếu có).
- **Phụ lục 4 ảnh chụp:** một trang Nôm và một trang Quốc ngữ mở bằng PPOCRLabel (đúng format, box đúng vị trí); một trang tính `.xlsx` (không lỗi font); một trang tính `.csv` mở bình thường (không lệch cột).

## 9. Tiến độ & checklist phát triển

- [x] **a. OCR Quốc ngữ:** `src/ocr_viet.py` (PyTesseract).
- [x] **b. Tích hợp OCR Hán Nôm:** upload ảnh, phân loại bố cục, OCR qua API kimhannom (`src/ocr_sino_nom.py`).
- [x] **c. Giao diện & kiểm tra thủ công:** Streamlit (`src/gui.py`) cho tách PDF, chỉnh tham số tiền xử lý, chạy OCR và sửa lỗi bán tự động.
- [ ] **d. Đặt tên ảnh, phân thư mục, phát hiện trang mất do scan.**
- [ ] **e. Gộp bounding box thành câu:** thuật toán gom cụm theo tọa độ để gộp box chữ/từ thành khối câu hoàn chỉnh.
- [ ] **f. Xuất PPOCRLabel:** `Label.txt`, `fileState.txt`.
- [ ] **g. Làm sạch văn bản & sửa chính tả Quốc ngữ:** từ điển hoặc mô hình ngôn ngữ/seq2seq để phát hiện và sửa lỗi OCR (có thể dùng AI hỗ trợ).
- [ ] **h. Dò đối ứng trang** và tạo `image_map.json`.
- [ ] **i. Ghép câu ngắt trang, tách câu và dóng hàng** (`src/aligning.py`).
- [ ] **j. Xuất `.csv` (UTF-8 BOM) và `.xlsx`** đúng 5 cột.
- [ ] **k. Script kiểm tra tự động** trước khi nộp (mục 6).
- [ ] **l. Benchmark tiền xử lý & OCR:** đánh giá định lượng bằng CER, WER qua `src/metric.py` và `src/benchmark_viet.py`; chỉ để nhóm đánh giá nội bộ, không phải tiêu chí nộp.
- [ ] **m. Thử thêm OCR đa năng cho Quốc ngữ** và voting.
- [ ] **n. Báo cáo PDF, `USER_GUIDE.md`, `source.zip`.**

## 10. Cấu trúc dự án

```text
.
├── pyproject.toml               # khai báo dự án uv và thư viện
├── uv.lock                      # khóa phiên bản thư viện để cài đặt tái lập được
├── README.md                    # tài liệu dự án
├── USER_GUIDE.md                # TODO: hướng dẫn chạy pipeline từ đầu đến cuối trên máy mới
├── .env                         # token API (không commit)
├── .gitignore
├── src/
│   ├── gui.py                   # giao diện Streamlit
│   ├── extraction.py            # tách PDF thành ảnh độ phân giải cao
│   ├── preprocess.py            # tiền xử lý hình thái, nhị phân hóa
│   ├── preprocess_settings.json # cấu hình tiền xử lý đã lưu
│   ├── ocr_viet.py              # OCR Quốc ngữ (Tesseract)
│   ├── ocr_sino_nom.py          # client API kimhannom
│   ├── metric.py                # CER, WER
│   ├── aligning.py              # dóng hàng câu
│   └── benchmark_viet.py        # benchmark OCR Quốc ngữ
├── T1_Sách Truyện Các Thánh (Tháng 1)
├── T1_Sách Truyện Các Thánh (Tháng 2)
├── T1_Sách Truyện Các Thánh (Tháng 3)
├── Dong_hang/                   # kết quả cuối cùng để nộp
├── Nom_Font/                    # font Hán Nôm
└── dictionaries-*/              # từ điển, font tham khảo
```

## 11. Môi trường đã chạy

> `TODO` (cần cho `USER_GUIDE.md`): phiên bản Python, hệ điều hành (ưu tiên Ubuntu), RAM, GPU nếu có. Với công cụ hoặc mô hình có tính phí: ghi rõ mô hình, prompt đã dùng và cách cài token.

## 12. Tài liệu tham khảo

- Hướng dẫn xây dựng dữ liệu song song Hán Nôm và Quốc ngữ, v2.3 (13/11/2026).
- Công cụ chuyển tự và OCR Hán Nôm: https://kimhannom.fit.hcmus.edu.vn/
- PPOCRLabel (công cụ đánh nhãn bounding box).
- Tesseract (UB-Mannheim build cho Windows): https://github.com/UB-Mannheim/tesseract/wiki

## 13. Ghi chú trích xuất ảnh

Mỗi trang Quốc ngữ tương ứng một trang Hán Nôm.

**T1_Sách Truyện Các Thánh (Tháng 1)** (470 trang)

- Việt: 13 - 237
- Hán Nôm: 241 - 465
- Extra: 1 - 12, 238 - 240, 466 - 470
- [x] Ảnh ngang: 338, 386, 430 (OCR lại)
- [x] Ảnh 465 xếp lại (󰀋傳各聖 trước, 印在寧富堂)

**- [x] T1_Sách Truyện Các Thánh (Tháng 2)** (458 trang)

- Việt: 7 - 231
- Hán Nôm: 234 - 456
- Extra: 1 - 6, 232 - 233, 457 - 458
- Phần chữ Nôm offset 1, tới trang 294.jpg offset 3, tới trang 312.jpg offset 5
- Phần chữ Nôm: trang thực của tài liệu
  - Mất 1 trang trống (dự đoán): 234
  - Mất 4 trang nội dung: 295, 296, 315, 316
  - 2 trang trùng: 424, 425
- [x] Thêm 一 vào 454.jpg (ngày thứ nhất)
- [x] Ảnh 456.jpg xếp lại (󰀋傳各聖 trước, 印在寧富堂)
- [x] BỎ TRANG 421.JPG, 422.JPG VÀ RENAME, XỬ LÝ CÁC FILE PHÍA SAU

**T1_Sách Truyện Các Thánh (Tháng 3)** (491 trang)

- Việt: 5 - 245
- Hán Nôm: 248 - 488
- Extra: 1 - 4, 246 - 247, 489 - 491
- Phần Quốc ngữ của Tháng 3 có offset 2, tới trang 93.jpg có offset 4, phần chữ Nôm offset 3
  - PDF trang 92.jpg (thì tài liệu là trang 94), trang 93.jpg thì tài liệu là trang 97
  - PDF trang 101.jpg thì tài liệu là trang 95, trang 102.jpg thì tài liệu là trang 96
  - Tới 103.jpg thì offset 2 trở lại
- Phần chữ Nôm:
  - Trang 412 và 413 bị ngược (409.jpg và 410.jpg)
- [x] Ảnh ngang: 298.jpg, 430.jpg, 483.jpg (OCR lại)
- [x] Ảnh ngược: 372.jpg
- Ảnh "nhăn": 390.jpg
- [x] RENAME TỪ TRANG 93.JPG ĐẾN 102.JPG
- [x] SỬA LẠI THỨ TỰ 409.JPG VÀ 410.JPG
- Khi dóng hàng, do mất 102.jpg Quốc ngữ bị mất nên 391 dùng kimhannom dịch phiên âm
- 390.jpg bị nhăn khi scan nên mất câu,
