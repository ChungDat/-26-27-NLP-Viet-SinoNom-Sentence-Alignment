# Pipeline

1. Clone repository:

   ```bash
   git clone https://github.com/ChungDat/-26-27-NLP-Viet-SinoNom-Sentence-Alignment.git
   cd -26-27-NLP-Viet-SinoNom-Sentence-Alignment
   ```

2. Cài thư viện Python bằng `uv`:

   ```bash
   uv sync
   ```

3. Cấu hình biến môi trường (`.env`):
   Tạo file `.env` ở thư mục gốc:

   ```bash
   touch .env
   ```

   Thêm token vào `.env`:

   ```env
   TOKEN="your_kimhannom_jwt_token_here"
   ```

4. Khởi tạo `streamlit`:

```bash
uv run streamlit run src/gui.py
```

5. Trích xuất ảnh thành các thư mục `vi` và `ch` với các tài liệu sách
6. Chạy [Scheduler](scripts/kim_api/README.md) để có kết quả api

```bash
nohup uv run python scripts/kim_api/scheduler.py --input-dir T1_Sách Truyện Các Thánh (Tháng 1)/ch --output-dir T1_Sách Truyện Các Thánh (Tháng 1)/api_result [--token "<TOKEN>"] > scheduler.log 2>&1 &
nohup uv run python scripts/kim_api/scheduler.py --input-dir T1_Sách Truyện Các Thánh (Tháng 2)/ch --output-dir T1_Sách Truyện Các Thánh (Tháng 2)/api_result [--token "<TOKEN>"] > scheduler.log 2>&1 &
nohup uv run python scripts/kim_api/scheduler.py --input-dir T1_Sách Truyện Các Thánh (Tháng 3)/ch --output-dir T1_Sách Truyện Các Thánh (Tháng 3)/api_result [--token "<TOKEN>"] > scheduler.log 2>&1 &
```

7. Chạy OCR Quốc ngữ để có `Label.txt` và `textState.txt`
8. Chạy OCR Hán Nôm sau khi chạy [Scheduler](scripts/kim_api/README.md) để có `Label.txt` và `textState.txt`.
9. Chạy `scripts/image_mapping.py` để tạo file ánh xạ ảnh.
10. Chạy `Label_to_CSV` để dóng hàng thủ công.
11. Chạy

```bash
uv run python scripts/prepare_and_align.py --config "configs/alignment_configs/T1_Sách Truyện Các Thánh (Tháng 1).yaml"
uv run python scripts/prepare_and_align.py --config "configs/alignment_configs/T1_Sách Truyện Các Thánh (Tháng 2).yaml"
uv run python scripts/prepare_and_align.py --config "configs/alignment_configs/T1_Sách Truyện Các Thánh (Tháng 3).yaml"
```

để có kết quả kiểm tra

12. Chạy

```bash
uv run python scripts/highlight_diff.py --config "configs/alignment_configs/T1_Sách Truyện Các Thánh (Tháng 1).yaml"
uv run python scripts/highlight_diff.py --config "configs/alignment_configs/T1_Sách Truyện Các Thánh (Tháng 2).yaml"
uv run python scripts/highlight_diff.py --config "configs/alignment_configs/T1_Sách Truyện Các Thánh (Tháng 3).yaml"
```

để có kết quả `.xlsx`.

13. Chạy

```bash
uv run python scripts/xlsx_to_csv.py "T1_Sách Truyện Các Thánh (Tháng 1)/T1_Sách Truyện Các Thánh (Tháng 1).xlsx"
uv run python scripts/xlsx_to_csv.py "T1_Sách Truyện Các Thánh (Tháng 2)/T1_Sách Truyện Các Thánh (Tháng 2).xlsx"
uv run python scripts/xlsx_to_csv.py "T1_Sách Truyện Các Thánh (Tháng 3)/T1_Sách Truyện Các Thánh (Tháng 3).xlsx"
```

để có kết quả `.csv`
