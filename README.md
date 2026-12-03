# Tiền xử lý dữ liệu - Đồ án cá nhân

Đồ án cá nhân môn Khai thác dữ liệu và ứng dụng: phân tích khám phá (EDA) và xây dựng pipeline tiền xử lý cho dữ liệu bảng (phần a) và dữ liệu văn bản (phần b). Toàn bộ kết quả được trình bày dưới dạng một Jupyter Book.

- **Sinh viên**: Họ tên sinh viên
- **MSSV**: MSSV
- **Jupyter Book**: https://inykekayline.github.io/Preprocessing-Individual-Lab/

## Bộ dữ liệu

| Phần | Bộ dữ liệu | Nguồn | Mô tả |
|------|------------|-------|-------|
| (a) Dữ liệu bảng | (sẽ cập nhật) | | |
| (b) Dữ liệu văn bản | (sẽ cập nhật) | | |

Dữ liệu thô không được đưa vào repo. Các notebook tự tải dữ liệu từ nguồn công khai khi chạy và lưu vào `data/raw/`.

## Cấu trúc repo

```
README.md
requirements.txt          # phiên bản cố định của mọi thư viện
book/
  _config.yml             # cấu hình Jupyter Book
  _toc.yml                # mục lục
  index.md                # trang giới thiệu
  report.md               # báo cáo tổng hợp, so sánh và thảo luận
src/                      # module hỗ trợ (đường dẫn, seed, tải dữ liệu)
data/
  raw/                    # dữ liệu tải về (không commit)
  processed/              # dữ liệu sau tiền xử lý (không commit)
.github/workflows/        # build và xuất bản sách lên GitHub Pages
```

## Cài đặt môi trường

Yêu cầu Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Build sách

```bash
jupyter-book build book
```

Lệnh này chạy lại toàn bộ notebook từ đầu trên kernel mới rồi sinh HTML trong `book/_build/html/`. Mở `book/_build/html/index.html` để xem.

Mỗi lần push lên nhánh `main`, GitHub Actions (`.github/workflows/deploy-book.yml`) tự build và xuất bản sách lên GitHub Pages.

## Tái lập kết quả

Mọi bước ngẫu nhiên (tạo giá trị thiếu nhân tạo, lấy mẫu, chia train/test, tái cân bằng) dùng chung seed `SEED = 42` trong `src/config.py`.
