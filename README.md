# Tiền xử lý dữ liệu - Đồ án cá nhân

Đồ án cá nhân môn Khai thác dữ liệu và ứng dụng: phân tích khám phá (EDA) và xây dựng pipeline tiền xử lý cho dữ liệu bảng (phần a) và dữ liệu văn bản (phần b). Toàn bộ kết quả được trình bày dưới dạng một Jupyter Book.

- **Sinh viên**: Lại Minh Thông
- **MSSV**: 24127127
- **Jupyter Book**: https://inykekayline.github.io/Preprocessing-Individual-Lab/

## Bộ dữ liệu

| Phần | Bộ dữ liệu | Nguồn | Mô tả |
|------|------------|-------|-------|
| (a) Dữ liệu bảng | Rain in Australia (weatherAUS) | [Kaggle](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package), [Hugging Face](https://huggingface.co/datasets/smilegeng/weatherAUS) | 145.460 quan trắc thời tiết hằng ngày tại 49 trạm ở Úc (2007 đến 2017), 23 cột (16 số, 5 phân loại, ngày, nhãn). Nhãn `RainTomorrow` (mưa ngày mai, Yes/No, lệch 78/22). 9 cột thiếu từ 5% trở lên, cao nhất `Sunshine` 48%. |
| (b) Dữ liệu văn bản | Twitter US Airline Sentiment | [Kaggle](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment), [Hugging Face](https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment) | 14.640 tweet gửi 6 hãng hàng không Mỹ (tháng 2/2015), 3 nhãn cảm xúc: negative 63%, neutral 21%, positive 16%. |

Dữ liệu thô không được đưa vào repo. Các notebook tự tải dữ liệu từ nguồn công khai khi chạy và lưu vào `data/raw/`.

## Cấu trúc repo

```
README.md
requirements.txt          # phiên bản cố định của mọi thư viện
book/
  _config.yml             # cấu hình Jupyter Book
  _toc.yml                # mục lục
  index.md                # trang giới thiệu
  01_EDA_tabular.ipynb            # phần (a): EDA dữ liệu bảng
  02_preprocessing_tabular.ipynb  # phần (a): tiền xử lý dữ liệu bảng
  03_text_preprocessing.ipynb     # phần (b): EDA và tiền xử lý văn bản
  report.md               # báo cáo tổng hợp, so sánh và thảo luận
src/
  config.py               # đường dẫn và seed dùng chung
  data.py                 # tải và kiểm tra dữ liệu (Hugging Face, dự phòng bản sao GitHub)
  stats_utils.py          # Little's MCAR test (EM), binary encoding
  text_utils.py           # các bước chuẩn hóa văn bản, tải dữ liệu NLTK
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

Mỗi lần push, GitHub Actions (`.github/workflows/deploy-book.yml`) build lại toàn bộ sách để phát hiện notebook lỗi. Chỉ bản trên nhánh `main` được xuất bản lên GitHub Pages.

Thời gian build khoảng 7 phút (chương tiền xử lý dữ liệu bảng khoảng 4 phút, chương văn bản khoảng 2 phút). Lần chạy đầu cần mạng để tải dữ liệu và tài nguyên NLTK (stopwords, punkt, wordnet, POS tagger) vào `data/raw/`.

## Tái lập kết quả

Mọi bước ngẫu nhiên (tạo giá trị thiếu nhân tạo, lấy mẫu, chia train/test, tái cân bằng) dùng chung seed `SEED = 42` trong `src/config.py`.
