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

Dữ liệu thô không được đưa vào repo. Notebook tự lấy dữ liệu khi chạy (mã trong `src/data.py`, gọi từ ô đầu tiên của mỗi chương) và lưu một bản vào `data/raw/`, các lần chạy sau đọc lại bản này. Nguồn được thử lần lượt, nguồn đầu tiên trả về đúng kích thước dữ liệu sẽ được dùng:

1. Thư mục `/kaggle/input`: khi chạy trên Kaggle và đã gắn dataset bằng "Add Input", không cần tải gì.
2. Hugging Face, qua thư viện `datasets`.
3. Kaggle, qua thư viện `kagglehub` (dataset công khai, không cần đăng nhập).
4. Bản sao công khai trên GitHub, chỉ dùng khi ba nguồn trên không truy cập được.

Mục [Nâng cao] Sentence Transformer của chương văn bản tải thêm mô hình `sentence-transformers/all-MiniLM-L6-v2` (khoảng 90 MB) từ Hugging Face. Nếu không có mạng, mục này được bỏ qua và phần còn lại vẫn chạy.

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
  data.py                 # tải và kiểm tra dữ liệu (Kaggle input, Hugging Face, kagglehub, dự phòng GitHub)
  stats_utils.py          # Little's MCAR test (EM), binary encoding
  text_utils.py           # các bước chuẩn hóa văn bản, tải dữ liệu NLTK
  text_models.py          # word cloud và Word2Vec (skip-gram, negative sampling) tự cài bằng numpy, matplotlib
tests/
  run_notebooks.py        # chạy lại mọi notebook, ghi thời gian chạy
  test_spec.py            # kiểm tra từng yêu cầu của đề bài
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
# Linux: cài bản torch chỉ dùng CPU trước để tránh tải vài GB thư viện CUDA
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Build sách

```bash
jupyter-book build book
```

Lệnh này chạy lại toàn bộ notebook từ đầu trên kernel mới rồi sinh HTML trong `book/_build/html/`. Mở `book/_build/html/index.html` để xem.

Mỗi lần push, GitHub Actions (`.github/workflows/deploy-book.yml`) build lại toàn bộ sách để phát hiện notebook lỗi. Chỉ bản trên nhánh `main` được xuất bản lên GitHub Pages.

Thời gian chạy toàn bộ notebook khoảng 8 phút (đo trên GitHub Actions và trên máy 4 nhân: chương EDA dữ liệu bảng khoảng 30 giây, chương tiền xử lý dữ liệu bảng khoảng 3,5 đến 4 phút, chương văn bản khoảng 3 đến 4,5 phút, trong đó mục Sentence Transformer khoảng 1 phút). Lần chạy đầu cần mạng để tải dữ liệu, tài nguyên NLTK (stopwords, punkt, wordnet, POS tagger) và mô hình Sentence Transformer.

## Kiểm thử theo đề bài

Thư mục `tests/` kiểm tra repo theo các yêu cầu của đề (Course Lab Book), không dựa vào nội dung notebook:

```bash
python tests/run_notebooks.py    # chạy lại từng notebook trên kernel mới, ghi thời gian chạy
pytest tests -v                  # kiểm tra yêu cầu: cấu trúc repo, dữ liệu, từng kỹ thuật bắt buộc
```

Mỗi test mang mã yêu cầu: G (nộp bài, chung), T (phần a, dữ liệu bảng), X (phần b, văn bản). Workflow `.github/workflows/spec-tests.yml` chạy bộ test này trên mỗi lần push vào nhánh khác `main`.

## Chạy trên Kaggle

1. Tạo notebook mới trên Kaggle, bật **Internet** trong phần Settings (cần xác minh số điện thoại).
2. (Tùy chọn) "Add Input" hai dataset `jsphyg/weather-dataset-rattle-package` và `crowdflower/twitter-airline-sentiment` để không phải tải lại dữ liệu.
3. Chạy trong một ô:

```
!git clone https://github.com/inykekayline/Preprocessing-Individual-Lab.git
%cd Preprocessing-Individual-Lab
!pip install -q -r requirements.txt
!python tests/run_notebooks.py
!pytest tests -q
```

Notebook đã chạy nằm ở `tests/_executed/`. Nếu phiên bản Python của Kaggle không cài được đúng các phiên bản trong `requirements.txt`, cài các thư viện còn thiếu (`missingno`, `kagglehub`, `sentence-transformers`) mà không ghim phiên bản; kết quả số có thể lệch rất nhỏ.

## Tái lập kết quả

Mọi bước ngẫu nhiên (tạo giá trị thiếu nhân tạo, lấy mẫu, chia train/test, tái cân bằng) dùng chung seed `SEED = 42` trong `src/config.py`.
