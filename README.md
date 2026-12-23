# Phát hiện URL độc hại bằng học máy

Phân loại chuỗi URL thành 4 lớp: benign, phishing, malware, defacement. Toàn bộ code chỉ xử lý
URL dạng chuỗi, không mở URL nào trong dữ liệu hay URL người dùng nhập.

## Chạy demo

```powershell
python run_demo.py
```

Lần đầu chạy, chương trình tự cài thư viện và tải danh sách Tranco. Trình duyệt mở `http://127.0.0.1:8000`. Tùy chọn: `--port 8080`, `--no-browser`. Dừng bằng Ctrl+C.

## Dữ liệu

Repo không kèm dữ liệu train và báo cáo. Thư mục `data/` và `reports/` chỉ có trên máy tác giả; muốn train lại
thì phải tự tải dữ liệu.

## Bản chính: v4

Demo dùng `models/v4`. Chạy lại v4, sau khi đã có `data/processed/clean.parquet` từ
`prepare_data.py` và `external_data.py`:

```powershell
$env:PYTHONUTF8 = "1"
.venv\Scripts\python src\fetch_commoncrawl.py              # URL sạch có đường dẫn (~25 phút)
.venv\Scripts\python src\fetch_commoncrawl.py --platforms  # GitHub, Google Docs, Dropbox, ...
.venv\Scripts\python src\build_dataset.py                  # gộp, gắn tag, chia 4 thư mục
.venv\Scripts\python src\train_v4.py                       # đặc trưng, tinh chỉnh, XGBoost (~1,5 giờ)
.venv\Scripts\python src\train_v4.py rf lr weights         # mô hình so sánh
.venv\Scripts\python src\reputation.py                     # hệ số uy tín, dò trên val Kaggle
.venv\Scripts\python src\evaluate_v4.py                    # thêm --val để chấm trên val
```

`build_dataset.py` đọc các danh sách khác (PhishTank, JPCERT, Phishing.Database, URLhaus, defacement) từ
`data/downloads/`; phải tự tải về trước.

## Chạy lại v2/v3 từ đầu

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
$env:PYTHONIOENCODING = "utf-8"
.venv\Scripts\python src\prepare_data.py     # làm sạch, kiểm tra rò rỉ, chia theo domain
.venv\Scripts\python src\label_evidence.py   # bằng chứng đảo nhãn
.venv\Scripts\python src\build_features.py   # featurizer + ma trận đặc trưng
.venv\Scripts\python src\train.py            # rf, lr, tune3, xgb, xgb_orig (có checkpoint)
.venv\Scripts\python src\decision.py         # hệ số quyết định theo lớp, dò trên val
.venv\Scripts\python src\external_data.py    # tập test chéo ngoài
.venv\Scripts\python src\evaluate.py         # metrics.json + hình
.venv\Scripts\python src\diagnostics.py      # khoảng tin cậy, phân tích lỗi
.venv\Scripts\python src\explain.py          # SHAP
.venv\Scripts\python src\compare_versions.py # so sánh v1, v2, v3 (cần models/v1, models/v2)
.venv\Scripts\python src\extra_checks.py     # hiệu chỉnh xác suất, thử subdomain, chuỗi giả mạo
```


`train.py` nhận tên bước, ví dụ `train.py xgb`. XGBoost lưu checkpoint mỗi 10 vòng ở
`models/ckpt/`; bị dừng thì chạy lại đúng lệnh đó. Muốn train mới hoàn toàn thì xóa thư mục này
và `reports/train_info.json`.

## Thêm URLhaus (lớp malware)

Từ 21/10/2026 abuse.ch yêu cầu Auth-Key miễn phí (https://auth.abuse.ch/). Tải CSV theo
https://urlhaus.abuse.ch/api/, lưu thành `data/external/urlhaus/urlhaus.csv`, rồi chạy lại
`external_data.py` và `evaluate.py`.

## Thư mục

- `data/raw` dữ liệu gốc, `data/processed` dữ liệu sạch và ma trận, `data/external` nguồn ngoài
- `src` pipeline, `models` mô hình đã lưu, `demo` backend và giao diện
- `reports` báo cáo (`REPORT.md`), bảng và hình
