"""Hằng số dùng chung. Mọi bước ngẫu nhiên đều dùng SEED."""
from pathlib import Path

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/malicious_phish.csv"
PROC = ROOT / "data/processed"
EXT = ROOT / "data/external"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"
CLASSES = ["benign", "phishing", "malware", "defacement"]

# Hai khối cuối file Kaggle (gốc PhishStorm) bị đảo nhãn phishing <-> benign.
# Chỉ số dòng 0-based sau pd.read_csv, đầu tính, cuối không tính. Xem REPORT.md mục 2.
SWAPPED_START = 555186

# v2: bộ Kaggle gần như không có trang benign phổ biến ở dạng chỉ có tên miền, nên mô hình v1
# học "tên miền trơn = phishing". Bổ sung tên miền Tranco hạng 1..TRANCO_TRAIN_MAX làm benign.
# Hạng thấp hơn (TRANCO_TEST_RANKS) để dành cho test chéo ngoài.
TRANCO_ZIP = EXT / "tranco/top-1m.csv.zip"
TRANCO_TRAIN_MAX = 200_000
TRANCO_TEST_RANKS = (200_001, 1_000_000)

# Bản chính hiện nay là v4 (train_v4.py, models/v4), không dùng cờ này. Cờ chỉ chọn v2 hay v3.
# "v2": 70 đặc trưng thủ công + TLD + TF-IDF URL (8.150 cột), siêu tham số của v1,
# tối đa 300 vòng. "v3": thêm 11 đặc trưng thương hiệu/tên miền và TF-IDF riêng cho host
# (11.161 cột), tinh chỉnh lại, tối đa 800 vòng. v3 không hơn v2 trên val (REPORT.md mục 4.3)
# nên v2 được chọn khi đó; mô hình v3 lưu ở models/v3. Cả hai đều dùng hệ số quyết định (decision.py).
VERSION = "v2"

for _p in (PROC, MODELS, FIGS):
    _p.mkdir(parents=True, exist_ok=True)
