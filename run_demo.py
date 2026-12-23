"""Chạy demo bằng một lệnh:  python run_demo.py  [--port 8000] [--no-browser]

Tự tạo .venv và cài requirements.txt nếu chưa có.
"""
import argparse
import subprocess
import sys
import threading
import time
import urllib.request
import venv
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = ROOT / ".venv" / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")

TRANCO = ROOT / "data/external/tranco/top-1m.csv.zip"


def open_when_ready(url):
    for _ in range(120):
        try:
            urllib.request.urlopen(url + "/api/health", timeout=1)
            webbrowser.open(url)
            return
        except OSError:
            time.sleep(0.5)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):  # console Windows có thể không phải UTF-8
        stream.reconfigure(encoding="utf-8", errors="replace")
    a = argparse.ArgumentParser()
    a.add_argument("--port", type=int, default=8000)
    a.add_argument("--no-browser", action="store_true")
    a = a.parse_args()
    for f in ("v4/featurizer.joblib", "v4/xgb.ubj", "v4/decision_weights.json", "v4/reputation.json"):
        if not (ROOT / "models" / f).exists():
            sys.exit(f"Thiếu models/{f}. Hãy train trước (xem README.md).")
    if not PY.exists():
        print("Tạo .venv và cài thư viện (chỉ lần đầu)...")
        venv.create(ROOT / ".venv", with_pip=True)
    if subprocess.run([PY, "-c", "import fastapi, uvicorn, xgboost, sklearn, tldextract"],
                      capture_output=True).returncode:
        subprocess.check_call([PY, "-m", "pip", "install", "-r", ROOT / "requirements.txt"])
    if not TRANCO.exists():
        print("Tải danh sách Tranco top 1 triệu để tra uy tín tên miền (chỉ lần đầu, ~10 MB)...")
        TRANCO.parent.mkdir(parents=True, exist_ok=True)
        tmp = TRANCO.with_suffix(".part")
        urllib.request.urlretrieve("https://tranco-list.eu/top-1m.csv.zip", tmp)
        tmp.replace(TRANCO)
    url = f"http://127.0.0.1:{a.port}"
    print(f"Demo: {url}  (Ctrl+C để dừng)")
    if not a.no_browser:
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    try:
        sys.exit(subprocess.call([PY, "-m", "uvicorn", "app:app", "--app-dir", ROOT / "demo",
                                  "--host", "127.0.0.1", "--port", str(a.port),
                                  "--log-level", "warning"]))
    except KeyboardInterrupt:
        pass
