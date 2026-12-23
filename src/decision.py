"""Bước 1 (v3): hệ số nhân xác suất cho từng lớp, chọn trên VAL để macro-F1 val cao nhất.

Trọng số cân bằng lớp lúc train đẩy xác suất về phía lớp thiểu số (nhất là phishing). Nhân xác
suất lớp c với w_c rồi chuẩn hóa lại tương đương cộng log(w_c) vào điểm (logit) của lớp đó.
Benign giữ w = 1. Test không tham gia.
"""
import json

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import f1_score

from config import MODELS, PROC

W_PATH = MODELS / "decision_weights.json"
GRID = np.exp(np.linspace(-2, 2, 41))


def f1(y, p):
    return f1_score(y, p, average="macro")


def search(P, y, passes=3):
    """Dò lần lượt từng lớp (coordinate ascent) trên lưới log-đều từ e^-2 tới e^2."""
    w, best = np.ones(P.shape[1]), f1(y, P.argmax(1))
    raw = best
    for _ in range(passes):
        for c in range(1, P.shape[1]):
            for g in GRID:
                v = w.copy()
                v[c] = g
                s = f1(y, (P * v).argmax(1))
                if s > best + 1e-6:
                    best, w = s, v
    return w, raw, best


def apply(P, w):
    Q = P * np.asarray(w)
    return Q / Q.sum(-1, keepdims=True)


def wrap(fn, w):
    g = lambda X: apply(fn(X), w)  # noqa: E731
    g.raw = fn
    return g


def load_weights():
    return {m: r["weights"] for m, r in json.loads(W_PATH.read_text("utf-8")).items()}


def main():
    from evaluate import load_models
    from train import codes
    df = pd.read_parquet(PROC / "clean.parquet")
    va = df[df["split"] == "val"]
    f = joblib.load(MODELS / "featurizer.joblib")
    X = sp.load_npz(PROC / "X_val.npz")
    out = {}
    for m, fn in load_models(f, adjust=False).items():
        y = codes(va["label_orig" if "gốc" in m else "label"])
        k = y >= 0
        w, raw, best = search(fn(X[k]), y[k])
        out[m] = {"weights": w.round(4).tolist(), "val_macro_f1_raw": raw,
                  "val_macro_f1_adjusted": best}
        print(m, out[m], flush=True)
    W_PATH.write_text(json.dumps(out, indent=1, ensure_ascii=False), "utf-8")


if __name__ == "__main__":
    main()
