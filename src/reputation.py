"""Uy tín tên miền: tín hiệu thứ hai, đứng ngoài mô hình chuỗi.

Mô hình chỉ thấy ký tự nên không biết ptit.edu.vn hay facebook.com là thật. Ở đây xác suất benign
được nhân với một hệ số nếu tên miền đăng ký nằm trong Tranco top 1 triệu, theo 3 bậc thứ hạng.
Không áp dụng cho dịch vụ nhiều người dùng (SharePoint, GitHub, Google Docs, ...) vì uy tín của dịch
vụ không nói gì về người đăng nội dung.

Không đưa thứ hạng vào mô hình: phần lớn benign mới lấy từ chính Tranco nên mô hình sẽ học thuộc
"có trong Tranco = benign". Vì lý do đó hệ số chỉ dò trên phần VAL của Kaggle, nơi URL benign
không được chọn theo Tranco. Ghi models/v4/reputation.json.
"""
import json

import numpy as np
import pandas as pd

from build_dataset import group_of
from config import CLASSES
from prepare_data import read_tranco
from urltools import registered_domain

TIERS = [10_000, 100_000, 1_000_000]
GRID = np.exp(np.linspace(0, 4, 17))          # chỉ được tăng benign, tối đa e^4 ≈ 55 lần


def ranks():
    t = read_tranco()
    return dict(zip(t["url"], t["rank"]))


def tier(norm, rank):
    """0..2 theo bậc hạng, -1 nếu không có trong Tranco hoặc là dịch vụ nhiều người dùng."""
    r = rank.get(registered_domain(norm))
    if r is None or group_of(norm)[1]:
        return -1
    return next(i for i, m in enumerate(TIERS) if r <= m)


def boost(P, tiers, factors):
    """Nhân xác suất benign theo bậc rồi chuẩn hóa lại."""
    Q = np.array(P, float)
    t = np.asarray(tiers)
    Q[:, 0] *= np.where(t >= 0, np.asarray(factors)[t], 1.0)
    return Q / Q.sum(1, keepdims=True)


def main():
    import scipy.sparse as sp
    import train_v4 as V
    from decision import apply, f1
    from train import codes
    df = pd.read_parquet(V.P4 / "clean.parquet")
    va = df[df["split"] == "val"].reset_index(drop=True)
    k = (va["source"] == "kaggle").to_numpy()
    w = json.loads((V.M4 / "decision_weights.json").read_text("utf-8"))["XGBoost"]["weights"]
    X = sp.load_npz(V.P4 / "X_val.npz")[k]
    P = apply(V.predictors(("xgb",))["XGBoost"](X), w)
    y = codes(va["label"][k])
    rank = ranks()
    t = np.array([tier(u, rank) for u in va["norm"][k]])
    out = {"share_in_tranco": {c: {str(m): float((t[y == i] == j).mean()) for j, m in enumerate(TIERS)}
                               for i, c in enumerate(CLASSES)}}
    fac, best = np.ones(3), f1(y, P.argmax(1))
    out["val_kaggle_before"] = best
    for _ in range(2):
        for j in range(3):
            for g in GRID:
                v = fac.copy()
                v[j] = g
                s = f1(y, boost(P, t, v).argmax(1))
                if s > best + 1e-6:
                    best, fac = s, v
    p0, p1 = P.argmax(1), boost(P, t, fac).argmax(1)
    out |= {"tiers": TIERS, "factors": fac.round(3).tolist(), "val_kaggle_after": best,
            "recall_before": [float((p0[y == c] == c).mean()) for c in range(4)],
            "recall_after": [float((p1[y == c] == c).mean()) for c in range(4)]}
    (V.M4 / "reputation.json").write_text(json.dumps(out, indent=1), "utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
