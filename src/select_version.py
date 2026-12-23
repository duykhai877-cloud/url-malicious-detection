"""Chọn phiên bản chỉ dựa trên val. Dò hệ số quyết định trên chính val rồi chấm trên val thì lạc
quan, nên ở đây val được chia đôi theo registered domain: dò hệ số trên nửa này, chấm trên nửa kia,
rồi đổi vai. Lặp với 5 cách chia (seed 42..46). Kết quả: reports/select_version.json."""
import json

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score

from config import MODELS, PROC, REPORTS, SEED
from decision import apply, search
from train import codes


def main():
    df = pd.read_parquet(PROC / "clean.parquet")
    va = df[df["split"] == "val"].reset_index(drop=True)
    y = codes(va["label"])
    P = {}
    for v in ("v2", "v3"):   # bản gốc lưu ở models/v2 và models/v3
        f = joblib.load(MODELS / v / "featurizer.joblib")
        b = xgb.Booster(model_file=MODELS / v / "xgb.ubj")
        P[v] = b.inplace_predict(f.transform(va["norm"]))
    doms = np.array(sorted(va["domain"].unique()))
    out = {v: {"raw": float(f1_score(y, p.argmax(1), average="macro")), "cross_fit": []}
           for v, p in P.items()}
    for s in range(SEED, SEED + 5):
        half = set(np.random.default_rng(s).permutation(doms)[: len(doms) // 2])
        a = va["domain"].isin(half).to_numpy()
        for v, p in P.items():
            sc = []
            for fit, ev in ((a, ~a), (~a, a)):
                w, _, _ = search(p[fit], y[fit])
                sc.append(f1_score(y[ev], apply(p[ev], w).argmax(1), average="macro"))
            out[v]["cross_fit"].append(round(float(np.mean(sc)), 4))
    for v in out:
        out[v]["cross_fit_mean"] = round(float(np.mean(out[v]["cross_fit"])), 4)
    out["v3_minus_v2_per_split"] = [round(a - b, 4) for a, b in
                                    zip(out["v3"]["cross_fit"], out["v2"]["cross_fit"])]
    (REPORTS / "select_version.json").write_text(json.dumps(out, indent=1), "utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
