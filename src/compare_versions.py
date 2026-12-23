"""So sánh XGBoost v1 (chỉ Kaggle), v2 (thêm Tranco hạng 1..200.000 làm benign) và v3
(thêm đặc trưng thương hiệu/host, tinh chỉnh lại). "v2" và "v3" có hệ số quyết định dò trên toàn bộ
val như decision.py; "_raw" là argmax xác suất gốc. Bản chính là v2 (models/), v3 ở models/v3.
Chỉ để báo cáo: việc chọn phiên bản dựa vào select_version.py (chỉ dùng val).

Mọi tập dùng ở đây đều không có domain nào trong train của v2 (train v1 là tập con của train v2),
trừ bảng tên miền phổ biến: cột in_train_v2 cho biết domain đó có nằm trong train v2 không.
"""
import json

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score

from config import CLASSES, MODELS, PROC, REPORTS
from decision import apply, search
from train import codes
from urltools import normalize_url, registered_domain

POPULAR = ["youtube.com", "facebook.com", "google.com", "github.com", "wikipedia.org",
           "amazon.com", "netflix.com", "microsoft.com", "apple.com", "tiktok.com",
           "instagram.com", "x.com", "linkedin.com", "reddit.com", "zoom.us", "shopee.vn",
           "vnexpress.net", "zalo.me", "tiki.vn", "dantri.com.vn", "chatgpt.com", "paypal.com"]


def load(v):
    d = MODELS / v if v else MODELS
    f = joblib.load(d / "featurizer.joblib")
    b = xgb.Booster(model_file=d / "xgb.ubj")
    b.set_param({"nthread": 8})
    return lambda urls: b.inplace_predict(f.transform(list(urls)))


def with_weights(fn, val):
    w, _, _ = search(fn(val["norm"]), codes(val["label"]))
    g = lambda urls: apply(fn(urls), w)  # noqa: E731
    g.w = w.round(4).tolist()
    return g


def main():
    df = pd.read_parquet(PROC / "clean.parquet")
    te = df[df["split"] == "test"]
    kg, tr_ = te[te["source"] == "kaggle"], te[te["source"] == "tranco"]
    ext = pd.read_parquet(PROC / "external.parquet")
    ext = ext[~ext["in_train"]]
    train_dom = set(df.loc[df["split"] == "train", "domain"])
    out, pop = {}, {}
    val = df[df["split"] == "val"]
    versions = {"v1": load("v1"), "v2_raw": load(""), "v3_raw": load("v3")}
    versions["v2"] = with_weights(versions["v2_raw"], val)
    versions["v3"] = with_weights(versions["v3_raw"], val)
    for name, fn in versions.items():
        y = codes(kg["label"])
        p = fn(kg["norm"]).argmax(1)
        pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=range(4), zero_division=0)
        bare = ~kg["norm"].str.contains("[/?]").to_numpy()
        r = {"kaggle_test": {"accuracy": float((p == y).mean()),
                             "macro_f1": float(f1_score(y, p, average="macro")),
                             "per_class": {c: {"precision": float(pr[i]), "recall": float(rc[i]),
                                               "f1": float(f1[i])} for i, c in enumerate(CLASSES)},
                             "recall_bare": {c: float((p[(y == i) & bare] == i).mean())
                                             for i, c in enumerate(CLASSES[:3])},
                             "recall_path": {c: float((p[(y == i) & ~bare] == i).mean())
                                             for i, c in enumerate(CLASSES[:3])}}}
        r["tranco_test_rank_1_200k"] = {"n": len(tr_),
                                        "recall_benign": float((fn(tr_["norm"]).argmax(1) == 0).mean())}
        P = fn(ext["norm"])
        for s, g in ext.groupby("source"):
            k = (ext["source"] == s).to_numpy()
            r[f"external_{s}"] = {"n": int(k.sum()),
                                  "recall": float((P[k].argmax(1) == codes(g["label"])).mean())}
        r["external_auc"] = float(roc_auc_score(ext["label"] != "benign", 1 - P[:, 0]))
        out[name] = r | ({"weights": fn.w} if hasattr(fn, "w") else {})
        Q = fn(map(normalize_url, POPULAR))
        for u, q in zip(POPULAR, Q):
            pop.setdefault(u, {"in_train_v2": registered_domain(u) in train_dom})[name] = {
                "pred": CLASSES[q.argmax()], "p_benign": round(float(q[0]), 3)}
    out["popular_domains"] = pop
    (REPORTS / "compare_versions.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
