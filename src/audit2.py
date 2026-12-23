"""Kiểm tra bổ sung: subdomain ở defacement, hiệu chỉnh xác suất, xung đột nhãn, URL mẫu."""
import json
import sys

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from config import CLASSES, MODELS, PROC, RAW, REPORTS
from features import manual_row, MANUAL_NAMES
from urltools import host_parts, is_valid, normalize_url, split_url

o = {}
df = pd.read_parquet(PROC / "clean.parquet")
df["sub"] = [bool(host_parts(split_url(u)[0])[0]) for u in df["norm"]]
o["subdomain_pct"] = {s: (g.groupby("label")["sub"].mean() * 100).round(2).to_dict() for s, g in df.groupby("split")}
o["subdomain_defacement_n"] = int((df["sub"] & (df["label"] == "defacement")).sum())
raw = pd.read_csv(RAW)
n = raw["url"].map(normalize_url)
ok = n.map(is_valid)
lab = raw["type"].where(raw.index < 555186, raw["type"].replace({"benign": "phishing", "phishing": "benign"}))
for k, l in (("orig", raw["type"]), ("fixed", lab)):
    c = l[ok].groupby(n[ok]).nunique()
    b = set(c.index[c > 1])
    o["conflict_" + k] = [len(b), int(n[ok].isin(b).sum())]
o["bare_exact"] = (100 * (~n[ok].str.contains("[/?]")).groupby(lab[ok]).mean()).round(3).to_dict()

f = joblib.load(MODELS / "featurizer.joblib")
b = xgb.Booster(model_file=MODELS / "xgb.ubj")


def cal(url, y):
    P = b.inplace_predict(f.transform(url))
    conf, hit = P.max(1), np.array(CLASSES)[P.argmax(1)] == np.asarray(y)
    bins = np.clip((conf * 10).astype(int), 0, 9)
    t = {f"{i/10:.1f}": [int((bins == i).sum()), round(float(conf[bins == i].mean()), 3),
                         round(float(hit[bins == i].mean()), 3)] for i in range(2, 10) if (bins == i).any()}
    ece = sum(v[0] * abs(v[1] - v[2]) for v in t.values()) / len(conf)
    hi = conf >= 0.99
    return {"ece": round(ece, 4), "bins[n,conf,acc]": t, ">=0.99": [int(hi.sum()), round(float(hit[hi].mean()), 4) if hi.any() else None]}


te, e = df[df["split"] == "test"], pd.read_parquet(PROC / "external.parquet")
e = e[~e["in_train"]]
o["cal_test"] = cal(te["norm"], te["label"])
t = e[e["source"] == "tranco"]
o["cal_tranco"] = cal(t["norm"], t["label"])
d = te[(te["label"] == "defacement") & ~te["sub"]].sample(2000, random_state=42)
p = lambda u: np.array(CLASSES)[b.inplace_predict(f.transform(u)).argmax(1)]
o["deface_recall_2000"] = round(float((p(d["norm"]) == "defacement").mean()), 4)
o["deface_recall_2000_with_sub"] = round(float((p("blog." + d["norm"]) == "defacement").mean()), 4)
o["demo"] = {u: dict(zip(CLASSES, b.inplace_predict(f.transform_raw([u]))[0].round(3).tolist())) for u in ("github.com", "google.com")}
(REPORTS / "audit2.json").write_text(json.dumps(o, indent=1, ensure_ascii=False), "utf-8")
print(json.dumps(o, ensure_ascii=False))
