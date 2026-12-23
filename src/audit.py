"""Tính lại độc lập các con số dùng trong báo cáo, từ dữ liệu gốc và mô hình đã lưu."""
import json
import re

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import tldextract
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix

from config import CLASSES, MODELS, PROC, RAW, REPORTS, SEED
from urltools import is_valid, normalize_url

o = {}
raw = pd.read_csv(RAW)
df = pd.read_parquet(PROC / "clean.parquet")
o["raw"] = [len(raw), raw["type"].value_counts().to_dict()]
n = raw["url"].map(normalize_url)
ok = n.map(is_valid)
o["invalid"] = int((~ok).sum())
o["clean"] = [len(df), int(df["norm"].nunique())]
o["normalize_not_idempotent"] = int((df["norm"].map(normalize_url) != df["norm"]).sum())
low = df.assign(l=df["norm"].str.lower()).groupby("l")["label"].agg(["size", "nunique"])
o["case_only_dups"] = [int((low["size"] > 1).sum()), int((low["nunique"] > 1).sum())]
# registered domain tính lại bằng thư viện, không qua urltools
ex = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
host = df["norm"].str.extract(r"^([^/?#]*)")[0].str.rsplit("@", n=1).str[-1].str.split(":").str[0].str.rstrip(".")
m = {h: (lambda e: f"{e.domain}.{e.suffix}" if e.suffix and e.domain else h)(ex(h)) for h in host.unique()}
d2 = host.map(m)
o["domain_mismatch"] = int((d2 != df["domain"]).sum())
g = df.assign(d2=d2).groupby("d2")["split"].nunique()
o["domains_in_multiple_splits"] = int((g > 1).sum())
o["split"] = pd.crosstab(df["split"], df["label"])[CLASSES].to_dict("index")

# mẫu rò rỉ, tính lại bằng regex trên raw + nhãn đã sửa
lab = raw["type"].where(raw.index < 555186, raw["type"].replace({"benign": "phishing", "phishing": "benign"}))
u = raw["url"]
pat = {"http://": u.str.match("(?i)http://"), "cuoi /": u.str.endswith("/"),
       "bare": ~n.str.contains("[/?]"), "ip": n.str.match(r"\d+\.\d+\.\d+\.\d+(?:[:/?]|$)"),
       "com_": n.str.contains("option=com_", regex=False), "index.php": n.str.contains("index.php", regex=False),
       "Mozi": n.str.contains("/Mozi.", regex=False)}
o["leak_pct"] = {k: (v[ok].groupby(lab[ok]).mean() * 100).round(1).to_dict() for k, v in pat.items()}
top = df[df["label"] == "malware"]["domain"].value_counts()
o["malware_top10_pct"] = round(100 * top.head(10).sum() / top.sum(), 1)
df["bare"] = ~df["norm"].str.contains("[/?]")
o["bare_pct"] = {s: (x.groupby("label")["bare"].mean() * 100).round(1).to_dict() for s, x in df.groupby("split")}

f = joblib.load(MODELS / "featurizer.joblib")
o["features"] = [f.n_numeric, f.n_manual - f.n_numeric, len(f.names) - f.n_manual, len(f.names)]
o["tld_cols"] = f.names[f.n_numeric:f.n_manual][-3:]
te = df[df["split"] == "test"].reset_index(drop=True)
X = f.transform(te["norm"])                 # tính lại đặc trưng từ chuỗi, không dùng X_test.npz
o["X_test_same"] = bool(abs(X - sp.load_npz(PROC / "X_test.npz")).max() < 1e-6)
y = te["label"].to_numpy()
C = np.array(CLASSES)
b, bo = (xgb.Booster(model_file=MODELS / f"{x}.ubj") for x in ("xgb", "xgb_orig_labels"))
rf, lr = joblib.load(MODELS / "rf.joblib"), joblib.load(MODELS / "lr.joblib")
o["rf_trees_lr_iter_xgb_rounds"] = [len(rf.estimators_), int(lr[-1].n_iter_[0]), b.num_boosted_rounds(), bo.num_boosted_rounds()]
P = {"XGB": C[b.inplace_predict(X).argmax(1)], "RF": C[rf.predict(X[:, :f.n_manual].toarray())],
     "LR": C[lr.predict(X)], "XGBo": C[bo.inplace_predict(X).argmax(1)]}
w = 1 / te.groupby("domain")["domain"].transform("size")
for k, p in P.items():
    r = classification_report(y, p, labels=CLASSES, output_dict=True)
    rw = classification_report(y, p, labels=CLASSES, output_dict=True, sample_weight=w)
    q = te["label_orig"].notna().to_numpy()
    ro = classification_report(te["label_orig"][q], p[q], labels=CLASSES, output_dict=True)
    o[k] = {"acc": round(float((y == p).mean()), 4), "mF1": round(r["macro avg"]["f1-score"], 4),
            "mF1_dom": round(rw["macro avg"]["f1-score"], 4),
            "orig_acc_mF1": [round(float((te["label_orig"][q] == p[q]).mean()), 4), round(ro["macro avg"]["f1-score"], 4)],
            **{c: [round(r[c][z], 4) for z in ("precision", "recall", "f1-score")] for c in CLASSES}}
p = P["XGB"]
bn = te["label"] == "benign"
o["xgb_benign_errors"] = [int((bn & (p != y)).sum()), int((bn & (p != y) & te["bare"]).sum())]
va = df[df["split"] == "val"]
pb = va["domain"] == "pastebin.com"
pv = C[b.inplace_predict(f.transform(va["norm"][pb])).argmax(1)]
o["pastebin_val"] = pd.crosstab(va["label"][pb].to_numpy(), pv).to_dict()
o["test_malware_top"] = te[te["label"] == "malware"]["domain"].value_counts(normalize=True).head(2).round(3).to_dict()

e = pd.read_parquet(PROC / "external.parquet")
tr = set(df.loc[df["split"] == "train", "domain"])
o["ext_all"] = e["source"].value_counts().to_dict()
e = e[~e["domain"].isin(tr)]
o["ext_used"] = e.groupby("source").agg(n=("norm", "size"), d=("domain", "nunique"), k=("in_kaggle", "sum")).to_dict("index")
XE = f.transform(e["norm"])
for k, q in {"XGB": C[b.inplace_predict(XE).argmax(1)], "RF": C[rf.predict(XE[:, :f.n_manual].toarray())],
             "LR": C[lr.predict(XE)], "XGBo": C[bo.inplace_predict(XE).argmax(1)]}.items():
    o["ext_" + k] = {s: round(float((q == e["label"])[(e["source"] == s).to_numpy()].mean()), 4) for s in ("openphish", "tranco")}

# SHAP: xếp hạng theo lớp, và chiều tác động của "không có dấu /"
rng = np.random.default_rng(SEED)
ix = np.concatenate([rng.choice(np.flatnonzero(y == c), 500, replace=False) for c in CLASSES])
S = b.predict(xgb.DMatrix(X[ix]), pred_contribs=True)[:, :, :-1]
nm = np.array(f.names, object)
imp = np.abs(S).mean(0)
o["shap_top"] = {c: [f"{nm[j]} {imp[i, j]:.3f}" for j in np.argsort(-imp[i])[:8]] for i, c in enumerate(CLASSES)}
tot = imp.mean(0)
gr = np.where(np.arange(len(nm)) < 70, "manual", np.where(np.arange(len(nm)) < 150, "tld", "tfidf"))
o["shap_share"] = {k: round(100 * float(tot[gr == k].sum() / tot.sum()), 1) for k in ("manual", "tld", "tfidf")}
j = int(np.flatnonzero(nm == "n_slash")[0])
v = X[ix][:, j].toarray().ravel()
o["shap_phishing_nslash"] = {"=0": float(S[v == 0, 1, j].mean()), ">0": float(S[v > 0, 1, j].mean())}
js = int(np.flatnonzero(nm == "n_subdomains")[0])
v = X[ix][:, js].toarray().ravel()
o["shap_deface_nsub"] = {"=0": float(S[v == 0, 3, js].mean()), ">0": float(S[v > 0, 3, js].mean())}
(REPORTS / "audit.json").write_text(json.dumps(o, indent=1, ensure_ascii=False, default=float), "utf-8")
print(json.dumps(o, ensure_ascii=False, default=float).replace('}, "', '},\n"'))
