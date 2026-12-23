"""Chẩn đoán sau đánh giá (không dùng để chỉnh mô hình): KTC theo domain, hình dạng URL ngoài."""
import json

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from config import CLASSES, MODELS, PROC, REPORTS, SEED
from evaluate import load_models
from train import codes

MAIN = ["XGBoost", "Random Forest", "Logistic Regression"]


def f1_from_counts(C):
    """C: (B,4,4) -> macro-F1 (B,)."""
    tp = np.einsum("bii->bi", C)
    return (2 * tp / np.maximum(C.sum(1) + C.sum(2), 1e-9)).mean(1)


def main():
    df_all = pd.read_parquet(PROC / "clean.parquet")
    df = df_all[df_all["source"] == "kaggle"]   # mục 1-2: chỉ phần Kaggle, như v1
    f = joblib.load(MODELS / "featurizer.joblib")
    models = load_models(f)
    rng = np.random.default_rng(SEED)
    out = {}

    # 1) macro-F1 test + KTC 95% bootstrap theo domain, hiệu số ghép cặp với XGBoost
    te = df[df["split"] == "test"]
    X = sp.load_npz(PROC / "X_test.npz")[(df_all.loc[df_all["split"] == "test", "source"] == "kaggle").to_numpy()]
    y = codes(te["label"])
    g, _ = pd.factorize(te["domain"])
    nd = g.max() + 1
    W = rng.poisson(1, (400, nd)).astype(np.float32)    # bootstrap Poisson theo domain
    boot = {}
    for m in MAIN:
        p = models[m](X).argmax(1)
        M = sp.csr_matrix((np.ones(len(y)), (g, y * 4 + p)), shape=(nd, 16))
        boot[m] = f1_from_counts((M.T @ W.T).T.reshape(-1, 4, 4))
        out.setdefault("test_macro_f1_ci95", {})[m] = np.percentile(boot[m], [2.5, 97.5]).round(4).tolist()
    for m in MAIN[1:]:
        out.setdefault("xgb_minus", {})[m] = np.percentile(boot["XGBoost"] - boot[m], [2.5, 97.5]).round(4).tolist()

    # 2) val vs test: mức dao động do vài domain lớn
    va = df[df["split"] == "val"]
    yv = codes(va["label"])
    pv = models["XGBoost"](sp.load_npz(PROC / "X_val.npz")[
        (df_all.loc[df_all["split"] == "val", "source"] == "kaggle").to_numpy()]).argmax(1)
    out["xgb_val"] = {"f1": dict(zip(CLASSES, f1_score(yv, pv, average=None).round(4).tolist())),
                      "confusion": confusion_matrix(yv, pv).tolist()}
    mal = va[yv == 2].assign(ok=pv[yv == 2] == 2).groupby("domain")["ok"].agg(["size", "mean"])
    out["val_malware_top_domains"] = mal.nlargest(5, "size").round(3).to_dict("index")
    out["top_domain_share"] = {s: {c: round(float(d["domain"].value_counts(normalize=True).iloc[0]), 3)
                                   for c, d in df[df["split"] == s].groupby("label")}
                               for s in ("train", "val", "test")}

    # 3) tập ngoài: hình dạng URL và AUC trên cùng hình dạng (chỉ có domain)
    e = pd.read_parquet(PROC / "external.parquet")
    e = e[~e["in_train"]].reset_index(drop=True)
    bare = ~e["norm"].str.contains("[/?]").to_numpy()
    ph = (e["source"] == "openphish").to_numpy()
    out["external_bare_domain_pct"] = {"openphish": round(100 * bare[ph].mean(), 1),
                                       "tranco": round(100 * bare[~ph].mean(), 1)}
    XE = f.transform(e["norm"])
    dom = e.loc[ph, "domain"].to_numpy()
    ud, di = np.unique(dom, return_inverse=True)
    for m, fn in models.items():
        s = 1 - fn(XE)[:, 0]
        neg = np.sort(s[~ph])
        rank = (np.searchsorted(neg, s[ph], "left") + np.searchsorted(neg, s[ph], "right")) / 2 / len(neg)
        num, cnt = np.bincount(di, rank), np.bincount(di)
        i = rng.integers(0, len(ud), (2000, len(ud)))
        r = {"auc": float(rank.mean()),
             "auc_ci95": np.percentile(num[i].sum(1) / cnt[i].sum(1), [2.5, 97.5]).round(3).tolist(),
             "n_bare_openphish": int((bare & ph).sum())}
        k = bare | ~ph
        r["auc_bare_only"] = float(roc_auc_score(ph[k], s[k]))
        r["openphish_flagged_bare"] = float((fn(XE[bare & ph]).argmax(1) != 0).mean())
        out.setdefault("external_auc", {})[m] = r

    # 4) tỉ lệ benign trong train theo hình dạng URL
    for key, d in (("train_bare_domain_kaggle", df), ("train_bare_domain_with_tranco", df_all)):
        tr = d[d["split"] == "train"]
        b = ~tr["norm"].str.contains("[/?]")
        out[key] = {c: {"n": int((b & (tr["label"] == c)).sum()),
                        "pct_of_class": round(100 * float(b[tr["label"] == c].mean()), 1)}
                    for c in CLASSES}
    (REPORTS / "diagnostics.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
