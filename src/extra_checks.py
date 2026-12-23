"""Kiểm tra bổ sung cho bản chính trong models/: hiệu chỉnh xác suất, rò rỉ subdomain ở defacement,
tác động SHAP của dấu '/' và subdomain, lỗi benign, và vài chuỗi giả mạo thương hiệu.
Chỉ xử lý chuỗi, không truy cập URL nào. Kết quả: reports/extra_checks.json."""
import json

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb

from config import CLASSES, MODELS, PROC, REPORTS, SEED
from decision import apply, load_weights
from train import codes
from urltools import host_parts, normalize_url, split_url

f = joblib.load(MODELS / "featurizer.joblib")
b = xgb.Booster(model_file=MODELS / "xgb.ubj")
b.set_param({"nthread": 8})
W = load_weights()["XGBoost"]
raw = lambda X: b.inplace_predict(X)  # noqa: E731
adj = lambda X: apply(raw(X), W)      # noqa: E731


def cal(P, y):
    conf, hit = P.max(1), P.argmax(1) == y
    bins = np.clip((conf * 15).astype(int), 0, 14)
    ece = sum((bins == i).sum() * abs(conf[bins == i].mean() - hit[bins == i].mean())
              for i in range(15) if (bins == i).any()) / len(conf)
    hi = conf >= 0.99
    ph = P.argmax(1) == 1
    return {"ece_15bins": round(float(ece), 4), "n_conf_ge_0.99": int(hi.sum()),
            "acc_conf_ge_0.99": round(float(hit[hi].mean()), 4),
            "phishing_pred_mean_conf": round(float(conf[ph].mean()), 3),
            "phishing_precision": round(float(hit[ph].mean()), 3)}


def main():
    o = {}
    df = pd.read_parquet(PROC / "clean.parquet")
    te = df[df["split"] == "test"].reset_index(drop=True)
    kg = (te["source"] == "kaggle").to_numpy()
    X = sp.load_npz(PROC / "X_test.npz")[kg]
    te = te[kg].reset_index(drop=True)
    y = codes(te["label"])
    R, A = raw(X), apply(raw(X), W)
    o["calibration_kaggle_test"] = {"raw": cal(R, y), "adjusted": cal(A, y)}
    ext = pd.read_parquet(PROC / "external.parquet")
    t = ext[(~ext["in_train"]) & (ext["source"] == "tranco")]
    Xt = f.transform(t["norm"])
    yt = codes(t["label"])
    o["calibration_tranco_external"] = {"raw": cal(raw(Xt), yt), "adjusted": cal(adj(Xt), yt)}

    # lỗi ở lớp benign
    p = A.argmax(1)
    bare = ~te["norm"].str.contains("[/?]").to_numpy()
    err = (y == 0) & (p != 0)
    o["benign_errors"] = {"total": int(err.sum()), "to_phishing": int(((y == 0) & (p == 1)).sum()),
                          "bare": int((err & bare).sum())}

    # rò rỉ subdomain: 2.000 URL defacement không có subdomain, thêm 'blog.'
    sub = np.array([bool(host_parts(split_url(u)[0])[0]) for u in te["norm"]])
    d = te[(te["label"] == "defacement").to_numpy() & ~sub].sample(2000, random_state=SEED)
    pr = lambda u: adj(f.transform(list(u))).argmax(1)  # noqa: E731
    o["defacement_subdomain_test"] = {
        "recall": round(float((pr(d["norm"]) == 3).mean()), 4),
        "recall_with_blog_prefix": round(float((pr("blog." + d["norm"]) == 3).mean()), 4)}

    # SHAP: cùng mẫu 500 URL/lớp như explain.py
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), 500, replace=False) for c in range(4)])
    S = b.predict(xgb.DMatrix(X[idx]), pred_contribs=True)[:, :, :-1]
    names = list(f.names)
    Xi = X[idx]
    sh = {}
    for feat, cls in (("n_slash", 1), ("n_subdomains", 3), ("brand_any", 1), ("brand_is_domain", 1)):
        if feat not in names:
            continue
        j = names.index(feat)
        v = Xi[:, j].toarray().ravel()
        s = S[:, cls, j]
        sh[f"{feat}->{CLASSES[cls]}"] = {"value=0": [int((v == 0).sum()), round(float(s[v == 0].mean()), 3)],
                                       "value>0": [int((v > 0).sum()), round(float(s[v > 0].mean()), 3)
                                                   if (v > 0).any() else None]}
    o["shap_mean_by_value[n,mean]"] = sh

    # chuỗi giả mạo thương hiệu tự đặt (không phải URL thật đã biết, không truy cập)
    probe = ["paypal.com", "paypa1.com", "paypai.com", "paypal.com.secure-login.net",
             "secure-paypal-verify.com", "g00gle.com", "faceb00k-login.com", "rnicrosoft.com",
             "amazon.com", "amaz0n-account.com", "apple.com", "appleid-verify.com"]
    Xp = f.transform([normalize_url(u) for u in probe])
    Pp, Rp = adj(Xp), raw(Xp)
    o["brand_probes"] = {u: {"pred": CLASSES[Pp[i].argmax()], "p_benign": round(float(Pp[i, 0]), 3),
                             "pred_raw": CLASSES[Rp[i].argmax()]} for i, u in enumerate(probe)}
    (REPORTS / "extra_checks.json").write_text(json.dumps(o, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps(o, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
