"""So sánh v2 (bản cũ) và v4 trên cùng tập test. Ghi reports/v4/metrics.json.

Tập test (không tập nào dùng để train hay chọn mô hình):
- kaggle : phần test Kaggle cũ                 - new    : URL từ nguồn mới, group chưa thấy khi train
- recent : phishing mới nhất (từ 2026-06/2026-11)  - tranco: 20.000 tên miền hạng 200k..1M
`--val` chạy cùng bảng lát cắt trên val, dùng khi chọn mô hình.
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

import train_v4 as V
from config import CLASSES, MODELS, PROC
from build_dataset import PRIVATE
from decision import apply
from evaluate import domain_ci, metrics
from reputation import boost, ranks, tier
from train import codes
from urltools import normalize_url

USER = {  # URL người dùng báo hoặc trang phổ biến; nhãn mong đợi benign. Chỉ chấm chuỗi.
    "https://seclab.ptit.edu.vn/login": 0, "https://ptit.edu.vn": 0, "https://ptit.edu.vn/login": 0,
    "youtube.com": 0, "facebook.com": 0, "https://facebook.com/login": 0, "https://github.com/login": 0,
    "https://www.paypal.com/signin": 0, "https://accounts.google.com/signin": 0, "https://zalo.me": 0,
    "https://tiktok.com/login": 0, "https://shopee.vn/buyer/login": 0, "https://hust.edu.vn/login": 0,
    "https://vietcombank.com.vn": 0, "https://online.mbbank.com.vn/login": 0,
    "https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOp/edit": 0,
    "https://drive.google.com/file/d/1AbCdEfGh/view": 0, "https://github.com/pytorch/pytorch": 0,
    "http://paypa1.com": 1, "http://g00gle.com/login": 1, "http://amaz0n-account.com": 1,
    "http://secure-paypal-verify.com/login": 1, "http://paypal.com.secure-login.net/webscr": 1,
    "http://117.197.133.50:47665/Mozi.m": 2, "http://178.215.224.173/bins/arm7": 2,
}
if PRIVATE.exists():
    USER |= json.loads(PRIVATE.read_text("utf-8"))["check"]


def old_v2():
    b = xgb.Booster(model_file=MODELS / "v2/xgb.ubj")
    w = json.loads((MODELS / "v2_main_weights.json").read_text("utf-8"))["XGBoost"]["weights"]
    return MODELS / "v2/featurizer.joblib", lambda X: apply(b.inplace_predict(X), w)


def slices(d, y, p):
    sh = d["domain"].isin(["sharepoint.com", "dropbox.com", "live.com", "1drv.ms"]) \
        | d["norm"].str.contains(r"^(?:docs|drive|sites)\.google\.com")
    vn, edu = d["tags"].str.contains(r"\bvn\b"), d["tags"].str.contains("edu_gov")
    m = {"tất cả": pd.Series(True, d.index), "tên miền trần": d["bare"], "có đường dẫn": ~d["bare"],
         "login": d["login"], ".vn có đường dẫn": vn & ~d["bare"], "edu/gov": edu,
         "SharePoint/Drive/Dropbox": sh, "GitHub": d["domain"].isin(["github.com", "githubusercontent.com"]),
         "nền tảng khác": d["plat"] & ~sh, "sinh tự động": d["tags"].str.contains("synthetic")}
    out = {}
    for n, k in m.items():
        k = k.to_numpy()
        for c, name in enumerate(CLASSES):
            q = k & (y == c)
            if q.sum() >= 20:
                out[f"{name} | {n}"] = {"n": int(q.sum()), "groups": int(d["group"][q].nunique()),
                                        "recall": float((p[q] == c).mean()),
                                        "flagged": float((p[q] != 0).mean())}
    return out


def main():
    val = "--val" in sys.argv
    df = pd.read_parquet(PROC / "v4/clean.parquet")
    d = df[df["split"].isin(["val"] if val else ["test", "recent"])].reset_index(drop=True)
    kg = d["source"].isin(["kaggle", "tranco"])
    sets = {"kaggle": d["source"] == "kaggle", "tranco_top": d["source"] == "tranco",
            "new": ~kg & (d["split"] != "recent"), "recent": d["split"] == "recent"}
    y = codes(d["label"])
    ext = pd.read_parquet(PROC / "external.parquet")
    ext = ext[(ext["source"] == "tranco") & ~ext["in_train"]].reset_index(drop=True)
    w4 = json.loads((V.M4 / "decision_weights.json").read_text("utf-8"))
    fp4 = V.M4 / "featurizer.joblib"
    fp2, p2 = old_v2()
    have = [k for k in ("xgb", "rf", "lr") if (V.M4 / ("xgb.ubj" if k == "xgb" else f"{k}.joblib")).exists()]
    models = {"v2": (fp2, p2)}
    for n, fn in V.predictors(have).items():
        models[f"v4 {n}"] = (fp4, lambda X, fn=fn, n=n: apply(fn(X), w4[n]["weights"]))
        if n == "XGBoost":
            models["v4 XGBoost (chưa nhân hệ số)"] = (fp4, fn)
    rj = json.loads((V.M4 / "reputation.json").read_text("utf-8"))
    rk = ranks()
    td, te = (np.array([tier(x, rk) for x in q["norm"]]) for q in (d, ext))
    tu = np.array([tier(normalize_url(u), rk) for u in USER])
    models["v4 + uy tín"] = models["v4 XGBoost"]
    cache, out = {}, {}
    for m, (fp, fn) in models.items():
        if fp not in cache:
            cache = {fp: (V.par_transform(fp, d["norm"]), V.par_transform(fp, ext["norm"]))}
        X, XE = cache[fp]
        rep = (lambda P, t: boost(P, t, rj["factors"])) if "uy tín" in m else (lambda P, t: P)
        P = rep(fn(X), td)
        p = P.argmax(1)
        r = {}
        for s, k in sets.items():
            k = k.to_numpy()
            if not k.any():
                continue
            if s in ("kaggle", "new"):
                r[s] = metrics(y[k], p[k])
            else:
                c = int(y[k][0])
                r[s] = {"n": int(k.sum()), "groups": int(d["group"][k].nunique()),
                        "recall": float((p[k] == c).mean()), "flagged": float((p[k] != 0).mean()),
                        "ci95": domain_ci(p[k] == c, d["domain"][k])}
        r["tổng"] = metrics(y, p)
        if not val:
            pe = rep(fn(XE), te).argmax(1)
            r["tranco_ngoài"] = {"n": len(pe), "recall": float((pe == 0).mean())}
            f = joblib.load(fp)
            U = rep(fn(f.transform_raw(list(USER))), tu)
            r["user"] = {u: {"expect": CLASSES[c], "pred": CLASSES[int(q.argmax())],
                             "p": round(float(q.max()), 3)} for (u, c), q in zip(USER.items(), U)}
        r["slices"] = slices(d, y, p)
        r["slices_new"] = slices(d[sets["new"]].reset_index(drop=True), y[sets["new"]], p[sets["new"]])
        out[m] = r
    name = "metrics_val.json" if val else "metrics.json"
    (V.R4 / name).write_text(json.dumps(out, indent=1, ensure_ascii=False), "utf-8")
    pd.set_option("display.width", 250)
    print(pd.DataFrame({m: {s: r[s].get("macro_f1", r[s].get("recall")) for s in r
                            if s in sets or s in ("tổng", "tranco_ngoài")} for m, r in out.items()}).round(4).to_string())
    print(pd.DataFrame({m: {c + "/" + k: r["tổng"]["per_class"][c][k] for c in CLASSES
                            for k in ("precision", "recall", "f1")} for m, r in out.items()}).round(3).to_string())
    a = pd.DataFrame({m: {k: v["recall"] for k, v in r["slices"].items()} for m, r in out.items()}).round(3)
    a.insert(0, "n", {k: v["n"] for k, v in out["v2"]["slices"].items()})
    print(a.to_string())
    if not val:
        for u in USER:
            print(f"{u[:66]:67}", *(f"{m}:{r['user'][u]['pred']} {r['user'][u]['p']}" for m, r in out.items()
                                    if m in ("v2", "v4 XGBoost", "v4 + uy tín")), sep=" | ")


if __name__ == "__main__":
    main()
