"""Mọi con số dùng trong báo cáo Word (v4). Ghi reports/v4/report_numbers.json.

`a`: SHAP, dừng sớm, hiệu chỉnh, nhóm lỗi (chỉ cần XGBoost).  `b`: so sánh 3 mô hình, KTC, tốc độ.
"""
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb

import train_v4 as V
from config import CLASSES, PROC, SEED
from decision import apply
from evaluate import metrics
from reputation import boost, ranks, tier
from train import codes

OUT = V.R4 / "report_numbers.json"


def save(**kw):
    r = json.loads(OUT.read_text("utf-8")) if OUT.exists() else {}
    r |= kw
    OUT.write_text(json.dumps(r, indent=1, ensure_ascii=False), "utf-8")
    print(json.dumps(kw, indent=1, ensure_ascii=False)[:6000], flush=True)


def ece(P, y, n=15):
    c, ok = P.max(1), P.argmax(1) == y
    b = np.minimum((c * n).astype(int), n - 1)
    return float(sum(abs(c[b == i].mean() - ok[b == i].mean()) * (b == i).mean() for i in range(n) if (b == i).any()))


def main(steps):
    df = pd.read_parquet(V.P4 / "clean.parquet")
    f = joblib.load(V.M4 / "featurizer.joblib")
    fp = V.M4 / "featurizer.joblib"
    W = json.loads((V.M4 / "decision_weights.json").read_text("utf-8"))
    fac = json.loads((V.M4 / "reputation.json").read_text("utf-8"))["factors"]
    te = df[df["split"].isin(["test", "recent"])].reset_index(drop=True)
    y = codes(te["label"])
    cache = V.P4 / "X_testrecent.npz"
    if cache.exists():
        X = sp.load_npz(cache)
    else:
        X = V.par_transform(fp, te["norm"])
        sp.save_npz(cache, X, compressed=False)
    b = xgb.Booster(model_file=V.M4 / "xgb.ubj")
    b.set_param({"nthread": 6})
    rk = ranks()
    system = lambda P, u: boost(apply(P, W["XGBoost"]["weights"]), [tier(x, rk) for x in u], fac)  # noqa: E731

    if "a" in steps:
        n = df[df["split"] == "train"]["label"].value_counts()[CLASSES]
        save(train_counts=n.to_dict(), class_weights={c: round(n.sum() / 4 / v, 3) for c, v in n.items()},
             split=pd.crosstab(df["split"], df["label"])[CLASSES].T.to_dict(),
             n_trees=b.num_boosted_rounds() * 4)
        h = pd.read_csv(V.R4 / "xgb_curve_xgb.csv")
        i, j = int(h["mlogloss"].argmin()), int(h["macro_f1"].argmax())
        save(early={"mlogloss_round": i + 1, "f1_there": h["macro_f1"][i], "f1_round": j + 1,
                    "f1_best": h["macro_f1"][j], "rounds_run": len(h)})
        P = system(b.inplace_predict(X), te["norm"])
        p = P.argmax(1)
        ext = pd.read_parquet(PROC / "external.parquet")
        ext = ext[(ext["source"] == "tranco") & ~ext["in_train"]]
        PE = system(b.inplace_predict(V.par_transform(fp, ext["norm"])), ext["norm"])
        q = PE.argmax(1) == 0
        save(ece={"test": ece(P, y), "tranco": ece(PE, np.zeros(len(PE), int))},
             tranco={"n": len(ext), "recall": float(q.mean())},
             conf99={"n": int((P.max(1) >= .99).sum()), "acc": float((p == y)[P.max(1) >= .99].mean())})
        bare = te["bare"].to_numpy()
        e = (y == 0) & (p != 0)
        save(benign_err={"n": int(e.sum()), "bare": int((e & bare).sum()), "share_bare_in_benign": float(bare[y == 0].mean()),
                         "recall_bare": float((p[(y == 0) & bare] == 0).mean()), "recall_path": float((p[(y == 0) & ~bare] == 0).mean())},
             phish_recall={"bare": float((p[(y == 1) & bare] == 1).mean()), "path": float((p[(y == 1) & ~bare] == 1).mean())})
        va = df[(df["split"] == "val") & (df["domain"] == "pastebin.com") & (df["label"] == "malware")]
        save(pastebin={"n": len(va), "right": int((system(b.inplace_predict(f.transform(va["norm"])), va["norm"]).argmax(1) == 2).sum())})
        tr = df[df["split"] == "train"]
        m = {c: float(np.mean([a.count(".") > d.count(".") for a, d in zip(g["norm"].str.split(r"[/?#:]", regex=True).str[0], g["domain"])]))
             for c, g in tr.groupby("label")}
        d = te[(te["label"] == "defacement") & (te["source"] == "kaggle")].sample(2000, random_state=SEED)["norm"]
        g = lambda u: float((system(b.inplace_predict(f.transform(u)), u).argmax(1) == 3).mean())  # noqa: E731
        save(has_subdomain_train=m, defacement_subdomain={"before": g(d.tolist()), "after": g(["blog." + u for u in d])})
    if "shap" in steps:
        k = np.concatenate([np.random.default_rng(SEED).choice(np.flatnonzero(y == c), 500, replace=False) for c in range(4)])
        t, parts = time.time(), []
        for s in range(0, 2000, 200):
            parts.append(b.predict(xgb.DMatrix(X[k[s:s + 200]]), pred_contribs=True)[:, :, :-1])
            print(s + 200, round(time.time() - t), "s", flush=True)
        S = np.concatenate(parts)
        nm = np.array(f.names)
        grp = np.where(np.arange(len(nm)) < f.n_numeric, "manual", np.where(np.arange(len(nm)) < f.n_manual, "tld",
                       np.where(np.char.startswith(nm.astype(str), "tfidf_host"), "tfidf_host", "tfidf_url")))
        a = np.abs(S)
        tot = a.sum((0, 1))
        top = {}
        Xk = X[k].tocsc()
        for c, name in enumerate(CLASSES):
            mean = a[:, c].mean(0)
            o = np.argsort(-mean)[:12]
            top[name] = []
            for i in o:
                v, s = Xk[:, i].toarray().ravel(), S[:, c, i]
                r = np.corrcoef(v, s)[0, 1] if v.std() > 0 else 0
                top[name].append([str(nm[i]), round(float(mean[i]), 3), round(float(r), 2)])
        col = lambda z: S[:, z[0], list(nm).index(z[1])]  # noqa: E731
        v = lambda z: X[k][:, list(nm).index(z)].toarray().ravel()  # noqa: E731
        ns, sd, kw = v("n_slash"), v("n_subdomains"), v("n_keywords")
        save(shap={"share": {g_: float(tot[grp == g_].sum() / tot.sum() * 100) for g_ in ("tfidf_url", "tfidf_host", "manual", "tld")},
                   "top": top,
                   "noslash_phishing": float(col((1, "n_slash"))[ns == 0].mean()),
                   "slash_phishing": float(col((1, "n_slash"))[ns > 0].mean()),
                   "sub_defacement": float(col((3, "n_subdomains"))[sd > 0].mean()),
                   "nosub_defacement": float(col((3, "n_subdomains"))[sd == 0].mean()),
                   "keyword_phishing": float(col((1, "n_keywords"))[kw > 0].mean()), "sec": time.time() - t})
    if "b" in steps:
        models = {"XGBoost": b.inplace_predict} | V.predictors(("rf", "lr"))
        dom, inv = np.unique(te["domain"], return_inverse=True)
        w1 = 1 / np.bincount(inv)[inv]
        rng = np.random.default_rng(SEED)
        boots = [rng.multinomial(len(dom), np.full(len(dom), 1 / len(dom))) for _ in range(1000)]

        def boot(p):
            C = sp.coo_matrix((np.ones(len(p)), (inv, y * 4 + p)), (len(dom), 16)).tocsr()
            M = np.stack([C.T @ r for r in boots]).reshape(-1, 4, 4)
            d = np.einsum("bii->bi", M)
            return (2 * d / (M.sum(1) + M.sum(2))).mean(1)
        res, bt = {}, {}
        s = te["norm"].sample(5000, random_state=SEED).tolist()
        t = time.perf_counter()
        Xs = f.transform(s)
        feat = (time.perf_counter() - t) / 5000 * 1e3
        preds = {m: apply(fn(X), W[m]["weights"]).argmax(1) for m, fn in models.items()}
        preds["Hệ thống"] = system(b.inplace_predict(X), te["norm"]).argmax(1)
        for m, p in preds.items():
            r = metrics(y, p)
            bt[m] = boot(p)
            res[m] = {"acc": r["accuracy"], "f1": r["macro_f1"], "per_class": r["per_class"], "cm": r["confusion"],
                      "ci": np.percentile(bt[m], [2.5, 97.5]).tolist(), "f1_domain": metrics(y, p, w1)["macro_f1"]}
            for n, q in (("kaggle", te["source"] == "kaggle"), ("recent", te["split"] == "recent")):
                q = q.to_numpy()
                res[m][n] = metrics(y[q], p[q])["macro_f1"] if n == "kaggle" else float((p[q] == 1).mean())
        ext = pd.read_parquet(PROC / "external.parquet")
        ext = ext[(ext["source"] == "tranco") & ~ext["in_train"]]
        XE = V.par_transform(fp, ext["norm"])
        for m, fn in models.items():
            res[m]["tranco"] = float((apply(fn(XE), W[m]["weights"]).argmax(1) == 0).mean())
            fn(Xs[:10])
            t = time.perf_counter()
            fn(Xs)
            res[m]["batch_ms"] = feat + (time.perf_counter() - t) / 5000 * 1e3
            one = []
            for u in s[:60]:
                t = time.perf_counter()
                fn(f.transform([u]))
                one.append(time.perf_counter() - t)
            res[m]["single_ms"] = float(np.median(one[10:]) * 1e3)
            res[m]["val"] = W[m]
        one = []
        for u in s[:25]:
            D = xgb.DMatrix(f.transform([u]))
            t = time.perf_counter()
            b.predict(D, pred_contribs=True)
            one.append(time.perf_counter() - t)
        save(compare=res, feature_ms=feat, shap_ms=float(np.median(one[5:]) * 1e3),
             diff={m: np.percentile(bt["XGBoost"] - bt[m], [2.5, 97.5]).tolist() for m in ("Random Forest", "Logistic Regression")})


if __name__ == "__main__":
    main(sys.argv[1:] or ["a", "shap", "b"])
