"""Đánh giá test nội bộ + test chéo ngoài. Ghi reports/metrics.json và hình."""
import json
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

from config import CLASSES, FIGS, MODELS, PROC, REPORTS, SEED
from train import codes

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"XGBoost": "#257de0", "Random Forest": "#f47230", "Logistic Regression": "#00b894"}
BLUES = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced",
                                                "#1b64be", "#0e3d7e"])
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": INK,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 160,
                     "savefig.bbox": "tight"})


def load_models(f, adjust=True):
    """adjust=True: nhân hệ số quyết định chọn trên val (decision.py). fn.raw = bản gốc."""
    from decision import load_weights, wrap
    m = _load_models(f)
    if not adjust:
        return m
    w = load_weights()
    return {k: wrap(fn, w[k]) for k, fn in m.items()}


def _load_models(f):
    def booster(name):
        b = xgb.Booster(model_file=MODELS / name)
        b.set_param({"nthread": 8})
        return b.inplace_predict
    lr, rf = (joblib.load(MODELS / f"{n}.joblib") for n in ("lr", "rf"))
    return {"XGBoost": booster("xgb.ubj"),
            "Random Forest": lambda X: rf.predict_proba(X[:, :f.n_manual].toarray()),
            "Logistic Regression": lr.predict_proba,
            "XGBoost (nhãn gốc)": booster("xgb_orig_labels.ubj")}


def metrics(y, p, w=None):
    pr, rc, f1, n = precision_recall_fscore_support(y, p, labels=range(4), average=None,
                                                    zero_division=0, sample_weight=w)
    out = {"accuracy": accuracy_score(y, p, sample_weight=w), "macro_f1": float(f1.mean()),
           "per_class": {c: dict(precision=pr[i], recall=rc[i], f1=f1[i], support=int(n[i]))
                         for i, c in enumerate(CLASSES)}}
    if w is None:
        out["confusion"] = confusion_matrix(y, p, labels=range(4)).tolist()
    return out


def domain_ci(hit, dom, n=2000):
    """KTC 95% của tỉ lệ, bootstrap theo domain (URL cùng domain không độc lập)."""
    g = pd.DataFrame({"h": hit, "d": dom}).groupby("d")["h"].agg(["sum", "size"]).to_numpy()
    i = np.random.default_rng(SEED).integers(0, len(g), (n, len(g)))
    r = g[i].sum(1)
    return np.percentile(r[:, 0] / r[:, 1], [2.5, 97.5]).round(4).tolist()


def plot_confusion(res):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, m in zip(axes, SERIES):
        cm = np.array(res[m]["confusion"])
        pct = cm / cm.sum(1, keepdims=True) * 100
        ax.imshow(pct, cmap=BLUES, vmin=0, vmax=100)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{pct[i, j]:.1f}%\n{cm[i, j]:,}", ha="center", va="center",
                        fontsize=8.5, color="white" if pct[i, j] > 50 else INK)
        ax.set_xticks(range(4), CLASSES, rotation=20)
        ax.set_yticks(range(4), CLASSES)
        ax.set_xticks(np.arange(-.5, 4), minor=True)
        ax.set_yticks(np.arange(-.5, 4), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="both", length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(f"{m} · macro-F1 {res[m]['macro_f1']:.3f}", loc="left", color=INK)
        ax.set_xlabel("Dự đoán")
    axes[0].set_ylabel("Nhãn thật")
    fig.suptitle("Ma trận nhầm lẫn trên test nội bộ (% theo hàng, số URL)", x=0.07, ha="left",
                 y=1.03, fontsize=12)
    fig.savefig(FIGS / "confusion_matrices.png")
    plt.close(fig)


def plot_f1(res):
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for k, (m, col) in enumerate(SERIES.items()):
        v = [res[m]["per_class"][c]["f1"] for c in CLASSES]
        x = np.arange(4) + (k - 1) * 0.25
        ax.bar(x, v, 0.235, color=col, label=m)
        for a, b in zip(x, v):
            ax.text(a, b + 0.012, f"{b:.2f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(4), CLASSES)
    ax.set_ylim(0, 1.08)
    ax.yaxis.grid(color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title("F1 từng lớp trên test nội bộ (domain chưa thấy khi train)", loc="left", pad=30)
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(-0.01, 1.0))
    fig.savefig(FIGS / "f1_per_class.png")
    plt.close(fig)


def main():
    df = pd.read_parquet(PROC / "clean.parquet")
    te_all = df[df["split"] == "test"].reset_index(drop=True)
    X_all = sp.load_npz(PROC / "X_test.npz")
    kg = (te_all["source"] == "kaggle").to_numpy()   # test nội bộ = phần Kaggle, như v1
    te, X = te_all[kg].reset_index(drop=True), X_all[kg]
    f = joblib.load(MODELS / "featurizer.joblib")
    y, yo = codes(te["label"]), codes(te["label_orig"])
    models = load_models(f)
    info = json.loads((REPORTS / "train_info.json").read_text("utf-8"))

    # ---- tốc độ: đặc trưng + dự đoán, theo lô và từng URL
    s = te["norm"].sample(5000, random_state=SEED).tolist()
    t = time.perf_counter()
    Xs = f.transform(s)
    feat_us = (time.perf_counter() - t) / len(s) * 1e6
    w = 1 / te.groupby("domain")["domain"].transform("size").to_numpy()

    internal = {}
    pred = {}
    for m, fn in models.items():
        fn(Xs[:10])
        t = time.perf_counter()
        fn(Xs)
        us = (time.perf_counter() - t) / len(s) * 1e6
        one = []
        for u in s[:50]:
            t = time.perf_counter()
            fn(f.transform([u]))
            one.append(time.perf_counter() - t)
        pred[m] = fn(X).argmax(1)
        raw = fn.raw(X).argmax(1)
        internal[m] = metrics(y, pred[m]) | {
            "raw_argmax": {"accuracy": accuracy_score(y, raw),
                           "macro_f1": float(f1_score(y, raw, average="macro"))},
            "domain_weighted": metrics(y, pred[m], w),
            "time": {"features_us_per_url": feat_us, "model_us_per_url_batch": us,
                     "single_url_ms_median": float(np.median(one) * 1e3)}}
    k = yo >= 0
    internal["XGBoost (nhãn gốc)"]["vs_original_labels"] = metrics(
        yo[k], pred["XGBoost (nhãn gốc)"][k])
    internal["XGBoost"]["vs_original_labels"] = metrics(yo[k], pred["XGBoost"][k])

    # ---- lát cắt: URL chỉ có domain vs URL có path/query
    bare = ~te["norm"].str.contains("[/?]").to_numpy()
    slices = {m: {f"{c} | {n}": {"recall": float((pred[m][q] == i).mean()), "n": int(q.sum())}
                  for i, c in enumerate(CLASSES)
                  for n, b in (("chỉ domain", bare), ("có path", ~bare))
                  if (q := (y == i) & b).sum() >= 50} for m in SERIES}

    # ---- tên miền Tranco hạng 1..200.000 thuộc tập test (domain không có trong train)
    tt, Xt = te_all[~kg].reset_index(drop=True), X_all[~kg]
    bucket = pd.cut(tt["tranco_rank"], [0, 1_000, 10_000, 100_000, 200_000],
                    labels=["1-1k", "1k-10k", "10k-100k", "100k-200k"])
    tranco_test = {}
    for m, fn in models.items():
        p = fn(Xt).argmax(1)
        tranco_test[m] = {"n": len(tt), "recall_benign": float((p == 0).mean()),
                          "pred": {CLASSES[i]: int((p == i).sum()) for i in range(4)},
                          "recall_by_rank": {str(b): {"n": int((bucket == b).sum()),
                                                      "recall": float((p[bucket == b] == 0).mean())}
                                             for b in bucket.cat.categories}}

    # ---- test chéo ngoài
    ext = pd.read_parquet(PROC / "external.parquet")
    use = ext[~ext["in_train"]].reset_index(drop=True)
    XE = f.transform(use["norm"])
    ye = codes(use["label"])
    external = {}
    for m, fn in models.items():
        P = fn(XE)
        p = P.argmax(1)
        r = {}
        for src, idx in use.groupby("source").groups.items():
            c = ye[idx[0]]
            d = use.loc[idx, "domain"]
            r[src] = {"label": CLASSES[c], "n": len(idx), "n_domains": int(d.nunique()),
                      "recall": float((p[idx] == c).mean()),
                      "recall_ci95": domain_ci(p[idx] == c, d),
                      "flagged_malicious": float((p[idx] != 0).mean()),
                      "pred": {CLASSES[i]: int((p[idx] == i).sum()) for i in range(4)}}
        r["auc_malicious_vs_benign"] = float(roc_auc_score(ye != 0, 1 - P[:, 0]))
        external[m] = r

    out = {"internal": internal, "slices": slices, "tranco_test": tranco_test,
           "external": external, "train": info}
    (REPORTS / "metrics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), "utf-8")
    plot_confusion(internal)
    plot_f1(internal)

    for m, r in internal.items():
        print(f"\n## {m}: acc {r['accuracy']:.4f} macroF1 {r['macro_f1']:.4f} "
              f"(domain-weighted {r['domain_weighted']['macro_f1']:.4f}) {r['time']}")
        print(pd.DataFrame(r["per_class"]).T.round(4).to_string())
        print(np.array(r["confusion"]))
        if "vs_original_labels" in r:
            v = r["vs_original_labels"]
            print("   chấm theo nhãn gốc: acc %.4f macroF1 %.4f" % (v["accuracy"], v["macro_f1"]))
    print(json.dumps(slices, indent=1, ensure_ascii=False))
    print(json.dumps(tranco_test, indent=1, ensure_ascii=False))
    print(json.dumps(external, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
