"""Train v4 trên data/processed/v4/clean.parquet. Bước: features, tune, xgb, rf, lr, weights.

Chọn siêu tham số và hệ số quyết định chỉ trên val. Mô hình ghi vào models/v4/, checkpoint
models/v4/ckpt/ (bị dừng thì chạy lại đúng lệnh đó).
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

import train as T
from config import MODELS, PROC, REPORTS, SEED
from decision import search
from features import UrlFeaturizer

M4, P4, R4 = MODELS / "v4", PROC / "v4", REPORTS / "v4"
for _p in (M4 / "ckpt", R4):
    _p.mkdir(parents=True, exist_ok=True)
T.BASE = T.BASE | dict(max_cached_hist_node=24)     # giảm đỉnh RAM
T.CKPT, T.REPORTS, T.INFO = M4 / "ckpt", R4, R4 / "train_info.json"
GRID4 = [
    dict(max_depth=10, min_child_weight=1, subsample=0.8, colsample_bytree=0.3, reg_lambda=1),
    dict(max_depth=12, min_child_weight=1, subsample=0.8, colsample_bytree=0.3, reg_lambda=1),
    dict(max_depth=14, min_child_weight=2, subsample=0.8, colsample_bytree=0.2, reg_lambda=2),
]
_F = None


def _load(path):
    global _F
    _F = joblib.load(path)


def _tf(chunk):
    return _F.transform(chunk)


def par_transform(path, norms, workers=5, size=20_000):
    """transform() song song theo khúc; kết quả giống hệt chạy tuần tự."""
    norms = list(norms)
    with ProcessPoolExecutor(workers, initializer=_load, initargs=(path,)) as ex:
        return sp.vstack(list(ex.map(_tf, [norms[i:i + size] for i in range(0, len(norms), size)])),
                         format="csr")


def predictors(which=("xgb", "rf", "lr")):
    import xgboost as xgb
    f, out = joblib.load(M4 / "featurizer.joblib"), {}
    if "xgb" in which:
        b = xgb.Booster(model_file=M4 / "xgb.ubj")
        b.set_param({"nthread": 8})
        out["XGBoost"] = b.inplace_predict
    if "rf" in which:
        rf = joblib.load(M4 / "rf.joblib")
        out["Random Forest"] = lambda X: rf.predict_proba(X[:, :f.n_manual].toarray())
    if "lr" in which:
        out["Logistic Regression"] = joblib.load(M4 / "lr.joblib").predict_proba
    return out


def main(steps):
    df = pd.read_parquet(P4 / "clean.parquet",
                         columns=["split", "label"] + (["norm"] if "features" in steps else []))
    fp = M4 / "featurizer.joblib"
    tr, va = (df[df["split"] == s] for s in ("train", "val"))
    if "features" in steps:
        t = time.time()
        f = UrlFeaturizer(extended=True, lower=True, max_tld=200).fit(tr["norm"])
        joblib.dump(f, fp, compress=3)
        T.log("featurizer", len(f.names), "cột", f"{time.time()-t:.0f}s")
        for n, d in (("train", tr), ("val", va)):
            X = par_transform(fp, d["norm"])
            sp.save_npz(P4 / f"X_{n}.npz", X, compressed=False)
            T.log(n, X.shape, f"nnz/hàng {X.nnz/X.shape[0]:.0f}", f"{time.time()-t:.0f}s")
        del X
    if not set(steps) & {"tune", "xgb", "rf", "lr", "weights"}:
        return
    f = joblib.load(fp)
    ytr, yva = T.codes(tr["label"]), T.codes(va["label"])
    Xva = sp.load_npz(P4 / "X_val.npz")
    load = lambda: sp.load_npz(P4 / "X_train.npz")  # noqa: E731
    if "tune" in steps:
        i = np.random.default_rng(SEED).choice(len(ytr), 100_000, replace=False)
        sub = load()[i]
        res = json.loads(T.INFO.read_text("utf-8")).get("tuning_v4", []) if T.INFO.exists() else []
        for k, p in enumerate(GRID4[len(res):], len(res)):
            b, sec, f1 = T.fit_xgb(sub, ytr[i], Xva, yva, p | {"eta": 0.3}, 120, 15, f"tune4_{k}")
            res.append(dict(params=p, rounds=b.num_boosted_rounds(), sec=sec, val_macro_f1=f1))
            T.log("tune4", k, res[-1])
            T.save_info(tuning_v4=res)
        del sub
    if "xgb" in steps:
        res = json.loads(T.INFO.read_text("utf-8"))["tuning_v4"]
        best = max(res, key=lambda r: r["val_macro_f1"])["params"] | {"eta": 0.2}
        b, sec, f1 = T.fit_xgb(load, ytr, Xva, yva, best, 600, 40, "xgb")
        b.save_model(M4 / "xgb.ubj")
        T.save_info(xgb=dict(train_sec=sec, val_macro_f1=f1, rounds=b.num_boosted_rounds(), params=best))
        T.log("XGB", round(sec), "s, val macro-F1", round(f1, 4), "vòng", b.num_boosted_rounds())
    if "rf" in steps:
        t = time.time()
        m = T.RandomForestClassifier(200, min_samples_leaf=2, max_features="sqrt", n_jobs=-1,
                                     class_weight="balanced", random_state=SEED)
        m.fit(load()[:, :f.n_manual].toarray(), ytr)
        joblib.dump(m, M4 / "rf.joblib", compress=3)
        f1 = T.f1_score(yva, m.predict(Xva[:, :f.n_manual].toarray()), average="macro")
        T.save_info(rf=dict(train_sec=time.time() - t, val_macro_f1=f1))
        T.log("RF val macro-F1", round(f1, 4), f"{time.time()-t:.0f}s")
    if "lr" in steps:
        t = time.time()
        num = T.make_pipeline(T.FunctionTransformer(np.log1p, accept_sparse=True),
                              T.StandardScaler(with_mean=False))
        m = T.make_pipeline(
            T.ColumnTransformer([("num", num, slice(0, f.n_numeric))], remainder="passthrough",
                                sparse_threshold=1.0),
            T.LogisticRegression(class_weight="balanced", max_iter=5000))
        m.fit(load(), ytr)
        joblib.dump(m, M4 / "lr.joblib", compress=3)
        f1 = T.f1_score(yva, m.predict(Xva), average="macro")
        T.save_info(lr=dict(train_sec=time.time() - t, val_macro_f1=f1, n_iter=int(m[-1].n_iter_[0])))
        T.log("LR val macro-F1", round(f1, 4), "iter", m[-1].n_iter_, f"{time.time()-t:.0f}s")
    if "weights" in steps:
        have = [k for k in ("xgb", "rf", "lr")
                if (M4 / ("xgb.ubj" if k == "xgb" else f"{k}.joblib")).exists()]
        out = {}
        for n, fn in predictors(have).items():
            w, raw, best = search(fn(Xva), yva)
            out[n] = {"weights": w.round(4).tolist(), "val_macro_f1_raw": raw,
                      "val_macro_f1_adjusted": best}
            T.log(n, out[n])
        (M4 / "decision_weights.json").write_text(json.dumps(out, indent=1), "utf-8")


if __name__ == "__main__":
    main(sys.argv[1:] or ["features", "tune", "xgb", "weights"])
