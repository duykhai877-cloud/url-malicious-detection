"""Train LR, RF, XGBoost (nhãn đã sửa) và XGBoost đối chứng (nhãn gốc). Không đụng tới test."""
import json
import pickle
import sys
import time

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from config import CLASSES, MODELS, PROC, REPORTS, SEED, VERSION

INFO = REPORTS / "train_info.json"
CKPT = MODELS / "ckpt"
CKPT.mkdir(exist_ok=True)
GRID = [  # tinh chỉnh nhẹ: 6 cấu hình
    dict(max_depth=6, min_child_weight=1, subsample=0.8, colsample_bytree=0.3, reg_lambda=1),
    dict(max_depth=6, min_child_weight=5, subsample=0.8, colsample_bytree=0.5, reg_lambda=5),
    dict(max_depth=8, min_child_weight=1, subsample=0.8, colsample_bytree=0.3, reg_lambda=1),
    dict(max_depth=8, min_child_weight=5, subsample=0.8, colsample_bytree=0.3, reg_lambda=5),
    dict(max_depth=10, min_child_weight=1, subsample=0.8, colsample_bytree=0.3, reg_lambda=1),
    dict(max_depth=10, min_child_weight=5, subsample=0.7, colsample_bytree=0.2, reg_lambda=5),
]
# v3: tinh chỉnh lại trên đặc trưng mới, dừng theo macro-F1 (cấu hình 0 là cấu hình của v1/v2)
GRID3 = [
    dict(max_depth=10, min_child_weight=1, subsample=0.8, colsample_bytree=0.3, reg_lambda=1),
    dict(max_depth=12, min_child_weight=1, subsample=0.8, colsample_bytree=0.3, reg_lambda=1),
    dict(max_depth=10, min_child_weight=1, subsample=0.8, colsample_bytree=0.5, reg_lambda=1),
    dict(max_depth=10, min_child_weight=3, subsample=0.8, colsample_bytree=0.3, reg_lambda=3),
    dict(max_depth=8, min_child_weight=1, subsample=0.8, colsample_bytree=0.5, reg_lambda=1),
]
XGB_ROUNDS, XGB_PATIENCE = (800, 50) if VERSION == "v3" else (300, 40)
BASE = dict(objective="multi:softprob", num_class=len(CLASSES), tree_method="hist", max_bin=64,
            eval_metric="mlogloss", seed=SEED, nthread=8,
            max_cached_hist_node=64)  # chặn bộ đệm histogram: đỉnh RAM ~2 GB thay vì ~5,6 GB


def codes(s):
    return pd.Categorical(s, categories=CLASSES).codes.astype(int)  # -1 nếu thiếu nhãn


def save_info(**kw):
    info = json.loads(INFO.read_text("utf-8")) if INFO.exists() else {}
    info |= kw
    INFO.write_text(json.dumps(info, indent=2), encoding="utf-8")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def dmat(X, y):
    return xgb.QuantileDMatrix(X, y, weight=compute_sample_weight("balanced", y),
                               max_bin=64, nthread=8)


def write_atomic(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def macro_f1(prob, d):
    return "macro_f1", f1_score(d.get_label(), prob.argmax(1), average="macro")


class Checkpoint(xgb.callback.TrainingCallback):
    """Lưu booster + lịch sử val sau mỗi `every` vòng; tự lo early stopping để chạy tiếp được."""

    def __init__(self, path, hist, score, es, every=10):
        self.path, self.hist, self.score, self.es, self.every = path, hist, score, es, every

    def save(self, model):
        write_atomic(self.path, pickle.dumps((bytes(model.save_raw("ubj")), self.hist)))

    def after_iteration(self, model, epoch, evals_log):
        self.hist.append({k: float(v[-1]) for k, v in evals_log["val"].items()})
        n = len(self.hist)
        if n % self.every == 0:
            self.save(model)
            log(f"  vòng {n}, val {self.hist[-1]}")
        return n - best_round(self.hist, self.score) >= self.es


def best_round(hist, score):
    v = [h[score] for h in hist]
    return 1 + int(np.argmax(v) if score == "macro_f1" else np.argmin(v))


def fit_xgb(Xtr, ytr, Xva, yva, params, rounds, es, name, score="macro_f1"):
    """Train có checkpoint: models/ckpt/<name>.pkl. Chạy lại sẽ tiếp từ vòng đã lưu."""
    ck = CKPT / f"{name}.pkl"
    b, hist = None, []
    if ck.exists():
        raw, hist = pickle.loads(ck.read_bytes())
        b = xgb.Booster(model_file=bytearray(raw))
        log(f"  tiếp tục {name} từ vòng {len(hist)}")
    t = time.time()
    if len(hist) < rounds and not (hist and len(hist) - best_round(hist, score) >= es):
        if callable(Xtr):       # v4: nạp muộn rồi bỏ ma trận gốc ngay để tiết kiệm RAM
            Xtr = Xtr()
        dtr = dmat(Xtr, ytr)
        del Xtr
        # DMatrix thường: chấm val trên QuantileDMatrix sparse chậm hơn nhiều lần
        dva = xgb.DMatrix(Xva, yva, weight=compute_sample_weight("balanced", yva), nthread=8)
        cb = Checkpoint(ck, hist, score, es)
        b = xgb.train(BASE | params, dtr, rounds - len(hist), evals=[(dva, "val")],
                      custom_metric=macro_f1, xgb_model=b, callbacks=[cb], verbose_eval=False)
        cb.save(b)
    b = b[: best_round(hist, score)]
    sec = time.time() - t
    f1 = f1_score(yva, b.inplace_predict(Xva).argmax(1), average="macro")
    pd.DataFrame(hist).rename_axis("round").to_csv(REPORTS / f"xgb_curve_{name}.csv")
    return b, sec, f1


def main(steps):
    df = pd.read_parquet(PROC / "clean.parquet")
    f = joblib.load(MODELS / "featurizer.joblib")
    Xtr, Xva = (sp.load_npz(PROC / f"X_{s}.npz") for s in ("train", "val"))
    tr, va = (df[df["split"] == s] for s in ("train", "val"))
    ytr, yva = codes(tr["label"]), codes(va["label"])

    if "rf" in steps:
        t = time.time()
        m = RandomForestClassifier(200, min_samples_leaf=2, max_features="sqrt", n_jobs=-1,
                                   class_weight="balanced", random_state=SEED)
        m.fit(Xtr[:, :f.n_manual].toarray(), ytr)
        sec = time.time() - t
        f1 = f1_score(yva, m.predict(Xva[:, :f.n_manual].toarray()), average="macro")
        joblib.dump(m, MODELS / "rf.joblib", compress=3)
        save_info(rf=dict(train_sec=sec, val_macro_f1=f1))
        log("RF", round(sec), "s, val macro-F1", round(f1, 4))
        del m

    if "lr" in steps:
        t = time.time()
        num = make_pipeline(FunctionTransformer(np.log1p, accept_sparse=True),
                            StandardScaler(with_mean=False))
        m = make_pipeline(
            ColumnTransformer([("num", num, slice(0, f.n_numeric))], remainder="passthrough",
                              sparse_threshold=1.0),
            LogisticRegression(class_weight="balanced", max_iter=5000))
        m.fit(Xtr, ytr)
        sec = time.time() - t
        f1 = f1_score(yva, m.predict(Xva), average="macro")
        joblib.dump(m, MODELS / "lr.joblib", compress=3)
        save_info(lr=dict(train_sec=sec, val_macro_f1=f1, n_iter=int(m[-1].n_iter_[0])))
        log("LR", round(sec), "s, val macro-F1", round(f1, 4), "iter", m[-1].n_iter_)

    if "tune" in steps:
        idx = np.random.default_rng(SEED).choice(len(ytr), 100_000, replace=False)
        info = json.loads(INFO.read_text("utf-8")) if INFO.exists() else {}
        res = info.get("tuning", [])
        for i, p in enumerate(GRID[len(res):], len(res)):  # bỏ qua cấu hình đã xong
            b, sec, f1 = fit_xgb(Xtr[idx], ytr[idx], Xva, yva, p | {"eta": 0.3}, 100, 15,
                                 f"tune{i}", score="mlogloss")
            res.append(dict(params=p, rounds=b.num_boosted_rounds(), sec=sec, val_macro_f1=f1))
            log("tune", i, res[-1])
            save_info(tuning=res)

    if "tune3" in steps:
        idx = np.random.default_rng(SEED).choice(len(ytr), 100_000, replace=False)
        info = json.loads(INFO.read_text("utf-8")) if INFO.exists() else {}
        res = info.get("tuning_v3", [])
        for i, p in enumerate(GRID3[len(res):], len(res)):
            b, sec, f1 = fit_xgb(Xtr[idx], ytr[idx], Xva, yva, p | {"eta": 0.3}, 150, 20,
                                 f"tune3_{i}")
            res.append(dict(params=p, rounds=b.num_boosted_rounds(), sec=sec, val_macro_f1=f1))
            log("tune3", i, res[-1])
            save_info(tuning_v3=res)

    if "xgb" in steps or "xgb_orig" in steps:
        info = json.loads(INFO.read_text("utf-8"))
        res = info["tuning_v3" if VERSION == "v3" else "tuning"]
        best = max(res, key=lambda r: r["val_macro_f1"])["params"] | {"eta": 0.2}
    if "xgb" in steps:
        b, sec, f1 = fit_xgb(Xtr, ytr, Xva, yva, best, XGB_ROUNDS, XGB_PATIENCE, "xgb")
        b.save_model(MODELS / "xgb.ubj")
        save_info(xgb=dict(train_sec=sec, val_macro_f1=f1, rounds=b.num_boosted_rounds(), params=best))
        log("XGB", round(sec), "s, val macro-F1", round(f1, 4), "rounds", b.num_boosted_rounds())
    if "xgb_orig" in steps:
        yo, yov = codes(tr["label_orig"]), codes(va["label_orig"])
        k, kv = yo >= 0, yov >= 0
        b, sec, f1 = fit_xgb(Xtr[k], yo[k], Xva[kv], yov[kv], best, XGB_ROUNDS, XGB_PATIENCE,
                             "xgb_orig")
        b.save_model(MODELS / "xgb_orig_labels.ubj")
        save_info(xgb_orig=dict(train_sec=sec, val_macro_f1=f1, rounds=b.num_boosted_rounds()))
        log("XGB-orig", round(sec), "s, val macro-F1 (nhãn gốc)", round(f1, 4))


if __name__ == "__main__":
    main(sys.argv[1:] or ["rf", "lr", "tune3" if VERSION == "v3" else "tune", "xgb", "xgb_orig"])
