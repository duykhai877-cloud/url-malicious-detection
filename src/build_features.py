import sys
import time

import joblib
import pandas as pd
import scipy.sparse as sp

from config import MODELS, PROC, VERSION
from features import UrlFeaturizer

if __name__ == "__main__":
    df = pd.read_parquet(PROC / "clean.parquet")
    t = time.time()
    if "--transform-only" in sys.argv:   # dùng lại featurizer đã lưu, chỉ tạo lại ma trận
        f = joblib.load(MODELS / "featurizer.joblib")
    else:
        f = UrlFeaturizer(extended=VERSION == "v3").fit(df.loc[df["split"] == "train", "norm"])
        print(f"fit {time.time()-t:.0f}s, {len(f.names)} features ({f.n_manual} manual+tld)")
        joblib.dump(f, MODELS / "featurizer.joblib", compress=3)
    for s in ("train", "val", "test"):
        t = time.time()
        X = f.transform(df.loc[df["split"] == s, "norm"])
        sp.save_npz(PROC / f"X_{s}.npz", X, compressed=False)
        print(s, X.shape, f"nnz/row={X.nnz/X.shape[0]:.0f}", f"{time.time()-t:.0f}s", flush=True)
