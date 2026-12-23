"""Backend demo. Chỉ phân tích CHUỖI URL: không phân giải DNS, không mở kết nối tới URL."""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]

import joblib  # noqa: E402
import xgboost as xgb  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from build_dataset import group_of  # noqa: E402
from config import CLASSES, MODELS  # noqa: E402
from decision import apply  # noqa: E402
from explain_vi import reasons  # noqa: E402
from reputation import boost, ranks, tier  # noqa: E402
from urltools import host_parts, is_valid, normalize_url, split_url  # noqa: E402

M4 = MODELS / "v4"
featurizer = joblib.load(M4 / "featurizer.joblib")
booster = xgb.Booster(model_file=M4 / "xgb.ubj")
booster.set_param({"nthread": 2})
weights = json.loads((M4 / "decision_weights.json").read_text("utf-8"))["XGBoost"]["weights"]
factors = json.loads((M4 / "reputation.json").read_text("utf-8"))["factors"]  # src/reputation.py
RANK = ranks()                         # Tranco top 1 triệu, đọc từ file đã tải sẵn

featurizer.transform(["example.com"])  # nạp sẵn để lần quét đầu không chậm

app = FastAPI(title="URL Threat Scanner")


class ScanIn(BaseModel):
    url: str = Field(min_length=1, max_length=2048)


@app.get("/api/health")
def health():
    return {"ok": True, "features": len(featurizer.names), "trees": booster.num_boosted_rounds()}


@app.post("/api/scan")
def scan(body: ScanIn):
    t0 = time.perf_counter()
    norm = normalize_url(body.url)
    if not is_valid(norm):
        raise HTTPException(422, "Chuỗi này không có dạng URL hợp lệ (cần tên miền hoặc IP).")
    host, port, path, query = split_url(norm)
    sub, domain, tld = host_parts(host)
    t1 = time.perf_counter()
    X = featurizer.transform([norm])
    t2 = time.perf_counter()
    model_proba = apply(booster.inplace_predict(X)[0], weights)
    proba = boost(model_proba[None], [tier(norm, RANK)], factors)[0]
    k = int(proba.argmax())
    t3 = time.perf_counter()
    sv = booster.predict(xgb.DMatrix(X), pred_contribs=True)[0, k, :-1]
    why = reasons(norm, featurizer.names, X.toarray().ravel(), sv)
    t4 = time.perf_counter()
    return {
        "input": body.url, "normalized": norm,
        "parts": {"host": host, "subdomain": sub, "domain": domain, "tld": tld, "port": port,
                  "path": path, "query": query},
        "tranco_rank": RANK.get(domain), "shared_service": group_of(norm)[1],
        "model_probabilities": {c: float(p) for c, p in zip(CLASSES, model_proba)},
        "bare_domain": not path and not query,
        "prediction": CLASSES[k],
        "probabilities": {c: float(p) for c, p in zip(CLASSES, proba)},
        "n_features": X.shape[1], "n_active": int(X.nnz),
        "n_trees": booster.num_boosted_rounds() * len(CLASSES),
        "reasons": why,
        "ms": {"normalize": (t1 - t0) * 1e3, "features": (t2 - t1) * 1e3,
               "model": (t3 - t2) * 1e3, "explain": (t4 - t3) * 1e3},
    }


app.mount("/", StaticFiles(directory=HERE / "static", html=True), name="static")
