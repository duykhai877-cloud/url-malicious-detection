"""Tải và dựng tập test chéo ngoài. Chỉ tải các FILE DANH SÁCH; không mở URL nào bên trong.

URLhaus: từ 21/10/2026 abuse.ch yêu cầu Auth-Key (miễn phí, https://auth.abuse.ch/).
Lấy link export CSV mới ở https://urlhaus.abuse.ch/api/ , tải về và đặt tại
data/external/urlhaus/urlhaus.csv ; script sẽ tự dùng file này nếu có.
"""
import io
import sys
import zipfile

import pandas as pd
import requests

from config import EXT, PROC, SEED, TRANCO_TEST_RANKS
from urltools import is_valid, normalize_url, registered_domain

OPENPHISH = "https://openphish.com/feed.txt"
TRANCO = "https://tranco-list.eu/top-1m.csv.zip"
RANKS = TRANCO_TEST_RANKS   # v2: hạng 1..200.000 đã dùng để train (prepare_data.py)
N_BENIGN = 20_000


def fetch(url, path):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=300)
    r.raise_for_status()
    path.write_bytes(r.content)
    return path


def main():
    parts = []
    lines = fetch(OPENPHISH, EXT / "openphish/feed.txt").read_text("utf-8").splitlines()
    parts.append(pd.DataFrame({"url": [x for x in lines if x.strip()], "label": "phishing",
                               "source": "openphish"}))

    with zipfile.ZipFile(fetch(TRANCO, EXT / "tranco/top-1m.csv.zip")) as z:
        t = pd.read_csv(io.BytesIO(z.read("top-1m.csv")), names=["rank", "url"])
    t = t[t["rank"].between(*RANKS)].sample(N_BENIGN, random_state=SEED)
    parts.append(pd.DataFrame({"url": "http://" + t["url"] + "/", "label": "benign",
                               "source": "tranco"}))

    uh = EXT / "urlhaus/urlhaus.csv"
    if uh.exists():
        cols = ["id", "dateadded", "url", "url_status", "last_online", "threat", "tags",
                "urlhaus_link", "reporter"]
        h = pd.read_csv(uh, comment="#", names=cols, quotechar='"', skipinitialspace=True)
        parts.append(pd.DataFrame({"url": h["url"], "label": "malware", "source": "urlhaus"}))
    else:
        print("URLhaus: KHÔNG có dữ liệu (cần Auth-Key) -> bỏ qua lớp malware", file=sys.stderr)

    df = pd.concat(parts, ignore_index=True)
    df["norm"] = df["url"].map(normalize_url)
    df = df[df["norm"].map(is_valid)].drop_duplicates("norm")
    df["domain"] = df["norm"].map(registered_domain)
    k = pd.read_parquet(PROC / "clean.parquet", columns=["domain", "split"])
    df["in_train"] = df["domain"].isin(set(k.loc[k["split"] == "train", "domain"]))
    df["in_kaggle"] = df["domain"].isin(set(k["domain"]))  # cả Kaggle lẫn Tranco hạng cao
    df.to_parquet(PROC / "external.parquet", index=False)
    print(df.groupby("source").agg(n=("norm", "size"), in_train=("in_train", "sum"),
                                   in_kaggle=("in_kaggle", "sum"),
                                   n_domains=("domain", "nunique")).to_string())
    print(df[(df.source == "openphish") & df.in_train].domain.value_counts().head(15).to_dict())


if __name__ == "__main__":
    main()
