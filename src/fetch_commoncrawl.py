"""Lấy URL sạch CÓ ĐƯỜNG DẪN từ chỉ mục Common Crawl (chỉ là chuỗi).

Chỉ tải các khối của file chỉ mục tại data.commoncrawl.org. KHÔNG mở bất kỳ URL nào trong đó.
cluster.idx cho biết khóa đầu tiên của mỗi khối ~3.000 URL (khóa SURT, đã sắp xếp), nên tìm nhị phân
là biết khối nào chứa một tên miền, hay chứa "tên-miền/login".
"""
import bisect
import json
import re
import sys
import time
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from config import ROOT, SEED
from prepare_data import read_tranco
from urltools import registered_domain, normalize_url

DL = ROOT / "data/downloads/commoncrawl"
BASE = "https://data.commoncrawl.org/cc-index/collections/CC-MAIN-2026-51/indexes/"
# Dịch vụ cho người dùng tự đăng nội dung: số khối ngẫu nhiên lấy trong khoảng của mỗi host
PLATFORMS = {h: 7 for h in """sharepoint.com docs.google.com drive.google.com sites.google.com
 forms.gle onedrive.live.com 1drv.ms dropbox.com github.com raw.githubusercontent.com gitlab.com
 bitbucket.org github.io blogspot.com wordpress.com weebly.com wixsite.com web.app firebaseapp.com
 pages.dev workers.dev vercel.app netlify.app medium.com notion.site bit.ly tinyurl.com mediafire.com
 forms.office.com amazonaws.com herokuapp.com gitbook.io webflow.io azurewebsites.net myshopify.com
 squarespace.com archive.org canva.com typeform.com duckdns.org""".split()}
# Lượt 2 (--platforms): dịch vụ có rất nhiều link độc hại trong nguồn xấu, cần nhiều link sạch để cân bằng
PLAT2 = {h: 14 for h in """github.com raw.githubusercontent.com docs.google.com drive.google.com
 sharepoint.com pages.dev web.app firebaseapp.com workers.dev vercel.app netlify.app r2.dev dropbox.com
 duckdns.org forms.office.com gitlab.com bitbucket.org amazonaws.com express.adobe.com
 onedrive.live.com""".split()}
PLAT_KEEP = 250
LOGIN = re.compile(r"log-?in|sign-?in|dang-?nhap|/auth|account|/sso", re.I)
WORKERS, RATE = 3, 2.5           # tối đa 2,5 yêu cầu/giây; Common Crawl chặn (403) nếu nhanh hơn nhiều
COLS = ["domain", "tranco_rank", "url", "status", "mime"]
STATUS = {"200", "301", "302", "303", "307", "308"}
LOGIN_PATHS = [")/login"]
LOGIN_HOSTS = [",login)", ",accounts)"]


def surt(host):
    return ",".join(reversed(host.split(".")))


def pick_domains():
    t = read_tranco()
    rng = np.random.default_rng(SEED)
    top = t[t["rank"] <= 1200]
    rest = t[t["rank"] > 1200].sample(900, random_state=SEED)
    vn = t[t["url"].str.endswith(".vn")]
    edu = vn[vn["url"].str.endswith((".edu.vn", ".gov.vn"))]
    vn = vn.drop(edu.index).sample(250, random_state=SEED)
    return t, pd.concat([top, rest, edu, vn]).drop_duplicates("url"), rng


RANK, SES = {}, None


def _init(rank):
    global SES
    RANK.update(rank)
    SES = requests.Session()
    SES.mount("https://", HTTPAdapter(pool_maxsize=6, max_retries=Retry(
        3, backoff_factor=2, status_forcelist=[500, 502, 503, 504])))


@lru_cache(maxsize=200_000)
def _dom(host_key):
    """'com,github,api' -> (registered domain, có giữ không, có phải nền tảng không)."""
    d = registered_domain(".".join(reversed(host_key.split(","))))
    plat = d in PLATFORMS or any(h.endswith("." + d) for h in PLATFORMS) or d in PLAT2
    return d, plat or d in RANK, plat


def _block(job):
    i, f, off, n = job
    r = SES.get(BASE + f, headers={"Range": f"bytes={off}-{off+n-1}"}, timeout=60)
    r.raise_for_status()
    by = defaultdict(list)
    for line in zlib.decompress(r.content, 31).decode("utf-8", "replace").splitlines():
        d, keep, plat = _dom(re.split(r"[):]", line, maxsplit=1)[0])
        if not keep:
            continue
        j = json.loads(line.split(" ", 2)[2])   # khóa có thể chứa "{" nên không tìm "{"
        u = j["url"]
        if j.get("status") in STATUS and not u.endswith("/robots.txt"):
            by[d, plat].append((u, j["status"], j.get("mime", "")))
    out, g = [], np.random.default_rng(SEED + i)
    for (d, plat), v in by.items():
        k = [x for x in v if LOGIN.search(x[0])][:40]
        m = [x for x in v if not LOGIN.search(x[0])]
        m = [m[a] for a in g.permutation(len(m))[:PLAT_KEEP if plat else 40]]
        out += [(d, RANK.get(d, -1), *x) for x in k + m]
    return out


def main():
    keys, locs = [], []
    with open(DL / "cluster.idx", encoding="utf-8", errors="replace") as f:
        for line in f:
            a = line.rstrip("\n").split("\t")
            keys.append(a[0].rsplit(" ", 1)[0])
            locs.append((a[1], int(a[2]), int(a[3])))
    at = lambda k: max(bisect.bisect_left(keys, k) - 1, 0)  # noqa: E731
    t, doms, rng = pick_domains()
    rank = dict(zip(t["url"], t["rank"]))
    want = set()
    for d, r in zip(doms["url"], doms["rank"]):
        s = surt(d)
        lo, hi = at(s + ")"), at(s + "-")
        want.add(lo)
        want.add(int(rng.integers(lo, hi + 1)))
        if hi > lo:
            want |= {at(s + p) for p in LOGIN_PATHS}
            if r <= 200:
                want |= {at(s + p) for p in LOGIN_HOSTS}
    for h, n in PLATFORMS.items():
        lo, hi = at(surt(h) + ")"), at(surt(h) + "-")
        want |= {lo} | set(rng.integers(lo, hi + 1, n).tolist())
    folder = "blocks"
    if "--platforms" in sys.argv:
        global PLAT_KEEP
        PLAT_KEEP, folder, want = 1200, "blocks_plat", set()
        for h, n in PLAT2.items():
            lo, hi = at(surt(h) + ")"), at(surt(h) + "-")
            pick = {lo} | set(rng.integers(lo, hi + 1, n).tolist())
            print(h, hi - lo + 1, "khối, lấy", len(pick), flush=True)
            want |= pick
    want = sorted(want)
    print(f"{len(doms)} tên miền -> {len(want)} khối, "
          f"{sum(locs[i][2] for i in want)/1e9:.2f} GB", flush=True)

    order = np.random.default_rng(SEED).permutation(len(want))  # dừng giữa chừng vẫn là mẫu ngẫu nhiên
    _init(rank)
    RAWD = DL / folder
    RAWD.mkdir(exist_ok=True)
    todo = [want[k] for k in order if not (RAWD / f"{want[k]}.parquet").exists()]
    print("còn", len(todo), "khối", flush=True)
    wait = 300
    with ThreadPoolExecutor(WORKERS) as ex:
        while todo:
            batch, todo = todo[:60], todo[60:]
            t0, fail = time.time(), []
            for i, r in zip(batch, ex.map(lambda i: _try((i, *locs[i])), batch)):
                if isinstance(r, Exception):
                    fail.append(i)
                    last = repr(r)[:120]
                else:
                    pd.DataFrame(r, columns=COLS).to_parquet(RAWD / f"{i}.parquet", index=False)
            todo = fail + todo
            print(f"{time.strftime('%H:%M:%S')} còn {len(todo)}, lỗi {len(fail)}, "
                  f"{time.time()-t0:.0f}s", flush=True)
            if len(fail) > 5:          # máy chủ yêu cầu chậm lại -> nghỉ dài, không thử dồn dập
                print("nghỉ", wait, "s:", last, flush=True)
                time.sleep(wait)
                wait = min(wait * 2, 1800)
            else:
                time.sleep(max(0, len(batch) / RATE - (time.time() - t0)))
    merge()


def _try(job):
    try:
        return _block(job)
    except Exception as e:  # noqa: BLE001
        return e


def merge():
    df = pd.concat([pd.read_parquet(f) for f in sorted(DL.glob("blocks*/*.parquet"))])
    df = df.drop_duplicates("url")
    df.to_parquet(DL / "cc_urls.parquet", index=False)
    print("xong", df.shape, "tên miền", df["domain"].nunique())


if __name__ == "__main__":
    merge() if "--merge" in sys.argv else main()
