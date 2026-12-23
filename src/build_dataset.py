"""v4: gộp mọi nguồn, gắn tag, ghi data/labeled/{benign,phishing,defacement,malware}/*.csv.

Mỗi dòng: url, source, tags, year, domain, group, split, used, reason.
- group: đơn vị chia tập. Trang thường = tên miền đăng ký. Dịch vụ nhiều người dùng (SharePoint,
  GitHub, Google Docs, ...) = từng người thuê, vì mỗi người thuê là một "trang" riêng.
- split: train/val/test theo group; "recent" = phishing mới nhất, không dùng để train hay chọn mô hình.
- used=False: giữ lại để tra cứu nhưng không đưa vào train/đánh giá, kèm lý do.
Chỉ xử lý chuỗi, không mở URL nào.
"""
import glob
import json
import re
import shutil
import zlib

import numpy as np
import pandas as pd
import tldextract

from config import CLASSES, PROC, REPORTS, ROOT, SEED
from features import BRANDS, SHORTENERS
from prepare_data import read_tranco
from urltools import is_ip, is_valid, normalize_url, registered_domain, split_url

DL, OUT = ROOT / "data/downloads", ROOT / "data/labeled"
PSL = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True)
RECENT = {"jpcert": "2026-06", "phishtank": "2026-11"}      # từ tháng này trở đi -> tập "recent"
# Nhiều người dùng, phân biệt bằng tên miền phụ
HOST_TENANT = set("""sharepoint.com wordpress.com weebly.com wixsite.com tumblr.com medium.com
 notion.site gitbook.io webflow.io myshopify.com typeform.com amazonaws.com duckdns.org
 000webhostapp.com blogspot.com livejournal.com xsph.ru wcomhost.com r2.dev cloudfront.net
 windows.net azurewebsites.net appspot.com zendesk.com freshdesk.com cpanel.site""".split())
# Nhiều người dùng, phân biệt bằng đường dẫn
PATH_TENANT = set("""docs.google.com drive.google.com sites.google.com forms.gle onedrive.live.com
 1drv.ms dropbox.com github.com raw.githubusercontent.com gitlab.com bitbucket.org mediafire.com
 archive.org telegra.ph graph.org canva.com forms.office.com qrco.de q-r.to ead.me linktr.ee
 new.express.adobe.com express.adobe.com pastebin.com cdn.discordapp.com catbox.moe files.catbox.moe
 storage.googleapis.com firebasestorage.googleapis.com img1.wsimg.com qr.io me-qr.com l.ead.me bityl.co
 campaign-archive.com scanned.page""".split()) | SHORTENERS
USER_SEG = {"github.com", "raw.githubusercontent.com", "gitlab.com", "bitbucket.org", "canva.com",
            "linktr.ee"}
LOGIN = re.compile(r"log-?in|sign-?in|dang-?nhap", re.I)
# URL người dùng đã báo lỗi: chỉ để kiểm tra, cấm vào train/val
PRIVATE = ROOT / "data/user/private_urls.json"   # URL riêng của người dùng, không đưa lên repo
HOLDOUT = {"ptit.edu.vn", "github.com/login"} | set(
    json.loads(PRIVATE.read_text("utf-8"))["holdout"] if PRIVATE.exists() else [])


def group_of(norm):
    """-> (group, là dịch vụ nhiều người dùng?)"""
    host, _, path, _ = split_url(norm)
    h = host.removeprefix("www.")
    if h in PATH_TENANT:
        seg = [s for s in path.split("/") if s]
        if h in USER_SEG:
            return f"{h}/{seg[0].lower() if seg else ''}", True
        return f"{h}/{'/'.join(seg[:5])}", True
    reg = registered_domain(norm)
    if reg in HOST_TENANT:
        return h, True
    if not is_ip(host):
        e = PSL(host)
        if e.is_private if hasattr(e, "is_private") else False:
            return (f"{e.domain}.{e.suffix}" if e.domain else h), True
    return reg, False


def frame(urls, label, source, year="", rank=np.nan):
    d = pd.DataFrame({"raw": list(urls)})
    d["year"], d["rank"] = (list(year) if not isinstance(year, str) else year), rank
    d["label"], d["source"] = label, source
    return d


def load_sources():
    p = pd.read_csv(DL / "phishtank_online.csv")
    j = []
    for f in sorted(glob.glob(str(DL / "jpcert/*.csv"))):
        try:
            j.append(pd.read_csv(f, on_bad_lines="skip", encoding_errors="replace"))
        except pd.errors.ParserError as e:
            print("bỏ", f, e)
    j = pd.concat(j).dropna(subset="URL")
    ioc = re.findall(r"Network IOC: (https?://.+?)(?:\\n|, Architecture)",
                     (DL / "urlhaus_2024-11_hf.json").read_text("utf-8"))
    uf = [re.sub(r"\^\$all$", "", x.strip()[2:]) for x in
          (DL / "urlhaus_filter.txt").read_text("utf-8").splitlines() if x.startswith("||")]
    z = pd.read_parquet(DL / "hf_defacement_hugoromao.parquet",
                        columns=["url", "date"]).dropna(subset="url")
    op = (DL / "openphish_2026-12-23.txt").read_text("utf-8").split()
    op += (ROOT / "data/external/openphish/feed.txt").read_text("utf-8").split()
    db = (DL / "phishing_database_active.txt").read_text("utf-8", "replace").splitlines()
    cc = pd.read_parquet(DL / "commoncrawl/cc_urls.parquet")
    # URL người dùng tự góp (tùy chọn): data/user/<nhãn>.txt, mỗi dòng một URL
    user = [frame([x.strip() for x in f.read_text("utf-8-sig").splitlines() if x.strip()], c, "user")
            for c in CLASSES if (f := ROOT / f"data/user/{c}.txt").exists()]
    return user + [
        frame(op, "phishing", "openphish", "2026-12"),
        frame(p["url"].str.replace("&amp;", "&"), "phishing", "phishtank",
              p["submission_time"].str[:7]),
        frame(j["URL"], "phishing", "jpcert", j["date"].astype(str).str[:7].str.replace("/", "-")),
        frame(db, "phishing", "phishing_database"),
        frame(ioc, "malware", "urlhaus_2024", "2024-11"),
        frame(uf, "malware", "urlhaus_filter"),
        frame(z["url"], "defacement", "zoneh_hf", z["date"].astype(str).str[:7]),
        frame(cc["url"], "benign", "commoncrawl", "2026-12", cc["tranco_rank"].to_numpy()),
    ]


def typosquats():
    """Tên miền nhái sinh tự động (nhãn phishing, tag synthetic). Một phần thương hiệu chỉ để test."""
    rng = np.random.default_rng(SEED)
    sub = {"o": "0", "l": "1", "i": "1", "e": "3", "a": "4", "s": "5", "m": "rn", "g": "q"}
    real = set(read_tranco()["url"])
    test_b = set(rng.choice(sorted(BRANDS), 8, replace=False))
    words = ["login", "secure", "verify", "support", "account", "update", "help", "online"]
    rows = []
    for b in BRANDS:
        s, v = b.split(".")[0], set()
        v |= {s[:i] + sub[c] + s[i + 1:] for i, c in enumerate(s) if c in sub}
        v |= {s[:i] + s[i + 1:] for i in range(1, len(s))} | {s[:i] + s[i] + s[i:] for i in range(len(s))}
        v |= {s[:i] + s[i + 1] + s[i] + s[i + 2:] for i in range(1, len(s) - 1)}
        v |= {x + sep + w for x in list(v)[:6] for w in words[:4] for sep in ("-", "")}
        for x in sorted(v - {s}):
            d = x + "." + rng.choice(["com", "com", "net", "org", "info", "top", "co"])
            if len(s) < 4 or d in real:            # tên có thật trong Tranco thì bỏ
                continue
            rows.append((d + rng.choice(["", "", "", "/login", "/signin", "/account/verify"]),
                         "test" if b in test_b else "train"))
    d = pd.DataFrame(rows, columns=["raw", "force"]).drop_duplicates("raw")
    d["label"], d["source"], d["year"], d["rank"] = "phishing", "synthetic_typosquat", "", np.nan
    return d, sorted(test_b)


def benign_logins(old, n=15_000):
    """Trang đăng nhập sinh tự động trên tên miền Tranco thuộc tập train (nhãn benign, synthetic).

    Tên miền do chính tổ chức đó kiểm soát nên URL dạng này là sạch dù trang có tồn tại hay không.
    """
    rng = np.random.default_rng(SEED + 1)
    q = old[(old["source"] == "tranco") & (old["split"] == "train")]
    q = q[~q["norm"].map(lambda u: group_of(u)[1])]
    vn = q[q["domain"].str.endswith(".vn")]
    q = pd.concat([vn, q.drop(vn.index).sample(n - len(vn), random_state=SEED)])
    sub = ["", "", "", "", "portal.", "sso.", "my.", "accounts.", "id.", "mail.", "app.", "lms.", "lab."]
    path = ["/login", "/login", "/login", "/signin", "/account/login", "/login.php", "/user/login",
            "/auth/login", "/users/sign_in", "/wp-login.php", "/login?next=/", "/Account/Login",
            "/customer/account/login", "/login.html", "/admin/login"]
    vp = [*path, "/dang-nhap", "/dang-nhap", "/dang-nhap.html"]
    d = frame([rng.choice(sub) + x + rng.choice(vp if x.endswith(".vn") else path) for x in q["domain"]],
              "benign", "synthetic_login")
    d["force"] = "train"
    return d


def benign_sharepoint(old, n=1500):
    """Link SharePoint/OneDrive sinh theo định dạng công khai của dịch vụ (benign, chỉ để train).

    Không có nguồn công khai nào chứa link SharePoint sạch, trong khi train có hàng trăm link
    phishing. Mẫu này chỉ xóa lối tắt "sharepoint = phishing", không chứng minh link thật là sạch.
    """
    rng = np.random.default_rng(SEED + 2)
    q = old[(old["source"] == "tranco") & (old["split"] == "train")]
    names = q["domain"].str.split(".").str[0].str.replace("-", "")
    names = names[names.str.len().between(3, 22)].sample(n, random_state=SEED + 2)
    al = np.array(list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_"))
    rid = lambda k: "".join(rng.choice(al, k))  # noqa: E731
    gid = lambda: "-".join("".join(rng.choice(list("0123456789abcdef"), k)) for k in (8, 4, 4, 4, 12))  # noqa: E731
    ppl = "an.nguyen j.smith maria linh.tran david hr admin.office khoa.le sales anna b.miller accounting".split()
    site = "HR Marketing Finance ProjectX IT Intranet Training Sales KeToan DuAn2026".split()
    out = []
    for x in names:
        t = x + (str(rng.integers(1, 999)) if rng.random() < .2 else "")
        u = rng.choice(ppl).replace(".", "_") + f"_{x}_" + rng.choice(["com", "com_vn", "org", "edu_vn", "net"])
        k, s_ = rng.choice(list("xwpbfuot")), rng.choice(site)
        doc = f"/_layouts/15/Doc.aspx?sourcedoc=%7B{gid()}%7D&file={rng.choice(site)}.xlsx&action=default&mobileredirect=true"
        out.append(rng.choice([
            f"{t}-my.sharepoint.com/:{k}:/{rng.choice(list('gr'))}/personal/{u}/E{rid(45)}?e={rid(6)}",
            f"{t}-my.sharepoint.com/:{k}:/r/personal/{u}{doc}",
            f"{t}-my.sharepoint.com/personal/{u}/_layouts/15/onedrive.aspx",
            f"{t}-my.sharepoint.com/personal/{u}/Documents/{s_}.docx",
            f"{t}.sharepoint.com/:{k}:/s/{s_}/E{rid(45)}?e={rid(6)}",
            f"{t}.sharepoint.com/sites/{s_}/Shared%20Documents/Forms/AllItems.aspx",
            f"{t}.sharepoint.com/sites/{s_}", f"{t}.sharepoint.com", f"{t}-my.sharepoint.com"]))
    d = frame(out, "benign", "synthetic_sharepoint")
    d["force"] = "train"
    return d


def cap(d, key, n):
    """Giữ tối đa n dòng ngẫu nhiên (cố định seed) cho mỗi giá trị key; trả về mặt nạ bị bỏ."""
    r = pd.Series(np.random.default_rng(SEED).random(len(d)), index=d.index)
    return r.groupby(key).rank(method="first") > n


def main():
    rep = {}
    syn, test_brands = typosquats()
    rep["synthetic_test_brands"] = test_brands
    old = pd.read_parquet(PROC / "clean.parquet").rename(columns={"tranco_rank": "rank"})
    old = old.assign(year="", force=np.nan)
    new = pd.concat([*load_sources(), syn, benign_logins(old), benign_sharepoint(old)], ignore_index=True)
    rep["raw_rows"] = new["source"].value_counts().to_dict()
    new["norm"] = new["raw"].map(normalize_url)
    new = new[new["norm"].map(is_valid) & (new["norm"].str.len() <= 2048)].copy()
    new = new.drop_duplicates(["norm", "label"])
    k = old.set_index("norm")["label"]
    new = new[~new["norm"].isin(k.index)]                 # đã có trong Kaggle/Tranco cũ
    new["domain"] = new["norm"].map(registered_domain)
    df = pd.concat([old, new], ignore_index=True)
    g = df["norm"].map(group_of)
    df["group"], df["plat"] = g.str[0], g.str[1]
    df["bare"] = ~df["norm"].str.contains("[/?#]")
    df["ip"] = df["norm"].map(lambda u: is_ip(split_url(u)[0]))
    rest = df["norm"].str.replace(r"^[^/?#]*", "", regex=True)
    df["login"] = rest.str.contains(LOGIN)
    df["reason"] = ""
    isnew = ~df["source"].isin(["kaggle", "tranco"])

    def drop(mask, why):
        df.loc[mask & (df["reason"] == ""), "reason"] = why

    # ---- nhãn không chắc
    tr = read_tranco()
    rank = dict(zip(tr["url"], tr["rank"]))
    df["rank"] = df["rank"].fillna(df["domain"].map(rank))
    bad = isnew & (df["label"] != "benign") & (df["source"] != "synthetic_typosquat")
    drop(df["norm"].duplicated(keep=False) & isnew & (df.groupby("norm")["label"].transform("nunique") > 1),
         "một URL có nhiều nhãn")
    drop(isnew & df["norm"].duplicated(), "trùng")
    drop(isnew & (df["label"] == "defacement") & df["bare"],
         "trang chủ bị deface: chuỗi URL giống hệt trang sạch")
    drop((df["source"].str.startswith("urlhaus")) & df["bare"], "nguồn chỉ còn host, mất đường dẫn")
    drop(bad & df["bare"] & ~df["plat"] & (df["rank"] <= 100_000),
         "tên miền trần phổ biến bị đưa vào danh sách đen")
    bg = set(df.loc[(df["label"] != "benign") & (df["source"] != "synthetic_typosquat"), "group"])
    drop(df["source"].isin(["commoncrawl", "synthetic_login"]) & df["group"].isin(bg) & ~(~df["plat"] & (df["rank"] <= 5000)),
         "group từng có URL độc hại")

    # ---- giảm trùng lặp mẫu: giới hạn số URL mỗi group / mỗi dịch vụ
    def limit(mask, key, n, why):
        q = df[mask & (df["reason"] == "")]
        df.loc[q.index[cap(q, q[key], n)], "reason"] = why
    src = df["source"]
    limit((src == "commoncrawl") & ~df["login"], "group", 20, "vượt giới hạn mỗi group")
    limit((src == "commoncrawl") & df["login"], "group", 12, "vượt giới hạn mỗi group")
    limit((src == "commoncrawl") & df["plat"], "domain", 3000, "vượt giới hạn mỗi dịch vụ")
    limit(src == "jpcert", "group", 3, "vượt giới hạn mỗi group")
    limit(src.isin(["phishtank", "phishing_database"]), "group", 10, "vượt giới hạn mỗi group")
    limit(src.isin(["jpcert", "phishtank", "phishing_database"]), "domain", 1500, "vượt giới hạn mỗi dịch vụ")
    limit(src.str.startswith("urlhaus"), "group", 10, "vượt giới hạn mỗi group")
    limit(src == "urlhaus_filter", "domain", 3000, "vượt giới hạn mỗi dịch vụ")
    limit(src == "zoneh_hf", "group", 5, "vượt giới hạn mỗi group")
    short = {h for h in df["domain"].unique() if h in SHORTENERS} | {"qrco.de", "q-r.to", "ead.me", "bityl.co"}
    limit(df["domain"].isin(short) & isnew, "domain", 200, "vượt giới hạn mỗi dịch vụ")
    for s, col, n in (("jpcert", None, 80_000), ("urlhaus_2024", "ip", 18_000)):
        q = df[(src == s) & (df["reason"] == "") & (df[col] if col else True)]
        if len(q) > n:
            df.loc[q.sample(len(q) - n, random_state=SEED).index, "reason"] = "vượt giới hạn mỗi nguồn"

    # ---- chia tập
    known = old.groupby("domain")["split"].first()
    s = df["split"].copy()
    todo = s.isna()
    s[todo & ~df["plat"]] = df["domain"][todo & ~df["plat"]].map(known)
    u = df["group"].map(lambda x: zlib.crc32(f"{SEED}|{x}".encode()) / 2**32)
    s = s.fillna(pd.Series(np.select([u < .70, u < .85], ["train", "val"], "test"), index=df.index))
    ext = pd.read_parquet(PROC / "external.parquet")
    ext_dom = set(ext.loc[ext["source"] == "tranco", "domain"])
    s[isnew & (df["domain"].isin(ext_dom) | df["group"].isin(HOLDOUT) | df["domain"].isin(HOLDOUT))] = "test"
    recent = (src == "openphish")
    for n, ym in RECENT.items():
        recent |= (src == n) & (df["year"] >= ym)
    rg = set(df.loc[recent, "group"])
    old_g = set(df.loc[~isnew, "group"])
    s[isnew & df["group"].isin(rg)] = "recent"             # cả group rời khỏi train/val
    s[df["force"].notna()] = df["force"][df["force"].notna()]
    df["split"] = s
    drop((s == "recent") & (df["label"] != "phishing"), "group nằm trong tập phishing mới nhất")
    drop((s == "recent") & df["group"].isin(old_g), "group đã có trong dữ liệu cũ")
    drop((s == "recent") & ~recent, "group nằm trong tập phishing mới nhất")
    other = df[(df["reason"] == "") & df["force"].isna()].groupby("group")["split"].agg(set)
    clash = np.array([f == f and isinstance(x, set) and x != {f}
                      for x, f in zip(df["group"].map(other), df["force"])])
    drop(clash, "group mẫu sinh trùng tập khác")

    df["used"] = df["reason"] == ""
    # ---- rò rỉ: group mới không nằm ở hai tập
    c = df[df["used"] & isnew].groupby("group")["split"].nunique()
    assert (c == 1).all(), c[c > 1].head()

    host = df["norm"].map(lambda x: split_url(x)[0])
    flags = {"bare": df["bare"], "path": ~df["bare"], "login": df["login"], "ip": df["ip"],
             "platform": df["plat"], "vn": host.str.endswith(".vn"),
             "edu_gov": host.str.contains(r"\.(?:edu|gov|ac)(?:\.|$)"),
             "synthetic": src.str.startswith("synthetic"), "weak_label": src == "commoncrawl"}
    tags = pd.Series("", index=df.index)
    for n, m in flags.items():
        tags += np.where(m, n + ";", "")
    df["tags"] = tags.str.rstrip(";")

    if OUT.exists():
        shutil.rmtree(OUT)                                  # thư mục do chính script này tạo
    cols = ["url", "source", "tags", "year", "domain", "group", "split", "used", "reason"]
    for c in CLASSES:
        (OUT / c).mkdir(parents=True)
        for n, q in df[df["label"] == c].groupby("source"):
            q.rename(columns={"norm": "url"})[cols].to_csv(OUT / c / f"{n}.csv", index=False,
                                                          encoding="utf-8-sig")
    keep = ["norm", "domain", "group", "label", "label_orig", "split", "source", "year", "rank", "plat",
            "bare", "login", "ip", "tags"]
    (PROC / "v4").mkdir(exist_ok=True)
    d = df[df["used"]][keep].reset_index(drop=True)
    d.to_parquet(PROC / "v4/clean.parquet", index=False)

    rep["used"] = {f"{a}/{b}": int(n) for (a, b), n in d.groupby(["label", "source"]).size().items()}
    rep["dropped"] = {f"{a}: {b}": int(n) for (a, b), n in
                      df[~df["used"]].groupby(["source", "reason"]).size().items()}
    ct = pd.crosstab(d["split"], d["label"])[CLASSES]
    rep["split_counts"] = ct.T.to_dict()
    lg = d[d["login"]]
    rep["login"] = pd.crosstab(lg["split"], lg["label"]).T.to_dict()
    pl = d[d["domain"].isin(["sharepoint.com", "google.com", "github.com", "dropbox.com",
                             "githubusercontent.com", "blogspot.com", "pages.dev", "web.app", "github.io"])]
    rep["platform"] = pd.crosstab(pl["domain"], pl["label"]).T.to_dict()
    vn = d[d["tags"].str.contains(r"\bvn\b") & ~d["bare"]]
    rep["vn_with_path"] = pd.crosstab(vn["split"], vn["label"]).T.to_dict()
    txt = json.dumps(rep, indent=1, ensure_ascii=False)
    (REPORTS / "data_report_v4.json").write_text(txt, "utf-8")
    print(txt)


if __name__ == "__main__":
    main()
