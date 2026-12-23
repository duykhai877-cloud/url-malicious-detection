"""Làm sạch, kiểm tra rò rỉ nhãn, chia 70/15/15 theo registered domain."""
import io
import json
import zipfile

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

from config import (CLASSES, PROC, RAW, REPORTS, SEED, SWAPPED_START, TRANCO_TRAIN_MAX,
                    TRANCO_ZIP)
from urltools import is_valid, normalize_url, registered_domain

SWAP = {"benign": "phishing", "phishing": "benign"}


def load():
    df = pd.read_csv(RAW)
    df["row"] = np.arange(len(df))
    df["label_orig"] = df.pop("type")
    tail = df["row"] >= SWAPPED_START
    df["label"] = df["label_orig"].where(~tail, df["label_orig"].replace(SWAP))
    df["norm"] = df["url"].map(normalize_url)
    return df


def conflict_stats(df, col):
    g = df.groupby("norm")[col].nunique()
    bad = g.index[g > 1]
    return {"urls": len(bad), "rows": int(df["norm"].isin(bad).sum())}


def swap_evidence(df):
    """Train mô hình nhỏ CHỈ trên phần ngoài khối nghi đảo nhãn, rồi chấm khối đó."""
    tail = df["row"] >= SWAPPED_START
    bp = df["label_orig"].isin(["benign", "phishing"])
    tr, te = df[~tail & bp], df[tail & bp]
    seen = set(tr["domain"])
    te = te[~te["domain"].isin(seen)]
    hv = HashingVectorizer(analyzer="char", ngram_range=(3, 5), n_features=2**18)
    clf = SGDClassifier(loss="log_loss", class_weight="balanced", random_state=SEED)
    clf.fit(hv.transform(tr["norm"]), tr["label_orig"])
    p = clf.predict(hv.transform(te["norm"]))
    out = {"n_eval_unseen_domain": len(te),
           "agree_with_original_label": float((p == te["label_orig"]).mean()),
           "agree_with_swapped_label": float((p == te["label"]).mean())}
    # Cùng một domain xuất hiện ở cả hai phần: nhãn nào khớp với phần còn lại?
    maj = df[~tail & bp].groupby("domain")["label_orig"].agg(lambda s: s.mode()[0])
    sh = df[tail & bp & df["domain"].isin(maj.index)]
    m = sh["domain"].map(maj)
    out |= {"n_shared_domain_rows": len(sh),
            "shared_domain_agree_original": float((m == sh["label_orig"]).mean()),
            "shared_domain_agree_swapped": float((m == sh["label"]).mean())}
    return out


def leakage_table(df, label):
    """% mỗi lớp chứa từng mẫu, trước (raw) và sau chuẩn hóa (norm)."""
    u, n = df["url"], df["norm"]
    sig = {
        "raw: http://": u.str.match(r"(?i)http://"),
        "raw: https://": u.str.match(r"(?i)https://"),
        "raw: www.": u.str.match(r"(?i)['\"]?(?:https?://)?www\."),
        "raw: '/' cuối": u.str.endswith("/"),
        "raw: bọc nháy / \\% / &amp;": u.str.contains(r"^'|\\%|&amp;"),
        "norm: chỉ có domain": ~n.str.contains("[/?]"),
        "norm: IP thay domain": n.str.match(r"^\d+\.\d+\.\d+\.\d+(?:[:/?]|$)"),
        "norm: có port": n.str.match(r"^[^/?#]+:\d+"),
        "norm: option=com_ (Joomla)": n.str.contains("option=com_", regex=False),
        "norm: index.php": n.str.contains("index.php", regex=False),
        "norm: Mozi (botnet)": n.str.contains("/Mozi.", regex=False),
        "norm: .exe": n.str.contains(".exe", regex=False),
        "norm: 'battle.net'": n.str.contains("battle.net", regex=False),
        "norm: 'paypal'": n.str.contains("paypal", case=False, regex=False),
    }
    t = pd.DataFrame(sig).groupby(df[label]).mean().T * 100
    return t[CLASSES].round(2)


def group_split(df, ratios=(0.70, 0.15, 0.15)):
    """Gán cả domain vào một tập; tham lam từ domain lớn nhất, bám tỉ lệ từng lớp."""
    ct = pd.crosstab(df["domain"], df["label"])[CLASSES]
    ct = ct.sample(frac=1, random_state=SEED)
    ct = ct.iloc[np.argsort(-ct.sum(axis=1).to_numpy(), kind="stable")]
    counts = ct.to_numpy(float)
    target = np.outer(ratios, counts.sum(0))
    have, weight = np.zeros_like(target), 1 / counts.sum(0)
    assign = np.empty(len(ct), int)
    for i, c in enumerate(counts):
        # thiếu hụt tương đối của từng tập, tính trên các lớp có trong domain
        deficit = ((target - have) / target * (c * weight)).sum(1)
        # không để một domain lớn làm vỡ chỉ tiêu của tập nhỏ
        over = (np.maximum(have + c - target, 0) * weight).sum(1)
        assign[i] = np.argmax(deficit - 1e3 * over)
        have[assign[i]] += c
    return pd.Series(np.array(["train", "val", "test"])[assign], index=ct.index)


def read_tranco():
    with zipfile.ZipFile(TRANCO_ZIP) as z:
        return pd.read_csv(io.BytesIO(z.read("top-1m.csv")), names=["rank", "url"])


def add_tranco(df):
    """Thêm tên miền Tranco hạng 1..TRANCO_TRAIN_MAX làm benign (chỉ là chuỗi, không truy cập).

    Domain đã có trong Kaggle đi theo tập của nó; domain mới chia ngẫu nhiên 70/15/15.
    URL đã có trong Kaggle thì giữ bản Kaggle.
    """
    t = read_tranco()
    t = t[t["rank"] <= TRANCO_TRAIN_MAX].copy()
    n0 = len(t)
    t["norm"] = t["url"].map(normalize_url)
    t = t[t["norm"].map(is_valid)].drop_duplicates("norm")
    n_valid = len(t)
    t = t[~t["norm"].isin(set(df["norm"]))].copy()
    t["domain"] = t["norm"].map(registered_domain)
    known = df.groupby("domain")["split"].first()
    new = pd.Index(sorted(set(t["domain"]) - set(known.index)))
    rnd = np.random.default_rng(SEED).choice(["train", "val", "test"], len(new), p=[.7, .15, .15])
    t["split"] = t["domain"].map(known).fillna(t["domain"].map(pd.Series(rnd, index=new)))
    t["label"] = t["label_orig"] = "benign"
    t["row"], t["source"], t["tranco_rank"] = -1, "tranco", t["rank"]
    rep = {"ranks": [1, TRANCO_TRAIN_MAX], "rows": n0, "valid_unique": n_valid,
           "already_in_kaggle": n_valid - len(t), "added": len(t),
           "domains_shared_with_kaggle": int(t["domain"].isin(known.index).sum()),
           "added_by_split": t["split"].value_counts().to_dict()}
    return t, rep


def main():
    rep = {}
    df = load()
    rep["raw_rows"] = len(df)
    rep["raw_counts"] = df["label_orig"].value_counts().to_dict()
    rep["raw_exact_duplicates"] = int(df["url"].duplicated().sum())
    rep["artifact_rows"] = {
        "quoted": int(df["url"].str.match(r"^'.*'$").sum()),
        "backslash_percent": int(df["url"].str.contains("\\%", regex=False).sum()),
        "amp_entity": int(df["url"].str.contains("&amp;", regex=False).sum())}

    ok = df["norm"].map(is_valid)
    rep["invalid_dropped"] = df.loc[~ok, "label_orig"].value_counts().to_dict()
    df = df[ok].copy()
    df["domain"] = df["norm"].map(registered_domain)

    rep["swap_evidence"] = swap_evidence(df)
    rep["conflicts_original_labels"] = conflict_stats(df, "label_orig")
    rep["conflicts_fixed_labels"] = conflict_stats(df, "label")
    for c in ("label_orig", "label"):
        leakage_table(df, c).to_csv(REPORTS / f"leakage_{c}.csv", encoding="utf-8-sig")

    g = df.groupby("norm")
    df["n_fixed"] = g["label"].transform("nunique")
    df["n_orig"] = g["label_orig"].transform("nunique")
    before = len(df)
    df = df[df["n_fixed"] == 1]
    rep["conflict_rows_dropped"] = before - len(df)
    before = len(df)
    df = df.drop_duplicates("norm").copy()
    rep["duplicate_rows_dropped"] = before - len(df)
    # Với biến thể nhãn gốc: None nếu URL có nhãn gốc mâu thuẫn
    df.loc[df["n_orig"] > 1, "label_orig"] = None
    rep["clean_rows"] = len(df)
    rep["clean_counts"] = df["label"].value_counts().to_dict()
    rep["clean_counts_original_labels"] = df["label_orig"].value_counts().to_dict()

    vc = df.groupby(["label", "domain"]).size()
    rep["domain_concentration"] = {
        c: {"n_domains": len(vc[c]),
            "top5": vc[c].nlargest(5).to_dict(),
            "top10_share_pct": round(100 * vc[c].nlargest(10).sum() / vc[c].sum(), 1)}
        for c in CLASSES}

    df["split"] = df["domain"].map(group_split(df))
    ct = pd.crosstab(df["split"], df["label"])[CLASSES].loc[["train", "val", "test"]]
    rep["split_counts"] = ct.T.to_dict()
    rep["split_pct_of_class"] = (ct / ct.sum() * 100).round(2).T.to_dict()
    doms = df.groupby("split")["domain"].agg(set)
    rep["domain_overlap"] = {f"{a}&{b}": len(doms[a] & doms[b]) for a, b in
                             (("train", "val"), ("train", "test"), ("val", "test"))}
    assert not any(rep["domain_overlap"].values())

    df["source"], df["tranco_rank"] = "kaggle", np.nan
    t, rep["tranco_added"] = add_tranco(df)
    cols = ["norm", "domain", "label", "label_orig", "split", "row", "source", "tranco_rank"]
    df = pd.concat([df[cols + ["url"]], t[cols + ["url"]]], ignore_index=True)
    doms = df.groupby("split")["domain"].agg(set)
    assert not any(doms[a] & doms[b] for a, b in
                   (("train", "val"), ("train", "test"), ("val", "test")))
    ct = pd.crosstab(df["split"], df["label"])[CLASSES].loc[["train", "val", "test"]]
    rep["split_counts_with_tranco"] = ct.T.to_dict()

    df[cols].to_parquet(PROC / "clean.parquet", index=False)
    txt = json.dumps(rep, indent=2, ensure_ascii=False)
    (REPORTS / "data_report.json").write_text(txt, encoding="utf-8")
    print(txt)
    print(leakage_table(df[df["source"] == "kaggle"], "label").to_string())


if __name__ == "__main__":
    main()
