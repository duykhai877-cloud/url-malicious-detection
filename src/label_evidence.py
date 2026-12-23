"""Ghi bằng chứng đảo nhãn vào reports/: CSV theo khối dòng, JSON và bản tóm tắt .md."""
import json

import pandas as pd

from config import RAW, REPORTS, SWAPPED_START

BRAND = r"paypal|battle\.net|login|signin|webscr|ebayisapi|verify|secure"


def main():
    df = pd.read_csv(RAW)
    rep = json.loads((REPORTS / "data_report.json").read_text("utf-8"))
    brand = df["url"].str.lower().str.contains(BRAND)
    b = df.index // 10_000 * 10_000
    t = pd.crosstab(b, df["type"])
    for c in ("benign", "phishing"):
        t[f"brand_kw_pct_in_{c}"] = (brand.where(df["type"] == c).groupby(b).mean()
                                     .astype(float) * 100).round(1)
    t.index.name = "row_start"
    t.to_csv(REPORTS / "label_swap_by_row_block.csv")

    tail = df.iloc[SWAPPED_START:]
    swapped = tail["type"].isin(["benign", "phishing"])
    runs = (tail["type"] != tail["type"].shift()).cumsum()
    r = tail.groupby(runs)["type"].agg(["first", "size"])
    r["row_start"] = [int(g.index[0]) for _, g in tail.groupby(runs)]
    r["row_end"] = r["row_start"] + r["size"] - 1
    r = r.reset_index(drop=True)
    cut = int(r.loc[r["size"].idxmax(), "row_start"])
    A, B = df.iloc[SWAPPED_START:cut], df.iloc[cut:]

    def block(d, lab):
        return {"row_start": int(d.index[0]), "row_end": int(d.index[-1]), "rows": len(d),
                "original_label": lab, "rows_with_that_label": int((d["type"] == lab).sum()),
                "brand_keyword_pct": round(100 * brand[d.index].mean(), 1)}
    rest = ~df.index.isin(tail.index)
    out = {"row_index": "0-based sau pd.read_csv (dòng trong file = chỉ số + 2)",
           "total_rows_relabelled": int(swapped.sum()),
           "benign_to_phishing": int((tail["type"] == "benign").sum()),
           "phishing_to_benign": int((tail["type"] == "phishing").sum()),
           "block_A": block(A, "benign"), "block_B": block(B, "phishing"),
           "reference_brand_keyword_pct_outside": {
               c: round(100 * brand[rest & (df["type"] == c)].mean(), 1)
               for c in ("benign", "phishing")},
           "conflicting_urls_before": rep["conflicts_original_labels"],
           "conflicting_urls_after": rep["conflicts_fixed_labels"],
           "independent_checks": rep["swap_evidence"]}
    (REPORTS / "label_swap_evidence.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), "utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print(r[r["size"] < 5000].to_string())


if __name__ == "__main__":
    main()
