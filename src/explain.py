"""SHAP cho XGBoost: top toàn cục theo lớp và giải thích 4 URL mẫu mỗi lớp."""
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import shap
import xgboost as xgb

from config import CLASSES, FIGS, MODELS, PROC, REPORTS, SEED
from evaluate import GRID, INK, INK2, plt
from train import codes

UP, DOWN = "#ec4647", "#257de0"


def defang(u, n=95):
    """Vô hiệu hóa URL khi in ra báo cáo để không bấm nhầm."""
    u = u.replace(".", "[.]").encode("ascii", "replace").decode()
    return u if len(u) <= n else u[: n - 1] + "…"


def main():
    df = pd.read_parquet(PROC / "clean.parquet")
    te = df[df["split"] == "test"].reset_index(drop=True)
    kg = (te["source"] == "kaggle").to_numpy()       # chỉ phần Kaggle, như v1
    te, X = te[kg].reset_index(drop=True), sp.load_npz(PROC / "X_test.npz")[kg]
    y = codes(te["label"])
    names = np.array(joblib.load(MODELS / "featurizer.joblib").names, dtype=object)
    b = xgb.Booster(model_file=MODELS / "xgb.ubj")

    def contribs(idx):  # TreeSHAP chính xác; cột cuối là base value
        d = xgb.DMatrix(X[idx])
        S = b.predict(d, pred_contribs=True)
        assert np.allclose(S.sum(2), b.predict(d, output_margin=True), atol=1e-2)
        return S

    # ---- toàn cục: 500 URL test mỗi lớp
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([rng.choice(np.flatnonzero(y == c), 500, replace=False)
                          for c in range(4)])
    S = contribs(idx)[:, :, :-1]
    imp = np.abs(S).mean(0)                       # (lớp, đặc trưng)
    tab = pd.DataFrame(imp.T, index=names, columns=CLASSES)
    tab.insert(0, "mean", tab.mean(axis=1))
    tab = tab.sort_values("mean", ascending=False)
    tab.head(100).round(4).to_csv(REPORTS / "shap_global_top100.csv", encoding="utf-8-sig")
    print(tab.head(25).round(3).to_string())
    grp = pd.Series(names).str.replace(r"^(tfidf_host|tfidf|tld).*", r"\1", regex=True)
    grp = grp.where(grp.isin(["tfidf", "tfidf_host", "tld"]), "thủ công")
    share = tab["mean"].reindex(names).groupby(grp.to_numpy()).sum()
    print((share / share.sum() * 100).round(1).to_dict())

    top = tab["mean"].head(20)[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.barh(top.index, top, height=0.62, color="#257de0")
    for i, v in enumerate(top):
        ax.text(v + top.max() * 0.01, i, f"{v:.2f}", va="center", fontsize=8.5, color=INK)
    ax.xaxis.grid(color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("Trung bình |SHAP| (log-odds), trung bình trên 4 lớp")
    ax.set_title("20 đặc trưng ảnh hưởng nhất tới XGBoost", loc="left")
    fig.savefig(FIGS / "shap_global.png")
    plt.close(fig)

    Xd = X[idx]
    for c, cl in enumerate(CLASSES):
        o = np.argsort(-imp[c])[:15]
        shap.plots.beeswarm(shap.Explanation(S[:, c][:, o], data=Xd[:, o].toarray(),
                                             feature_names=list(names[o])),
                            max_display=15, show=False, plot_size=(7.5, 5.5))
        plt.title(f"SHAP cho lớp {cl}: dương = đẩy về {cl}", loc="left", fontsize=11)
        plt.savefig(FIGS / f"shap_beeswarm_{cl}.png")
        plt.close("all")

    # ---- cục bộ: mỗi lớp 3 URL đoán đúng + 1 URL đoán sai, khác domain
    from decision import apply, load_weights
    p = apply(b.inplace_predict(X), load_weights()["XGBoost"])   # cùng quyết định với demo
    hat = p.argmax(1)
    md = ["# Giải thích SHAP cho URL mẫu (URL đã defang)", ""]
    for c, cl in enumerate(CLASSES):
        pool = te[y == c].sample(frac=1, random_state=SEED).drop_duplicates("domain").index
        ok = hat[pool] == c
        pick = list(pool[ok][:3]) + list(pool[~ok][:1])
        Sl = contribs(pick)
        fig, axes = plt.subplots(len(pick), 1, figsize=(8.5, 2.7 * len(pick)))
        md.append(f"## {cl}")
        for ax, i, s in zip(axes, pick, Sl):
            k = hat[i]                            # giải thích lớp mà mô hình chọn
            sv = s[k, :-1]
            o = np.argsort(-np.abs(sv))[:8]
            vals = X[i].toarray().ravel()[o]
            lab = [f"{n} = {v:.3g}" for n, v in zip(names[o], vals)]
            ax.barh(range(8), sv[o], height=0.6, color=np.where(sv[o] > 0, UP, DOWN))
            ax.set_yticks(range(8), lab, fontsize=8)
            ax.invert_yaxis()
            ax.axvline(0, color=INK2, lw=1)
            ax.xaxis.grid(color=GRID)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            ax.spines[["left", "bottom"]].set_visible(False)
            verdict = "ĐÚNG" if k == c else "SAI"
            ax.set_title(f"{defang(te.norm[i], 80)}\n→ {CLASSES[k]} ({p[i, k]:.0%}), {verdict}",
                         loc="left", fontsize=8.5)
            md += [f"- `{defang(te.norm[i])}`  ",
                   f"  thật **{cl}**, đoán **{CLASSES[k]}** ({p[i, k]:.1%}), {verdict}. "
                   + "; ".join(f"`{l}` {v:+.2f}" for l, v in zip(lab[:6], sv[o][:6]))]
        axes[-1].set_xlabel("SHAP (log-odds) cho lớp được chọn: đỏ đẩy lên, xanh kéo xuống")
        fig.suptitle(f"URL mẫu, nhãn thật: {cl}", x=0.02, ha="left", fontsize=12)
        fig.tight_layout()
        fig.savefig(FIGS / f"shap_examples_{cl}.png")
        plt.close(fig)
        md.append("")
    (REPORTS / "shap_examples.md").write_text("\n".join(md), "utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
