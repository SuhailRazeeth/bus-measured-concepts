"""Round 7 (supervisor review, CPU, about 20-30 min). Reads finished run folders of 08 and the round 6 BUSI pairs;
trains nothing.

A  BUSI without near-duplicates (B3): AUC of every model on all BUSI images, on one image per near-duplicate cluster,
   and with every duplicated image removed, with an image bootstrap and the difference to the black box.
   Needs stats/round6/I_busi_near_duplicates.csv (written by 21_round6.py).
B  Decision curves (B9): net benefit of the seed-ensemble probabilities at threshold probabilities 1% to 50%, per dataset
   and pooled with equal weights over the four datasets with patient identifiers, with patient bootstrap intervals for
   the difference to the black box at 2%, 5%, 10% and 20%. The probabilities are used as produced (no recalibration).
C  Lesion size (B9): within each dataset the lesions are split into tertiles of the reference mask area in original
   image pixels (pixel spacing differs between datasets, so size is relative), AUC per tertile pooled over datasets,
   and the difference to the black box.
D  Sensitivity of the measured concepts to their fixed parameters (B4): number of angular bins K (64, 128, 256),
   spiculation frequency cut-off f (4, 8, 16) and band-width factor of the intensity concepts (0.06, 0.12, 0.24, which
   is d = factor x equivalent radius). For each setting: Spearman correlation with the default concept over all
   MedSAM masks, and the AUC of each expected BI-RADS pair on BrEaST measured on MedSAM masks.

Output: <work_root>/stats/round7/{report.txt, *.csv, fig_decision_curves.pdf/.png}
Usage:  python 22_round7.py [--boot 2000]
"""
import argparse
import importlib
import inspect
import re
import warnings

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import common
from common import GEOM_COLS, INT_COLS, ds_dir, load_cfg, read_mask, roi_manifest_path

warnings.filterwarnings("ignore")
s15 = importlib.import_module("15_stats")
s17 = importlib.import_module("17_revision2")
s19 = importlib.import_module("19_revision3")
s14 = importlib.import_module("14_birads_validation")
DS4 = s19.DS4
BB, HYB = s19.BB, s19.HYB
KEY = [BB, "Multitask black box", "Joint CBM p=0.5", "Sequential CBM", HYB, "Black box with measured concepts"]
PT = np.round(np.r_[np.arange(0.01, 0.10, 0.01), np.arange(0.10, 0.51, 0.025)], 3)
PT_CI = [0.02, 0.05, 0.10, 0.20]


def sig(z):
    return 1 / (1 + np.exp(-z))


def net_benefit(y, p, pt):
    n = len(y)
    pos = p >= pt
    tp = np.sum(pos & (y == 1)) / n
    fp = np.sum(pos & (y == 0)) / n
    return tp - fp * pt / (1 - pt)


def img_boot(y, s, sb, B, seed=0):
    rng = np.random.default_rng(seed)
    a, d = [], []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        x = s19.fauc(y[i], s[i])
        a.append(x)
        d.append(x - s19.fauc(y[i], sb[i]))
    return np.array(a), np.array(d)


def clusters(pairs, uids):
    """union-find over near-duplicate pairs -> cluster id per uid."""
    par = {u: u for u in uids}

    def f(u):
        while par[u] != u:
            par[u] = par[par[u]]
            u = par[u]
        return u

    for a_, b_ in zip(pairs.a, pairs.b):
        if a_ in par and b_ in par:
            par[f(a_)] = f(b_)
    return pd.Series({u: f(u) for u in uids})


# -------------------------------------------------- concept measurement with exposed parameters (same code as common)
def _patched(fn, subs):
    src = inspect.getsource(fn)
    for a_, b_ in subs:
        assert src.count(a_) >= 1, f"pattern not found in {fn.__name__}: {a_}"
        src = src.replace(a_, b_)
    ns = dict(vars(common))
    exec(src, ns)
    return ns[fn.__name__]


GEOM_P = _patched(common.mask_geometry, [("def mask_geometry(mask: np.ndarray) -> dict:", "def mask_geometry(mask, K=128, F=8):"),
                                         ("np.linspace(-np.pi, np.pi, 129)", "np.linspace(-np.pi, np.pi, K + 1)"),
                                         ("0, 127)", "0, K - 1)"), ("np.arange(128)", "np.arange(K)"),
                                         ("range(128)", "range(K)"), ("period=128", "period=K"),
                                         ("spec[8:]", "spec[F:]")])
INT_P = _patched(common.intensity_concepts, [("def intensity_concepts(img: np.ndarray, mask: np.ndarray) -> dict:",
                                              "def intensity_concepts(img, mask, BF=0.12):"),
                                             ("0.12 * np.sqrt", "BF * np.sqrt")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    W = cfg["work_root"]
    CR = W / "cbm_runs"
    out = W / "stats" / "round7"
    out.mkdir(parents=True, exist_ok=True)
    rep = ["ROUND 7 ANALYSES (supervisor review)", ""]
    man = pd.read_csv(roi_manifest_path(cfg))
    rowsA, rowsB, rowsBci, rowsC = [], [], [], []

    # lesion area in original pixels from the reference mask (C)
    area = {}
    for r in man[man.dataset.isin(DS4)].itertuples():
        mp = getattr(r, "mask_path", None)
        if isinstance(mp, str) and mp:
            try:
                area[r.uid] = float((read_mask(mp) > 0).sum())
            except Exception:
                pass
    area = pd.Series(area, dtype=float)
    print(f"mask areas: {len(area)} lesions", flush=True)

    pairs_f = W / "stats" / "round6" / "I_busi_near_duplicates.csv"
    pairs = pd.read_csv(pairs_f) if pairs_f.exists() else None

    curves = {}
    for bk, bname in s15.BACKBONES.items():
        cfgs = dict(s15.configs(bk))
        cfgs.update({k: (r.format(bk=bk), m) for k, (r, m) in s19.EXTRA.items()})
        R = {k: s17.load_full(CR / r, m) for k, (r, m) in cfgs.items()}
        R = {k: v for k, v in R.items() if v}
        if BB not in R:
            continue
        print(f"{bname}: {sorted(R)}", flush=True)
        models = [k for k in KEY if k in R]

        # ------------------------------------------------------------ A BUSI without near-duplicates
        if pairs is not None and "BUSI" in R[BB]:
            st = s19.Site("BUSI", {k: R[k]["BUSI"] for k in models if "BUSI" in R[k]}, 10)
            cl = clusters(pairs, st.uids)
            dup = cl.map(cl.value_counts()).values > 1
            keep1 = ~pd.Series(cl.values).duplicated().values
            sets = {"all images": np.ones(len(cl), bool), "one per cluster": keep1, "duplicates removed": ~dup}
            for k in st.L:
                for nm, m in sets.items():
                    y, s, sb = st.y[m], st.score(k)[m], st.score(BB)[m]
                    auc_b, d_b = img_boot(y, s, sb, a.boot)
                    rowsA.append(dict(backbone=bname, model=k, subset=nm, n=int(m.sum()), n_malignant=int(y.sum()),
                                      auc=round(s19.fauc(y, s), 3), auc_ci=s19.ci(auc_b),
                                      minus_bb=s19.ci(d_b) if k != BB else ""))

        sites = {h: s19.Site(h, {k: R[k][h] for k in models if h in R[k]}, a.boot) for h in DS4 if h in R[BB]}
        H = [h for h in DS4 if h in sites]

        # ------------------------------------------------------------ B decision curves
        for k in models:
            if not all(k in sites[h].L for h in H):
                continue
            nb = np.array([[net_benefit(sites[h].y, sig(sites[h].score(k)), pt) for pt in PT] for h in H])
            curves[(bname, k)] = nb.mean(0)
            for j, pt in enumerate(PT):
                rowsB.append(dict(backbone=bname, model=k, threshold=pt, net_benefit=round(float(nb[:, j].mean()), 4)))
        nball = np.array([[np.mean(sites[h].y) - (1 - np.mean(sites[h].y)) * pt / (1 - pt) for pt in PT] for h in H])
        curves[(bname, "Treat all")] = nball.mean(0)
        for k in models:
            if k == BB or not all(k in sites[h].L for h in H):
                continue
            r = dict(backbone=bname, model=k)
            P = {h: (sig(sites[h].score(k)), sig(sites[h].score(BB))) for h in H}
            for pt in PT_CI:
                d = np.mean([[net_benefit(sites[h].y[i], P[h][0][i], pt) - net_benefit(sites[h].y[i], P[h][1][i], pt)
                              for i in sites[h].idx] for h in H], 0)
                r[f"dNB_{int(pt * 100)}pct"] = s19.ci(d, 4)
            rowsBci.append(r)

        # ------------------------------------------------------------ C lesion size tertiles
        for k in (models if len(area) else []):
            if not all(k in sites[h].L for h in H):
                continue
            r = dict(backbone=bname, model=k)
            for t, nm in enumerate(("small", "medium", "large")):
                per, dif, ns = [], [], 0
                for h in H:
                    st = sites[h]
                    ar = area.reindex(st.uids).values
                    q = np.nanpercentile(ar, [100 / 3, 200 / 3])
                    m = (np.digitize(ar, q) == t) & ~np.isnan(ar)
                    ns += int(m.sum())
                    s, sb = st.score(k), st.score(BB)
                    per.append([s19.fauc(st.y[i][m[i]], s[i][m[i]]) for i in st.idx])
                    dif.append([s19.fauc(st.y[i][m[i]], s[i][m[i]]) - s19.fauc(st.y[i][m[i]], sb[i][m[i]]) for i in st.idx])
                r[f"{nm}_n"] = ns
                r[f"{nm}_auc"] = s19.ci(np.nanmean(per, 0))
                if k != BB:
                    r[f"{nm}_minus_bb"] = s19.ci(np.nanmean(dif, 0))
            rowsC.append(r)

    # ------------------------------------------------------------ B figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if curves:
        bks = list(dict.fromkeys(b for b, _ in curves))
        sty = {BB: ("#000000", "-"), HYB: ("#0072B2", "-"), "Sequential CBM": ("#D55E00", "--"),
               "Joint CBM p=0.5": ("#009E73", ":"), "Multitask black box": ("#CC79A7", "-."),
               "Black box with measured concepts": ("#E69F00", "--"), "Treat all": ("#999999", "-")}
        fig, axs = plt.subplots(1, len(bks), figsize=(3.4 * len(bks), 2.8), sharey=True, squeeze=False)
        for ax, bname in zip(axs[0], bks):
            for (b, k), v in curves.items():
                if b == bname:
                    c, ls = sty.get(k, ("#555555", "-"))
                    ax.plot(PT, v, color=c, ls=ls, lw=1.1, label=k)
            ax.axhline(0, color="#999999", lw=0.8, ls=":")
            ax.set_xlabel("Threshold probability", fontsize=8)
            ax.set_title(bname, fontsize=8)
            ax.set_xlim(0, 0.5)
            ax.set_ylim(-0.05, None)
            ax.tick_params(labelsize=7)
        axs[0][0].set_ylabel("Net benefit", fontsize=8)
        axs[0][-1].legend(fontsize=6, frameon=False)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig_decision_curves.{ext}", dpi=600, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------ D concept parameter sensitivity
    print("D: re-measuring concepts on MedSAM masks", flush=True)
    sam = pd.read_csv(W / "medsam" / "sam_geometry.csv")[["uid", "sam_mask_path"]]
    df = man[["uid", "dataset", "label", "roi_path"]].merge(sam, on="uid")
    df = df[df.sam_mask_path.notna() & (df.sam_mask_path.astype(str) != "")].reset_index(drop=True)
    GEO = [(64, 8), (128, 8), (256, 8), (128, 4), (128, 16)]
    BFS = [0.06, 0.12, 0.24]
    meas = []
    for i, r in enumerate(df.itertuples()):
        img = cv2.imread(r.roi_path, cv2.IMREAD_GRAYSCALE)
        msk = cv2.imread(r.sam_mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None or msk is None:
            continue
        if msk.shape != img.shape:
            msk = cv2.resize(msk, img.shape[::-1], interpolation=cv2.INTER_NEAREST)
        m = msk > 127 if msk.max() > 1 else msk > 0
        row = dict(uid=r.uid, dataset=r.dataset)
        mo = m.astype(np.uint8)
        for K, F in GEO:
            g = GEOM_P(mo, K=K, F=F)
            row[f"g_radial_cv|K{K}_f{F}"] = g["g_radial_cv"]
            row[f"g_spiculation|K{K}_f{F}"] = g["g_spiculation"]
        for bf in BFS:
            for c, v in INT_P(img, m, BF=bf).items():
                row[f"{c}|bf{bf}"] = v
        meas.append(row)
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(df)}", flush=True)
    M = pd.DataFrame(meas)
    M.to_csv(out / "D_concepts_by_setting.csv", index=False)
    default = {"g_radial_cv": "K128_f8", "g_spiculation": "K128_f8", **{c: "bf0.12" for c in INT_COLS}}
    rowsD = []
    for col in M.columns:
        if "|" not in col:
            continue
        c, setting = col.split("|")
        ref = M[f"{c}|{default[c]}"]
        ok = M[col].notna() & ref.notna()
        rowsD.append(dict(concept=c, setting=setting, default=setting == default[c],
                          spearman_vs_default=round(spearmanr(M.loc[ok, col], ref[ok])[0], 3)))
    # BI-RADS expected pairs on BrEaST, MedSAM masks
    try:
        meta = s14.load_table(ds_dir(cfg, "BrEaST"))
    except BaseException as e:
        print(f"BrEaST table not available ({e!r}), D2 skipped", flush=True)
        meta = pd.DataFrame({"uid": [], "case": []})
    meta["uid"] = "BrEaST/" + meta[s14.m01._find_col(meta, "case") or "case"].astype(str).str.strip()
    desc = [c for c in meta.columns if c != "uid" and not pd.api.types.is_numeric_dtype(meta[c])
            and not any(k in str(c).lower().replace(" ", "_") for k in s14.SKIP) and 2 <= meta[c].nunique() <= 60]
    NA = {"not applicable", "not available", "none"}
    auc_rows = []
    for dkey, ckey, concept, sign in s14.EXPECTED:
        cols_c = [c for c in M.columns if c.startswith(concept + "|")]
        if not cols_c:
            continue
        for col in [c for c in desc if dkey in str(c).lower()]:
            tk = s14.tokens(meta[col])
            if ckey == "NONCIRC":
                cats = sorted({t for ts in tk for t in ts if t not in NA | {"circumscribed", "no"}})
            else:
                cats = sorted({t for ts in tk for t in ts if re.search(ckey, t)})
            if not cats:
                continue
            ydf = pd.DataFrame({"uid": meta.uid, "y": tk.apply(lambda ts: any(t in cats for t in ts)).astype(int)})
            ydf = ydf[tk.apply(lambda ts: len(ts) > 0 and not set(ts) <= NA).values]
            if ydf.y.sum() < 10:
                continue
            mm = ydf.merge(M[["uid"] + cols_c], on="uid")
            r = dict(descriptor=col, category="non-circumscribed" if ckey == "NONCIRC" else "/".join(cats),
                     concept=concept, n_pos=int(mm.y.sum()))
            for cc in cols_c:
                r[cc.split("|")[1]] = round(s14.auc(mm.y.values, sign * mm[cc].values.astype(float)), 3)
            auc_rows.append(r)

    # ------------------------------------------------------------ report
    def block(title, rows):
        d = pd.DataFrame(rows)
        return [title, d.to_string(index=False) if len(d) else "(no data)", ""], d

    with pd.option_context("display.width", 260, "display.max_columns", 40, "display.max_colwidth", 60):
        for key, title, rows in (
                ("A_busi_dedup", "A  BUSI WITHOUT NEAR-DUPLICATES: AUC [95% image bootstrap CI] and difference to the black box", rowsA),
                ("B_decision_ci", "B  DECISION CURVES: difference in net benefit to the black box, pooled [95% CI]", rowsBci),
                ("C_lesion_size", "C  LESION SIZE TERTILES (within dataset): AUC and difference to the black box, pooled", rowsC),
                ("D_spearman", "D1 CONCEPT PARAMETERS: Spearman correlation with the default setting (all MedSAM masks)", rowsD),
                ("D_birads_auc", "D2 CONCEPT PARAMETERS: oriented AUC of the expected BI-RADS pairs on BrEaST (MedSAM masks)", auc_rows)):
            lines, d = block(title, rows)
            d.to_csv(out / f"{key}.csv", index=False)
            rep += lines
        B = pd.DataFrame(rowsB)
        B.to_csv(out / "B_decision_curves.csv", index=False)
        if len(B):
            sel = B[B.threshold.isin(PT_CI)].pivot_table(index=["backbone", "model"], columns="threshold", values="net_benefit")
            rep += ["B  NET BENEFIT at selected thresholds (pooled, no recalibration)", sel.round(4).to_string(), ""]
    txt = "\n".join(rep)
    (out / "report.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    print(f"\nsaved {out}")
