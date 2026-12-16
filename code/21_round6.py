"""Round 6 (supervisor review, CPU, about 15 min). Reads finished run folders of 08; trains nothing.

A  Primary non-inferiority with a 97.5% Hartung and Knapp interval (two encoders tested, comment B6).
B  Specificity at 95% and 98% sensitivity with patient bootstrap CIs and the difference to the black box (B9).
C  Leakage as information: out-of-fold log-loss of a logistic regression on the MedSAM targets alone and with the
   predicted concepts added (nats per lesion), and the same refit with the radiologist measurements as the
   reference instead of the MedSAM targets, which removes denoising of MedSAM errors (B7).
D  Partial correction: only the k = 1, 2, 3 concepts with the largest absolute contribution |w_j c_j| of each case are
   replaced by radiologist measurements, named against shuffled hybrid (B8).
E  Concept fidelity: R^2 of the predicted concepts (seed ensemble) against the MedSAM targets and the radiologist
   measurements of the held-out lesions, for every model family (B5).
F  Descriptor validation by the lower 95% limit of the malignancy adjusted AUC (reads stats/round5) and the number of
   lesions per descriptor (B5).
G  Fig. 3 with the sequential CBM (Spearman correlation with the radiologist measurements per concept and dataset) (A24).
H  Fig. 6 from the seed ensemble of the BiomedCLIP hybrid on the same six BUS-BRA cases (minor 8).
I  BUSI near-duplicates: images whose 64-bit difference hash differs in at most 4 bits (B3).

Output: <work_root>/stats/round6/{report.txt, *.csv, fig3_faithfulness_seq.pdf/.png, fig6_hybrid_cases_ensemble.pdf/.png}
Usage:  python 21_round6.py [--boot 2000]
"""
import argparse
import importlib
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t as tdist

from common import load_cfg, roi_manifest_path

warnings.filterwarnings("ignore")
s15 = importlib.import_module("15_stats")
s17 = importlib.import_module("17_revision2")
s19 = importlib.import_module("19_revision3")
DS4 = s19.DS4
BB, HYB = s19.BB, s19.HYB
FAMILIES = ["Joint CBM p=0.5", "Joint CBM p=0", "Sequential CBM", "Independent CBM", HYB, "Hybrid CBM, penalty 1.0",
            "Shuffled-concept CBM", "Shuffled-concept hybrid", "Multitask black box"]
CORR = ["Joint CBM p=0.5", "Sequential CBM", HYB, "Shuffled-concept hybrid"]


def sig(z):
    return 1 / (1 + np.exp(-z))


def logloss(y, s):
    p = np.clip(sig(s), 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def ens(runs, uids, prefix=None):
    """seed ensemble of the predicted concepts (prefix None) or of a reference column set ('t_' or 'gt_')."""
    names, cc = s17.concept_cols(runs[0][1])
    if prefix:
        return names, runs[0][0].loc[uids, [f"{prefix}{n}" for n in names]].values.astype(float)
    return names, np.mean([p.loc[uids, cc].values.astype(float) for p, _ in runs], 0)


def partial(runs, k):
    """seed ensemble logit with the k most influential concepts of each case replaced by radiologist values."""
    zs = []
    for p, meta in runs:
        names, cc = s17.concept_cols(meta)
        w = np.ravel(meta["diag_w"])[: len(names)]
        C = p[cc].values.astype(float)
        T = p[[f"gt_{n}" for n in names]].values.astype(float)
        T = np.where(np.isnan(T), C, T)
        top = np.argsort(-np.abs(C * w), 1)[:, :k]
        M = np.zeros_like(C, bool)
        np.put_along_axis(M, top, True, 1)
        zs.append(p.logit.values.astype(float) + (np.where(M, T, C) - C) @ w)
    return np.mean(zs, 0)


def dhash(path, n=8):
    from PIL import Image
    im = Image.open(path).convert("L").resize((n + 1, n))
    a = np.asarray(im, dtype=np.int16)
    return np.packbits((a[:, 1:] > a[:, :-1]).ravel())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    W = cfg["work_root"]
    CR = W / "cbm_runs"
    out = W / "stats" / "round6"
    out.mkdir(parents=True, exist_ok=True)
    rows = {k: [] for k in "ABCDE"}
    faith, cases = [], None
    rep = ["ROUND 6 ANALYSES (supervisor review)", ""]

    for bk, bname in s15.BACKBONES.items():
        cfgs = dict(s15.configs(bk))
        cfgs.update({k: (r.format(bk=bk), m) for k, (r, m) in s19.EXTRA.items()})
        R = {k: s17.load_full(CR / r, m) for k, (r, m) in cfgs.items()}
        R = {k: v for k, v in R.items() if v}
        if BB not in R:
            continue
        print(f"{bname}: {sorted(R)}", flush=True)
        sites = {h: s19.Site(h, {k: v[h] for k, v in R.items() if h in v}, a.boot) for h in DS4 if h in R[BB]}
        H = [h for h in DS4 if h in sites]

        # ------------------------------------------------------------ A 97.5% interval of the primary estimate
        for k in R:
            if k == BB or not all(k in sites[h].L for h in H):
                continue
            d = np.column_stack([sites[h].boot(sites[h].score(k)) - sites[h].boot(sites[h].score(BB)) for h in H])
            est = np.array([s19.fauc(sites[h].y, sites[h].score(k)) - s19.fauc(sites[h].y, sites[h].score(BB)) for h in H])
            re = s19.random_effects(est, np.nanvar(d, 0))
            if not re:
                continue
            se = (re["mu"] - re["hk_lo"]) / tdist.ppf(0.975, len(H) - 1)
            q = tdist.ppf(0.9875, len(H) - 1)
            rows["A"].append(dict(backbone=bname, model=k, delta_re=round(re["mu"], 4), ci95=f"[{re['hk_lo']:+.3f}, {re['hk_hi']:+.3f}]",
                                  ci975=f"[{re['mu'] - q * se:+.3f}, {re['mu'] + q * se:+.3f}]", lower975=round(re["mu"] - q * se, 4),
                                  NI_002_at_975=bool(re["mu"] - q * se > -0.02)))

        # ------------------------------------------------------------ B specificity at high sensitivity
        for k in R:
            if not all(k in sites[h].L for h in H):
                continue
            r = dict(backbone=bname, model=k)
            for sens in (0.95, 0.98):
                per, dif = [], []
                for h in H:
                    st = sites[h]
                    s, sb = st.score(k), st.score(BB)
                    v = [(s19.spec_at(st.y[i], s[i], sens), s19.spec_at(st.y[i], sb[i], sens)) for i in st.idx[:500]]
                    per.append([x for x, _ in v])
                    dif.append([x - y for x, y in v])
                r[f"spec{int(sens * 100)}"] = s19.ci(np.mean(per, 0))
                r[f"spec{int(sens * 100)}_minus_bb"] = s19.ci(np.mean(dif, 0))
            rows["B"].append(r)

        # ------------------------------------------------------------ C log-loss leakage, MedSAM and radiologist reference
        for k in FAMILIES[:-1]:
            if not all(k in sites[h].runs for h in H):
                continue
            acc = {}
            for h in H:
                st = sites[h]
                _, C = ens(st.runs[k], st.uids)
                for ref in ("t_", "gt_"):
                    _, T = ens(st.runs[k], st.uids, ref)
                    ok = ~np.isnan(T).any(1)
                    m0 = s19.oof_scores(np.where(ok[:, None], T, np.nan), st.y, st.pid)
                    m1 = s19.oof_scores(np.where(ok[:, None], np.column_stack([C, T]), np.nan), st.y, st.pid)
                    both = ~np.isnan(m0) & ~np.isnan(m1)
                    l0, l1 = logloss(st.y, m0), logloss(st.y, m1)
                    dl = [np.mean(l0[i][both[i]] - l1[i][both[i]]) for i in st.idx]
                    da = [s19.fauc(st.y[i][both[i]], m1[i][both[i]]) - s19.fauc(st.y[i][both[i]], m0[i][both[i]]) for i in st.idx]
                    acc.setdefault(ref, {"dl": [], "da": []})
                    acc[ref]["dl"].append(dl)
                    acc[ref]["da"].append(da)
            for ref, v in acc.items():
                rows["C"].append(dict(backbone=bname, model=k, reference="MedSAM" if ref == "t_" else "radiologist",
                                      logloss_gain_nats=s19.ci(np.mean(v["dl"], 0), 4), auc_gain=s19.ci(np.mean(v["da"], 0))))

        # ------------------------------------------------------------ D partial correction
        for k in CORR:
            if not all(k in sites[h].runs for h in H):
                continue
            r = dict(backbone=bname, model=k)
            for kk in (1, 2, 3, 11):
                d = np.mean([sites[h].boot(partial(sites[h].runs[k], kk)) - sites[h].boot(sites[h].score(k)) for h in H], 0)
                r[f"k{kk}"] = s19.ci(d)
            rows["D"].append(r)

        # ------------------------------------------------------------ E concept fidelity
        for k in FAMILIES:
            if not all(k in sites[h].runs for h in H):
                continue
            r = dict(backbone=bname, model=k)
            for ref in ("t_", "gt_"):
                vals = []
                for h in H:
                    st = sites[h]
                    _, C = ens(st.runs[k], st.uids)
                    _, T = ens(st.runs[k], st.uids, ref)
                    for j in range(C.shape[1]):
                        ok = ~np.isnan(T[:, j])
                        if ok.sum() > 10:
                            vals.append(1 - np.sum((T[ok, j] - C[ok, j]) ** 2) / np.sum((T[ok, j] - T[ok, j].mean()) ** 2))
                r["R2_vs_" + ("MedSAM" if ref == "t_" else "radiologist")] = round(float(np.mean(vals)), 3)
            rows["E"].append(r)

        # ------------------------------------------------------------ G faithfulness of the sequential CBM
        k = "Sequential CBM"
        for h in H:
            if k in sites[h].runs:
                names, C = ens(sites[h].runs[k], sites[h].uids)
                _, G = ens(sites[h].runs[k], sites[h].uids, "gt_")
                for j, n in enumerate(names):
                    ok = ~np.isnan(G[:, j])
                    faith.append(dict(backbone=bname, heldout=h, concept=n, rho=spearmanr(C[ok, j], G[ok, j])[0] if ok.sum() > 10 else np.nan))

        # ------------------------------------------------------------ H ensemble case explanations (BiomedCLIP hybrid, BUS-BRA)
        if bk == "biomedclip" and "BUS-BRA" in R.get(HYB, {}):
            runs = R[HYB]["BUS-BRA"]
            names, cc = s17.concept_cols(runs[0][1])
            u = runs[0][0].index
            contrib = np.mean([p.loc[u, cc].values.astype(float) * np.ravel(m["diag_w"])[: len(names)] for p, m in runs], 0)
            zc = np.mean([p.loc[u, cc].values.astype(float) @ np.ravel(m["diag_w"])[: len(names)] + np.ravel(m.get("diag_b", [0]))[0]
                          for p, m in runs], 0)
            z = np.mean([p.loc[u].logit.values.astype(float) for p, _ in runs], 0)
            cases = pd.DataFrame(contrib, index=u, columns=names).assign(concept_part=zc, residual=z - zc, logit=z,
                                                                       label=runs[0][0].loc[u].label.values)

    # ------------------------------------------------------------ F validation by lower confidence limit
    fv = W / "stats" / "round5" / "descriptor_adjusted.csv"
    if fv.exists():
        D = pd.read_csv(fv)
        D = D[D.source == "Sequential CBM"].copy()
        D["lower_adj"] = D.adj_label_bb_ci.str.extract(r"\[([-\d.]+),").astype(float)
        P = D.pivot_table(index=["descriptor", "concept", "n_pos"], columns="backbone", values=["adj_label_bb", "lower_adj"])
        P.columns = [f"{a}_{b}" for a, b in P.columns]
        P["valid_lower_ci"] = (P.filter(like="lower_adj") > 0.5).all(1)
        P["valid_055"] = (P.filter(like="adj_label_bb_") >= 0.55).all(1)
        P.reset_index().to_csv(out / "F_validation.csv", index=False)
        rep += ["F  DESCRIPTOR VALIDATION: adjusted AUC, lower 95% limit, number of lesions with the descriptor",
                P.round(3).to_string(), ""]

    # ------------------------------------------------------------ G figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f13 = importlib.import_module("13_figures")
    if faith:
        F = pd.DataFrame(faith)
        F.to_csv(out / "G_faithfulness_seq.csv", index=False)
        bks = list(dict.fromkeys(F.backbone))
        fig, axs = plt.subplots(1, len(bks), figsize=(3.6 * len(bks), 3.4), sharey=True, squeeze=False)
        for ax, bname in zip(axs[0], bks):
            M = F[F.backbone == bname].pivot(index="concept", columns="heldout", values="rho")
            M = M[[h for h in DS4 if h in M.columns]]
            im = ax.imshow(M.values, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
            ax.set_xticks(range(M.shape[1]), M.columns, rotation=30, fontsize=7)
            ax.set_yticks(range(M.shape[0]), [f13.NICE.get(c, c) for c in M.index], fontsize=7)
            for (i, j), v in np.ndenumerate(M.values):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6)
            ax.set_title(f"Sequential CBM, {bname}", fontsize=8)
            ax.grid(False)
        fig.colorbar(im, ax=axs[0].tolist(), shrink=0.8, label="Spearman correlation")
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig3_faithfulness_seq.{ext}", dpi=600, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------ H figure (same six cases as Fig. 6)
    f11 = W / "figures" / "fig11_hybrid_cases.csv"
    if cases is not None and f11.exists():
        uids = pd.read_csv(f11).uid.tolist()
        man = pd.read_csv(roi_manifest_path(cfg)).set_index("uid")
        cc = cases.loc[[u for u in uids if u in cases.index]]
        mz, mr = cases.concept_part.mean(), cases.residual.mean()
        names = [c for c in cases.columns if c.startswith(("g_", "i_"))]
        lim = float(np.abs(cc[names + ["residual"]].values).max()) * 1.1
        fig, axs = plt.subplots(len(cc), 2, figsize=(6.6, 1.55 * len(cc)), gridspec_kw={"width_ratios": [1, 2.6]})
        import cv2
        for row, (u, r) in zip(np.atleast_2d(axs), cc.iterrows()):
            img = cv2.imread(str(man.loc[u, "roi_path"]), cv2.IMREAD_GRAYSCALE) if u in man.index else None
            if img is not None:
                row[0].imshow(img, cmap="gray")
            row[0].set_axis_off()
            p = sig(r.logit)
            row[0].set_title(f"{'malignant' if r.label == 1 else 'benign'}, P(malignant) = {p:.2f}", fontsize=7, loc="left")
            v = np.r_[r[names].values.astype(float), r.residual]
            yy = np.arange(len(v))[::-1]
            row[1].barh(yy, v, color=[f13.POS if x > 0 else f13.NEG for x in v[:-1]] + ["#9a9995"], height=0.7)
            row[1].axvline(0, color="#52514e", lw=0.8)
            row[1].set_xlim(-lim, lim)
            row[1].set_yticks(yy, [f13.NICE.get(n, n) for n in names] + ["image residual"], fontsize=6)
            cs = abs(r.concept_part - mz) / (abs(r.concept_part - mz) + abs(r.residual - mr) + 1e-9)
            row[1].set_title(f"concepts {r.concept_part:+.2f}, residual {r.residual:+.2f} (concept share {cs * 100:.0f}%)",
                             fontsize=7, loc="right")
            row[1].grid(axis="y", visible=False)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig6_hybrid_cases_ensemble.{ext}", dpi=600, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------ I BUSI near-duplicates
    man = pd.read_csv(roi_manifest_path(cfg))
    bu = man[man.dataset == "BUSI"]
    path_col = "image_path" if "image_path" in bu else "roi_path"
    hs = np.array([dhash(p) for p in bu[path_col]])
    bits = np.unpackbits(hs[:, None, :] ^ hs[None, :, :], axis=2).sum(2)
    iu = np.triu_indices(len(hs), 1)
    close = bits[iu] <= 4
    pairs = pd.DataFrame({"a": bu.uid.values[iu[0]][close], "b": bu.uid.values[iu[1]][close], "hamming": bits[iu][close],
                          "label_a": bu.label.values[iu[0]][close], "label_b": bu.label.values[iu[1]][close]})
    pairs.to_csv(out / "I_busi_near_duplicates.csv", index=False)
    involved = len(set(pairs.a) | set(pairs.b))

    names = {"A": "A  PRIMARY ESTIMATE WITH 97.5% HARTUNG AND KNAPP INTERVAL (two encoders)",
             "B": "B  SPECIFICITY AT 95% AND 98% SENSITIVITY, pooled [95% CI], and difference to the black box",
             "C": "C  LEAKAGE AS INFORMATION: out-of-fold log-loss gain (nats per lesion) and AUC gain of adding the predicted concepts",
             "D": "D  PARTIAL CORRECTION: AUC change when the k most influential concepts are replaced by radiologist values",
             "E": "E  CONCEPT FIDELITY: mean R^2 over concepts and datasets"}
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
        for key, title in names.items():
            df = pd.DataFrame(rows[key])
            df.to_csv(out / f"{key}.csv", index=False)
            rep += [title, df.to_string(index=False) if len(df) else "(no data)", ""]
    rep += ["I  BUSI NEAR-DUPLICATES (difference hash, Hamming distance <= 4)",
            f"   {len(bu)} BUSI images, {len(pairs)} near-duplicate pairs, {involved} images involved, "
            f"{int((pairs.label_a != pairs.label_b).sum())} pairs with different labels", ""]
    txt = "\n".join(rep)
    (out / "report.txt").write_text(txt + "\n", encoding="utf-8")
    print(txt)
    print(f"\nsaved {out}")
