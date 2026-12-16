"""Round 8 (comment B2, CPU, about 10-20 min). Residual-penalty sweep of the hybrid CBM, beta = 0.01 to 3.
Reads finished run folders of 08 (run_tier1b.sh for beta = 0.1 and 1.0, run_tier4_beta.sh for 0.01, 0.03, 0.3, 3.0);
trains nothing. Every interval is a 95% interval, "pooled" = equal-weight mean over BUS-BRA, BUS-UCLM, BUSB, BrEaST,
and every bootstrap resamples patients (shared draws, so comparisons are paired).

For each encoder and beta:
  A  internal validation AUC (mean best_val_auc over seeds and held-out datasets, training data only), i.e. the
     selection rule of the paper applied to the wider grid
  B  pooled AUC, difference to the black box (patient bootstrap and Hartung-Knapp random effects, as in Table V)
  C  concept share of the seed ensemble: covariance share kappa = Cov(z_c, z) / Var(z) and variance share
     rho = Var(z_c) / [Var(z_c) + Var(z_r)], and the AUC of the concept part and of the residual on their own
  D  leakage and correction: AUC change when the predicted concepts are replaced by the MedSAM targets ('t_')
     and by the radiologist measurements ('gt_')

Output: <work_root>/stats/round8/{report.txt, beta_sweep.csv, fig_beta_sweep.pdf/.png}
Usage:  python 23_beta_sweep.py [--boot 2000]
"""
import argparse
import importlib
import warnings

import numpy as np
import pandas as pd

from common import load_cfg

warnings.filterwarnings("ignore")
s15 = importlib.import_module("15_stats")
s17 = importlib.import_module("17_revision2")
s19 = importlib.import_module("19_revision3")
DS4 = s19.DS4
BB = s19.BB
BETAS = [(0.01, "_rp001"), (0.03, "_rp003"), (0.1, "_rp01"), (0.3, "_rp03"), (1.0, "_rp1"), (3.0, "_rp3")]


def name(beta):
    return f"Hybrid beta={beta:g}"


def shares(st, k):
    """seed-ensemble concept part and logit of model k on one site."""
    ZC, Z = [], []
    for p, m in st.runs[k]:
        nm, cc = s17.concept_cols(m)
        w = np.ravel(m["diag_w"])[: len(nm)]
        ZC.append(p[cc].values.astype(float) @ w + np.ravel(m["diag_b"])[0])
        Z.append(p.logit.values.astype(float))
    return np.column_stack(ZC).mean(1), np.column_stack(Z).mean(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    CR = cfg["work_root"] / "cbm_runs"
    out = cfg["work_root"] / "stats" / "round8"
    out.mkdir(parents=True, exist_ok=True)
    rows = []

    for bk, bname in s15.BACKBONES.items():
        cfgs = {BB: (f"{bk}_medsam_u12", "bb")}
        cfgs.update({name(b): (f"{bk}_medsam_noexp_ic_u12{suf}", "hyb") for b, suf in BETAS})
        R = {k: s17.load_full(CR / r, m) for k, (r, m) in cfgs.items()}
        R = {k: v for k, v in R.items() if v}
        if BB not in R:
            continue
        print(f"{bname}: {sorted(R)}", flush=True)
        sites = {}
        for h in DS4:
            have = {k: v[h] for k, v in R.items() if h in v}
            if BB in have:
                sites[h] = s19.Site(h, have, a.boot)
        H = list(sites)
        bb_boot = {h: sites[h].boot(sites[h].score(BB)) for h in H}

        for b, _ in BETAS:
            k = name(b)
            if k not in R or not all(k in sites[h].L for h in H):
                continue
            r = dict(backbone=bname, beta=b, seeds=min(len(sites[h].runs[k]) for h in H))
            # A internal validation, held-out datasets DS4 only, so every beta is compared on the same runs
            r["internal_val_auc"] = float(np.nanmean([m.get("best_val_auc", np.nan) for h in H for _, m in R[k][h]]))
            # B accuracy and difference to the black box
            ab = np.column_stack([sites[h].boot(sites[h].score(k)) for h in H])
            est = np.array([s19.fauc(sites[h].y, sites[h].score(k)) - s19.fauc(sites[h].y, sites[h].score(BB)) for h in H])
            d = ab - np.column_stack([bb_boot[h] for h in H])
            r["pooled_auc"] = float(np.mean([s19.fauc(sites[h].y, sites[h].score(k)) for h in H]))
            r["pooled_auc_ci"] = s19.ci(ab.mean(1))
            r["minus_bb_patient_boot"] = s19.ci(d.mean(1))
            re = s19.random_effects(est, np.nanvar(d, 0))
            if re:
                r["minus_bb_hksj"] = f"{re['mu']:+.3f} [{re['hk_lo']:+.3f}, {re['hk_hi']:+.3f}]"
                r["hksj_lower"] = re["hk_lo"]
                r["NI_0.02"] = bool(re["hk_lo"] > -0.02)
            # C concept share and part AUCs
            kap, rho, ac, ar = [], [], [], []
            for h in H:
                st = sites[h]
                zc, z = shares(st, k)
                zr = z - zc
                kb, rb = [], []
                for i in st.idx[:1000]:
                    kb.append(np.cov(zc[i], z[i])[0, 1] / np.var(z[i], ddof=1))
                    rb.append(np.var(zc[i]) / (np.var(zc[i]) + np.var(zr[i])))
                kap.append(kb), rho.append(rb)
                ac.append(s19.fauc(st.y, zc)), ar.append(s19.fauc(st.y, zr))
            r["kappa"] = s19.ci(np.mean(kap, 0)).replace("+", "")
            r["rho"] = s19.ci(np.mean(rho, 0)).replace("+", "")
            r["kappa_point"] = float(np.mean([np.mean(x) for x in kap]))
            r["auc_concept_part"] = float(np.mean(ac))
            r["auc_residual_part"] = float(np.mean(ar))
            # D replacement by MedSAM targets (leakage) and by radiologist values (correction)
            for src, lab in (("t_", "medsam_replacement"), ("gt_", "radiologist_correction")):
                dd = np.column_stack([s19.boot_nan(sites[h], sites[h].score(k, src)) - sites[h].boot(sites[h].score(k)) for h in H])
                r[lab] = s19.ci(dd.mean(1))
            rows.append(r)
            print(f"  beta {b:g}: AUC {r['pooled_auc']:.3f}, minus BB {r.get('minus_bb_hksj', '?')}, kappa {r['kappa']}", flush=True)

    T = pd.DataFrame(rows)
    T.to_csv(out / "beta_sweep.csv", index=False)
    rep = ["ROUND 8: RESIDUAL-PENALTY SWEEP OF THE HYBRID CBM (comment B2)", ""]
    if len(T):
        best = T.loc[T.groupby("backbone").internal_val_auc.idxmax(), ["backbone", "beta"]]
        cols = ["backbone", "beta", "seeds", "internal_val_auc", "pooled_auc", "minus_bb_hksj", "NI_0.02", "kappa", "rho",
                "auc_concept_part", "auc_residual_part", "medsam_replacement", "radiologist_correction"]
        with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 30):
            rep += [T[[c for c in cols if c in T]].round(3).to_string(index=False), "",
                    "Penalty selected on internal validation:", best.to_string(index=False), ""]
        # figure: accuracy and concept share against beta
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        col = {"DINOv2": ("#E69F00", "o"), "BiomedCLIP": ("#0072B2", "s")}
        fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.7))
        for bname, g in T.groupby("backbone"):
            g = g.sort_values("beta")
            c, mk = col.get(bname, ("#555555", "o"))
            mu = g.minus_bb_hksj.str.extract(r"([+-]\d\.\d+) \[([+-]\d\.\d+), ([+-]\d\.\d+)\]").astype(float)
            axs[0].errorbar(g.beta, mu[0], yerr=[mu[0] - mu[1], mu[2] - mu[0]], color=c, marker=mk, ms=4, lw=1.1, capsize=2, label=bname)
            axs[1].plot(g.beta, g.kappa_point, color=c, marker=mk, ms=4, lw=1.1, label=bname)
        axs[0].axhline(0, color="#999999", lw=0.8, ls=":")
        axs[0].axhline(-0.02, color="#999999", lw=0.8, ls="--")
        axs[0].set_ylabel("AUC difference to black box", fontsize=8)
        axs[1].set_ylabel("Concept share κ", fontsize=8)
        axs[1].set_ylim(0, 1)
        for ax in axs:
            ax.set_xscale("log")
            ax.set_xlabel("Residual penalty β", fontsize=8)
            ax.tick_params(labelsize=7)
        axs[1].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig_beta_sweep.{ext}", dpi=600, bbox_inches="tight")
        plt.close(fig)
    open(out / "report.txt", "w", encoding="utf-8").write("\n".join(rep))
    print("\n".join(rep))
    print("saved", out)
