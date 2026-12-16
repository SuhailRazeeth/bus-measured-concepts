"""GPU time of all training runs (comment m13, CPU, seconds). Sums the per-epoch wall time that 08_train_cbm.py
records in every run.json (training plus internal validation of each epoch). Test prediction, MedSAM segmentation
and feature extraction are not logged and are reported separately as small additions.

Output: <work_root>/stats/gpu_hours.txt
Usage:  python 24_gpu_hours.py
"""
import json

import pandas as pd

from common import load_cfg

cfg = load_cfg()
CR = cfg["work_root"] / "cbm_runs"
rows = []
for f in CR.glob("*/*/run.json"):
    try:
        m = json.load(open(f))
    except Exception:
        continue
    log = m.get("log", [])
    rows.append(dict(experiment=f.parent.parent.name, run=f.parent.name, epochs=len(log),
                     hours=sum(e.get("sec", 0) for e in log) / 3600))
T = pd.DataFrame(rows)
if T.empty:
    raise SystemExit(f"no run.json found under {CR}")
by = T.groupby("experiment").agg(runs=("run", "size"), epochs=("epochs", "sum"), gpu_hours=("hours", "sum")).sort_values("gpu_hours", ascending=False)
rep = [f"GPU TIME OF ALL TRAINING RUNS (from run.json logs under {CR})", "",
       by.round(1).to_string(), "",
       f"Total: {len(T)} training runs, {T.epochs.sum()} epochs, {T.hours.sum():.1f} GPU hours",
       f"Mean per run: {T.hours.mean() * 60:.1f} minutes, median epochs per run: {T.epochs.median():.0f}"]
out = cfg["work_root"] / "stats" / "gpu_hours.txt"
out.parent.mkdir(parents=True, exist_ok=True)
open(out, "w").write("\n".join(rep))
print("\n".join(rep))
print("saved", out)
