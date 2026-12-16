#!/bin/bash
# Tier 4 (comment B2): residual-penalty sweep of the hybrid CBM. beta = 0.1 and 1.0 already exist (run_tier1b.sh),
# so four new values are trained: 0.01, 0.03, 0.3 and 3.0.
# 4 penalties x 2 encoders x 4 held-out datasets x 3 seeds = 96 training runs (the same size as run_tier3.sh).
# Only the four datasets with masks and patient identifiers are held out (BUSI is still used for training).
# Finished runs are skipped by 08, so the script can be restarted after a crash.
# Usage (from the pilot folder):  mkdir -p logs && nohup bash run_tier4_beta.sh > logs/tier4.log 2>&1 &
C="python -u 08_train_cbm.py --geom medsam --no_expert --intensity --unfreeze 12 --modes hyb --heldout BUS-BRA BUS-UCLM BUSB BrEaST"
bash run_retry.sh \
  "$C --backbone biomedclip --res_pen 0.01 --suffix _rp001" \
  "$C --backbone biomedclip --res_pen 3.0 --suffix _rp3" \
  "$C --backbone dinov2_b --res_pen 0.01 --suffix _rp001" \
  "$C --backbone dinov2_b --res_pen 3.0 --suffix _rp3" \
  "$C --backbone biomedclip --res_pen 0.03 --suffix _rp003" \
  "$C --backbone biomedclip --res_pen 0.3 --suffix _rp03" \
  "$C --backbone dinov2_b --res_pen 0.03 --suffix _rp003" \
  "$C --backbone dinov2_b --res_pen 0.3 --suffix _rp03"
echo "[$(date '+%F %T')] training done, analysing"
python -u 23_beta_sweep.py
W=$(python -c "from common import load_cfg; print(load_cfg()['work_root'])")
echo "[$(date '+%F %T')] TIER4 ALL DONE. Results in $W/stats/round8/"
