#!/usr/bin/env bash
# Seeds 1-4 for the main E3/E4 cells (Section 3.6). Resumable: rerun to continue.
# Stage 1: XGBoost, A0 and A1 (binary audit), four datasets  (~40 min per seed)
# Stage 2: SMOTE ensemble and HCAPT-Detect, A0 and A1, DAPT 2020  (~3 h per seed)
cd "$(dirname "$0")"
export LOKY_MAX_CPU_COUNT=8 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
for s in 1 2 3 4; do
  python -u e3_protocols.py --datasets dapt,ton,unsw,cic --models xgb --features A0,A1b \
    --seed $s --out out_seeds/xgb_s$s > out_seeds/xgb_s$s.log 2>&1
  echo "XGB SEED $s EXIT $?" >> out_seeds/progress.log
done
for s in 1 2 3 4; do
  python -u e3_protocols.py --datasets dapt --models ens_smote,hcapt --features A0,A1b \
    --seed $s --out out_seeds/full_s$s > out_seeds/full_s$s.log 2>&1
  echo "FULL SEED $s EXIT $?" >> out_seeds/progress.log
done
echo "ALL SEEDS DONE" >> out_seeds/progress.log
