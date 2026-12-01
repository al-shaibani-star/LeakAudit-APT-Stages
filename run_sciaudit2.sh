#!/usr/bin/env bash
# Rerun the score runs that failed on a ragged CSV (fixed in append()); starts once run_sciaudit.sh is done.
cd "$(dirname "$0")"
export LOKY_MAX_CPU_COUNT=8 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
LOG=out_sciaudit_progress.log
until grep -q "SCIAUDIT DONE" $LOG; do sleep 60; done
for s in 0 1 2 3 4; do
  for try in 1 2 3; do
    python -u e3_protocols.py --datasets ton,unsw,cic --protocols TS --models xgb --features A0,A1b --seed $s --out out_score/xgb_s$s >> out_sciaudit_score_xgb_s$s.log 2>&1
    rc=$?; echo "score2_xgb_s$s TRY $try EXIT $rc $(date +%H:%M)" >> $LOG; [ $rc -eq 0 ] && break
  done
done
echo "SCIAUDIT2 DONE $(date +%H:%M)" >> $LOG
