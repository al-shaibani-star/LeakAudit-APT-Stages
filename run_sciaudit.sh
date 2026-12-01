#!/usr/bin/env bash
# SciAuditX follow-up analyses (2026-11-30). Sequential to stay within memory; resumable; retries x3.
#   1 random-removal control, XGBoost, DAPT T/S (R in seed 0), 20 draws, seeds 0-4      -> out_rnd/xgb_s<seed>   (W02, W01)
#   2 pipelines with saved scores, DAPT T/S, seed 0                          -> out_score/full_s0     (W01)
#   3 XGBoost with saved scores on the other datasets, seeds 0-4             -> out_score/xgb_s<seed> (W01)
#   4 threshold sensitivity, XGBoost A1b at tau 0.28 and 0.36, seeds 0-2     -> out_tau/t<tau>_s<seed> (W07)
#   5 random-removal control, SMOTE ensemble, DAPT T/S, 10 draws, seed 0     -> out_rnd/ens_s0        (W02)
cd "$(dirname "$0")"
export LOKY_MAX_CPU_COUNT=8 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
LOG=out_sciaudit_progress.log

run() {  # name, then e3_protocols arguments
  local name=$1; shift
  for try in 1 2 3; do
    python -u e3_protocols.py "$@" >> "out_sciaudit_${name}.log" 2>&1
    rc=$?
    echo "$name TRY $try EXIT $rc $(date +%H:%M)" >> $LOG
    [ $rc -eq 0 ] && return 0
  done
}

run rnd_xgb_s0 --datasets dapt --protocols RTS --models xgb --features A0,A1b --rnd-draws 20 --seed 0 --out out_rnd/xgb_s0
for s in 1 2 3 4; do
  run rnd_xgb_s$s --datasets dapt --protocols TS --models xgb --features A0,A1b --rnd-draws 20 --seed $s --out out_rnd/xgb_s$s
done
run full_s0 --datasets dapt --protocols TS --models ens_smote,hcapt --features A0,A1b --seed 0 --out out_score/full_s0
for s in 0 1 2 3 4; do
  run score_xgb_s$s --datasets ton,unsw,cic --protocols TS --models xgb --features A0,A1b --seed $s --out out_score/xgb_s$s
done
for tau in 0.28 0.36; do
  for s in 0 1 2; do
    run tau${tau}_s$s --models xgb --features A1b --tau-n $tau --seed $s --out out_tau/t${tau}_s$s
  done
done
run rnd_ens_s0 --datasets dapt --protocols TS --models ens_smote --features A0,A1b --rnd-draws 10 --seed 0 --out out_rnd/ens_s0
echo "SCIAUDIT DONE $(date +%H:%M)" >> $LOG
