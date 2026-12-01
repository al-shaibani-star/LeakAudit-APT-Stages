#!/usr/bin/env bash
# 2 x 2 ablation of HCAPT-Detect (GAN top-up x Zero-Trust step), DAPT 2020, protocols R, T, S,
# A0 and A1 (binary audit), seeds 0-4. ~2 h per seed. Resumable: rerun to continue.
cd "$(dirname "$0")"
export LOKY_MAX_CPU_COUNT=8 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
mkdir -p out_abl
for s in 0 1 2 3 4; do
  python -u e3_protocols.py --datasets dapt --models abl --features A0,A1b --protocols RTS \
    --seed $s --out out_abl/abl_s$s > out_abl/abl_s$s.log 2>&1
  echo "ABL SEED $s EXIT $? $(date +%H:%M)" >> out_abl/progress.log
done
echo "ABLATION DONE" >> out_abl/progress.log
