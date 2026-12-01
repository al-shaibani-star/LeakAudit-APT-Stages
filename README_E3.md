# E3 / E4: Deployment-aware protocols and the audited 2 x 2 design

Script: `e3_protocols.py` (Sections 3.4, 3.5, 5.3 and 5.4 of the follow-up paper).
Figure: `e3_figures.py` writes `out_e3_mild/fig4_audit_rules.png` (Fig. 4).

## Feature sets: code name vs paper name

| Code | Paper | Rule (audit on each training fold, tau_N = 0.34) |
| --- | --- | --- |
| `A0` | A0 | published features, identifiers removed |
| `A1b` | **A1** (main) | drop a feature if the binary attack-vs-normal audit flags it |
| `A1m` | A1-maj | drop it only if a strict majority of the per-class audits flag it |
| `A1` | A1-union | drop it if any per-class audit flags it (first design; fails with many classes) |

Classes with fewer than 100 training flows do not vote. The union rule is still available as `--features A1`.

## Runs (2026-11-28, seed 0)

```powershell
$env:LOKY_MAX_CPU_COUNT=8; $env:OPENBLAS_NUM_THREADS=4; $env:OMP_NUM_THREADS=4
python e3_protocols.py --datasets dapt,ton,unsw --models xgb --features A0,A1 --out out_e3_xgb
python e3_protocols.py --datasets cic --models xgb --features A0,A1 --out out_e3_xgb
python e3_protocols.py --datasets dapt --models ens_smote,hcapt --features A0,A1 --out out_e3_dapt_full   # about 3.5 h
python e3_protocols.py --datasets dapt,ton,unsw,cic --models xgb --features A1m,A1b --out out_e3_mild    # about 1 h
python e3_figures.py
```

Cap the worker counts as above. With 24 default loky workers the full DAPT run ran out of
Windows commit memory. Runs are resumable: finished cells in `e3_cells.csv` are skipped.

## Main results (XGBoost, binary F1 / FPR)

| Dataset | Protocol | A0 | A1 (binary) | A1-maj | A1-union |
| --- | --- | --- | --- | --- | --- |
| CIC-IDS-2017 | R | 0.997 / 0.001 | 0.886 / 0.061 | 0.877 / 0.066 | 0.345 / 0.904 |
| CIC-IDS-2017 | T | 0.244 / 0.003 | 0.099 / 0.042 | 0.261 / 0.036 | 0.164 / 0.355 |
| DAPT 2020 | R | 0.931 / 0.043 | 0.881 / 0.082 | 0.889 / 0.074 | 0.873 / 0.088 |
| DAPT 2020 | T | 0.387 / 0.021 | 0.486 / 0.054 | 0.478 / 0.037 | 0.405 / 0.094 |
| DAPT 2020 | S | 0.247 / 0.033 | 0.372 / 0.065 | 0.356 / 0.052 | 0.365 / 0.091 |
| ToN-IoT | R | 0.999 / 0.006 | 0.994 / 0.033 | 0.949 / 0.343 | 0.924 / 0.526 |
| ToN-IoT | S | 0.948 / 0.017 | 0.960 / 0.019 | 0.886 / 0.311 | 0.846 / 0.682 |
| UNSW-NB15 | R | 0.951 / 0.155 | 0.939 / 0.209 | 0.942 / 0.196 | 0.797 / 0.897 |

1. The audit effect changes sign with the protocol: it costs F1 under R and gains 10 to 12 pp under
   T and S on DAPT 2020.
2. The union rule drops most features on many-class datasets (6 of 42 on UNSW-NB15), and FPR reaches 0.90.
3. On CIC-IDS-2017 the binary audit drops Destination Port and both Init_Win_bytes features in every fold.
4. No rule helps CIC-IDS-2017 under leave-one-day-out (unseen attack families).

## Full pipelines on DAPT 2020 (binary F1 / FPR)

```powershell
python e3_protocols.py --datasets dapt --models ens_smote,hcapt --features A1b --out out_e3_dapt_A1b   # about 2 h
```

| Model | Features | R | T | S |
| --- | --- | --- | --- | --- |
| SMOTE ensemble | A0 | 0.924 / 0.050 | 0.448 / 0.023 | 0.313 / 0.039 |
| SMOTE ensemble | A1 (binary) | 0.882 / 0.081 | 0.474 / 0.057 | 0.378 / 0.062 |
| HCAPT-Detect | A0 | 0.928 / 0.035 | 0.429 / 0.015 | 0.325 / 0.029 |
| HCAPT-Detect | A1 (binary) | 0.880 / 0.062 | 0.420 / 0.029 | 0.343 / 0.082 |

The audit gain under S shrinks with pipeline size: +12.4 pp (XGBoost), +6.6 pp (SMOTE ensemble),
+1.8 pp (HCAPT-Detect). HCAPT-Detect with A1 detects more unseen reconnaissance, foothold and
exfiltration, but less lateral movement (0.482 vs 0.613).

## Seeds 1 to 4 and paired tests (2026-11-29)

```powershell
bash run_seeds.sh                                   # XGBoost ~40 min per seed, full pipelines ~2.6 h per seed
python e3_aggregate.py --out out_seeds/aggregate    # mean +- sd over seeds 0-4, McNemar + Holm on seeds 1-4
```

Outputs: `out_seeds/aggregate/e3_seed_summary.csv`, `e3_mcnemar.csv`, `e3_mcnemar_summary.csv`.
The tables above are seed 0. Five-seed means (binary F1 mean +- sd / FPR), A0 vs A1 (code A1b):

| Dataset | Model | Protocol | A0 | A1 |
| --- | --- | --- | --- | --- |
| DAPT 2020 | XGBoost | R | 0.931 +- 0.001 / 0.043 | 0.881 +- 0.001 / 0.081 |
| DAPT 2020 | XGBoost | T | 0.387 +- 0.000 / 0.021 | 0.487 +- 0.000 / 0.055 |
| DAPT 2020 | XGBoost | S | 0.255 +- 0.012 / 0.031 | 0.373 +- 0.004 / 0.060 |
| DAPT 2020 | SMOTE ensemble | T | 0.451 +- 0.012 / 0.023 | 0.475 +- 0.006 / 0.057 |
| DAPT 2020 | SMOTE ensemble | S | 0.314 +- 0.004 / 0.036 | 0.378 +- 0.002 / 0.059 |
| DAPT 2020 | HCAPT-Detect | T | 0.438 +- 0.010 / 0.014 | 0.423 +- 0.005 / 0.032 |
| DAPT 2020 | HCAPT-Detect | S | 0.315 +- 0.010 / 0.027 | 0.346 +- 0.023 / 0.056 |
| CIC-IDS-2017 | XGBoost | R | 0.997 +- 0.000 / 0.001 | 0.888 +- 0.002 / 0.059 |
| CIC-IDS-2017 | XGBoost | T | 0.237 +- 0.047 / 0.004 | 0.079 +- 0.028 / 0.042 |
| ToN-IoT | XGBoost | S | 0.898 +- 0.073 / 0.195 | 0.908 +- 0.069 / 0.203 |

1. Audit gain under S: +11.7 pp (XGBoost), +6.3 pp (SMOTE ensemble), +3.2 pp (HCAPT-Detect).
   Under T: +10.0, +2.4 and -1.5 pp.
2. McNemar (Holm): A0 better in every R and H test; A1 better in every DAPT T test. Under S on
   DAPT, A1 wins reconnaissance and foothold, A0 wins lateral movement and exfiltration (driven by
   the extra false alarms on the 13,431 shared held-out normal flows).
3. ToN-IoT under S is bimodal: seeds 2 and 3 give FPR 0.45-0.48 for both A0 and A1 (held-out
   normal hosts change with the seed); the other seeds give 0.006-0.025.
4. XGBoost on fixed splits (DAPT T, UNSW official split) gives the same result in every seed.

## Ablation of HCAPT-Detect (2026-11-29)

2 x 2 design on DAPT 2020: imbalance treatment (SMOTE vs WGAN-GP top-up + SMOTE) x Zero-Trust step (off/on),
features A0 and A1b, protocols R, T, S, seeds 0-4. Model code `abl` in `e3_protocols.py` writes the four corners
`abl_none`, `abl_zt`, `abl_gan`, `abl_full` from one run (shared validator; `abl_none` = ens_smote, `abl_full` = hcapt,
and both reproduce the main five-seed cells exactly).

```
bash run_ablation.sh                 # seeds 0-4 -> out_abl/abl_s<seed>/  (~85 min per seed)
bash finish_abl.sh                   # resumes seeds 3 and 4 with retries (they hit out-of-memory once)
python e3_ablation.py --out out_abl/aggregate
```

Outputs: `abl_summary.csv`, `abl_effects.csv` (main effects and interaction, pp of F1), `abl_mcnemar.csv`,
`abl_mcnemar_summary.csv` (seeds 0-4, Holm within test x protocol), `abl_stage_S.csv` (per-stage detection under S).

Main effects, pp of binary F1 (mean over 5 seeds):

| Features | Protocol | GAN effect | Zero-Trust effect | Interaction |
|---|---|---|---|---|
| A0 | R | +0.6 | -0.1 | 0.0 |
| A0 | T | -1.3 | -0.1 | -0.1 |
| A0 | S | +0.1 | 0.0 | 0.0 |
| A1 | R | +0.3 | -0.8 | -0.2 |
| A1 | T | -5.3 | +0.1 | +0.5 |
| A1 | S | -3.8 | +0.7 | +0.2 |

Findings:
1. The GAN top-up explains HCAPT-Detect's smaller audit gain. Audit gain under S/T: SMOTE only +6.3/+2.4 pp,
   GAN only +2.3/-2.0 pp, full pipeline +3.2/-1.5 pp.
2. The GAN lowers both FPR and recall in every cell. That helps under R and hurts on unseen days/stages
   (A1, S: foothold 0.925 -> 0.830, lateral movement 0.653 -> 0.512, exfiltration 0.800 -> 0.493).
3. Zero-Trust changes F1 by under 0.8 pp everywhere; it only adds alerts.

Written into the paper as Section 5.5 (Tables 15 and 16; tables renumbered after captions were added to Tables 1 to 5), with updates to 5.4, 6.1, 6.3, 6.4, the abstract,
C4, RQ table and conclusion (doc rev 148).

## Still to do

- A1-maj and A1-union are seed 0 only (sensitivity checks).

## SciAuditX follow-up analyses (2026-12-01)

Queue: `run_sciaudit.sh`, then `run_sciaudit2.sh` (score reruns after the ragged-CSV fix in `append()` of `e3_protocols.py`).
`e3_protocols.py --rnd-draws N` adds the random-removal control (feature sets RND00.., each dropping as many random
columns as A1b in that fold), and every pred `.npz` now stores the attack score. Analysis: `python e3_sciaudit_analysis.py`
(parts A to E) writes to `out_sciaudit/`:

| Part | File | Content |
|---|---|---|
| A | a_pooled.csv, a_per_unit.csv | recall, FPR, balanced accuracy per unit and pooled (seeds 1-4) |
| B | b_cluster_bootstrap.csv | A1 - A0 in pp with 95% CI, bootstrap over Flow-ID groups (1,000 resamples) |
| C | c_random_removal.csv | A1 against random removal of the same size (out_rnd/) |
| D | d_threshold_free.csv, d_units.csv | ROC-AUC per held-out unit from the saved scores |
| E | e_tau_sensitivity.csv, e_tau_matched.csv | XGBoost at tau_N 0.28 and 0.36; e_tau_matched compares seeds 0-2 with seeds 0-2 |

Main results (paper Section 5.4, Appendix A): on DAPT 2020 the audited XGBoost beats all random removals under S and
99% under T in F1, but ROC-AUC is unchanged (0.910 vs 0.912 under S); the audit gain is an operating-point effect.
