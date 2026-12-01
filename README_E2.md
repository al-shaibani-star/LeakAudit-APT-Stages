# E2: Calibrating the LeakAudit threshold

Script: `e2_calibrate_threshold.py` (Section 3.3 of the follow-up paper). It reuses the
dataset loaders, the identifier filter and the published drop lists of `Paper2-LeakAudit`,
and the injection model of its `scripts/leak_injection_benchmark.py`.

## Run

```powershell
python e2_calibrate_threshold.py --quick                          # NSL-KDD only, about 30 s
python e2_calibrate_threshold.py --stage-injection --out out_e2   # all six datasets, about 6.5 min
```

## Results (2026-11-28)

- **tau_N\* = 0.34** (NMI = MI / H(Y)), pooled over six datasets; mean Youden J = 0.863.
  The optimum is shallow: mean J is 0.83 to 0.86 for tau_N between 0.27 and 0.37.
- **Leave-one-dataset-out:** tau_N\* ranges from 0.28 to 0.36; held-out detection AUC 0.954 to 1.000;
  mean held-out TPR (p >= 0.6) 0.918 at mean FPR 0.112.

| Held-out | H(Y) | tau_N* | TPR p>=0.6 | TPR p=0.6 | Real flagged | AUC |
| --- | --- | --- | --- | --- | --- | --- |
| NSL-KDD | 0.692 | 0.36 | 0.950 | 0.75 | 0 / 25 | 1.000 |
| UNSW-NB15 | 0.653 | 0.36 | 0.944 | 0.72 | 0 / 25 | 1.000 |
| ToN-IoT Network | 0.548 | 0.34 | 0.836 | 0.18 | 1 / 35 | 0.984 |
| Edge-IIoTset | 0.424 | 0.36 | 0.792 | 0.12 | 1 / 31 | 0.987 |
| DAPT 2020 | 0.563 | 0.28 | 0.996 | 0.98 | 7 / 35 | 0.992 |
| CIC-IDS-2017 | 0.298 | 0.28 | 0.988 | 0.94 | 21 / 51 | 0.954 |

- **Stage-level injection (DAPT 2020):** the raw 0.20-nats rule detects 0% of injected leaks for
  lateral movement and exfiltration; NMI at 0.34 detects 81% and 75%, with no real column flagged.
- **Baselines (p >= 0.6, mean over datasets):** raw 0.20 nats TPR 0.809 / FPR 0.007; RF importance
  TPR 0.947 / AUC 0.995; correlation TPR 0.487; single-feature AUC TPR 0.442.

## Caveats to state in the paper

1. The negative set was filtered with the old 0.20-nats rule, so the raw rule's near-zero FPR is
   partly built in, and tau_N\* is not fully independent of the old threshold.
2. CIC-IDS-2017 uses the capped read of the published benchmark (60,000 rows per file). Its
   label prior is skewed (H = 0.298), so the 21 "false alarms" are mostly packet-length statistics
   with raw MI just under 0.20 nats, which the published paper already named as CIC candidates.
3. Detection at p = 0.6 depends on the dataset (0.12 to 0.98), because donor values equal to 0 or 1
   dilute the injected signal.
4. At tau_N\* = 0.34, E1 still flags 29 (reconnaissance), 40 (foothold), 1 (lateral movement) and
   32 (binary) of 77 DAPT 2020 features in all folds. Calibration changes the counts only a little.
