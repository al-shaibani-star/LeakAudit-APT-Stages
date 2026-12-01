# E1: Stage-conditional LeakAudit on DAPT 2020

Script: `e1_stage_nmi.py` (Section 3.2 of the follow-up paper).

## Run

```powershell
python e1_stage_nmi.py --quick                     # smoke test, about 20 s
python e1_stage_nmi.py --protocol R --out out_e1_R  # stratified 5-fold, about 1 min
python e1_stage_nmi.py --protocol H --out out_e1_H  # Flow-ID-grouped 5-fold, about 1 min
python e1_stage_nmi.py --protocol R --n-boot 200 --out out_e1_R_boot   # + bootstrap intervals
python e1_stage_nmi.py --protocol R --discrete none --out out_e1_R_ksgall   # estimator check
```

The data loading matches `05-Implementation/revision/r08_dapt_stages.py` from the GAN paper:
82,577 labelled flows and 77 features after the identifier columns are removed.

## First results (2026-11-28, tau_N = 0.2885 placeholder until E2)

| Target | Train flows per fold | H(Y_s), nats | Max raw MI | Flagged at raw 0.20 nats | Flagged at NMI >= 0.29 (all 5 folds) |
| --- | --- | --- | --- | --- | --- |
| Reconnaissance | 9,527 | 0.442 | 0.297 | 7 to 10 | 36 to 37 |
| Establish foothold | 6,883 | 0.371 | 0.279 | 12 to 13 | 44 |
| Lateral movement | 109 to 110 | 0.016 | 0.006 | 0 | 1 (Bwd Init Win Bytes) |
| Data exfiltration | 12 (low support) | 0.002 | 0.0006 | 0 | 0 to 4, unstable; REVIEW only |
| All attacks (binary) | 16,532 | 0.563 | 0.361 | 30 | 37 |

Protocol H (Flow-ID groups) gives the same picture.

### What this shows

1. **The published threshold cannot see rare stages.** Raw MI for lateral movement and exfiltration
   never exceeds 0.006 nats, because the label entropy itself is only 0.016 and 0.002 nats.
   The 0.20-nats rule flags nothing for these stages in any fold, under either protocol.
2. **One feature is a proxy across stages.** `Bwd Init Win Bytes` (the TCP initial window of the
   responder) has the highest NMI for reconnaissance (0.67), foothold (0.75), binary (0.64) and is
   the only feature flagged for lateral movement (0.39). An initial window size is set by the host
   operating system, so it is a likely testbed fingerprint (criterion L3), not attack behaviour.
   This needs a provenance check before it is called leakage.
3. **NMI = 0.29 is too loose for the large stages.** It flags 36 to 44 of 77 features for
   reconnaissance and foothold. Translating 0.20 nats into NMI units does not give a usable
   threshold, which is why E2 (threshold calibration) is needed.
4. **Estimator matters for rare classes.** With KSG on every column (as the released
   `leak_audit.util.compute_mi` does), exfiltration NMI reaches 2.49 for `Protocol`, above the
   theoretical maximum of 1. KSG is biased on discrete columns when the class is tiny. With the
   plug-in estimator for discrete columns (`--discrete auto`, 22 columns) values stay below 1.
   For reconnaissance, foothold and binary, both estimators flag exactly the same features.

## Bootstrap intervals (200 resamples of all flows in D_s, tau_N = 0.2885)

| Stage | Clearly above tau_N | Straddling | Median width | Widest | Bwd Init Win Bytes |
| --- | --- | --- | --- | --- | --- |
| Reconnaissance | 37 | 1 | 0.014 | 0.017 | 0.677 [0.668, 0.683] |
| Establish foothold | 44 | 0 | 0.015 | 0.021 | 0.755 [0.748, 0.765] |
| Lateral movement | 3 | 15 | 0.082 | 0.155 | 0.428 [0.382, 0.469] |
| Data exfiltration | 0 | 12 | 0.111 | 0.568 | 0.258 [0.158, 0.372] |

Caveat: resampling repeats rows, and duplicates bias KSG upward. Bootstrap medians for the rare
stages sit above the fold means (lateral 0.428 vs 0.394, exfiltration 0.258 vs 0.219). Use the
intervals for their width, not their location.
