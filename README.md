# LeakAudit-APT-Stages

Code and results for the manuscript **"Leakage-Audited and Deployment-Aware Evaluation of APT Detection: Extending LeakAudit to Multi-Stage Attacks in the HCAPT-Defense Framework"**.

The study extends the LeakAudit mutual-information screen to multi-stage APT detection. It:

1. audits DAPT 2020 per attack stage (E1);
2. calibrates the threshold on injected leakage (τ_N* = 0.34, E2);
3. re-evaluates the HCAPT-Defense pipeline under random (R), host-grouped (H), chronological (T) and stage-held-out (S) protocols, with and without the audit (E3/E4);
4. runs the follow-up checks: random-removal control, threshold-free metrics, cluster bootstrap, and τ sensitivity.

## Layout

| Path | Content |
| --- | --- |
| `e1_stage_nmi.py` | E1: stage-conditional NMI audit of DAPT 2020 (`README_E1.md`) |
| `e2_calibrate_threshold.py` | E2: threshold calibration on injected leakage (`README_E2.md`) |
| `e3_protocols.py` | E3/E4: protocols × feature sets × models (`README_E3.md`) |
| `e3_ablation.py`, `e3_aggregate.py` | Ablation of HCAPT-Detect; aggregation over seeds |
| `e3_sciaudit_analysis.py` | Random-removal control, ROC-AUC, cluster bootstrap, τ sensitivity |
| `e3_figures.py`, `make_figures_v2.py`, `make_figures_v3.py` | Figures |
| `run_*.sh` | Batch runs (seeds, ablation, follow-up analyses) |
| `out_*/` | Result tables (CSV/JSON) for every run reported in the paper |
| `figures_v2/` | Paper figures (PNG/PDF) |

Per-flow score files (`*.npz`) are not included because of their size. Rerunning the scripts regenerates them.

## Setup

```bash
pip install -r requirements.txt
```

The scripts reuse code from two companion repositories. Point to them with environment variables:

| Variable | Points to | Default |
| --- | --- | --- |
| `LEAKAUDIT_DIR` | a checkout of [leak-audit](https://github.com/al-shaibani-star/leak-audit) | `../leak-audit` |
| `HCAPT_DIR` | a checkout of the HCAPT-Detect code (`src/`, `revision/`, `data/`) | `../HCAPT-Detec` |
| `DAPT_CSV_DIR` | the DAPT 2020 CSV files | `$HCAPT_DIR/data/dapt-2020/csv` |

## Data

DAPT 2020, CIC-IDS-2017, UNSW-NB15 and ToN-IoT are public. Download them from their original sources; they are not redistributed here.

## Reproducing

The commands for each experiment are in `README_E1.md`, `README_E2.md` and `README_E3.md`. Cap worker threads on machines with limited memory:

```bash
export LOKY_MAX_CPU_COUNT=8 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
```
