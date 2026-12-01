"""
E2 - Calibrating the LeakAudit threshold on injected leakage (Section 3.3 of the follow-up paper).

Question (RQ3): which normalised-MI threshold tau_N separates injected label proxies from real
features, and does it transfer to a dataset it was not chosen on?

Design
  Base       Each dataset's training split (70/30, seed 42), identifiers removed, and the columns
             the published audit already flagged removed (results/<name>/audit_summary.json of the
             LeakAudit paper; for DAPT 2020, columns with binary MI >= 0.20 nats). The remaining
             real columns are the NEGATIVES. Some may still leak, so false-alarm rates are
             conservative.
  Injection  Same model as scripts/leak_injection_benchmark.py of the published paper: a column
             equals the binary label with probability p and a permuted value of a random real
             column otherwise. --n-inject columns per trial, --trials trials per strength.
             Injected columns with p >= --p-min are the POSITIVES.
  Score      NMI = MI / H(Y), with KSG (k = 3) for continuous columns and the plug-in estimator
             for discrete ones (integer-valued, <= 32 levels), as in E1. Real-column MI does not
             depend on the injected columns (MI is per column), so it is computed once.
  Selection  For every tau_N on a grid, TPR on positives and FPR on negatives per dataset.
             tau_N* maximises Youden's J = TPR - FPR, averaged over datasets (each dataset weighs
             the same). Ties go to the smallest tau_N.
  Transfer   Leave-one-dataset-out: tau_N* is chosen on the other datasets and scored on the
             held-out one. Reported with detection AUC (threshold-free).
  Baselines  Fixed 0.20 nats (published rule), |point-biserial r| >= 0.50, single-feature AUC
             >= 0.90, RandomForest importance top-k (k = injected count, as published). Scored on
             the first --baseline-trials trials of every strength.
  Stage test DAPT 2020 only (--stage-injection): inject columns that copy Y_s (stage s vs normal)
             into D_s, and report TPR / FPR of tau_N* per stage.

Usage (PowerShell, from this folder):
    python e2_calibrate_threshold.py --quick                       # 1 dataset, few trials
    python e2_calibrate_threshold.py --stage-injection             # all six datasets
    python e2_calibrate_threshold.py --datasets nsl-kdd,dapt-2020

Outputs (in --out, default ./out_e2):
    e2_scores.csv        every scored column: dataset, kind (real/injected), p, trial, MI, NMI
    e2_grid.csv          per dataset and tau_N: TPR, FPR, J
    e2_lodo.csv          leave-one-dataset-out tau_N* and held-out performance
    e2_baselines.csv     per dataset, detector and strength: TPR, FPR, detection AUC
    e2_stage.csv         (with --stage-injection) per DAPT stage: TPR / FPR at tau_N*
    e2_youden.png        J against tau_N per dataset, with tau_N*
    e2_run.json          settings, tau_N*, data counts, versions, run time
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).parent
import os
# Set LEAKAUDIT_DIR to a checkout of https://github.com/al-shaibani-star/leak-audit
PAPER1 = Path(os.environ.get("LEAKAUDIT_DIR", HERE.resolve().parent / "leak-audit"))
sys.path.insert(0, str(PAPER1))
sys.path.insert(0, str(PAPER1 / "scripts"))
from leak_audit.util import coerce_numeric                    # noqa: E402
from run_audit import LOADERS, is_identifier, DATA_ROOT        # noqa: E402

_spec = importlib.util.spec_from_file_location("e1", HERE / "e1_stage_nmi.py")
e1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e1)

ALL_DATASETS = ["nsl-kdd", "edge-iiotset", "cic-ids-2017", "unsw-nb15", "ton-iot-network", "dapt-2020"]
RAW_TAU = 0.20
CORR_TAU, AUC_TAU = 0.50, 0.90
CIC_ROWS_PER_FILE = 60_000


# --------------------------------------------------------------------------- data
def load_cic_capped():
    """Memory-capped CIC-IDS-2017 read, as in the published injection benchmark."""
    files = sorted((DATA_ROOT / "cic-ids-2017" / "ml-csv").glob("*.csv"))
    parts = []
    for f in files:
        d = pd.read_csv(f, low_memory=False, nrows=CIC_ROWS_PER_FILE, encoding="latin-1")
        d.columns = [c.strip() for c in d.columns]
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    lab = "Label" if "Label" in df.columns else df.columns[-1]
    y = (df[lab].astype(str).str.upper() != "BENIGN").astype(int)
    return df.drop(columns=[lab]), y


def load_dataset(name: str):
    """Return (X DataFrame, binary y, stage labels or None)."""
    if name == "dapt-2020":
        X, y_stage, names, _g, _d, _u = e1.load_dapt(e1.CSV_DIR)
        return pd.DataFrame(X, columns=names), (y_stage != 0).astype(int), y_stage
    if name == "cic-ids-2017":
        X, y = load_cic_capped()
    else:
        X, y, _ = LOADERS[name]()
    keep = [c for c in X.columns if not is_identifier(c)]
    return coerce_numeric(X[keep]), np.asarray(y).astype(int), None


def published_drop(name: str):
    p = PAPER1 / "results" / name / "audit_summary.json"
    if not p.exists():
        return None
    s = json.load(open(p))
    return set(s.get("mi_cols_dropped", [])) | set(s.get("id_cols_dropped", []))


# --------------------------------------------------------------------------- scoring
def is_discrete(col: np.ndarray, max_levels: int = 32) -> bool:
    return bool(np.all(np.equal(np.mod(col, 1), 0)) and np.unique(col).size <= max_levels)


def entropy_nats(y) -> float:
    p = float(np.mean(y))
    return 0.0 if p in (0.0, 1.0) else float(-p * np.log(p) - (1 - p) * np.log(1 - p))


def mi_columns(M: np.ndarray, y, seed, n_jobs) -> np.ndarray:
    disc = np.array([is_discrete(M[:, j]) for j in range(M.shape[1])])
    keep = M.std(axis=0) > 0
    out = np.zeros(M.shape[1])
    if keep.any():
        out[keep] = mutual_info_classif(M[:, keep], y, discrete_features=disc[keep],
                                        n_neighbors=3, random_state=seed, n_jobs=n_jobs)
    return np.maximum(out, 0.0)


def inject_block(Xb: np.ndarray, y, p, n_cols, rng) -> np.ndarray:
    """Published injection model: label with prob p, permuted donor value otherwise."""
    cols = []
    for _ in range(n_cols):
        follow = rng.random(len(y)) < p
        donor = Xb[:, rng.integers(0, Xb.shape[1])]
        cols.append(np.where(follow, y, rng.permutation(donor)).astype(float))
    return np.column_stack(cols)


def baseline_scores(Xfull: np.ndarray, y, k, seed):
    """Per-column scores and flags of the three published comparison screens."""
    Xc = Xfull - Xfull.mean(axis=0)
    yc = y - y.mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.abs((Xc * yc[:, None]).sum(0) / (np.sqrt((Xc ** 2).sum(0)) * np.sqrt((yc ** 2).sum())))
    r = np.nan_to_num(r)
    auc = np.array([0.5 if np.all(c == c[0]) else max(roc_auc_score(y, c), 1 - roc_auc_score(y, c))
                    for c in Xfull.T])
    rf = RandomForestClassifier(n_estimators=60, max_depth=12, n_jobs=-1, random_state=seed)
    imp = rf.fit(Xfull, y).feature_importances_
    top = np.zeros(len(imp), dtype=bool)
    top[np.argsort(-imp)[:k]] = True
    return {"corr": (r, r >= CORR_TAU), "single_auc": (auc, auc >= AUC_TAU), "rf_import": (imp, top)}


# --------------------------------------------------------------------------- per dataset
def run_dataset(name, args, rng_master):
    t0 = time.time()
    print(f"\n=== {name}", flush=True)
    X, y, y_stage = load_dataset(name)
    drop = published_drop(name)
    Xtr, _, ytr, _, str_idx, _ = train_test_split(
        X, y, np.arange(len(y)), test_size=0.3, random_state=args.seed, stratify=y)
    if len(Xtr) > args.mi_sample:
        sub = np.random.RandomState(args.seed).choice(len(Xtr), args.mi_sample, replace=False)
        Xtr, ytr, str_idx = Xtr.iloc[sub], ytr[sub], str_idx[sub]
    if drop is None:   # DAPT 2020: apply the published rule (binary MI >= 0.20 nats) here
        mi0 = mi_columns(Xtr.values.astype(float), ytr, args.seed, args.n_jobs)
        drop = set(Xtr.columns[mi0 >= RAW_TAU])
    base = Xtr[[c for c in Xtr.columns if c not in drop]]
    base = base.loc[:, base.std() > 0]
    Xb = base.values.astype(float)
    H = entropy_nats(ytr)
    print(f"  base: {Xb.shape[0]:,} rows x {Xb.shape[1]} real columns "
          f"({len(drop)} audit-flagged removed), H(Y) = {H:.4f}", flush=True)

    mi_real = mi_columns(Xb, ytr, args.seed, args.n_jobs)
    rows = [dict(dataset=name, kind="real", p=np.nan, trial=-1, column=c, mi=m, nmi=m / H)
            for c, m in zip(base.columns, mi_real)]

    base_rows = []
    for p in args.strengths:
        rng = np.random.default_rng(rng_master.integers(1 << 31))
        blocks = [inject_block(Xb, ytr, p, args.n_inject, rng) for _ in range(args.trials)]
        M = np.hstack(blocks)
        mi_inj = mi_columns(M, ytr, args.seed, args.n_jobs)
        for t in range(args.trials):
            for k in range(args.n_inject):
                m = mi_inj[t * args.n_inject + k]
                rows.append(dict(dataset=name, kind="injected", p=p, trial=t,
                                 column=f"inj_{t}_{k}", mi=m, nmi=m / H))
        for t in range(min(args.baseline_trials, args.trials)):
            Xfull = np.hstack([Xb, blocks[t]])
            truth = np.r_[np.zeros(Xb.shape[1], bool), np.ones(args.n_inject, bool)]
            sc = baseline_scores(Xfull, ytr.astype(float), args.n_inject, args.seed)
            mi_t = np.r_[mi_real, mi_inj[t * args.n_inject:(t + 1) * args.n_inject]]
            sc["leakaudit_020"] = (mi_t, mi_t >= RAW_TAU)
            for det, (score, flag) in sc.items():
                base_rows.append(dict(dataset=name, detector=det, p=p, trial=t,
                                      tpr=flag[truth].mean(), fpr=flag[~truth].mean(),
                                      auc=roc_auc_score(truth, score)))
        inj = np.array([r["nmi"] for r in rows if r["kind"] == "injected" and r["p"] == p])
        print(f"  p={p:.2f}: injected NMI median {np.median(inj):.3f} "
              f"[{np.percentile(inj, 5):.3f}, {np.percentile(inj, 95):.3f}]", flush=True)
    print(f"  real NMI: median {np.median(mi_real / H):.3f}, max {np.max(mi_real / H):.3f} "
          f"({time.time() - t0:.0f}s)", flush=True)

    stage_rows = []
    if args.stage_injection and y_stage is not None:
        stage_rows = stage_injection(X, y_stage[str_idx], str_idx, drop, args, rng_master)
    info = dict(rows_train_sample=int(len(ytr)), real_columns=int(Xb.shape[1]),
                audit_dropped=len(drop), H=H, seconds=round(time.time() - t0, 1))
    return rows, base_rows, stage_rows, info


def stage_injection(X, ys, idx, drop, args, rng_master):
    """DAPT 2020: inject copies of Y_s into D_s = normal + stage s (training sample)."""
    Xs_all = X.iloc[idx]
    Xs_all = Xs_all[[c for c in Xs_all.columns if c not in drop]]
    out = []
    for s in range(1, len(e1.STAGES)):
        sel = (ys == 0) | (ys == s)
        Xb = Xs_all.values[sel].astype(float)
        keep = Xb.std(axis=0) > 0
        Xb = Xb[:, keep]
        yb = (ys[sel] == s).astype(int)
        H = entropy_nats(yb)
        mi_real = mi_columns(Xb, yb, args.seed, args.n_jobs)
        for c, m in enumerate(mi_real):
            out.append(dict(stage=e1.STAGES[s], kind="real", p=np.nan, n_stage=int(yb.sum()),
                            H=H, mi=m, nmi=m / H if H else 0.0))
        for p in args.strengths:
            rng = np.random.default_rng(rng_master.integers(1 << 31))
            M = np.hstack([inject_block(Xb, yb, p, args.n_inject, rng) for _ in range(args.trials)])
            for m in mi_columns(M, yb, args.seed, args.n_jobs):
                out.append(dict(stage=e1.STAGES[s], kind="injected", p=p, n_stage=int(yb.sum()),
                                H=H, mi=m, nmi=m / H if H else 0.0))
        print(f"  stage {e1.STAGES[s]}: {int(yb.sum())} flows, H = {H:.4f}", flush=True)
    return out


# --------------------------------------------------------------------------- calibration
def grid_table(scores: pd.DataFrame, grid, p_min) -> pd.DataFrame:
    out = []
    for d, g in scores.groupby("dataset"):
        neg = g.loc[g.kind == "real", "nmi"].values
        pos = g.loc[(g.kind == "injected") & (g.p >= p_min), "nmi"].values
        for t in grid:
            tpr, fpr = (pos >= t).mean(), (neg >= t).mean()
            out.append(dict(dataset=d, tau_n=round(t, 4), tpr=tpr, fpr=fpr, j=tpr - fpr))
    return pd.DataFrame(out)


def pick_tau(grid_df: pd.DataFrame, datasets) -> float:
    m = grid_df[grid_df.dataset.isin(datasets)].groupby("tau_n").j.mean()
    return float(m[m == m.max()].index.min())


def lodo(scores, grid_df, args):
    out = []
    datasets = sorted(scores.dataset.unique())
    for d in datasets:
        others = [o for o in datasets if o != d]
        tau = pick_tau(grid_df, others) if others else pick_tau(grid_df, [d])
        g = scores[scores.dataset == d]
        neg = g.loc[g.kind == "real", "nmi"].values
        row = dict(held_out=d, tau_n_star=tau, fpr=(neg >= tau).mean(),
                   n_real=len(neg), real_flagged=int((neg >= tau).sum()))
        pos = g.loc[(g.kind == "injected") & (g.p >= args.p_min), "nmi"].values
        row["tpr_p_ge_pmin"] = (pos >= tau).mean()
        row["j"] = row["tpr_p_ge_pmin"] - row["fpr"]
        for p in args.strengths:
            pp = g.loc[(g.kind == "injected") & (g.p == p), "nmi"].values
            row[f"tpr_p{p:.2f}"] = (pp >= tau).mean()
        y_true = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
        row["detection_auc"] = roc_auc_score(y_true, np.r_[neg, pos]) if len(pos) and len(neg) else np.nan
        out.append(row)
    return pd.DataFrame(out)


def youden_plot(grid_df, tau_star, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    for d, g in grid_df.groupby("dataset"):
        ax.plot(g.tau_n, g.j, lw=1.2, label=d)
    m = grid_df.groupby("tau_n").j.mean()
    ax.plot(m.index, m.values, color="black", lw=2.2, label="mean over datasets")
    ax.axvline(tau_star, color="black", ls="--", lw=1)
    ax.axvline(0.2885, color="grey", ls=":", lw=1)
    ax.text(tau_star, 0.02, f" tau_N* = {tau_star:.2f}", fontsize=8)
    ax.text(0.2885, 0.10, " 0.20 nats at balance", fontsize=7, color="grey")
    ax.set_xlabel("NMI threshold tau_N")
    ax.set_ylabel("Youden J = TPR - FPR")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title("Threshold calibration on injected leakage (positives: p >= p_min)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--datasets", default=",".join(ALL_DATASETS))
    ap.add_argument("--out", type=Path, default=HERE / "out_e2")
    ap.add_argument("--strengths", default="0.2,0.4,0.6,0.7,0.8,0.9,1.0")
    ap.add_argument("--p-min", type=float, default=0.6)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--n-inject", type=int, default=5)
    ap.add_argument("--baseline-trials", type=int, default=3)
    ap.add_argument("--mi-sample", type=int, default=50_000)
    ap.add_argument("--grid", default="0.01,0.60,0.01", help="start,stop,step")
    ap.add_argument("--stage-injection", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--quick", action="store_true", help="nsl-kdd only, 3 trials, 10k rows")
    args = ap.parse_args()
    args.strengths = [float(s) for s in args.strengths.split(",")]
    a, b, st = (float(v) for v in args.grid.split(","))
    grid = np.round(np.arange(a, b + st / 2, st), 4)
    datasets = args.datasets.split(",")
    if args.quick:
        datasets, args.trials, args.baseline_trials, args.mi_sample = ["nsl-kdd"], 3, 1, 10_000
        args.out = HERE / "out_e2_quick"
    args.out.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    rng_master = np.random.default_rng(args.seed)
    all_rows, all_base, all_stage, info = [], [], [], {}
    for d in datasets:
        try:
            r, b_, s_, i_ = run_dataset(d, args, rng_master)
        except MemoryError as exc:
            print(f"  SKIPPED {d}: out of memory ({exc})", flush=True)
            info[d] = dict(skipped=f"MemoryError: {exc}")
            continue
        all_rows += r
        all_base += b_
        all_stage += s_
        info[d] = i_
        pd.DataFrame(all_rows).to_csv(args.out / "e2_scores.csv", index=False)  # checkpoint

    scores = pd.DataFrame(all_rows)
    grid_df = grid_table(scores, grid, args.p_min)
    grid_df.to_csv(args.out / "e2_grid.csv", index=False)
    tau_star = pick_tau(grid_df, sorted(scores.dataset.unique()))
    mj = grid_df.groupby("tau_n").j.mean()
    plateau = [float(mj[mj >= mj.max() - 1e-9].index.min()), float(mj[mj >= mj.max() - 1e-9].index.max())]
    info["_calibration"] = dict(mean_j_max=float(mj.max()), plateau_tau_n=plateau)
    print(f"[plateau] mean J = {mj.max():.3f} for tau_N in [{plateau[0]:.2f}, {plateau[1]:.2f}]")
    lo = lodo(scores, grid_df, args)
    lo.to_csv(args.out / "e2_lodo.csv", index=False)
    base_df = pd.DataFrame(all_base)
    if len(base_df):
        base_df.to_csv(args.out / "e2_baselines.csv", index=False)
    youden_plot(grid_df, tau_star, args.out / "e2_youden.png")

    stage_df = pd.DataFrame(all_stage)
    if len(stage_df):
        srows = []
        for s, g in stage_df.groupby("stage"):
            neg = g.loc[g.kind == "real", "nmi"].values
            pos = g.loc[(g.kind == "injected") & (g.p >= args.p_min), "nmi"].values
            rawpos = g.loc[(g.kind == "injected") & (g.p >= args.p_min), "mi"].values
            srows.append(dict(stage=s, n_stage=int(g.n_stage.iloc[0]), H=g.H.iloc[0],
                              tau_n_star=tau_star, tpr_nmi=(pos >= tau_star).mean(),
                              fpr_nmi=(neg >= tau_star).mean(), real_flagged=int((neg >= tau_star).sum()),
                              tpr_raw_020=(rawpos >= RAW_TAU).mean(),
                              detection_auc=roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))],
                                                          np.r_[neg, pos])))
        pd.DataFrame(srows).to_csv(args.out / "e2_stage.csv", index=False)

    meta = dict(experiment="E2 threshold calibration", datasets=datasets, tau_n_star=tau_star,
                p_min=args.p_min, strengths=args.strengths, trials=args.trials,
                n_inject=args.n_inject, baseline_trials=args.baseline_trials,
                mi_sample=args.mi_sample, grid=args.grid, seed=args.seed, quick=args.quick,
                per_dataset=info, seconds=round(time.time() - t_start, 1),
                versions=dict(python=sys.version.split()[0], sklearn=sklearn.__version__,
                              numpy=np.__version__, pandas=pd.__version__,
                              platform=platform.platform()))
    (args.out / "e2_run.json").write_text(json.dumps(meta, indent=2, default=float))

    print(f"\n[tau_N*] pooled over {len(scores.dataset.unique())} datasets: {tau_star:.2f}")
    print("[LODO]\n" + lo[["held_out", "tau_n_star", "tpr_p_ge_pmin", "fpr", "real_flagged",
                            "n_real", "j", "detection_auc"]].round(3).to_string(index=False))
    if len(base_df):
        pb = (base_df[base_df.p >= args.p_min].groupby("detector")[["tpr", "fpr", "auc"]]
              .mean().round(3))
        print("[baselines, p >= p_min, pooled]\n" + pb.to_string())
    if len(stage_df):
        print("[stage injection]\n" + pd.read_csv(args.out / "e2_stage.csv").round(3).to_string(index=False))
    print(f"[done] {meta['seconds']}s, outputs in {args.out}")


if __name__ == "__main__":
    main()
