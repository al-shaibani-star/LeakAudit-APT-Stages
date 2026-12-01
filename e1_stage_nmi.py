"""
E1 - Stage-conditional LeakAudit on DAPT 2020 (Section 3.2 of the follow-up paper).

For every APT stage s, the audit compares stage-s flows with normal flows only
(D_s = Normal + stage s, Y_s = 1 for stage s) and measures, for each feature X_j:

    MI(X_j; Y_s)                    KSG (k = 3) for continuous columns,
                                    plug-in for discrete columns (see --discrete)
    H(Y_s)                          label entropy in nats
    NMI(X_j; Y_s) = MI / H(Y_s)     share of the label's uncertainty one feature removes

Why NMI: MI <= H(Y_s). On DAPT 2020, H(Y_s) is about 0.016 nats for lateral movement
and 0.002 nats for exfiltration, so the fixed threshold of 0.20 nats from the published
LeakAudit can never flag a feature for those stages. The script reports both flags
(raw MI >= 0.20 nats and NMI >= tau_N) so this can be shown directly.

Protocol (leakage-safe): the audit runs on the TRAINING portion of every fold only.
  R  stratified 5-fold over stages (default)
  H  stratified group 5-fold, group = Flow ID (as protocol P2 in the GAN paper)
Each fold yields its own per-stage drop list; the script reports how often each
feature is flagged across folds (selection frequency).

Support rule: a stage with fewer than --n-min training flows in a fold is audited
and reported, but its candidates are marked REVIEW (manual provenance check under
criteria L1-L4), not DROP.

Optional bootstrap (--n-boot): 95% percentile intervals of NMI per stage and feature,
computed on all flows of D_s. This is descriptive only and is labelled as such.

Data loading follows revision/r08_dapt_stages.py from the GAN re-evaluation paper:
the unlabelled pvt-thursday file is skipped and Flow ID, addresses, ports, Timestamp,
Activity and Stage are removed before the audit.

Usage (PowerShell, from this folder):
    python e1_stage_nmi.py                         # protocol R, no bootstrap
    python e1_stage_nmi.py --protocol H
    python e1_stage_nmi.py --n-boot 200            # adds bootstrap intervals (slow)
    python e1_stage_nmi.py --quick                 # 2 folds, small smoke test

Outputs (in --out, default ./out_e1):
    e1_fold_stage_feature.csv   one row per fold x stage x feature
    e1_stage_entropy.csv        H(Y_s), class counts and support status per fold x stage
    e1_selection_frequency.csv  per stage x feature: mean NMI, mean MI, flag frequencies
    e1_bootstrap_ci.csv         (only with --n-boot) NMI intervals per stage x feature
    e1_heatmap_nmi.png          mean NMI, top features x stages
    e1_run.json                 settings, data counts, versions, run time
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

import os
# Set HCAPT_DIR to a checkout of the HCAPT-Detect code (holds data/dapt-2020/csv).
HCAPT_DIR = Path(os.environ.get("HCAPT_DIR", Path(__file__).resolve().parent.parent / "HCAPT-Detec"))
CSV_DIR = Path(os.environ.get("DAPT_CSV_DIR", HCAPT_DIR / "data" / "dapt-2020" / "csv"))

STAGES = ["Normal", "Reconnaissance", "Establish Foothold",
          "Lateral Movement", "Data Exfiltration"]
STAGE_TO_INT = {s.lower(): i for i, s in enumerate(STAGES)} | {"benign": 0}
DROP = ["Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port",
        "Timestamp", "Activity", "Stage"]
DAY_OF = {"monday": "Mon", "tuesday": "Tue", "wednesday": "Wed",
          "thursday": "Thu", "friday": "Fri"}

RAW_TAU = 0.20           # published LeakAudit threshold, in nats
DEFAULT_TAU_N = 0.2885   # = 0.20 / ln 2, the same threshold in NMI units for a balanced label


# --------------------------------------------------------------------------- data
def load_dapt(csv_dir: Path):
    frames = []
    for p in sorted(csv_dir.glob("*.pcap_Flow.csv")):
        df = pd.read_csv(p, low_memory=False)
        if "Stage" not in df.columns:
            print(f"[load] {p.name}: no Stage column, skipped")
            continue
        df["_day"] = next(v for k, v in DAY_OF.items() if k in p.name)
        frames.append(df)
    big = pd.concat(frames, ignore_index=True)
    big["_y"] = big["Stage"].astype(str).str.strip().str.lower().map(STAGE_TO_INT)
    n_unknown = int(big["_y"].isna().sum())
    big = big.dropna(subset=["_y"]).reset_index(drop=True)
    big["_y"] = big["_y"].astype(int)

    feats = big.drop(columns=[c for c in DROP + ["_day", "_y"] if c in big.columns])
    feats = feats.apply(pd.to_numeric, errors="coerce")
    X = np.nan_to_num(feats.values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    X = np.clip(X, -1e12, 1e12)
    groups = big["Flow ID"].astype(str).values if "Flow ID" in big.columns else None
    return X, big["_y"].values, list(feats.columns), groups, big["_day"].values, n_unknown


def discrete_mask(X: np.ndarray, mode: str, max_levels: int = 32) -> np.ndarray:
    """Which columns get the plug-in estimator.

    auto: integer-valued columns with at most `max_levels` distinct values
          (flag counts and similar), as the methodology states.
    none: KSG for every column, which is what the released leak_audit.util.compute_mi does.
    """
    if mode == "none":
        return np.zeros(X.shape[1], dtype=bool)
    mask = np.zeros(X.shape[1], dtype=bool)
    for j in range(X.shape[1]):
        col = X[:, j]
        if np.all(np.equal(np.mod(col, 1), 0)):
            mask[j] = np.unique(col).size <= max_levels
    return mask


# --------------------------------------------------------------------------- audit
def entropy_nats(y_bin: np.ndarray) -> float:
    p = float(np.mean(y_bin))
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * np.log(p) - (1 - p) * np.log(1 - p))


def stage_mi(X, y_bin, disc, seed, n_jobs):
    """MI of every column with a binary label. Constant columns get MI = 0."""
    keep = X.std(axis=0) > 0
    mi = np.zeros(X.shape[1])
    if keep.any():
        mi[keep] = mutual_info_classif(
            X[:, keep], y_bin, discrete_features=disc[keep],
            n_neighbors=3, random_state=seed, n_jobs=n_jobs)
    return np.maximum(mi, 0.0)


def make_folds(y, groups, protocol, n_splits, seed):
    if protocol == "R":
        return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(y, y))
    if groups is None:
        raise SystemExit("Protocol H needs the Flow ID column.")
    return list(StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(y, y, groups))


def audit_fold(X, y, train_idx, disc, args, fold):
    """Per-stage NMI on the training portion of one fold."""
    rows, ent_rows = [], []
    Xtr, ytr = X[train_idx], y[train_idx]
    targets = [(s, STAGES[s]) for s in range(1, len(STAGES))] + [("all", "All attacks (binary)")]
    for key, name in targets:
        if key == "all":
            sel = np.ones(len(ytr), dtype=bool)
            yb = (ytr != 0).astype(int)
        else:
            sel = (ytr == 0) | (ytr == key)
            yb = (ytr[sel] == key).astype(int)
        n_pos, n_neg = int(yb.sum()), int((yb == 0).sum())
        H = entropy_nats(yb)
        support = "ok" if n_pos >= args.n_min else "low"
        t0 = time.time()
        mi = stage_mi(Xtr[sel], yb, disc, args.seed, args.n_jobs) if n_pos > 0 else np.zeros(X.shape[1])
        nmi = mi / H if H > 0 else np.zeros_like(mi)
        ent_rows.append(dict(fold=fold, stage=name, n_stage=n_pos, n_normal=n_neg,
                             H_nats=H, max_mi=float(mi.max()), max_nmi=float(nmi.max()),
                             support=support, seconds=round(time.time() - t0, 1)))
        for j, f in enumerate(args.feature_names):
            flag_n = bool(nmi[j] >= args.tau_n)
            rows.append(dict(
                fold=fold, stage=name, feature=f, discrete=bool(disc[j]),
                mi=float(mi[j]), H_nats=H, nmi=float(nmi[j]),
                flag_raw_020=bool(mi[j] >= RAW_TAU),
                flag_nmi=flag_n,
                action=("DROP" if support == "ok" else "REVIEW") if flag_n else "keep",
            ))
        print(f"  fold {fold} | {name:<22} n={n_pos:>6} H={H:.4f} "
              f"max MI={mi.max():.4f} max NMI={nmi.max():.3f} "
              f"flags raw={int((mi >= RAW_TAU).sum())} nmi={int((nmi >= args.tau_n).sum())} "
              f"[{support}] {time.time() - t0:.0f}s", flush=True)
    return rows, ent_rows


def bootstrap_ci(X, y, disc, args):
    """Descriptive 95% intervals of NMI on all flows of each D_s (not fold-based)."""
    rng = np.random.RandomState(args.seed)
    out = []
    for s in range(1, len(STAGES)):
        sel_idx = np.where((y == 0) | (y == s))[0]
        draws = []
        for b in range(args.n_boot):
            idx = rng.choice(sel_idx, size=sel_idx.size, replace=True)
            yb = (y[idx] == s).astype(int)
            H = entropy_nats(yb)
            mi = stage_mi(X[idx], yb, disc, args.seed + b, args.n_jobs)
            draws.append(mi / H if H > 0 else np.zeros_like(mi))
            if (b + 1) % 10 == 0:
                print(f"  bootstrap {STAGES[s]}: {b + 1}/{args.n_boot}", flush=True)
        draws = np.vstack(draws)
        lo, med, hi = np.percentile(draws, [2.5, 50, 97.5], axis=0)
        for j, f in enumerate(args.feature_names):
            out.append(dict(stage=STAGES[s], feature=f, nmi_median=med[j],
                            nmi_lo95=lo[j], nmi_hi95=hi[j],
                            clearly_above=bool(lo[j] >= args.tau_n),
                            straddles=bool(lo[j] < args.tau_n <= hi[j])))
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- report
def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["stage", "feature"])
    s = g.agg(mean_nmi=("nmi", "mean"), sd_nmi=("nmi", "std"),
              mean_mi=("mi", "mean"),
              freq_flag_nmi=("flag_nmi", "mean"),
              freq_flag_raw_020=("flag_raw_020", "mean"),
              discrete=("discrete", "first")).reset_index()
    return s.sort_values(["stage", "mean_nmi"], ascending=[True, False])


def heatmap(summary: pd.DataFrame, tau_n: float, path: Path, top: int = 20):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stages = [s for s in STAGES[1:] + ["All attacks (binary)"] if s in set(summary["stage"])]
    piv = summary.pivot(index="feature", columns="stage", values="mean_nmi")[stages]
    order = piv.max(axis=1).sort_values(ascending=False).index[:top]
    piv = piv.loc[order]
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(piv) + 1.6))
    im = ax.imshow(piv.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(stages)))
    short = {"Reconnaissance": "Recon-\nnaissance", "Establish Foothold": "Establish\nfoothold",
             "Lateral Movement": "Lateral\nmovement", "Data Exfiltration": "Data\nexfiltration",
             "All attacks (binary)": "All attacks\n(binary)"}
    ax.set_xticklabels([short.get(s, s) for s in stages], fontsize=8)
    ax.set_yticks(range(len(piv)))
    ax.set_yticklabels(piv.index, fontsize=8)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v > 0.6 else "black",
                    fontweight="bold" if v >= tau_n else "normal")
    ax.set_title(f"Stage-conditional NMI, mean over folds (bold: NMI >= {tau_n:.2f})", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="NMI")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--csv-dir", type=Path, default=CSV_DIR)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "out_e1")
    ap.add_argument("--protocol", choices=["R", "H"], default="R")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--tau-n", type=float, default=DEFAULT_TAU_N,
                    help="NMI threshold (placeholder until E2 calibrates it)")
    ap.add_argument("--n-min", type=int, default=100)
    ap.add_argument("--discrete", choices=["auto", "none"], default="auto")
    ap.add_argument("--n-boot", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--quick", action="store_true", help="2 folds on a 20%% sample (smoke test)")
    args = ap.parse_args()

    t_start = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    X, y, names, groups, days, n_unknown = load_dapt(args.csv_dir)
    if args.quick:
        rng = np.random.RandomState(args.seed)
        keep = np.zeros(len(y), dtype=bool)
        for s in np.unique(y):          # keep every rare-stage flow, 20% of the rest
            idx = np.where(y == s)[0]
            keep[idx if idx.size < 1000 else rng.choice(idx, idx.size // 5, replace=False)] = True
        X, y, days = X[keep], y[keep], days[keep]
        groups = groups[keep] if groups is not None else None
        args.folds = 2
    args.feature_names = names
    disc = discrete_mask(X, args.discrete)
    counts = {STAGES[s]: int((y == s).sum()) for s in range(len(STAGES))}
    print(f"[data] {len(y):,} flows, {len(names)} features "
          f"({int(disc.sum())} discrete), unknown-stage rows dropped: {n_unknown}")
    print(f"[data] {counts}")

    folds = make_folds(y, groups, args.protocol, args.folds, args.seed)
    rows, ent = [], []
    for k, (tr, _te) in enumerate(folds):
        print(f"[fold {k}] protocol {args.protocol}, {len(tr):,} training flows", flush=True)
        r, e = audit_fold(X, y, tr, disc, args, k)
        rows += r
        ent += e
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "e1_fold_stage_feature.csv", index=False)
    pd.DataFrame(ent).to_csv(args.out / "e1_stage_entropy.csv", index=False)
    summ = summarise(df)
    summ.to_csv(args.out / "e1_selection_frequency.csv", index=False)
    heatmap(summ, args.tau_n, args.out / "e1_heatmap_nmi.png")

    if args.n_boot > 0:
        print(f"[bootstrap] {args.n_boot} resamples per stage", flush=True)
        bootstrap_ci(X, y, disc, args).to_csv(args.out / "e1_bootstrap_ci.csv", index=False)

    meta = dict(
        experiment="E1 stage-conditional LeakAudit", dataset="DAPT 2020",
        protocol=args.protocol, folds=args.folds, quick=args.quick,
        tau_raw_nats=RAW_TAU, tau_n=args.tau_n, n_min=args.n_min,
        discrete_mode=args.discrete, n_discrete=int(disc.sum()),
        n_boot=args.n_boot, seed=args.seed, n_flows=int(len(y)),
        n_features=len(names), stage_counts=counts, unknown_dropped=n_unknown,
        dropped_columns=DROP, seconds=round(time.time() - t_start, 1),
        versions=dict(python=sys.version.split()[0], sklearn=sklearn.__version__,
                      numpy=np.__version__, pandas=pd.__version__,
                      platform=platform.platform()),
    )
    (args.out / "e1_run.json").write_text(json.dumps(meta, indent=2))

    # short console summary
    print("\n[summary] features flagged in at least one fold (NMI >= %.3f):" % args.tau_n)
    for st, g in summ[summ.freq_flag_nmi > 0].groupby("stage"):
        top = ", ".join(f"{r.feature} ({r.mean_nmi:.2f}, {r.freq_flag_nmi:.0%})"
                        for r in g.head(8).itertuples())
        print(f"  {st}: {len(g)} -> {top}")
    print(f"[done] {meta['seconds']}s, outputs in {args.out}")


if __name__ == "__main__":
    main()
