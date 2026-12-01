"""
E3 - Deployment-aware protocols for HCAPT-Detect (Sections 3.4 and 3.5 of the follow-up paper).

Runs the detection pipeline under four protocols and two feature sets, so the same script
serves E3 (protocol effect, --features A0) and E4 (the 2 x 2 design, --features A0,A1).

Protocols (Section 3.4)
  R  stratified 5-fold over flows                                        all datasets
  H  stratified group 5-fold, group = Flow ID (DAPT) or source IP (ToN)  dapt, ton
  T  chronological: leave-one-capture-day-out (DAPT, CIC);               dapt, cic, unsw
     official train/test files (UNSW-NB15)
  S  stage / attack-type held out, binary: train on normal + all other   dapt, ton
     classes, test on the unseen class + held-out normal
     (on DAPT 2020, S and T largely coincide: each stage was captured on one day)

Feature sets (Section 3.5)
  A0  schema-filtered published features
  A1  A0 minus the stage-conditional audit drop list, recomputed on EVERY training fold:
      a feature is dropped when NMI(X_j; Y_s) >= tau_N for any class s with >= n_min
      training flows (tau_N = 0.34 from E2). Classes below n_min are not used to drop.
  A1m milder: drop only if a strict majority of the audited classes flag the feature
  A1b milder: drop only if the binary attack-vs-normal audit flags the feature

Models (Section 3.5)
  xgb        single XGBoost (reference)
  ens_smote  SMOTE top-up + RF/XGBoost/DNN soft vote (strongest configuration in the GAN paper)
  hcapt      HCAPT-Detect as corrected in the GAN paper: WGAN-GP top-up for classes with
             >= 1,000 training flows and SMOTE otherwise, RF/XGBoost/DNN soft vote, then the
             LightGBM risk scorer (odd-indexed features) and the Zero-Trust CHALLENGE rule with
             the pre-declared thresholds (high_conf 0.85, high_risk 0.70)
  abl        2 x 2 ablation of HCAPT-Detect from one fit per fold: abl_none (SMOTE ensemble),
             abl_zt (SMOTE ensemble + Zero-Trust), abl_gan (GAN top-up ensemble, no Zero-Trust),
             abl_full (GAN top-up + Zero-Trust = hcapt). Both arms share the same risk scorer.
  Every fitted object (encoders, scaler, audit, top-up, generator, learners, validator) sees the
  training portion of the fold only. Multi-class (stage / attack type) for R, H, T; binary for S.

Reuses: revision/r08_dapt_stages.py (fit_predict, wilson), revision/r14_iot_corpora.py (topup,
encode), src/zero_trust.py (RiskScorer) and revision/r02_tables_nslkdd.py (zt_policy).

Usage (PowerShell, from this folder):
    python e3_protocols.py --quick                                   # DAPT, xgb, 2 folds, 20% sample
    python e3_protocols.py --datasets dapt --models xgb,ens_smote,hcapt
    python e3_protocols.py --datasets dapt,ton,unsw,cic --models xgb  # fast pass over all
    python e3_protocols.py --features A0,A1                           # E4: the 2 x 2 design

Outputs (in --out, default ./out_e3), appended as each cell finishes so a run can resume:
    e3_cells.csv      one row per dataset x protocol x feature set x model x fold/held-out unit
    e3_stage.csv      per-class recall (and detected-as-attack rate) with Wilson intervals
    e3_dropped.csv    per fold: features dropped by the A1 audit
    e3_summary.csv    pooled per dataset x protocol x feature set x model
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import zlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

HERE = Path(__file__).parent
import os
# Set HCAPT_DIR to a checkout of the HCAPT-Detect code (revision/ and src/).
IMPL = Path(os.environ.get("HCAPT_DIR", HERE.resolve().parent / "HCAPT-Detec"))
REV = IMPL / "revision"
sys.path.insert(0, str(REV))
sys.path.insert(0, str(IMPL / "src"))

import rev_common as rc                                            # noqa: E402
from r08_dapt_stages import fit_predict, wilson, release_gpu       # noqa: E402
from r14_iot_corpora import topup, TON_DROP                        # noqa: E402
from r02_tables_nslkdd import zt_policy, DEFAULT_ZT                # noqa: E402
import zero_trust as zt                                            # noqa: E402

_spec = importlib.util.spec_from_file_location("e1", HERE / "e1_stage_nmi.py")
e1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e1)

DATA = IMPL / "data"
PROTOCOLS = {"dapt": "RHTS", "ton": "RHS", "unsw": "RT", "cic": "RT"}
SUPPORT = rc.SUPPORT_THRESHOLD        # 1,000: WGAN-GP at or above, SMOTE below


# --------------------------------------------------------------------------- data
def load(name, quick, seed):
    """Return X (float32), y (int class), classes, groups, time key, official split mask."""
    groups = tkey = official_test = None
    if name == "dapt":
        X, y, feats, groups, tkey, _ = e1.load_dapt(e1.CSV_DIR)
        classes = e1.STAGES
    elif name == "ton":
        df = pd.read_csv(DATA / "ton-iot" / "network" / "train_test_network.csv", low_memory=False)
        types = df["type"].astype(str).str.strip().str.lower()
        classes = ["normal"] + sorted(t for t in types.unique() if t != "normal")
        y = types.map({c: i for i, c in enumerate(classes)}).values.astype(int)
        groups = df["src_ip"].astype(str).values
        F = df.drop(columns=TON_DROP + ["label", "type"])
        X, feats = encode_all(F)
    elif name == "unsw":
        d = DATA / "UNSW-NB15"
        tr = pd.read_csv(d / "UNSW_NB15_training-set.csv", low_memory=False, encoding="utf-8-sig")
        te = pd.read_csv(d / "UNSW_NB15_testing-set.csv", low_memory=False, encoding="utf-8-sig")
        df = pd.concat([tr, te], ignore_index=True)
        df.columns = [c.strip().lstrip("\ufeff").lower() for c in df.columns]
        official_test = np.r_[np.zeros(len(tr), bool), np.ones(len(te), bool)]
        cat = df["attack_cat"].astype(str).str.strip().replace({"": "Normal", "nan": "Normal"})
        classes = ["Normal"] + sorted(c for c in cat.unique() if c != "Normal")
        y = cat.map({c: i for i, c in enumerate(classes)}).values.astype(int)
        X, feats = encode_all(df.drop(columns=["id", "label", "attack_cat"]))
    elif name == "cic":
        parts = []
        rng = np.random.RandomState(seed)
        for f in sorted((DATA / "cic-ids-2017" / "ml-csv").glob("*.csv")):
            # random 60,000 rows per file, read without loading the whole file (memory cap)
            with open(f, "rb") as fh:
                n_rows = sum(1 for _ in fh) - 1
            keep = np.sort(rng.choice(n_rows, size=min(n_rows, 60_000), replace=False))
            chunks, start = [], 0
            for ch in pd.read_csv(f, encoding="latin-1", chunksize=100_000, low_memory=True):
                stop = start + len(ch)
                sel = keep[(keep >= start) & (keep < stop)] - start
                chunks.append(ch.iloc[sel])
                start = stop
            dd = pd.concat(chunks, ignore_index=True)
            dd.columns = [c.strip() for c in dd.columns]
            dd["_day"] = f.name.split("-")[0]
            parts.append(dd)
        df = pd.concat(parts, ignore_index=True)
        lab = df["Label"].astype(str).str.strip()
        lab = lab.where(lab.str.upper() != "BENIGN", "BENIGN")
        classes = ["BENIGN"] + sorted(c for c in lab.unique() if c != "BENIGN")
        y = lab.map({c: i for i, c in enumerate(classes)}).values.astype(int)
        tkey = df["_day"].values
        X, feats = encode_all(df.drop(columns=["Label", "_day"]))
    else:
        raise ValueError(name)
    if quick:
        rng = np.random.RandomState(seed)
        keep = np.zeros(len(y), bool)
        for c in np.unique(y):
            idx = np.flatnonzero(y == c)
            keep[idx if idx.size < 1000 else rng.choice(idx, idx.size // 5, replace=False)] = True
        X, y = X[keep], y[keep]
        groups = groups[keep] if groups is not None else None
        tkey = tkey[keep] if tkey is not None else None
        official_test = official_test[keep] if official_test is not None else None
    return np.asarray(X, np.float32), y, list(classes), list(feats), groups, tkey, official_test


def encode_all(F: pd.DataFrame):
    """Numeric coercion; object columns become integer codes. The code book is global, but codes
    are arbitrary labels and tree learners only split on them, so no label information enters."""
    out, names = [], []
    for c in F.columns:
        s = F[c]
        if s.dtype == object:
            num = pd.to_numeric(s, errors="coerce")
            v = num.values if num.notna().mean() > 0.5 else pd.Categorical(s.astype(str)).codes
        else:
            v = pd.to_numeric(s, errors="coerce").values
        out.append(np.nan_to_num(np.asarray(v, np.float64), nan=0.0, posinf=0.0, neginf=0.0))
        names.append(c)
    X = np.clip(np.column_stack(out), -1e12, 1e12)
    return X, names


# --------------------------------------------------------------------------- splits
def splits_for(proto, y, groups, tkey, official_test, classes, seed):
    """Yield (unit, train_idx, test_idx, binary) per protocol."""
    if proto == "R":
        for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y)):
            yield f"fold{f}", tr, te, False
    elif proto == "H":
        for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(y, y, groups)):
            yield f"fold{f}", tr, te, False
    elif proto == "T":
        if official_test is not None:
            yield "official", np.flatnonzero(~official_test), np.flatnonzero(official_test), False
            return
        for day in pd.unique(tkey):
            te = tkey == day
            if (y[te] != 0).sum() == 0:
                continue                        # benign-only day: no attack to detect
            yield f"day-{day}", np.flatnonzero(~te), np.flatnonzero(te), True
    elif proto == "S":
        normal = np.flatnonzero(y == 0)
        if groups is not None:                  # held-out normal = whole groups
            from sklearn.model_selection import GroupShuffleSplit
            a, b = next(GroupShuffleSplit(1, test_size=0.2, random_state=seed).split(normal, groups=groups[normal]))
        else:
            perm = np.random.RandomState(seed).permutation(normal.size)
            a, b = perm[: int(0.8 * normal.size)], perm[int(0.8 * normal.size):]
        ntr, nte = normal[a], normal[b]
        for c in range(1, len(classes)):
            att, others = np.flatnonzero(y == c), np.flatnonzero((y != 0) & (y != c))
            yield f"unseen-{classes[c]}", np.r_[ntr, others], np.r_[nte, att], True


# --------------------------------------------------------------------------- A1 audit
def _nmi(Xs, yb, disc, seed):
    """NMI = MI / H(Y) for a binary target, on at most 50,000 rows (published sample cap)."""
    if len(yb) > 50_000:
        idx = np.random.RandomState(seed).choice(len(yb), 50_000, replace=False)
        Xs, yb = Xs[idx], yb[idx]
    H = e1.entropy_nats(yb)
    if H <= 0:
        return None
    return e1.stage_mi(Xs, yb, disc, seed, 6) / H      # 6 workers: each copies the data


A1_RULES = {"A1": "union", "A1m": "majority", "A1b": "binary"}


def audit_drops(Xtr, ytr, tau_n, n_min, seed, rules):
    """Stage-conditional NMI audit on the training fold (E1 method, calibrated tau_N).

    union    (A1):  drop a feature flagged for ANY attack class with >= n_min training flows
    majority (A1m): drop it only if a strict majority of those audited classes flag it
    binary   (A1b): drop it only if the attack-vs-normal audit flags it
    Returns {feature-set name: sorted list of dropped column indices}.
    """
    disc = e1.discrete_mask(Xtr, "auto")
    out = {}
    if {"A1", "A1m"} & set(rules):
        flags = []
        for s in np.unique(ytr):
            if s == 0 or (ytr == s).sum() < n_min:
                continue
            sel = (ytr == 0) | (ytr == s)
            nmi = _nmi(Xtr[sel], (ytr[sel] == s).astype(int), disc, seed)
            if nmi is not None:
                flags.append(nmi >= tau_n)
        F = np.array(flags).reshape(-1, Xtr.shape[1])
        if "A1" in rules:
            out["A1"] = np.flatnonzero(F.any(0)).tolist()
        if "A1m" in rules:
            out["A1m"] = np.flatnonzero(F.sum(0) > len(F) / 2).tolist() if len(F) else []
    if "A1b" in rules:
        nmi = _nmi(Xtr, (ytr != 0).astype(int), disc, seed)
        out["A1b"] = [] if nmi is None else np.flatnonzero(nmi >= tau_n).tolist()
    return out


# --------------------------------------------------------------------------- models
ABL = ["abl_none", "abl_zt", "abl_gan", "abl_full"]   # 2 x 2 ablation: GAN top-up x Zero-Trust step


def model_names(m):
    """Result names a --models entry produces (abl yields the four ablation corners)."""
    return ABL if m == "abl" else [m]


def _gan_topup(Xtr, ytr, k, seed, gan_epochs):
    """WGAN-GP top-up among classes with >= SUPPORT flows, then SMOTE for the rest."""
    counts = np.bincount(ytr, minlength=k)
    big = [c for c in range(k) if counts[c] >= SUPPORT]
    Xa, ya = Xtr, ytr
    if len(big) > 1:
        sel = np.isin(ytr, big)
        remap = {c: i for i, c in enumerate(big)}
        Xg, yg = topup("wgan", Xtr[sel], np.vectorize(remap.get)(ytr[sel]), len(big), seed, gan_epochs)
        back = np.array(big)
        Xa, ya = np.vstack([Xtr, Xg[sel.sum():]]), np.r_[ytr, back[yg[sel.sum():]]]
    return topup("smote", Xa, ya, k, seed, gan_epochs)


def _risk(Xtr, ytr, Xte, seed):
    """Zero-Trust risk scores: LightGBM on odd-indexed features, real training rows only."""
    n_val = max(1, int(0.2 * len(ytr)))
    perm = np.random.RandomState(seed).permutation(len(ytr))
    va, fi = perm[:n_val], perm[n_val:]
    zt.SEED = seed
    risk = zt.RiskScorer(feature_indices=list(range(1, Xtr.shape[1], 2)))
    risk.fit(Xtr[fi], ytr[fi], Xtr[va], ytr[va])
    return risk.predict_risk(Xte)


def _zt(p, r):
    return zt_policy(p, r, DEFAULT_ZT["high_conf"], DEFAULT_ZT["high_risk"])[1]


def run_model(model, Xtr, ytr, Xte, k, seed, gan_epochs):
    """Return (probabilities, final labels) on the test rows; for "abl", a dict name -> labels."""
    ens = dict(rf_kw={"max_samples": 50_000, "n_jobs": 8})
    if model == "xgb":
        p = fit_predict("xgb", Xtr, ytr, Xte, k, seed)
        return p, p.argmax(1)
    if model == "ens_smote":
        Xa, ya = topup("smote", Xtr, ytr, k, seed, gan_epochs)
        p = fit_predict("ens", Xa, ya, Xte, k, seed, **ens)
        return p, p.argmax(1)
    if model == "hcapt":
        Xa, ya = _gan_topup(Xtr, ytr, k, seed, gan_epochs)
        p = fit_predict("ens", Xa, ya, Xte, k, seed, **ens)
        return p, _zt(p, _risk(Xtr, ytr, Xte, seed))
    if model == "abl":
        Xa, ya = topup("smote", Xtr, ytr, k, seed, gan_epochs)
        ps = fit_predict("ens", Xa, ya, Xte, k, seed, **ens)
        release_gpu()
        Xa, ya = _gan_topup(Xtr, ytr, k, seed, gan_epochs)
        pg = fit_predict("ens", Xa, ya, Xte, k, seed, **ens)
        del Xa, ya
        r = _risk(Xtr, ytr, Xte, seed)
        return {"abl_none": ps.argmax(1), "abl_zt": _zt(ps, r), "abl_gan": pg.argmax(1), "abl_full": _zt(pg, r)}
    raise ValueError(model)


# --------------------------------------------------------------------------- metrics
def cell_metrics(y_true, pred, binary):
    yt = (y_true != 0).astype(int)
    yp = (pred != 0).astype(int)
    m = rc.binary_metrics(yt, yp)
    out = dict(binary_f1=m["f1"], binary_recall=m["recall"], binary_fpr=m["fpr"],
               n_test=int(len(y_true)), n_attack=int(yt.sum()))
    if not binary:
        cls = np.unique(y_true)
        f1s = [2 * ((pred == c) & (y_true == c)).sum() / max((pred == c).sum() + (y_true == c).sum(), 1)
               for c in cls]
        out["macro_f1_class"] = float(np.mean(f1s))
    return out


def append(df_row, path):
    new = pd.DataFrame([df_row] if isinstance(df_row, dict) else df_row)
    if path.exists():
        cols = pd.read_csv(path, nrows=0).columns.tolist()
        if [c for c in new.columns if c not in cols]:  # a row brings a new column: rewrite with the union
            pd.concat([pd.read_csv(path), new], ignore_index=True).to_csv(path, index=False)
            return
        new = new.reindex(columns=cols)
    new.to_csv(path, mode="a", header=not path.exists(), index=False)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--datasets", default="dapt,ton,unsw,cic")
    ap.add_argument("--protocols", default="RHTS", help="subset of R, H, T, S")
    ap.add_argument("--features", default="A0", help="comma list of A0, A1 (union), A1m (majority), A1b (binary audit)")
    ap.add_argument("--models", default="xgb,ens_smote,hcapt")
    ap.add_argument("--tau-n", type=float, default=0.34)
    ap.add_argument("--n-min", type=int, default=100)
    ap.add_argument("--gan-epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=HERE / "out_e3")
    ap.add_argument("--rnd-draws", type=int, default=0,
                    help="random-removal control: N feature sets RNDxx, each dropping as many random columns as A1b")
    ap.add_argument("--quick", action="store_true", help="DAPT only, 20%% sample, first 2 units per protocol")
    args = ap.parse_args()
    if args.quick:   # smaller data only; models and --out stay as given
        args.datasets = "dapt"
        if args.out == HERE / "out_e3":
            args.out = HERE / "out_e3_quick"
    args.out.mkdir(parents=True, exist_ok=True)
    cells_csv, stage_csv, drop_csv = (args.out / n for n in ("e3_cells.csv", "e3_stage.csv", "e3_dropped.csv"))
    done = set()
    if cells_csv.exists():
        prev = pd.read_csv(cells_csv)
        done = set(zip(prev.dataset, prev.protocol, prev.features, prev.model, prev.unit))
    models, feats_sets = args.models.split(","), args.features.split(",")
    feats_sets += [f"RND{r:02d}" for r in range(args.rnd_draws)]
    (args.out / "e3_run.json").write_text(json.dumps(vars(args) | {"out": str(args.out)}, indent=2))

    for name in args.datasets.split(","):
        t0 = time.time()
        X, y, classes, fnames, groups, tkey, off = load(name, args.quick, args.seed)
        k = len(classes)
        print(f"\n=== {name}: {len(y):,} rows, {X.shape[1]} features, {k} classes "
              f"{np.bincount(y, minlength=k).tolist()} ({time.time() - t0:.0f}s)", flush=True)
        for proto in PROTOCOLS[name]:
            if proto not in args.protocols:
                continue
            units = list(splits_for(proto, y, groups, tkey, off, classes, args.seed))
            if args.quick:
                units = units[:2]
            for unit, tr, te, binary in units:
                ytr = (y[tr] != 0).astype(int) if binary else y[tr]
                kk = 2 if binary else k
                todo = [fs for fs in feats_sets
                        if any((name, proto, fs, n, unit) not in done for m in models for n in model_names(m))]
                rules = [fs for fs in todo if fs in A1_RULES]
                if any(fs.startswith("RND") for fs in todo) and "A1b" not in rules:
                    rules.append("A1b")
                drops = {fs: [] for fs in feats_sets}
                if rules:
                    drops.update(audit_drops(X[tr], y[tr], args.tau_n, args.n_min, args.seed, rules))
                    for fs in [f for f in feats_sets if f.startswith("RND")]:
                        rr = np.random.RandomState((args.seed * 1_000_003 + zlib.crc32(unit.encode())
                                                    + int(fs[3:]) * 7919) % (2 ** 31))
                        drops[fs] = sorted(rr.choice(X.shape[1], len(drops["A1b"]), replace=False).tolist())
                    for fs in rules:
                        append(dict(dataset=name, protocol=proto, unit=unit, rule=A1_RULES[fs],
                                    n_dropped=len(drops[fs]),
                                    dropped="; ".join(fnames[j] for j in drops[fs])), drop_csv)
                for fs in feats_sets:
                    cols = np.setdiff1d(np.arange(X.shape[1]), drops[fs])
                    for m0 in models:
                        if all((name, proto, fs, n, unit) in done for n in model_names(m0)):
                            continue
                        t1 = time.time()
                        try:
                            out = run_model(m0, X[tr][:, cols], ytr, X[te][:, cols], kk,
                                            args.seed, args.gan_epochs)
                        except Exception as exc:                       # noqa: BLE001
                            print(f"  {proto} {unit} {fs} {m0}: FAILED {type(exc).__name__}: {exc}", flush=True)
                            continue
                        finals = out if isinstance(out, dict) else {m0: out[1]}
                        for m, final in finals.items():
                            if (name, proto, fs, m, unit) in done:
                                continue
                            yte = y[te]
                            met = (cell_metrics((yte != 0).astype(int), final, True) if binary
                                   else cell_metrics(yte, final, False))
                            row = dict(dataset=name, protocol=proto, features=fs, model=m, unit=unit, seed=args.seed,
                                       n_features=len(cols), seconds=round(time.time() - t1, 1), **met)
                            pred_dir = args.out / "pred"           # per-sample predictions for McNemar
                            pred_dir.mkdir(exist_ok=True)
                            np.savez_compressed(pred_dir / f"{name}_{proto}_{fs}_{m}_{unit}.npz",
                                                te=np.asarray(te, np.int32), y=yte.astype(np.int16),
                                                pred=np.asarray(final).astype(np.int16),
                                                score=(1 - out[0][:, 0]).astype(np.float32) if not isinstance(out, dict)
                                                else np.zeros(0, np.float32))
                            append(row, cells_csv)
                            srows = []
                            for c in range(1, k):
                                msk = yte == c
                                if not msk.any():
                                    continue
                                det = wilson(int((final[msk] != 0).sum()), int(msk.sum()))
                                cor = wilson(int((final[msk] == c).sum()), int(msk.sum())) if not binary else (np.nan,) * 3
                                srows.append(dict(dataset=name, protocol=proto, features=fs, model=m, unit=unit, seed=args.seed,
                                                  cls=classes[c], n=int(msk.sum()),
                                                  detected=det[0], det_lo=det[1], det_hi=det[2],
                                                  class_recall=cor[0]))
                            append(srows, stage_csv)
                            release_gpu()
                            print(f"  {proto} {unit:<24} {fs} {m:<9} F1={met['binary_f1']:.4f} "
                                  f"FPR={met['binary_fpr']:.4f} feats={len(cols)} ({row['seconds']:.0f}s)", flush=True)

    # pooled summary: mean over folds / held-out units
    c = pd.read_csv(cells_csv)
    num = [x for x in ("binary_f1", "binary_recall", "binary_fpr", "macro_f1_class", "n_features") if x in c]
    summ = c.groupby(["dataset", "protocol", "features", "model"])[num].agg(["mean", "std"]).round(4)
    summ.columns = ["_".join(t) for t in summ.columns]
    summ.reset_index().to_csv(args.out / "e3_summary.csv", index=False)
    print("\n" + summ[[x for x in summ.columns if x.startswith(("binary_f1", "binary_fpr"))]].to_string())


if __name__ == "__main__":
    main()
