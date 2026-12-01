"""SciAuditX follow-up analyses on DAPT 2020 (2026-11-30).

A. Prevalence-robust view of T and S (W01): per held-out unit, attack prevalence, recall (detection), FPR and
   F1; pooled unseen-stage recall over the four S units; mean FPR; balanced accuracy. Seeds 1-4, saved labels.
B. Cluster bootstrap of the audit effect (W15): A1 - A0 in mean-over-units F1, recall and FPR, resampling
   Flow-ID groups within every held-out unit (1,000 resamples per seed, seeds 1-4 pooled).
C. Random-removal control (W02): position of A1 within 20 size-matched random removals (out_rnd).
D. Threshold-free metrics (W01): ROC-AUC per unit from saved scores (out_rnd A0/A1b, out_score).
E. Threshold sensitivity (W07): audit effect at tau 0.28 / 0.34 / 0.36 (out_tau vs out_seeds).

    python e3_sciaudit_analysis.py [--parts ABCDE] [--out out_sciaudit]
"""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
MODELS = {"xgb": "XGBoost", "ens_smote": "SMOTE ensemble", "hcapt": "HCAPT-Detect"}


def pred_dirs(model, seeds=(1, 2, 3, 4)):
    sub = "xgb" if model == "xgb" else "full"
    return {s: HERE / f"out_seeds/{sub}_s{s}/pred" for s in seeds}


def unit_of(path, proto):
    return re.sub(rf".*?_{proto}_[^_]+_(?:xgb|ens_smote|hcapt|abl_\w+?)_", "", Path(path).stem)


def load_pair(d, proto, model, unit, fa="A0", fb="A1b"):
    a = np.load(d / f"dapt_{proto}_{fa}_{model}_{unit}.npz")
    b = np.load(d / f"dapt_{proto}_{fb}_{model}_{unit}.npz")
    assert np.array_equal(a["te"], b["te"])
    return a, b


def rates(y, p):
    t, q = y != 0, p != 0
    tp, fp, fn = (t & q).sum(), (~t & q).sum(), (t & ~q).sum()
    rec = tp / max(t.sum(), 1)
    fpr = fp / max((~t).sum(), 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    return rec, fpr, f1


def part_a(out):
    rows = []
    for m in MODELS:
        for s, d in pred_dirs(m).items():
            for proto in ("T", "S"):
                for f in sorted(glob.glob(str(d / f"dapt_{proto}_A0_{m}_*.npz"))):
                    unit = unit_of(f, proto)
                    a, b = load_pair(d, proto, m, unit)
                    y = a["y"]
                    for fs, z in (("A0", a), ("A1", b)):
                        rec, fpr, f1 = rates(y, z["pred"])
                        rows.append(dict(model=m, seed=s, protocol=proto, unit=unit, features=fs,
                                         n_attack=int((y != 0).sum()), n_normal=int((y == 0).sum()),
                                         prevalence=float((y != 0).mean()), recall=rec, fpr=fpr, f1=f1,
                                         tp=int(((y != 0) & (z["pred"] != 0)).sum())))
    u = pd.DataFrame(rows)
    u.to_csv(out / "a_units.csv", index=False)
    per_unit = u.groupby(["model", "protocol", "unit", "features"])[["prevalence", "recall", "fpr", "f1"]].mean()
    # pooled over units within a seed, then mean +- sd over seeds
    g = u.groupby(["model", "protocol", "features", "seed"])
    pooled = pd.DataFrame({
        "pooled_recall": g.tp.sum() / g.n_attack.sum(),
        "mean_unit_recall": g.recall.mean(),
        "mean_fpr": g.fpr.mean(),
        "mean_f1": g.f1.mean(),
    })
    pooled["balanced_acc"] = (pooled.mean_unit_recall + 1 - pooled.mean_fpr) / 2
    summ = pooled.groupby(["model", "protocol", "features"]).agg(["mean", "std"])
    summ.columns = ["_".join(c) for c in summ.columns]
    per_unit.round(4).to_csv(out / "a_per_unit.csv")
    summ.round(4).to_csv(out / "a_pooled.csv")
    print("\nA. per unit (mean over seeds 1-4)\n", per_unit.round(3).unstack("features").to_string())
    print("\nA. pooled\n", summ.round(3).to_string())


def part_b(out, B=1000):
    import e3_protocols as e3
    _, _, _, _, groups, _, _ = e3.load("dapt", False, 0)
    gcodes = pd.factorize(pd.Series(groups))[0]
    rows = []
    for m in MODELS:
        for s, d in pred_dirs(m).items():
            rng = np.random.default_rng(1000 + s)
            for proto in ("T", "S"):
                units = [unit_of(f, proto) for f in sorted(glob.glob(str(d / f"dapt_{proto}_A0_{m}_*.npz")))]
                stats = {k: np.zeros((B, len(units))) for k in ("f1", "rec", "fpr")}
                point = {k: [] for k in stats}
                for j, unit in enumerate(units):
                    a, b = load_pair(d, proto, m, unit)
                    y, pa, pb = a["y"] != 0, a["pred"] != 0, b["pred"] != 0
                    g = pd.factorize(gcodes[a["te"]])[0]
                    G = g.max() + 1
                    # per-group counts for A0 and A1: tp, fp, fn, pos, neg
                    def counts(p):
                        return np.stack([np.bincount(g, (y & p), G), np.bincount(g, (~y & p), G),
                                         np.bincount(g, (y & ~p), G), np.bincount(g, y, G), np.bincount(g, ~y, G)])
                    ca, cb = counts(pa), counts(pb)
                    W = rng.multinomial(G, np.full(G, 1 / G), size=B).astype(float)   # bootstrap group weights
                    for c, sign in ((cb, 1), (ca, -1)):
                        tp, fp, fn, pos, neg = (W @ c[i] for i in range(5))
                        stats["f1"][:, j] += sign * 2 * tp / np.maximum(2 * tp + fp + fn, 1)
                        stats["rec"][:, j] += sign * tp / np.maximum(pos, 1)
                        stats["fpr"][:, j] += sign * fp / np.maximum(neg, 1)
                    for k, f in (("f1", 2), ("rec", 0), ("fpr", 1)):
                        point[k].append(rates(a["y"], b["pred"])[f] - rates(a["y"], a["pred"])[f])
                for k in stats:
                    draws = stats[k].mean(1)
                    rows.append(dict(model=m, seed=s, protocol=proto, metric=k, point=np.mean(point[k]),
                                     draws=draws))
    r = pd.DataFrame(rows)
    out_rows = []
    for (m, proto, k), g in r.groupby(["model", "protocol", "metric"]):
        allb = np.concatenate(g.draws.values)
        out_rows.append(dict(model=m, protocol=proto, metric=k, effect_pp=100 * g.point.mean(),
                             ci_lo_pp=100 * np.percentile(allb, 2.5), ci_hi_pp=100 * np.percentile(allb, 97.5)))
    res = pd.DataFrame(out_rows)
    res.round(2).to_csv(out / "b_cluster_bootstrap.csv", index=False)
    print("\nB. cluster bootstrap, A1 - A0 (pp), Flow-ID groups, seeds 1-4 pooled\n", res.round(2).to_string())


def part_c(out):
    cells = [pd.read_csv(f) for f in glob.glob(str(HERE / "out_rnd/*_s*/e3_cells.csv"))]
    if not cells:
        print("C: no random-removal results yet")
        return
    c = pd.concat(cells, ignore_index=True)
    c["kind"] = np.where(c.features.str.startswith("RND"), "random", c.features)
    # per seed: mean over units (as in the paper), then compare A1b with each random draw
    per = c.groupby(["model", "protocol", "seed", "features", "kind"])[["binary_f1", "binary_recall", "binary_fpr"]].mean().reset_index()
    rows = []
    for (m, proto), g in per.groupby(["model", "protocol"]):
        a0 = g[g.kind == "A0"].binary_f1.mean()
        a1 = g[g.kind == "A1b"]
        rnd = g[g.kind == "random"]
        pct = np.mean([(rnd[rnd.seed == s].binary_f1 < a1[a1.seed == s].binary_f1.iloc[0]).mean()
                       for s in a1.seed.unique() if (rnd.seed == s).any()])
        rows.append(dict(model=m, protocol=proto, seeds=a1.seed.nunique(), draws_per_seed=int(rnd.groupby("seed").size().mean()),
                         A0_f1=a0, A1_f1=a1.binary_f1.mean(), random_f1_mean=rnd.binary_f1.mean(),
                         random_f1_p05=rnd.binary_f1.quantile(.05), random_f1_p95=rnd.binary_f1.quantile(.95),
                         A1_percentile=100 * pct,
                         A0_fpr=g[g.kind == "A0"].binary_fpr.mean(), A1_fpr=a1.binary_fpr.mean(), random_fpr_mean=rnd.binary_fpr.mean(),
                         A0_recall=g[g.kind == "A0"].binary_recall.mean(), A1_recall=a1.binary_recall.mean(),
                         random_recall_mean=rnd.binary_recall.mean()))
    res = pd.DataFrame(rows)
    res.round(4).to_csv(out / "c_random_removal.csv", index=False)
    print("\nC. random-removal control\n", res.round(3).to_string())


def part_d(out):
    rows = []
    for f in sorted(glob.glob(str(HERE / "out_rnd/xgb_s*/pred/*_A0_*.npz")) + glob.glob(str(HERE / "out_score/*/pred/*_A0_*.npz"))):
        p = Path(f)
        mm = re.match(r"(\w+?)_([RTS])_A0_(xgb|ens_smote|hcapt)_(.+)", p.stem)
        ds, proto, m, unit = mm.groups()
        if proto == "R":
            continue
        seed = int(re.search(r"_s(\d+)", str(p.parent.parent)).group(1))
        for fs in ("A0", "A1b"):
            z = np.load(p.parent / f"{ds}_{proto}_{fs}_{m}_{unit}.npz")
            y = z["y"] != 0
            if len(z["score"]) == 0 or y.all() or (~y).all():
                continue
            rec, fpr, f1 = rates(z["y"], z["pred"])
            rows.append(dict(dataset=ds, protocol=proto, model=m, unit=unit, seed=seed, features=fs,
                             roc_auc=roc_auc_score(y, z["score"]), recall=rec, fpr=fpr, f1=f1))
    if not rows:
        print("D: no scored predictions yet")
        return
    r = pd.DataFrame(rows)
    r.to_csv(out / "d_units.csv", index=False)
    s = r.groupby(["dataset", "protocol", "model", "features"])[["roc_auc", "recall", "fpr", "f1"]].mean().unstack("features")
    s.round(4).to_csv(out / "d_threshold_free.csv")
    print("\nD. threshold-free (mean over units and seeds)\n", s.round(3).to_string())


def part_e(out):
    base = pd.read_csv(HERE / "out_seeds/aggregate/e3_seed_summary.csv")
    base = base[base.model == "xgb"].set_index(["dataset", "protocol", "features"])
    rows = []
    for tau in ("0.28", "0.36"):
        cells = [pd.read_csv(f) for f in glob.glob(str(HERE / f"out_tau/t{tau}_s*/e3_cells.csv"))]
        if not cells:
            continue
        c = pd.concat(cells)
        g = c.groupby(["dataset", "protocol", "seed"])[["binary_f1", "binary_fpr", "n_features"]].mean().groupby(["dataset", "protocol"]).mean()
        for (ds, proto), r in g.iterrows():
            a0 = base.loc[(ds, proto, "A0")]
            a1 = base.loc[(ds, proto, "A1b")]
            rows.append(dict(dataset=ds, protocol=proto, tau=float(tau), n_features=r.n_features,
                             audit_effect_pp=100 * (r.binary_f1 - a0.binary_f1_mean),
                             audit_effect_034_pp=100 * (a1.binary_f1_mean - a0.binary_f1_mean),
                             fpr=r.binary_fpr, n_seeds=int(c[(c.dataset == ds) & (c.protocol == proto)].seed.nunique())))
    if not rows:
        print("E: no threshold-sensitivity results yet")
        return
    res = pd.DataFrame(rows)
    res.round(3).to_csv(out / "e_tau_sensitivity.csv", index=False)
    print("\nE. threshold sensitivity (XGBoost)\n", res.round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="ABCDE")
    ap.add_argument("--out", type=Path, default=HERE / "out_sciaudit")
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True)
    for k, fn in zip("ABCDE", (part_a, part_b, part_c, part_d, part_e)):
        if k in a.parts:
            fn(a.out)
