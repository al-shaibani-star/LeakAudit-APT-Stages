"""Aggregate E3/E4 over seeds (Section 3.6): mean +- sd and exact McNemar tests, A0 vs A1.

Seed 0 comes from the first runs (out_e3_xgb, out_e3_mild, out_e3_dapt_full, out_e3_dapt_A1b),
seeds 1-4 from out_seeds/*_s<seed>. Paper names: A1 = code A1b (binary audit).

McNemar compares A0 with A1b on the same test flows (same dataset, model, protocol, seed, unit),
on binary correctness (attack vs normal). R, H and T units have disjoint test sets, so they are
pooled per seed; S units share their held-out normal flows, so each S unit is tested alone.
Holm correction runs over all comparisons within one protocol. Seed 0 has no saved predictions,
so the tests use seeds 1-4.

    python e3_aggregate.py [--seeds-root out_seeds] [--out out_seeds/aggregate]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
SEED0 = ["out_e3_xgb", "out_e3_mild", "out_e3_dapt_full", "out_e3_dapt_A1b"]
KEEP = {"A0", "A1b"}


def load_cells(root):
    parts = []
    for d in SEED0:
        f = HERE / d / "e3_cells.csv"
        if f.exists():
            c = pd.read_csv(f)
            parts.append(c.assign(seed=c["seed"] if "seed" in c else 0))
    for f in sorted(root.glob("*_s*/e3_cells.csv")):
        parts.append(pd.read_csv(f))
    c = pd.concat(parts, ignore_index=True)
    c = c[c.features.isin(KEEP)].drop_duplicates(["dataset", "protocol", "features", "model", "unit", "seed"])
    return c


def summarise(c):
    # mean over units within a seed first, then mean +- sd across seeds
    per_seed = c.groupby(["dataset", "model", "protocol", "features", "seed"])[
        ["binary_f1", "binary_fpr", "binary_recall", "n_features"]].mean()
    g = per_seed.groupby(["dataset", "model", "protocol", "features"])
    out = g.agg(["mean", "std"])
    out.columns = ["_".join(t) for t in out.columns]
    out["n_seeds"] = g.size()
    return out.reset_index()


def mcnemar(root):
    rows = []
    for d in sorted(root.glob("*_s*")):
        pdir = d / "pred"
        if not pdir.exists():
            continue
        seed = int(d.name.rsplit("_s", 1)[1])
        files = {f.stem: f for f in pdir.glob("*.npz")}
        groups = {}
        for stem in files:
            ds, proto, fs, rest = stem.split("_", 3)
            if fs != "A0":
                continue
            model, unit = rest.split("_", 1) if not rest.startswith("ens_smote") else ("ens_smote", rest[10:])
            other = f"{ds}_{proto}_A1b_{model}_{unit}"
            if other not in files:
                continue
            key = (ds, model, proto, seed, unit if proto == "S" else "pooled")
            groups.setdefault(key, []).append((files[stem], files[other]))
        for (ds, model, proto, s, unit), pairs in groups.items():
            b = c_ = 0
            for fa, fb in pairs:
                A, B = np.load(fa), np.load(fb)
                assert np.array_equal(A["te"], B["te"])
                truth = A["y"] != 0
                ok_a, ok_b = (A["pred"] != 0) == truth, (B["pred"] != 0) == truth
                b += int((ok_a & ~ok_b).sum())     # A0 right, A1 wrong
                c_ += int((~ok_a & ok_b).sum())    # A1 right, A0 wrong
            p = binomtest(min(b, c_), b + c_, 0.5).pvalue if b + c_ else 1.0
            rows.append(dict(dataset=ds, model=model, protocol=proto, seed=s, unit=unit,
                             a0_only=b, a1_only=c_, p=p))
    m = pd.DataFrame(rows)
    if m.empty:
        return m
    m["p_holm"] = np.nan
    for proto, idx in m.groupby("protocol").groups.items():
        p = m.loc[idx, "p"].values
        order = np.argsort(p)
        adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]).clip(max=1)
        m.loc[idx[order], "p_holm"] = adj
    m["better"] = np.where(m.a1_only > m.a0_only, "A1", "A0")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds-root", type=Path, default=HERE / "out_seeds")
    ap.add_argument("--out", type=Path, default=HERE / "out_seeds" / "aggregate")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    s = summarise(load_cells(a.seeds_root))
    s.to_csv(a.out / "e3_seed_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.round(4).to_string())
    m = mcnemar(a.seeds_root)
    m.to_csv(a.out / "e3_mcnemar.csv", index=False)
    if not m.empty:
        t = m.groupby(["dataset", "model", "protocol"]).apply(
            lambda g: pd.Series(dict(tests=len(g), sig_holm=int((g.p_holm < 0.05).sum()),
                                     a1_better_sig=int(((g.p_holm < 0.05) & (g.better == "A1")).sum()),
                                     a0_better_sig=int(((g.p_holm < 0.05) & (g.better == "A0")).sum()))),
            include_groups=False)
        t.to_csv(a.out / "e3_mcnemar_summary.csv")
        print("\n", t.to_string())


if __name__ == "__main__":
    main()
