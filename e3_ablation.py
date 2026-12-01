"""Aggregate the 2 x 2 ablation of HCAPT-Detect (GAN top-up x Zero-Trust step) over seeds.

Reads out_abl/abl_s<seed>/ (written by run_ablation.sh). For each feature set and protocol it reports
binary F1, recall and FPR (mean +- sd over seeds) for the four corners, the two main effects and their
interaction in percentage points of F1, and exact McNemar tests (Holm within protocol) for
  GAN effect:  abl_none vs abl_gan   (no Zero-Trust)
  ZT effect:   abl_gan  vs abl_full  (with the GAN top-up)
  audit gain:  A0 vs A1b for each corner
R and T folds have disjoint test sets and are pooled within a seed; S units are tested one by one.

    python e3_ablation.py [--root out_abl] [--out out_abl/aggregate]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
CORNERS = ["abl_none", "abl_zt", "abl_gan", "abl_full"]
LABEL = {"abl_none": "SMOTE ensemble", "abl_zt": "SMOTE + Zero-Trust",
         "abl_gan": "GAN top-up ensemble", "abl_full": "GAN + Zero-Trust (HCAPT-Detect)"}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order]).clip(max=1)
    out = np.empty_like(p)
    out[order] = adj
    return out


def summarise(c):
    per_seed = c.groupby(["features", "protocol", "model", "seed"])[["binary_f1", "binary_recall", "binary_fpr"]].mean()
    g = per_seed.groupby(["features", "protocol", "model"])
    s = g.agg(["mean", "std"])
    s.columns = ["_".join(t) for t in s.columns]
    s["n_seeds"] = g.size()
    f1 = per_seed["binary_f1"].unstack("model")          # rows: features, protocol, seed
    eff = pd.DataFrame({
        "gan_effect_pp": 100 * ((f1.abl_gan - f1.abl_none) + (f1.abl_full - f1.abl_zt)) / 2,
        "zt_effect_pp": 100 * ((f1.abl_zt - f1.abl_none) + (f1.abl_full - f1.abl_gan)) / 2,
        "interaction_pp": 100 * ((f1.abl_full - f1.abl_zt) - (f1.abl_gan - f1.abl_none)),
    })
    e = eff.groupby(["features", "protocol"]).agg(["mean", "std"])
    e.columns = ["_".join(t) for t in e.columns]
    return s.reset_index(), e.reset_index()


def mcnemar(root):
    rows = []
    for d in sorted(p for p in root.glob("abl_s*") if p.is_dir()):
        seed = int(d.name.rsplit("_s", 1)[1])
        files = {f.stem: f for f in (d / "pred").glob("*.npz")}

        def key(ds, proto, fs, m, unit):
            return f"{ds}_{proto}_{fs}_{m}_{unit}"

        units = sorted({(s.split("_")[1], s.split("_")[2], s.split("_", 5)[5]) for s in files})
        pairs = [("gan", "A0", "abl_none", "A0", "abl_gan"), ("gan", "A1b", "abl_none", "A1b", "abl_gan"),
                 ("zt", "A0", "abl_gan", "A0", "abl_full"), ("zt", "A1b", "abl_gan", "A1b", "abl_full")]
        pairs += [("audit", m, m, "A1b", m) for m in CORNERS]    # (A0, m) vs (A1b, m)
        for test, fa, ma, fb, mb in pairs:
            fa = "A0" if test == "audit" else fa
            groups = {}
            for proto, fs, unit in units:
                if fs != fa:
                    continue
                a, b = key("dapt", proto, fa, ma, unit), key("dapt", proto, fb, mb, unit)
                if a in files and b in files:
                    groups.setdefault((proto, unit if proto == "S" else "pooled"), []).append((files[a], files[b]))
            for (proto, unit), prs in groups.items():
                n01 = n10 = 0
                for f_a, f_b in prs:
                    A, B = np.load(f_a), np.load(f_b)
                    assert np.array_equal(A["te"], B["te"])
                    truth = A["y"] != 0
                    ok_a, ok_b = (A["pred"] != 0) == truth, (B["pred"] != 0) == truth
                    n10 += int((ok_a & ~ok_b).sum())
                    n01 += int((~ok_a & ok_b).sum())
                p = binomtest(min(n10, n01), n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
                rows.append(dict(test=test, features=fb if test != "audit" else ma, protocol=proto, seed=seed,
                                 unit=unit, first_only=n10, second_only=n01, p=p))
    m = pd.DataFrame(rows)
    if m.empty:
        return m
    m["p_holm"] = np.nan
    for (_t, _proto), idx in m.groupby(["test", "protocol"]).groups.items():
        m.loc[idx, "p_holm"] = holm(m.loc[idx, "p"].values)
    m["better"] = np.where(m.second_only > m.first_only, "second", "first")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=HERE / "out_abl")
    ap.add_argument("--out", type=Path, default=HERE / "out_abl" / "aggregate")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    c = pd.concat([pd.read_csv(f) for f in sorted(a.root.glob("abl_s*/e3_cells.csv"))], ignore_index=True)
    c = c[c.model.isin(CORNERS)]
    s, e = summarise(c)
    s.to_csv(a.out / "abl_summary.csv", index=False)
    e.to_csv(a.out / "abl_effects.csv", index=False)
    pd.set_option("display.width", 220)
    print(s.round(4).to_string(), "\n\n", e.round(2).to_string())
    m = mcnemar(a.root)
    m.to_csv(a.out / "abl_mcnemar.csv", index=False)
    if not m.empty:
        t = m.groupby(["test", "features", "protocol"]).apply(
            lambda g: pd.Series(dict(tests=len(g), sig=int((g.p_holm < 0.05).sum()),
                                     second_better=int(((g.p_holm < 0.05) & (g.better == "second")).sum()),
                                     first_better=int(((g.p_holm < 0.05) & (g.better == "first")).sum()))),
            include_groups=False)
        t.to_csv(a.out / "abl_mcnemar_summary.csv")
        print("\n", t.to_string())
    st = pd.concat([pd.read_csv(f) for f in sorted(a.root.glob("abl_s*/e3_stage.csv"))], ignore_index=True)
    st = st[(st.protocol == "S") & st.model.isin(CORNERS)]
    if not st.empty:
        per = st.groupby(["features", "model", "cls", "seed"]).detected.mean().groupby(["features", "model", "cls"]).agg(["mean", "std"])
        per.to_csv(a.out / "abl_stage_S.csv")
        print("\n", per.round(3).unstack("model").to_string())


if __name__ == "__main__":
    main()
