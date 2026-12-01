"""Publication figures (v2) for the stage-aware LeakAudit paper.

Writes PNG (300 dpi) and PDF to figures_v2/:
  fig01_workflow      methodology overview with four phase panels (Graphviz)
  fig02_protocols     schematic of protocols R, H, T, S
  fig03_design        2 x 2 audit x protocol design and 2 x 2 ablation, with measured F1
  fig04_e1_audit      stage-conditional NMI heatmap + flag counts under three thresholds
  fig05_e2_calib      Youden J curves, screen comparison, stage-level injection
  fig06_protocols     protocol effect (A0): DAPT 2020 models and other datasets
  fig07_audit_rules   audit rules under protocol R (seed 0)
  fig08_audit_effect  A0 vs A1 by protocol and model
  fig09_stages        unseen-stage detection, A0 vs A1, per model
  fig10_ablation      GAN top-up x Zero-Trust ablation

Data: out_e1_R, out_e2, out_seeds/aggregate, out_e3_xgb + out_e3_mild (seed 0 rules), out_abl/aggregate.
Table 12 values (five-seed unseen-stage detection) are taken from the paper table, which was computed
from out_seeds and out_abl.

    python make_figures_v2.py
"""
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch, Rectangle
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures_v2"
OUT.mkdir(exist_ok=True)

# ---- style: validated categorical palette (light), recessive chrome ----
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
MODEL_C = {"xgb": BLUE, "ens_smote": ORANGE, "hcapt": AQUA}
MODEL_N = {"xgb": "XGBoost", "ens_smote": "SMOTE ensemble", "hcapt": "HCAPT-Detect"}
TINT = {BLUE: "#e6effb", ORANGE: "#fdebe3", AQUA: "#e2f5ee", YELLOW: "#fdf2d9"}

plt.rcParams.update({
    "font.family": "Arial", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "white",
    "hatch.linewidth": 0.8, "hatch.color": "white",
})


def style(ax, ygrid=True):
    ax.set_axisbelow(True)
    if ygrid:
        ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.tick_params(length=2.5, width=0.6)


def title(ax, s):
    ax.set_title(s, loc="left", fontweight="bold", pad=6)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("saved", name)


summ = pd.read_csv(HERE / "out_seeds/aggregate/e3_seed_summary.csv").set_index(["dataset", "model", "protocol", "features"])


def S(ds, m, p, f, col="binary_f1"):
    r = summ.loc[(ds, m, p, f)]
    return r[f"{col}_mean"], r[f"{col}_std"]


# =====================================================================================
# Fig. 1  workflow (Graphviz, four phase clusters)
# =====================================================================================
def fig01():
    def node(name, head, lines, fill="white", border=AXIS, pen=1.0, bold_head=True):
        body = "".join(f'<TR><TD ALIGN="LEFT"><FONT POINT-SIZE="11.5" COLOR="{INK2}">{l}</FONT></TD></TR>' for l in lines)
        h = f"<B>{head}</B>" if bold_head else head
        return (f'{name} [label=<<TABLE BORDER="0" CELLSPACING="1" CELLPADDING="1">'
                f'<TR><TD ALIGN="LEFT"><FONT POINT-SIZE="13" COLOR="{INK}">{h}</FONT></TD></TR>{body}</TABLE>>, '
                f'fillcolor="{fill}", color="{border}", penwidth={pen}];')

    def out(name, head, lines, c):
        return node(name, head, lines, fill="white", border=c, pen=2.0)

    dot = [
        'digraph G {', 'graph [rankdir=TB, splines=spline, nodesep=0.25, newrank=true, compound=true, ranksep=0.32, fontname="Arial", bgcolor="white", pad=0.15];',
        'node [shape=box, style="rounded,filled", fontname="Arial", margin="0.12,0.06"];',
        f'edge [color="{MUTED}", arrowsize=0.7, penwidth=1.1, fontname="Arial", fontsize=8.5, fontcolor="{INK2}"];',
        node("data", "Public benchmarks", ["DAPT 2020 (APT stages) · ToN-IoT · UNSW-NB15", "CIC-IDS-2017 · NSL-KDD · Edge-IIoTset"]),
        node("filt", "Schema-level identifier filter (§3.1)", ["drop Flow ID, addresses, ports, timestamps", "77 numeric features on DAPT 2020"]),
        # phase 1
        'subgraph cluster_a { label=<<B>  (a) Stage-conditional audit · E1 (§3.2)</B>>; labeljust=l; fontsize=13; '
        f'style="rounded,filled"; fillcolor="{TINT[BLUE]}"; color="{BLUE}"; penwidth=1.2;',
        node("a1", "Stage subsets D<SUB>s</SUB>", ["normal flows + flows of stage s", "one-vs-rest label Y<SUB>s</SUB>"]),
        node("a2", "NMI = MI(X<SUB>j</SUB>; Y<SUB>s</SUB>) / H(Y<SUB>s</SUB>)", ["KSG (k = 3) or plug-in estimator", "bounded in [0, 1] for every stage"]),
        node("a3", "Uncertainty and support", ["200 bootstrap resamples", "review only if fewer than 100 flows"]),
        out("ao", "Stage drop lists, proxy candidates", ["Table 6, Table 7, Fig. 4"], BLUE),
        '}',
        # phase 2
        'subgraph cluster_b { label=<<B>  (b) Threshold calibration · E2 (§3.3)</B>>; labeljust=l; fontsize=13; '
        f'style="rounded,filled"; fillcolor="{TINT[ORANGE]}"; color="{ORANGE}"; penwidth=1.2;',
        node("b1", "Injected label copies", ["strength p = 0.2 to 1.0", "100 columns per strength and dataset"]),
        node("b2", "Youden J over τ<SUB>N</SUB> grid", ["J = TPR − FPR, step 0.01", "smallest τ<SUB>N</SUB> at the maximum"]),
        node("b3", "Leave-one-dataset-out", ["select on five datasets", "score the sixth"]),
        out("bo", "τ<SUB>N</SUB>* = 0.34", ["Table 8, Table 9, Fig. 5"], ORANGE),
        '}',
        # phase 3
        'subgraph cluster_c { label=<<B>  (c) Deployment-aware re-evaluation · E3/E4 (§3.4–3.6)</B>>; labeljust=l; fontsize=13; '
        f'style="rounded,filled"; fillcolor="{TINT[AQUA]}"; color="{AQUA}"; penwidth=1.2;',
        node("c1", "Protocols R · H · T · S", ["random · host-disjoint", "held-out day · held-out stage (Fig. 2)"]),
        node("c2", "Per-fold binary audit at τ<SUB>N</SUB>*", ["A0 published vs A1 audited", "fitted on training folds only"]),
        node("c3", "Three detectors", ["XGBoost · SMOTE ensemble", "HCAPT-Detect (GAN + ensemble + Zero-Trust)"]),
        node("c4", "Scoring over five seeds", ["binary F1, FPR, stage detection", "exact McNemar with Holm"]),
        out("co", "Audited, deployment-aware ceiling (RQ4)", ["Tables 10 to 14, Figs. 6 to 9"], AQUA),
        '}',
        # phase 4
        'subgraph cluster_d { label=<<B>  (d) Ablation · §5.5</B>>; labeljust=l; fontsize=13; '
        f'style="rounded,filled"; fillcolor="{TINT[YELLOW]}"; color="{YELLOW}"; penwidth=1.2;',
        node("d1", "GAN top-up × Zero-Trust step", ["four variants, A0 and A1", "protocols R, T, S, five seeds"]),
        out("do", "Component effects", ["Tables 15, 16, Fig. 10"], YELLOW),
        '}',
        'data -> filt;', 'filt -> a1 [lhead=cluster_a];', 'filt -> b1 [lhead=cluster_b];', 'filt -> c1 [lhead=cluster_c];',
        'a1 -> a2 -> a3 -> ao;', 'b1 -> b2 -> b3 -> bo;', 'c1 -> c2 -> c3 -> c4 -> co;', 'd1 -> do;',
        f'bo -> c2 [color="{ORANGE}", penwidth=1.6, xlabel=<<FONT COLOR="{ORANGE}"><B>τ<SUB>N</SUB>*</B></FONT>>];',
        f'ao -> c2 [color="{BLUE}", penwidth=1.3, style=dashed, xlabel=<<FONT COLOR="{BLUE}">flags for disclosure</FONT>>];',
        f'c3 -> d1 [color="{YELLOW}", penwidth=1.6, lhead=cluster_d, constraint=false];', 'co -> d1 [style=invis];',
        '}',
    ]
    src = OUT / "fig01_workflow.dot"
    src.write_text("\n".join(dot), encoding="utf-8")
    for ext in ("png", "pdf"):
        args = ["dot", f"-T{ext}"] + (["-Gdpi=300"] if ext == "png" else [])
        res = subprocess.run(args, input="\n".join(dot).encode("utf-8"), capture_output=True, check=True)
        (OUT / f"fig01_workflow.{ext}").write_bytes(res.stdout)
    print("saved fig01_workflow")


# =====================================================================================
# Fig. 2  protocol schematics
# =====================================================================================
def fig02():
    fig, axes = plt.subplots(4, 1, figsize=(7.0, 4.4))
    rng = np.random.RandomState(3)
    TR, TE, NO = BLUE, ORANGE, "#f0efec"

    def cells(ax, colors, labels=None, groups=None, hatch=None):
        n = len(colors)
        for i, c in enumerate(colors):
            ax.add_patch(Rectangle((i, 0), 0.92, 1, facecolor=c, edgecolor="white", linewidth=0.5,
                                   hatch=(hatch[i] if hatch else None)))
        if groups:
            for (a, b, lab) in groups:
                ax.plot([a, b - 0.08], [-0.18, -0.18], color=MUTED, lw=0.8)
                ax.text((a + b) / 2, -0.32, lab, ha="center", va="top", fontsize=7.2, color=INK2)
        ax.set_xlim(-0.2, n + 0.1)
        ax.set_ylim(-0.75, 1.15)
        ax.axis("off")

    # (a) R: flows of all hosts shuffled, one fold tested
    n = 40
    fold = rng.randint(0, 5, n)
    cells(axes[0], [TE if f == 0 else TR for f in fold])
    axes[0].set_title("(a) R · random stratified 5-fold: flows of one host or session fall on both sides",
                      loc="left", fontsize=8.5, fontweight="bold")
    # (b) H: whole groups held out
    sizes = [6, 5, 7, 4, 6, 5, 7]
    col, groups, x = [], [], 0
    for g, s in enumerate(sizes):
        col += [TE if g in (2, 5) else TR] * s
        groups.append((x, x + s, f"host {g + 1}"))
        x += s
    cells(axes[1], col, groups=groups)
    axes[1].set_title("(b) H · host-disjoint: whole Flow-ID groups or source hosts are held out",
                      loc="left", fontsize=8.5, fontweight="bold")
    # (c) T: capture days
    days = [("Mon (benign)", 6, False), ("Tue", 9, False), ("Wed", 8, True), ("Thu", 9, False), ("Fri", 8, False)]
    col, groups, x = [], [], 0
    for d, s, t in days:
        col += [TE if t else TR] * s
        groups.append((x, x + s, d))
        x += s
    cells(axes[2], col, groups=groups)
    axes[2].set_title("(c) T · chronological: one capture day with attacks is held out in turn",
                      loc="left", fontsize=8.5, fontweight="bold")
    # (d) S: stage held out + 20% normal groups
    blocks = [("normal", 16, "mix"), ("recon.", 7, TR), ("foothold", 7, TE), ("lateral", 4, TR), ("exfil.", 3, TR)]
    col, groups, hatch, x = [], [], [], 0
    for lab, s, c in blocks:
        if c == "mix":
            for i in range(s):
                col.append(TE if i % 5 == 0 else TR)
                hatch.append("////" if i % 5 == 0 else None)
        else:
            col += [c] * s
            hatch += [None] * s
        groups.append((x, x + s, lab))
        x += s
    cells(axes[3], col, groups=groups, hatch=hatch)
    axes[3].set_title("(d) S · stage-held-out: one stage plus 20% of normal groups form the test set",
                      loc="left", fontsize=8.5, fontweight="bold")
    fig.legend(handles=[Patch(facecolor=TR, label="training flows"), Patch(facecolor=TE, label="test flows"),
                        Patch(facecolor=TE, hatch="////", label="held-out normal groups (S)")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(hspace=0.55, bottom=0.1, top=0.95)
    save(fig, "fig02_protocols")


# =====================================================================================
# Fig. 3  design grids with measured values
# =====================================================================================
def fig03():
    abl = pd.read_csv(HERE / "out_abl/aggregate/abl_summary.csv").set_index(["features", "protocol", "model"])
    eff = pd.read_csv(HERE / "out_abl/aggregate/abl_effects.csv").set_index(["features", "protocol"]).loc[("A1b", "S")]
    fig = plt.figure(figsize=(7.0, 3.3))
    W, H = 1.6, 1.0  # cell size in data units

    def cell(ax, x0, y0, shade):
        ax.add_patch(FancyBboxPatch((x0 + 0.04, y0 + 0.04), W - 0.08, H - 0.08,
                                    boxstyle="round,pad=0,rounding_size=0.06", facecolor=shade, edgecolor=AXIS, lw=0.8))

    # (a) audit x protocol: three models per cell
    ax = fig.add_axes([0.0, 0.02, 0.50, 0.86])
    rows = [("A0", "A0\npublished"), ("A1b", "A1\naudited")]
    cols = [("R", "B0 · random (R)"), ("S", "B1 · stage held out (S)")]
    for i, (f, fl) in enumerate(rows):
        y0 = (1 - i) * H
        for j, (p, pl) in enumerate(cols):
            x0 = j * W
            cell(ax, x0, y0, TINT[BLUE] if p == "R" else "#ffffff")
            for k, m in enumerate(["xgb", "ens_smote", "hcapt"]):
                yy = y0 + 0.74 - k * 0.24
                mv = S("dapt", m, p, f)[0]
                ax.add_patch(Rectangle((x0 + 0.14, yy - 0.06), 0.07, 0.12, color=MODEL_C[m]))
                ax.text(x0 + 0.27, yy, {"xgb": "XGBoost", "ens_smote": "SMOTE ens.", "hcapt": "HCAPT-Detect"}[m], va="center", fontsize=7, color=INK2)
                ax.text(x0 + W - 0.14, yy, f"{mv:.3f}", va="center", ha="right", fontsize=7.6, color=INK,
                        fontweight="bold" if m == "hcapt" else None)
        ax.text(-0.08, y0 + H / 2, fl, ha="right", va="center", fontsize=8, color=INK)
    for j, (p, pl) in enumerate(cols):
        ax.text(j * W + W / 2, 2 * H + 0.06, pl, ha="center", va="bottom", fontsize=8, color=INK)
    ax.text(W, -0.06, "binary F1 on DAPT 2020, mean over five seeds", ha="center", va="top", fontsize=7, color=MUTED)
    ax.set_xlim(-0.75, 2 * W + 0.05)
    ax.set_ylim(-0.3, 2 * H + 0.35)
    ax.axis("off")
    ax.text(-0.75, 2 * H + 0.33, "(a) Audit × protocol design", fontsize=9, fontweight="bold", va="top")

    # (b) ablation GAN x ZT under S with A1
    ax = fig.add_axes([0.52, 0.02, 0.48, 0.86])
    corners = {(0, 0): ("abl_none", "SMOTE ensemble"), (0, 1): ("abl_zt", "SMOTE + Zero-Trust"),
               (1, 0): ("abl_gan", "GAN top-up"), (1, 1): ("abl_full", "HCAPT-Detect")}
    for (i, j), (m, nm) in corners.items():
        r = abl.loc[("A1b", "S", m)]
        x0, y0 = j * W, (1 - i) * H
        cell(ax, x0, y0, TINT[ORANGE] if i == 0 else TINT[AQUA])
        ax.text(x0 + W / 2, y0 + 0.76, nm, ha="center", fontsize=7.2, color=INK2)
        ax.text(x0 + W / 2, y0 + 0.47, f"F1 {r.binary_f1_mean:.3f}", ha="center", fontsize=9.5, color=INK, fontweight="bold")
        ax.text(x0 + W / 2, y0 + 0.22, f"FPR {r.binary_fpr_mean:.3f}", ha="center", fontsize=7.2, color=INK2)
    ax.text(-0.08, 1.5 * H, "SMOTE", ha="right", va="center", fontsize=8)
    ax.text(-0.08, 0.5 * H, "GAN top-up\n+ SMOTE", ha="right", va="center", fontsize=8)
    ax.text(W / 2, 2 * H + 0.06, "Zero-Trust off", ha="center", va="bottom", fontsize=8)
    ax.text(1.5 * W, 2 * H + 0.06, "Zero-Trust on", ha="center", va="bottom", fontsize=8)
    ax.annotate("", xy=(2 * W + 0.12, 0.3), xytext=(2 * W + 0.12, 1.7), arrowprops=dict(arrowstyle="-|>", color=AQUA, lw=1.5))
    ax.text(2 * W + 0.2, 1.0, f"GAN\n{eff.gan_effect_pp_mean:+.1f} pp".replace("-", "−"), va="center", fontsize=7.5, color=INK)
    ax.annotate("", xy=(1.5 * W + 0.3, -0.1), xytext=(0.5 * W - 0.3, -0.1), arrowprops=dict(arrowstyle="-|>", color=YELLOW, lw=1.5))
    ax.text(W, -0.17, f"Zero-Trust {eff.zt_effect_pp_mean:+.1f} pp (main effects, pp of F1)".replace(" -", " −"), ha="center", va="top", fontsize=7.2, color=INK)
    ax.set_xlim(-0.8, 2 * W + 0.75)
    ax.set_ylim(-0.3, 2 * H + 0.35)
    ax.axis("off")
    ax.text(-0.8, 2 * H + 0.33, "(b) Ablation: protocol S, audited features", fontsize=9, fontweight="bold", va="top")
    save(fig, "fig03_design")


# =====================================================================================
# Fig. 4  E1 heatmap + flag counts under three thresholds
# =====================================================================================
def fig04():
    e = pd.read_csv(HERE / "out_e1_R/e1_fold_stage_feature.csv")
    order = ["Reconnaissance", "Establish Foothold", "Lateral Movement", "Data Exfiltration", "All attacks (binary)"]
    short = ["Recon.", "Foothold", "Lateral", "Exfil.", "Binary"]
    piv = e.groupby(["feature", "stage"]).nmi.mean().unstack()[order]
    top = piv.max(axis=1).sort_values(ascending=False).index[:20]
    piv = piv.loc[top]
    fig = plt.figure(figsize=(7.0, 5.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1], wspace=0.55)
    ax = fig.add_subplot(gs[0])
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq", ["#f4f8fe", "#9ec5f4", "#3987e5", "#184f95"])
    im = ax.imshow(piv.values, cmap=cmap, vmin=0, vmax=0.8, aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.6,
                    color="white" if v > 0.5 else INK, fontweight="bold" if v >= 0.34 else None)
            if v >= 0.34:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=INK, lw=0.9))
    ax.set_xticks(range(5), short, rotation=0)
    ax.set_yticks(range(len(top)), [t if len(t) < 24 else t[:22] + "…" for t in top], fontsize=7)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_visible(False)
    cb.set_label("mean NMI over five folds", fontsize=7.5)
    title(ax, "(a) Stage-conditional NMI, top 20 features")

    ax = fig.add_subplot(gs[1])
    rules = [("raw MI ≥ 0.20 nats", lambda d: d.mi >= 0.20, MUTED),
             ("NMI ≥ 0.29 (translated)", lambda d: d.nmi >= 0.2885, BLUE),
             ("NMI ≥ τ$_N$* = 0.34", lambda d: d.nmi >= 0.34, ORANGE)]
    y = np.arange(len(order))
    h = 0.26
    for k, (lab, fn, c) in enumerate(rules):
        cnt = e[fn(e)].groupby(["stage", "fold"]).size().unstack(fill_value=0).reindex(order).fillna(0)
        cnt = cnt.reindex(columns=range(5), fill_value=0)
        m, lo, hi = cnt.mean(1), cnt.min(1), cnt.max(1)
        yy = y + (k - 1) * h
        ax.barh(yy, m, h * 0.9, color=c, label=lab)
        ax.errorbar(m, yy, xerr=[m - lo, hi - m], fmt="none", ecolor=INK2, elinewidth=0.7, capsize=1.5)
        for yi, v, hv in zip(yy, m, hi):
            ax.text(hv + 0.8, yi, f"{v:.0f}" if v == int(v) else f"{v:.1f}", va="center", fontsize=6.8, color=INK2)
    ax.set_yticks(y, short)
    ax.invert_yaxis()
    ax.set_xlabel("features flagged per fold (of 77)")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_xlim(0, 52)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=7, ncol=1)
    title(ax, "(b) Flags by threshold rule")
    save(fig, "fig04_e1_audit")


# =====================================================================================
# Fig. 5  E2 calibration
# =====================================================================================
def fig05():
    g = pd.read_csv(HERE / "out_e2/e2_grid.csv")
    lodo = pd.read_csv(HERE / "out_e2/e2_lodo.csv")
    b = pd.read_csv(HERE / "out_e2/e2_baselines.csv")
    st = pd.read_csv(HERE / "out_e2/e2_stage.csv").set_index("stage")
    fig = plt.figure(figsize=(7.0, 4.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.9], hspace=0.6, wspace=0.32)
    ax = fig.add_subplot(gs[0, :])
    names = {"nsl-kdd": "NSL-KDD", "unsw-nb15": "UNSW-NB15", "ton-iot-network": "ToN-IoT", "edge-iiotset": "Edge-IIoTset",
             "dapt-2020": "DAPT 2020", "cic-ids-2017": "CIC-IDS-2017"}
    for d, gg in g.groupby("dataset"):
        ax.plot(gg.tau_n, gg.j, color=AXIS, lw=0.9)
    mean = g.groupby("tau_n").j.mean()
    ax.plot([], [], color=AXIS, lw=0.9, label="each of the six datasets")
    ax.plot(mean.index, mean.values, color=BLUE, lw=2.2, label="mean over six datasets")
    ax.axvline(0.34, color=ORANGE, lw=1.3, ls="--")
    ax.axvline(0.2885, color=INK2, lw=0.9, ls=":")
    ax.text(0.345, 0.06, "τ$_N$* = 0.34", color=ORANGE, fontsize=7.5)
    ax.text(0.284, 0.06, "0.29 = 0.20 nats\nat balance", color=INK2, fontsize=7, ha="right")
    ax.axvspan(0.27, 0.37, color=TINT[ORANGE], zorder=0)
    ax.set_xlim(0, 0.61)
    ax.set_ylim(0, 1)
    ax.set_xlabel("NMI threshold τ$_N$")
    ax.set_ylabel("Youden J (TPR − FPR)")
    style(ax)
    ax.legend(frameon=False, loc="lower right")
    title(ax, "(a) Threshold selection (shaded: mean J within 0.03 of its peak)")

    # (b) screen comparison at p >= 0.6
    ax = fig.add_subplot(gs[1, 0])
    bb = b[b.p >= 0.6].groupby("detector")[["tpr", "fpr"]].mean()
    rows = [("raw 0.20 nats", bb.loc["leakaudit_020"]), ("correlation", bb.loc["corr"]),
            ("single-feature AUC", bb.loc["single_auc"]), ("RF importance", bb.loc["rf_import"]),
            ("calibrated NMI", pd.Series({"tpr": lodo.tpr_p_ge_pmin.mean(), "fpr": lodo.fpr.mean()}))]
    y = np.arange(len(rows))
    ax.barh(y - 0.18, [r.tpr for _, r in rows], 0.34, color=BLUE, label="TPR (leaks, p ≥ 0.6)")
    ax.barh(y + 0.18, [r.fpr for _, r in rows], 0.34, color=ORANGE, label="FPR (real columns)")
    for yi, (_, r) in zip(y, rows):
        ax.text(r.tpr + 0.02, yi - 0.18, f"{r.tpr:.2f}", va="center", fontsize=6.8, color=INK2)
        ax.text(r.fpr + 0.02, yi + 0.18, f"{r.fpr:.2f}", va="center", fontsize=6.8, color=INK2)
    ax.set_yticks(y, [n for n, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.4, -0.13), ncol=2)
    title(ax, "(b) Leak screens compared")

    # (c) stage-level injection, raw vs calibrated
    ax = fig.add_subplot(gs[1, 1])
    order = ["Reconnaissance", "Establish Foothold", "Lateral Movement", "Data Exfiltration"]
    short = ["Recon.", "Foothold", "Lateral", "Exfil."]
    x = np.arange(4)
    raw, cal = st.loc[order, "tpr_raw_020"].values, st.loc[order, "tpr_nmi"].values
    ax.bar(x - 0.19, raw, 0.36, color=MUTED, label="raw 0.20 nats")
    ax.bar(x + 0.19, cal, 0.36, color=ORANGE, label="NMI ≥ τ$_N$*")
    for xi, a, c in zip(x, raw, cal):
        ax.text(xi - 0.19, a + 0.02, f"{a:.2f}", ha="center", fontsize=6.8, color=INK2)
        ax.text(xi + 0.19, c + 0.02, f"{c:.2f}", ha="center", fontsize=6.8, color=INK2)
    ax.set_xticks(x, [f"{s}\nH={st.loc[o, 'H']:.3f}" for s, o in zip(short, order)], fontsize=7)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("TPR on injected stage leaks")
    style(ax)
    ax.legend(frameon=False, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    title(ax, "(c) Stage-level injection")
    save(fig, "fig05_e2_calib")


# =====================================================================================
# Fig. 6  protocol effect (A0)
# =====================================================================================
def fig06():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1.15, 1.15, 1], "wspace": 0.38})
    P = ["R", "H", "T", "S"]
    x = np.arange(4)
    for ax, col, lab in [(axes[0], "binary_f1", "binary F1"), (axes[1], "binary_fpr", "false-positive rate")]:
        for k, m in enumerate(["xgb", "ens_smote", "hcapt"]):
            v = np.array([S("dapt", m, p, "A0", col) for p in P])
            ax.bar(x + (k - 1) * 0.26, v[:, 0], 0.24, yerr=v[:, 1], color=MODEL_C[m], label=MODEL_N[m],
                   error_kw=dict(elinewidth=0.7, ecolor=INK2, capsize=1.5))
        ax.set_xticks(x, P)
        ax.set_ylabel(lab)
        style(ax)
    axes[0].set_ylim(0, 1)
    axes[1].set_ylim(0, 0.06)
    title(axes[0], "(a) DAPT 2020: F1")
    title(axes[1], "(b) DAPT 2020: FPR")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.36, -0.06))
    fig.subplots_adjust(bottom=0.2)
    ax = axes[2]
    DS = [("ton", "ToN-IoT", BLUE), ("unsw", "UNSW-NB15", ORANGE), ("cic", "CIC-IDS-2017", AQUA)]
    for d, n, c in DS:
        ps = [p for p in P if (d, "xgb", p, "A0") in summ.index]
        v = [S(d, "xgb", p, "A0")[0] for p in ps]
        ax.plot([P.index(p) for p in ps], v, ":o", color=c, ms=4.5, lw=1.2, label=n)
        dy = {"ton": -0.06, "unsw": 0.05, "cic": 0.0}[d]
        ax.text(P.index(ps[-1]) + 0.12, v[-1] + dy, f"{v[-1]:.2f}", fontsize=6.8, color=c, va="center", fontweight="bold")
    ax.set_xticks(x, P)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("binary F1 (XGBoost)")
    style(ax)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    title(ax, "(c) Other datasets")
    save(fig, "fig06_protocols")


# =====================================================================================
# Fig. 7  audit rules under R (seed 0)
# =====================================================================================
def fig07():
    c = pd.concat([pd.read_csv(HERE / "out_e3_xgb/e3_cells.csv"), pd.read_csv(HERE / "out_e3_mild/e3_cells.csv")])
    c = c[(c.model == "xgb") & (c.protocol == "R")]
    g = c.groupby(["dataset", "features"])[["binary_f1", "binary_fpr", "n_features"]].mean()
    DS = [("cic", "CIC-IDS-2017"), ("dapt", "DAPT 2020"), ("ton", "ToN-IoT"), ("unsw", "UNSW-NB15")]
    FS = [("A0", "A0 published", BLUE), ("A1b", "A1 binary audit", ORANGE), ("A1m", "A1-maj", AQUA), ("A1", "A1-union", YELLOW)]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.7), gridspec_kw={"wspace": 0.38})
    x = np.arange(4)
    w = 0.2
    for ax, col, lab in zip(axes, ["binary_f1", "binary_fpr", "n_features"], ["binary F1", "false-positive rate", "features kept"]):
        for i, (code, label, color) in enumerate(FS):
            vals = [g.loc[(d, code), col] for d, _ in DS]
            ax.bar(x + (i - 1.5) * w, vals, w * 0.92, color=color, label=label)
        ax.set_xticks(x, ["CIC", "DAPT", "ToN", "UNSW"])
        ax.set_ylabel(lab)
        style(ax)
    for j, (d, _) in enumerate(DS):
        v = g.loc[(d, "A1"), "binary_fpr"]
        axes[1].text(x[j] + 1.5 * w, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.8, color=INK2)
    axes[0].set_ylim(0, 1.05)
    axes[1].set_ylim(0, 1.05)
    title(axes[0], "(a) F1")
    title(axes[1], "(b) FPR")
    title(axes[2], "(c) Features kept")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.subplots_adjust(bottom=0.2)
    save(fig, "fig07_audit_rules")


# =====================================================================================
# Fig. 8  audit effect A0 vs A1 (dumbbells)
# =====================================================================================
def fig08():
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.5), gridspec_kw={"wspace": 0.55, "width_ratios": [1, 1, 1]})
    rows = [(m, p) for p in ["R", "H", "T", "S"] for m in ["xgb", "ens_smote", "hcapt"]]
    y = np.arange(len(rows))[::-1].astype(float)
    y -= np.repeat(np.arange(4)[::-1] * 0.6, 3)[::-1][::-1] * 0  # keep simple spacing
    ylab = [f"{p} · {MODEL_N[m]}" for m, p in rows]
    for ax, col, lab, lim in [(axes[0], "binary_f1", "binary F1", (0.2, 1.0)), (axes[1], "binary_fpr", "false-positive rate", (0, 0.1))]:
        for yi, (m, p) in zip(y, rows):
            a, b = S("dapt", m, p, "A0", col)[0], S("dapt", m, p, "A1b", col)[0]
            ax.plot([a, b], [yi, yi], color=MODEL_C[m], lw=1.6, alpha=0.6)
            ax.scatter([a], [yi], s=26, facecolor="white", edgecolor=MODEL_C[m], linewidth=1.3, zorder=3)
            ax.scatter([b], [yi], s=26, color=MODEL_C[m], zorder=3)
            if col == "binary_f1":
                d = 100 * (b - a)
                ax.text(lim[1] + 0.01, yi, f"{d:+.1f}", va="center", fontsize=6.8, color=INK if abs(d) >= 5 else INK2)
        ax.set_xlim(*lim)
        ax.set_yticks(y, ylab if ax is axes[0] else [""] * len(y), fontsize=7)
        ax.set_xlabel(lab)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for k in range(1, 4):
            ax.axhline(y[3 * k - 1] - 0.5, color=GRID, lw=0.8)
    axes[0].text(1.0 + 0.01, y[0] + 0.9, "Δ pp", fontsize=6.8, color=MUTED)
    title(axes[0], "(a) DAPT 2020: F1")
    title(axes[1], "(b) DAPT 2020: FPR")
    ax = axes[2]
    rows2 = [("cic", "R"), ("cic", "T"), ("ton", "R"), ("ton", "H"), ("ton", "S"), ("unsw", "R"), ("unsw", "T")]
    nm = {"cic": "CIC", "ton": "ToN", "unsw": "UNSW"}
    y2 = np.arange(len(rows2))[::-1]
    for yi, (d, p) in zip(y2, rows2):
        a, b = S(d, "xgb", p, "A0")[0], S(d, "xgb", p, "A1b")[0]
        ax.plot([a, b], [yi, yi], color=BLUE, lw=1.6, alpha=0.6)
        ax.scatter([a], [yi], s=26, facecolor="white", edgecolor=BLUE, linewidth=1.3, zorder=3)
        ax.scatter([b], [yi], s=26, color=BLUE, zorder=3)
        ax.text(1.06, yi, f"{100 * (b - a):+.1f}", va="center", fontsize=6.8, color=INK2)
    ax.set_yticks(y2, [f"{nm[d]} · {p}" for d, p in rows2], fontsize=7)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("binary F1 (XGBoost)")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    title(ax, "(c) Other datasets")
    h = [Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, label="A0 published"),
         Line2D([], [], marker="o", ls="", color=INK2, label="A1 audited")] + \
        [Line2D([], [], color=MODEL_C[m], lw=2, label=MODEL_N[m]) for m in MODEL_C]
    fig.legend(handles=h, frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.04), fontsize=7.5)
    fig.subplots_adjust(bottom=0.2)
    save(fig, "fig08_audit_effect")


# =====================================================================================
# Fig. 9  unseen-stage detection (Table 12 values)
# =====================================================================================
T12 = {  # stage: {model: (A0 mean, A0 sd, A1 mean, A1 sd)}
    "Reconnaissance\n(11,909 flows)": {"xgb": (.019, .018, .261, .003), "ens_smote": (.075, .001, .272, .014), "hcapt": (.110, .024, .245, .063)},
    "Establish foothold\n(8,604 flows)": {"xgb": (.644, .026, .925, .003), "ens_smote": (.823, .011, .925, .005), "hcapt": (.724, .006, .830, .004)},
    "Lateral movement\n(137 flows)": {"xgb": (.632, .020, .639, .029), "ens_smote": (.696, .013, .653, .017), "hcapt": (.620, .019, .512, .024)},
    "Data exfiltration\n(15 flows, low support)": {"xgb": (.093, .076, .733, .149), "ens_smote": (.480, .197, .800, .000), "hcapt": (.160, .037, .493, .060)},
}


def fig09():
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 2.6), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, (stage, d) in zip(axes, T12.items()):
        for k, m in enumerate(["xgb", "ens_smote", "hcapt"]):
            a0, s0, a1, s1 = d[m]
            ax.bar(k - 0.19, a0, 0.36, color="white", edgecolor=MODEL_C[m], linewidth=1.2, hatch="////", yerr=s0,
                   error_kw=dict(elinewidth=0.7, ecolor=INK2, capsize=1.5))
            ax.bar(k + 0.19, a1, 0.36, color=MODEL_C[m], yerr=s1, error_kw=dict(elinewidth=0.7, ecolor=INK2, capsize=1.5))
            ax.text(k + 0.19, min(a1 + s1 + 0.03, 1.0), f"{a1:.2f}", ha="center", fontsize=6.3, color=INK2)
        ax.set_xticks(range(3), ["XGB", "SMOTE\nens.", "HCAPT"], fontsize=7)
        ax.set_title(stage, fontsize=7.8, loc="left", fontweight="bold")
        ax.set_ylim(0, 1.08)
        style(ax)
    plt.rcParams["hatch.color"] = MUTED
    axes[0].set_ylabel("detection rate of the held-out stage")
    h = [Patch(facecolor="white", edgecolor=INK2, hatch="////", label="A0 published"),
         Patch(facecolor=INK2, label="A1 audited")]
    fig.legend(handles=h, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.07))
    fig.subplots_adjust(bottom=0.24)
    save(fig, "fig09_stages")


# =====================================================================================
# Fig. 10  ablation
# =====================================================================================
def fig10():
    plt.rcParams["hatch.color"] = "white"
    abl = pd.read_csv(HERE / "out_abl/aggregate/abl_summary.csv").set_index(["features", "protocol", "model"])
    eff = pd.read_csv(HERE / "out_abl/aggregate/abl_effects.csv").set_index(["features", "protocol"])
    stg = pd.read_csv(HERE / "out_abl/aggregate/abl_stage_S.csv").set_index(["features", "model", "cls"])
    V = [("abl_none", "SMOTE ensemble", ORANGE, None), ("abl_zt", "SMOTE + Zero-Trust", ORANGE, "////"),
         ("abl_gan", "GAN top-up", AQUA, None), ("abl_full", "GAN + Zero-Trust (HCAPT-Detect)", AQUA, "////")]
    fig = plt.figure(figsize=(7.0, 5.2))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.42)
    P = ["R", "T", "S"]
    for col, (f, fl) in enumerate([("A0", "A0 published"), ("A1b", "A1 audited")]):
        ax = fig.add_subplot(gs[0, col])
        x = np.arange(3)
        for k, (m, lab, c, h) in enumerate(V):
            r = [abl.loc[(f, p, m)] for p in P]
            ax.bar(x + (k - 1.5) * 0.2, [q.binary_f1_mean for q in r], 0.19, color=c, hatch=h, label=lab,
                   yerr=[q.binary_f1_std for q in r], error_kw=dict(elinewidth=0.6, ecolor=INK2, capsize=1.2))
        ax.set_xticks(x, P)
        ax.set_ylim(0, 1)
        ax.set_ylabel("binary F1")
        style(ax)
        title(ax, f"({'ab'[col]}) F1, {fl}")
    # (c) main effects
    ax = fig.add_subplot(gs[0, 2])
    rows = [(f, p) for f in ["A0", "A1b"] for p in P]
    y = np.arange(len(rows))[::-1]
    ax.barh(y + 0.17, [eff.loc[r].gan_effect_pp_mean for r in rows], 0.32, color=AQUA, label="GAN top-up",
            xerr=[eff.loc[r].gan_effect_pp_std for r in rows], error_kw=dict(elinewidth=0.6, ecolor=INK2, capsize=1.2))
    ax.barh(y - 0.17, [eff.loc[r].zt_effect_pp_mean for r in rows], 0.32, color=YELLOW, label="Zero-Trust step",
            xerr=[eff.loc[r].zt_effect_pp_std for r in rows], error_kw=dict(elinewidth=0.6, ecolor=INK2, capsize=1.2))
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(y, [f"{'A0' if f == 'A0' else 'A1'} · {p}" for f, p in rows], fontsize=7)
    ax.set_xlabel("main effect on F1 (pp)")
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.4, -0.27), ncol=2)
    title(ax, "(c) Main effects")
    # (d) per-stage S detection, A1
    ax = fig.add_subplot(gs[1, :2])
    order = ["Reconnaissance", "Establish Foothold", "Lateral Movement", "Data Exfiltration"]
    x = np.arange(4)
    for k, (m, lab, c, h) in enumerate(V):
        v = [stg.loc[("A1b", m, o)] for o in order]
        ax.bar(x + (k - 1.5) * 0.2, [q["mean"] for q in v], 0.19, color=c, hatch=h,
               yerr=[q["std"] for q in v], error_kw=dict(elinewidth=0.6, ecolor=INK2, capsize=1.2))
    ax.set_xticks(x, ["Reconnaissance", "Foothold", "Lateral\nmovement", "Exfiltration\n(15 flows)"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("detection of held-out stage")
    style(ax)
    title(ax, "(d) Unseen-stage detection under S, A1 audited")
    # (e) audit gain per variant
    ax = fig.add_subplot(gs[1, 2])
    for k, (m, lab, c, h) in enumerate(V):
        gains = [100 * (abl.loc[("A1b", p, m)].binary_f1_mean - abl.loc[("A0", p, m)].binary_f1_mean) for p in ["T", "S"]]
        ax.bar(np.arange(2) + (k - 1.5) * 0.2, gains, 0.19, color=c, hatch=h)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks([0, 1], ["T", "S"])
    ax.set_ylabel("audit gain A1 − A0 (pp)")
    style(ax)
    title(ax, "(e) Audit gain")
    fig.legend(handles=[Patch(facecolor=c, hatch=h, label=lab) for _, lab, c, h in V], frameon=False, ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, -0.01), fontsize=7.5)
    fig.subplots_adjust(bottom=0.12)
    save(fig, "fig10_ablation")


if __name__ == "__main__":
    for f in (fig01, fig02, fig03, fig04, fig05, fig06, fig07, fig08, fig09, fig10):
        f()
