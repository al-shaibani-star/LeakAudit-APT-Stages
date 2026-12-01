"""Fig. 4 of the follow-up paper: XGBoost binary F1 and FPR by audit rule (protocol R).

Reads out_e3_xgb (A0, union A1) and out_e3_mild (A1b binary audit, A1m majority).
Paper names: A1 = binary audit (code A1b), A1-maj (code A1m), A1-union (code A1).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
c = pd.concat([pd.read_csv(HERE / "out_e3_xgb/e3_cells.csv"), pd.read_csv(HERE / "out_e3_mild/e3_cells.csv")])
c = c[(c.model == "xgb") & (c.protocol == "R")]
g = c.groupby(["dataset", "features"])[["binary_f1", "binary_fpr", "n_features"]].mean()

DS = [("cic", "CIC-IDS-2017"), ("dapt", "DAPT 2020"), ("ton", "ToN-IoT"), ("unsw", "UNSW-NB15")]
FS = [("A0", "A0 published", "#2a78d6"), ("A1b", "A1 binary audit", "#eb6834"),
      ("A1m", "A1-maj", "#1baf7a"), ("A1", "A1-union", "#eda100")]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharex=True)
x = np.arange(len(DS))
w = 0.2
for ax, col, title in zip(axes, ["binary_f1", "binary_fpr"], ["(a) Binary F1", "(b) False-positive rate"]):
    for i, (code, label, color) in enumerate(FS):
        vals = [g.loc[(d, code), col] for d, _ in DS]
        ax.bar(x + (i - 1.5) * w, vals, w * 0.9, color=color, label=label, zorder=2)
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x, [n for _, n in DS], fontsize=9)
    ax.grid(axis="y", color="#e0dfda", linewidth=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#999")
    ax.spines["bottom"].set_color("#999")
    ax.tick_params(colors="#444")
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="lower center", ncol=4)
# label the union rule's FPR so the failure is readable without the colour
for j, (d, _) in enumerate(DS):
    v = g.loc[(d, "A1"), "binary_fpr"]
    axes[1].text(x[j] + 1.5 * w, v + 0.02, f"{v:.2f}", ha="center", fontsize=7.5, color="#333")
fig.tight_layout(rect=(0, 0.08, 1, 1))
out = HERE / "out_e3_mild/fig4_audit_rules.png"
fig.savefig(out, dpi=200)
print(out)
