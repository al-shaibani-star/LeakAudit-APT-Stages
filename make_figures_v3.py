"""Merged figures for the shortened paper (v3).

Builds on make_figures_v2.py and writes to figures_v2/:
  fig_design   Fig. 2  protocols R/H/T/S (a-d) + the two 2 x 2 designs (e, f)        [v2 fig02 + fig03]
  fig_effects  Fig. 5  audit effect A0 vs A1 (a-c) + audit rules under R, seed 0 (d-f) [v2 fig08 + fig07]
  fig01_workflow_final_v3.png  the author's Fig. 1 with its table/figure numbers updated

Paper figure order after the merge: 1 workflow, 2 design, 3 E1 audit, 4 E2 calibration, 5 effects,
6 unseen stages, 7 ablation.

    python make_figures_v3.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
from PIL import Image, ImageDraw, ImageFont

import make_figures_v2 as v2

OUT = v2.OUT


def draw_into(sf, func, relabel=None):
    """Run a v2 figure function so that it draws into subfigure `sf` instead of a new figure."""
    orig = plt.subplots, plt.figure, v2.save
    plt.subplots = lambda *a, figsize=None, **k: (sf, sf.subplots(*a, **k))
    plt.figure = lambda *a, figsize=None, **k: sf
    v2.save = lambda fig, name: None
    try:
        func()
    finally:
        plt.subplots, plt.figure, v2.save = orig
    for t in sf.findobj(Text):
        s = t.get_text()
        for a, b in (relabel or {}).items():
            if s.startswith(a):
                t.set_text(b + s[len(a):])
                break


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("saved", name)


def fig_design():
    fig = plt.figure(figsize=(7.0, 6.6))
    top, bottom = fig.subfigures(2, 1, height_ratios=[3.4, 3.2], hspace=0.02)
    draw_into(top, v2.fig02)
    draw_into(bottom, v2.fig03, {"(a) Audit": "(e) Audit", "(b) Ablation": "(f) Ablation"})
    save(fig, "fig_design")


def fig_effects():
    fig = plt.figure(figsize=(7.0, 6.6))
    top, bottom = fig.subfigures(2, 1, height_ratios=[3.6, 3.0], hspace=0.04)
    draw_into(top, v2.fig08)
    draw_into(bottom, v2.fig07, {"(a) F1": "(d) Audit rules, R: F1", "(b) FPR": "(e) Audit rules, R: FPR",
                                 "(c) Features kept": "(f) Features kept"})
    save(fig, "fig_effects")


def fig1_relabel():
    """Rewrite the four reference lines inside the author's Fig. 1 (text only, layout unchanged)."""
    im = Image.open(OUT / "fig01_workflow_final.png").convert("RGB")
    d = ImageDraw.Draw(im)
    color = (85, 91, 94)
    new = {  # search box (excluding node borders) -> new text
        (85, 898, 505, 942): "Table 3, Table 4, Fig. 3",
        (615, 905, 1035, 948): "Table 5, Fig. 4",
        (755, 1165, 1035, 1205): "Tables 10, 11, Fig. 7",
        (1210, 1165, 1880, 1210): "Tables 6 to 9, Figs. 5 and 6",
    }
    px = im.load()
    for (x0, y0, x1, y1), text in new.items():
        xs, ys = [], []
        for x in range(x0, x1):
            for y in range(y0, y1):
                r, g, b = px[x, y]
                if r < 200 and abs(r - g) < 25 and abs(g - b) < 25:  # gray text only
                    xs.append(x)
                    ys.append(y)
        bx0, by0, bx1, by1 = min(xs), min(ys), max(xs), max(ys)
        d.rectangle((bx0 - 3, by0 - 3, bx1 + 3, by1 + 3), fill="white")
        cap = by1 - by0  # glyph height incl. comma/descender
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", size=round(cap * 1.05))
        top = by0 - font.getbbox("T")[1]
        d.text((bx0, top), text, fill=color, font=font)
        print(f"relabelled box at ({bx0},{by0})-({bx1},{by1}) -> {text}")
    im.save(OUT / "fig01_workflow_final_v3.png", dpi=(300, 300), optimize=True)


if __name__ == "__main__":
    fig_design()
    fig_effects()
    fig1_relabel()
