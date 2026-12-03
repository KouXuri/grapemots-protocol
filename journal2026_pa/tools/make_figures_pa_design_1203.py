#!/usr/bin/env python3
"""Fig. 1 (the videos) and Fig. 2 (study design and folds) of the PA manuscript (2026-12-03).

Fig. 1  four GrapeMOTS frames cut by tools/extract_fig_frames_1203.py on raptor (runs/pa_fig_1203: three frames of the
        multi-view flight PathPlanning_8 at 1.3, 6.1 and 11.3 s and one frame of the frontal pass NoPathPlanning_1),
        with every reference box (thin) and reference trajectory 1042 (thick), which is annotated in the first and
        third frame and not in the second. GrapeMOTS imagery: CC BY 4.0, Ariza-Sentis et al. (2024).
Fig. 2  a  the study design; b  the folds of the cross-validated detectors, checked against
        results/folds_1203.json (tools/folds_1203.py: the split files of the crop detectors, 21 entries, and of the
        whole-frame detectors, 7 entries, on raptor).
Style as tools/make_figures_pa119_1121.py: 119 mm wide, Arial 8 pt (TrueType embedded), lines >= 0.5 pt, dark
blue / second blue / mid blue / greys, no orange, every distinction also carried by fill or line width.
Output: figures/pa_submission/Fig1.{jpg,tif,png} (photographs: 600 dpi raster), Fig2.{pdf,eps,png}.
    .venv/bin/python cadence_journal_1119/tools/make_figures_pa_design_1203.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
OUT = HERE / "figures/pa_submission"
FR = ROOT / "runs/pa_fig_1203"
MM = 1 / 25.4
W = 119 * MM
DARK, SECOND, MID, GREY, LIGHT, INK = "#1D3D6B", "#4F7CAC", "#7FA6CE", "#8C8C8C", "#D9D9D9", "#333333"
FILL = "#EEF1F4"
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "sans-serif", "font.sans-serif": ["Arial"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "axes.linewidth": 0.6,
    "text.color": INK, "axes.edgecolor": INK, "savefig.dpi": 600, "savefig.pad_inches": 0.02,
})

# ----------------------------------------------------------------------------- Fig. 1
meta = json.loads((FR / "frames.json").read_text())
assert [(m["video"], m["index"]) for m in meta] == [("PathPlanning_8", 20), ("PathPlanning_8", 92),
                                                    ("PathPlanning_8", 170), ("NoPathPlanning_1", 600)]
assert [1042 in m["gt_ids"] for m in meta[:3]] == [True, False, True]
G = 1042
gap, top = 2.0 * MM, 3.6 * MM
iw = (W - gap) / 2
ih = iw * meta[0]["height"] / meta[0]["width"]
H = 2 * (ih + top) + 0.6 * MM
fig = plt.figure(figsize=(W, H))
thin = [pe.Stroke(linewidth=1.1, foreground="black", alpha=0.55), pe.Normal()]
thick = [pe.Stroke(linewidth=2.9, foreground="black"), pe.Normal()]
for k, (m, lab) in enumerate(zip(meta, "abcd")):
    r, c = divmod(k, 2)
    x0 = c * (iw + gap) / W
    y0 = 1 - (r + 1) * (ih + top) / H
    ax = fig.add_axes([x0, y0, iw / W, ih / H])
    ax.imshow(plt.imread(FR / m["file"]), interpolation="none")
    for g, b in zip(m["gt_ids"], m["gt_boxes"]):
        if m["video"] == "PathPlanning_8" and g == G:
            continue
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="white", lw=0.45,
                               path_effects=thin))
    if m["video"] == "PathPlanning_8" and G in m["gt_ids"]:
        b = m["gt_boxes"][m["gt_ids"].index(G)]
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec="white", lw=1.5,
                               path_effects=thick))
    ax.set_xlim(0, m["width"]); ax.set_ylim(m["height"], 0)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(x0, y0 + (ih + 0.6 * MM) / H, lab, fontweight="bold", va="bottom", ha="left")
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "Fig1.jpg", dpi=600, pil_kwargs={"quality": 92})       # placed in the LaTeX manuscript
fig.savefig(OUT / "Fig1.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})   # combination art for submission
fig.savefig(OUT / "Fig1.png", dpi=300)
plt.close(fig)

# ----------------------------------------------------------------------------- Fig. 2
FOLDS = {  # test video: (training videos, selection video); seeds 0-2 alike, crop and whole frame alike
    2: ((1, 3, 4, 5, 6, 7), 8), 3: ((1, 2, 4, 5, 6, 7), 8), 4: ((1, 2, 3, 6, 7, 8), 5), 5: ((1, 2, 3, 4, 7, 8), 6),
    6: ((1, 2, 3, 4, 5, 8), 7), 7: ((1, 2, 3, 4, 5, 6), 8), 8: ((1, 3, 4, 5, 6, 7), 2)}
for t, (tr, sel) in FOLDS.items():
    assert sorted(tr + (sel, t)) == list(range(1, 9)) and 1 in tr
FJ = json.loads((HERE / "results/folds_1203.json").read_text())   # tools/folds_1203.py, from the split files
num = lambda v: int(v.rsplit("_", 1)[1])  # noqa: E731
for fam in ("crop", "whole"):
    for r in FJ[fam]:
        assert FOLDS[num(r["test"])] == (tuple(sorted(num(v) for v in r["train"])), num(r["selection"][0])), (fam, r["test"])
assert len(FJ["crop"]) == 21 and len(FJ["whole"]) == 7

fig = plt.figure(figsize=(W, 100 * MM))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 119); ax.set_ylim(0, 100); ax.axis("off")


def box(x, y, w, h, head, body, fc=FILL, ec=GREY, hc=DARK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=0.6))
    ax.text(x + 1.5, y + h - 1.5, head, fontweight="bold", va="top", ha="left", color=hc)
    ax.text(x + 1.5, y + h - 5.4, body, va="top", ha="left", linespacing=1.22)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=SECOND, lw=0.8, shrinkA=0, shrinkB=0, mutation_scale=7))


X = (2.5, 41.5, 80.5)        # left edges of the three columns
BW = 36.5                    # box width
ax.text(0.3, 99.6, "a", fontweight="bold", va="top")
box(X[0], 80, BW, 18.5, "GrapeMOTS, 2023",
    "8 multi-view flights, one\nvine each (PP1\u2013PP8)\n3 frontal passes over the\nsame plants (NP1\u2013NP3)")
box(X[1], 80, BW, 18.5, "Detectors",
    "YOLO26s, crop and whole\nframe; YOLO26m, crop;\n3 seeds; folds in b")
box(X[2], 80, BW, 18.5, "Other datasets",
    "AgriSORT (grapes)\nAPPLE MOTS (apples)\nLettuceMOTS (lettuce)")
ax.plot([X[0] + BW / 2, X[2] + BW / 2], [77, 77], color=SECOND, lw=0.8)
for x in X:
    ax.plot([x + BW / 2, x + BW / 2], [80, 77], color=SECOND, lw=0.8)
    arrow(x + BW / 2, 77, x + BW / 2, 73.5)
box(X[0], 46, BW, 27.5, "1  Association alone",
    "reference boxes as\ndetections, five associators\nduplicates by class\ngate and retention\ninterventions\n(also the other datasets)",
    fc="white", ec=SECOND)
box(X[1], 46, BW, 27.5, "2  Detector errors",
    "real detections\nfive fixes, alone and in\nall 32 combinations\nShapley shares\nconfidence thresholds\n(also apples and lettuce)",
    fc="white", ec=SECOND)
box(X[2], 46, BW, 27.5, "3  Vine level",
    "counts per test vine\nratio or line fitted on\nthe other vines\nindependent detectors\nbaseline: their mean count\n(GrapeMOTS test vines)",
    fc="white", ec=SECOND)
for x in X:
    arrow(x + BW / 2, 46, x + BW / 2, 42.5)
box(X[0], 30, X[2] + BW - X[0], 12.5, "Every run scored by the count decomposition",
    "$P-G=U+D-M$: ownerless, duplicate and missed identities\n$\\Gamma=(U+D+M)/G$ and AssA, per vine and for the total")

# b: folds
ax.text(0.3, 27.0, "b", fontweight="bold", va="top")
cw, ch, gx, gy = 7.4, 2.95, 21.0, 1.2
for j in range(8):
    ax.text(gx + j * cw + cw / 2, gy + 7 * ch + 0.9, f"PP{j + 1}", ha="center", va="bottom")
for r, (t, (tr, sel)) in enumerate(sorted(FOLDS.items())):
    y = gy + (6 - r) * ch
    ax.text(gx - 1.4, y + ch / 2, f"PP{t}", ha="right", va="center")
    for j in range(1, 9):
        fc = LIGHT if j in tr else (MID if j == sel else DARK)
        ax.add_patch(Rectangle((gx + (j - 1) * cw, y), cw, ch, fc=fc, ec="white", lw=0.8))
ax.text(gx - 11.6, gy + 3.5 * ch, "Test\nvideo", ha="center", va="center")
lx = gx + 8 * cw + 4.0
for k, (fc, lab) in enumerate(((LIGHT, "Training"), (MID, "Selection"), (DARK, "Test"))):
    y = gy + 5.0 * ch - k * 2.0 * ch
    ax.add_patch(Rectangle((lx, y), 4.2, ch, fc=fc, ec="white", lw=0.8))
    ax.text(lx + 5.6, y + ch / 2, lab, va="center")
fig.savefig(OUT / "Fig2.pdf")
fig.savefig(OUT / "Fig2.eps")
fig.savefig(OUT / "Fig2.png", dpi=300)
plt.close(fig)
print("Fig1", round(W / MM), "x", round(H / MM), "mm; Fig2 119 x 100 mm")
