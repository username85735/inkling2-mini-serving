"""Comparison chart. usage: python compare_chart.py OUT.png   (INTER_DIR: a folder with the Inter font)

227 and 387 are measured. The others are quoted from Unsloth's documentation, read 2026-11-28, not reproduced.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path

for w in ("Regular", "Medium", "SemiBold", "Bold"):
    p = os.path.join(os.environ.get("INTER_DIR", "."), f"Inter-{w}.ttf")
    if os.path.exists(p):
        fm.fontManager.addfont(p)
plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#6f6e69", "#e6e5e0", "#b5b3aa"
COL = {"llama.cpp (quoted)": "#cfcec8", "Unsloth (quoted)": "#9c9b95", "This stack (measured)": "#4f8edb"}
GROUPS = [("RTX PRO 6000", "this stack: temp. 1.0*", (81.35, 125.24, 227)), ("NVIDIA B200", "this stack: greedy*", (68.00, 117.3, 387))]

fig = plt.figure(figsize=(5.0, 5.1), dpi=260, facecolor="white")
ax = fig.add_axes([0.105, 0.155, 0.865, 0.625], facecolor="white")
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(AXIS)
ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
ax.tick_params(axis="y", labelsize=10.5, colors=MUTED, length=0)
ax.tick_params(axis="x", length=0)
W = 0.27
R_PX = 15  # corner radius at the rounded (top) end, in output pixels


def column(ax, x, v, color):
    """A bar with rounded top corners, square at the baseline; same radius in pixels both ways."""
    px = ax.transData.transform([(0, 0), (1, 1)])
    rx, ry = R_PX / (px[1][0] - px[0][0]), R_PX / (px[1][1] - px[0][1])
    a, b, K = x - W / 2, x + W / 2, 0.5523
    M, L, C, Z = Path.MOVETO, Path.LINETO, Path.CURVE4, Path.CLOSEPOLY
    pts = [(a, 0), (a, v - ry), (a, v - ry * (1 - K)), (a + rx * (1 - K), v), (a + rx, v),
           (b - rx, v), (b - rx * (1 - K), v), (b, v - ry * (1 - K)), (b, v - ry), (b, 0), (a, 0)]
    ax.add_patch(PathPatch(Path(pts, [M, L, C, C, C, L, C, C, C, L, Z]), facecolor=color, lw=0, zorder=3))


BOX = dict(facecolor="white", edgecolor="none", pad=0.8)
ax.set_xlim(-0.5, 1.56)
ax.set_ylim(0, 462)
for g, (name, sub, vals) in enumerate(GROUPS):
    for k, (v, c) in enumerate(zip(vals, COL.values())):
        x = g + (k - 1) * (W + 0.02)
        column(ax, x, v, c)
        mine = k == 2
        ax.text(x, v + 6, f"{v:.0f}", ha="center", va="bottom", fontsize=13.5 if mine else 12,
                fontweight="bold" if mine else "normal", color=INK if mine else INK2, zorder=4, bbox=BOX)
        if mine:
            ax.text(x, v + 38, f"{vals[2] / vals[1]:.1f}× Unsloth", ha="center", va="bottom", fontsize=11.5, color=INK2, zorder=4, bbox=BOX)
    ax.text(g, -13, name, ha="center", va="top", fontsize=13, fontweight="semibold", color=INK)
    ax.text(g, -43, sub, ha="center", va="top", fontsize=10.5, color=MUTED)
ax.set_xticks([])
ax.set_yticks([0, 100, 200, 300, 400])
fig.text(0.03, 0.935, "Inkling 2 Mini, one request", fontsize=17, fontweight="bold", color=INK)
fig.text(0.03, 0.888, "Output tokens per second. Higher is faster.", fontsize=11.5, color=INK2)
fig.legend(handles=[Patch(color=c, label=n) for n, c in COL.items()], loc="upper left", bbox_to_anchor=(0.015, 0.875), ncol=3,
           frameon=False, fontsize=10, handlelength=0.9, handleheight=0.9, handletextpad=0.45, columnspacing=1.1, labelcolor=INK2)
fig.text(0.03, 0.012, "* Conditions differ between systems: see the caption.", fontsize=9, color=MUTED)
fig.savefig(sys.argv[1], facecolor="white")
print("ok", sys.argv[1])
