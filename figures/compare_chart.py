"""Comparison chart. usage: python compare_chart.py OUT.png   (INTER_DIR: a folder with the Inter font)

227 and 387 are measured. The others are quoted from Unsloth's documentation, read 2026-11-30, not reproduced.
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import PathPatch
from matplotlib.path import Path
for w in ("Regular", "Medium", "SemiBold", "Bold"):
    p = os.path.join(os.environ.get("INTER_DIR", "."), f"Inter-{w}.ttf")
    if os.path.exists(p): fm.fontManager.addfont(p)
plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
INK, INK2, MUTED, GRID, AXIS, GREY, BLUE, PALE = "#0b0b0b", "#52514e", "#6f6e69", "#e6e5e0", "#b5b3aa", "#d3d2cb", "#4f8edb", "#bfd5f1"
OUT = sys.argv[1]


def start(title, sub, box, note):
    fig = plt.figure(figsize=(5, 5), dpi=320, facecolor="white")
    ax = fig.add_axes(box, facecolor="white")
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.set_xticks([]); ax.set_yticks([])
    fig.text(0.05, 0.952, title, fontsize=17, fontweight="bold", color=INK, va="top")
    fig.text(0.05, 0.884, sub, fontsize=10, color=INK2, va="top")
    fig.text(0.05, 0.03, note, fontsize=8, color=MUTED, linespacing=1.45, va="bottom")
    return fig, ax


def points(fig, ax):
    lo, hi = ax.get_ylim()
    return lambda n: n * (hi - lo) / (5 * 72 * ax.get_position().height)


def column(ax, x, v, w, color, r=13):
    """Rounded end, square at the zero baseline; the same radius in pixels both ways."""
    px = ax.transData.transform([(0, 0), (1, 1)])
    sgn = 1 if v >= 0 else -1
    rx, ry = r / (px[1][0] - px[0][0]), min(r / (px[1][1] - px[0][1]), abs(v)) * sgn
    a, b, K = x - w / 2, x + w / 2, 0.5523
    M, L, C, Z = Path.MOVETO, Path.LINETO, Path.CURVE4, Path.CLOSEPOLY
    pts = [(a, 0), (a, v - ry), (a, v - ry * (1 - K)), (a + rx * (1 - K), v), (a + rx, v),
           (b - rx, v), (b - rx * (1 - K), v), (b, v - ry * (1 - K)), (b, v - ry), (b, 0), (a, 0)]
    ax.add_patch(PathPatch(Path(pts, [M, L, C, C, C, L, C, C, C, L, Z]), facecolor=color, lw=0, zorder=3))


# 1. one request
fig, ax = start("Inkling 2 Mini, one request", "Output tokens per second. Blue measured, grey quoted.", [0.05, 0.225, 0.9, 0.58],
    "Drafter use is under each bar. Other conditions differ: see the caption.")
ax.set_xlim(-0.75, 6.75); ax.set_ylim(0, 430)
pt = points(fig, ax)
for name, c, bars in (("RTX PRO 6000", 1, (("llama.cpp", 81.35, "not stated"), ("Unsloth", 125.24, "probably off"), ("This stack", 227, "drafter on"))),
                      ("NVIDIA B200", 5, (("llama.cpp", 68.0, "not stated"), ("Unsloth", 117.3, "drafter on"), ("This stack", 387, "drafter on")))):
    for k, (system, v, state) in enumerate(bars):
        x, mine = c + k - 1, system == "This stack"
        column(ax, x, v, 0.78, BLUE if mine else GREY)
        ax.text(x, v + pt(3), f"{v:.0f}", ha="center", va="bottom", fontsize=13.5 if mine else 11, fontweight="bold" if mine else "normal", color=INK if mine else INK2)
        ax.text(x, -pt(12), system, ha="center", va="baseline", fontsize=8.2, fontweight="semibold" if mine else "normal", color=INK if mine else INK2)
        ax.text(x, -pt(22), state, ha="center", va="baseline", fontsize=6.8, color=MUTED)
    ax.text(c, -pt(42), name, ha="center", va="baseline", fontsize=12.5, fontweight="semibold", color=INK)
fig.savefig(OUT, facecolor="white")

print("ok")
