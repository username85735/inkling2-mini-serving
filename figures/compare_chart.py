"""Comparison chart. usage: python compare_chart.py OUT.png [note]   (INTER_DIR: a folder with the Inter font)

227 and 387 are measured. The others are quoted, not reproduced, with other prompts and precision:
Unsloth's documentation (read 2026-11-30) and the Hugging Face blog post of 2026-11-25 (SGLang, vLLM).
With "note", the conditions are printed under the chart.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import PathPatch
from matplotlib.path import Path

for w in ("Regular", "Medium", "SemiBold", "Bold"):
    p = os.path.join(os.environ.get("INTER_DIR", "."), f"Inter-{w}.ttf")
    if os.path.exists(p):
        fm.fontManager.addfont(p)
plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
INK, INK2, MUTED, AXIS, GREY, BLUE, BG = "#0b0b0b", "#52514e", "#6f6e69", "#b5b3aa", "#dddcd6", "#3a80e0", "#ffffff"
NOTE = len(sys.argv) > 2
# name, center, bars: (system, tokens per second, drafter)
GROUPS = [("RTX PRO 6000", 2.0, (("llama.cpp", 81.35, "not\nstated"), ("Unsloth", 125.24, "probably\noff"), ("SGLang", 166.6, "drafter\non"),
                                 ("vLLM", 190.6, "drafter\non"), ("This stack", 227, "drafter\non"))),
          ("NVIDIA B200", 6.75, (("llama.cpp", 68.00, "not\nstated"), ("Unsloth", 117.3, "drafter\non"), ("This stack", 387, "drafter\non")))]

fig = plt.figure(figsize=(5.4, 6.75 if NOTE else 6.1), dpi=240, facecolor=BG)
ax = fig.add_axes([0.035, 0.265 if NOTE else 0.2, 0.93, 0.6 if NOTE else 0.655], facecolor=BG)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(AXIS)
ax.set_xticks([])
ax.set_yticks([])
W, R_PX = 0.88, 14  # bar width; corner radius at the rounded (top) end, in output pixels
ax.set_xlim(-0.55, 8.3)
ax.set_ylim(0, 412)
H = fig.get_size_inches()[1] * 72 * ax.get_position().height  # plot height in points
pt = lambda n: n * 412 / H  # points to data units


def column(x, v, color):
    """A bar with rounded top corners, square at the zero baseline; same radius in pixels both ways."""
    px = ax.transData.transform([(0, 0), (1, 1)])
    rx, ry = R_PX / (px[1][0] - px[0][0]), R_PX / (px[1][1] - px[0][1])
    a, b, K = x - W / 2, x + W / 2, 0.5523
    M, L, C, Z = Path.MOVETO, Path.LINETO, Path.CURVE4, Path.CLOSEPOLY
    pts = [(a, 0), (a, v - ry), (a, v - ry * (1 - K)), (a + rx * (1 - K), v), (a + rx, v),
           (b - rx, v), (b - rx * (1 - K), v), (b, v - ry * (1 - K)), (b, v - ry), (b, 0), (a, 0)]
    ax.add_patch(PathPatch(Path(pts, [M, L, C, C, C, L, C, C, C, L, Z]), facecolor=color, lw=0, zorder=3))


for name, center, bars in GROUPS:
    for k, (system, v, state) in enumerate(bars):
        x, mine = center + k - (len(bars) - 1) / 2, system == "This stack"
        column(x, v, BLUE if mine else GREY)
        ax.text(x, v + pt(4), f"{v:.0f}", ha="center", va="bottom", fontsize=17 if mine else 11.5,
                fontweight="bold" if mine else "normal", color=INK if mine else INK2, zorder=4)
        ax.text(x, -pt(13), system, ha="center", va="baseline", fontsize=7.9, fontweight="bold" if mine else "normal", color=INK if mine else INK2)
        for i, word in enumerate(state.split("\n")):
            ax.text(x, -pt(25 + 9 * i), word, ha="center", va="baseline", fontsize=6.9, color=MUTED)
    ax.text(center, -pt(58), name, ha="center", va="baseline", fontsize=13.5, fontweight="semibold", color=INK)
top = 1 - 0.2 / fig.get_size_inches()[1]
fig.text(0.035, top, "Inkling 2 Mini, one request", fontsize=19, fontweight="bold", color=INK, va="top")
fig.text(0.035, top - 0.39 / fig.get_size_inches()[1], "Output tokens per second. Blue measured, grey quoted.", fontsize=11, color=INK2, va="top")
if NOTE:
    fig.text(0.035, 0.028, "Drafter use is under each bar. Quoted figures were not reproduced; prompts and precision differ.\n"
             "llama.cpp, Unsloth: Unsloth's documentation, 4-bit. SGLang, vLLM: Hugging Face blog, Nov 25.\n"
             "RTX: temperature 1.0 for SGLang, vLLM and this stack. B200: greedy for Unsloth and this stack.\n"
             "Not stated for the rest. On the RTX card this stack runs part of the model at 8 bits.", fontsize=6.9, color=MUTED, linespacing=1.45)
else:
    fig.text(0.035, 0.022, "Drafter use is under each bar. Other conditions differ: see the caption.", fontsize=8, color=MUTED)
fig.savefig(sys.argv[1], facecolor=BG)
print("ok")
