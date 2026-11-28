"""Figures for the note at https://logitlogic.com/notes/inkling-2-mini-one-gpu/

usage: python figs.py train_log.jsonl OUT_DIR   (FIG_FONT_DIR: a folder with Liberation Serif)
"""
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

FONT_DIR = os.environ.get("FIG_FONT_DIR", "/usr/share/fonts/truetype/liberation")
for f in ("Regular", "Bold", "Italic"):
    p = os.path.join(FONT_DIR, f"LiberationSerif-{f}.ttf")
    if os.path.exists(p):
        fm.fontManager.addfont(p)

INK, INK2, LIGHT, GRID, BAND = "#1c1b19", "#5e5c57", "#a19d95", "#e4e1da", "#efede8"
plt.rcParams.update({
    "font.family": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "axes.unicode_minus": True, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "axes.linewidth": 0.7,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "svg.fonttype": "path", "svg.hashsalt": "logitlogic-inkling2mini",
})

# ---------------- data ----------------
USERS = [1, 2, 4, 8, 16, 32, 64]
T1_TOTAL = [223, 337, 493, 684, 1121, 1759, 2838]   # T1_BENCH, one session, temperature 1.0
T0_TOTAL = [244, 377, 534, 772, 1395, 2399, 3351]   # RUN1 sweep, separate pod, temperature 0
T1_PER = [227, 194, 137, 99, 82, 65, 52]            # median per request
T0_PER = [243, 199, 144, 99, 98, 81, 58]
UNSLOTH_1, MAINLINE_1 = 125.24, 81.35               # quoted (Unsloth), not reproduced

LIVE_TAU = (2.8978, 3.2047)                          # RUN1 live, 40 prompts x 512, bs 1, greedy
WALL = [  # (label, base, tuned): single-request wall clock, shipped vs tuned drafter
    ("RTX\nmedian", 239.8, 242.9), ("RTX\nmean", 243.3, 254.9), ("RTX\ntotal", 230.7, 238.2),
    ("B200\nmedian", 376, 371), ("B200\nmean", 380, 404),
]

CTX = [1000, 8000, 32000, 128000, 262171, 524315, 1040027]
COLD = [0.08, 0.287, 1.5, 8.1, 29.6, 81.1, 290.4]            # 32k: observed 1.3-1.7 s
CACHED = [0.08, 0.086, 0.1175, 0.103, 0.167, 0.210, 0.387]   # 32k: observed 0.090-0.145 s


def pct(a, b):
    return 100 * (b / a - 1)


def log2x(ax, right=80, left=0.55):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(USERS))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.set_xlim(left, right)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def panel_label(ax, s, x=-0.16):
    ax.text(x, 1.04, s, transform=ax.transAxes, fontsize=plt.rcParams["font.size"] + 0.5, fontweight="bold", color=INK)


# ---------------- figure 1: concurrency ----------------
def fig1(stacked):
    if stacked:
        fig, (a, b) = plt.subplots(2, 1, figsize=(5.0, 6.3))
    else:
        fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.55))
    fs = plt.rcParams["font.size"]
    for ax, t1, t0, lab in ((a, T1_TOTAL, T0_TOTAL, "total output (tokens/s)"),
                            (b, T1_PER, T0_PER, "decode speed per request (tokens/s)")):
        log2x(ax)
        ax.plot(USERS, t0, color=INK2, lw=1.1, ls=(0, (4, 2.5)), marker="o", ms=3.2, mfc="white", mew=0.9,
                label="temperature 0 (separate session)")
        ax.plot(USERS, t1, color=INK, lw=1.7, marker="o", ms=3.6, label="temperature 1.0")
        ax.set_xlabel("concurrent requests (doubling)")
        ax.set_ylabel(lab)
    a.set_ylim(0, 3700)
    a.set_xlim(0.55, 150)
    a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a.annotate("2,838", (64, 2838), xytext=(5, 0), textcoords="offset points", ha="left", va="center", color=INK, fontsize=fs - 0.5)
    a.annotate("3,351", (64, 3351), xytext=(5, 0), textcoords="offset points", ha="left", va="center", color=INK2, fontsize=fs - 0.5)
    a.legend(frameon=False, fontsize=fs - 1, loc="upper left")
    b.set_ylim(0, 270)
    b.axhline(UNSLOTH_1, color=LIGHT, lw=0.9, ls=(0, (1, 1.6)))
    b.text(78, UNSLOTH_1 + 4, "Unsloth build (quoted)", ha="right", va="bottom", fontsize=fs - 1.5, color=INK2)
    b.axhline(MAINLINE_1, color=LIGHT, lw=0.9, ls=(0, (1, 1.6)))
    b.text(0.6, MAINLINE_1 + 4, "llama.cpp mainline\n(quoted)", ha="left", va="bottom", fontsize=fs - 1.5, color=INK2)
    b.annotate("227", (1, 227), xytext=(-5, 0), textcoords="offset points", ha="right", va="center", color=INK, fontsize=fs - 0.5)
    b.annotate("52", (64, 52), xytext=(0, -9), textcoords="offset points", ha="center", va="top", color=INK, fontsize=fs - 0.5)
    panel_label(a, "(a)", -0.13 if stacked else -0.2)
    panel_label(b, "(b)", -0.13 if stacked else -0.2)
    fig.tight_layout(h_pad=1.6 if stacked else None)
    return fig


# ---------------- figure 2: acceptance vs wall clock ----------------
def fig2(stacked, log):
    steps = [r["step"] for r in log]
    taus = [r["tau_chain"] for r in log]
    gain = [pct(taus[0], t) for t in taus]
    if stacked:
        fig, (a, b) = plt.subplots(2, 1, figsize=(5.0, 6.3))
    else:
        fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.55), gridspec_kw={"width_ratios": [1.15, 1]})
    fs = plt.rcParams["font.size"]
    a.plot(steps, gain, color=INK, lw=1.5, marker="o", ms=2.6, label="offline \u03c4, held-out (every checkpoint)")
    live = pct(*LIVE_TAU)
    a.scatter([5700], [live], marker="D", s=24, color="white", edgecolors=INK, linewidths=1.1, zorder=5,
              label="live \u03c4, step 5700 (40 prompts, one request)")
    a.set_xlabel("training step")
    a.set_ylabel("gain over shipped drafter (%)")
    a.set_ylim(0, 12.5)
    a.set_xlim(-200, 6300)
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a.grid(axis="y", color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.legend(frameon=False, fontsize=fs - 1, loc="lower right")
    labels = ["live\n\u03c4"] + [w[0] for w in WALL]
    vals = [live] + [pct(w[1], w[2]) for w in WALL]
    cols = [INK] + [LIGHT] * len(WALL)
    b.axhspan(-2, 2, color=BAND, lw=0, zorder=0)
    b.bar(range(len(vals)), vals, color=cols, width=0.6, zorder=3)
    b.axhline(0, color=INK2, lw=0.7, zorder=4)
    for i, v in enumerate(vals):
        b.text(i, v + (0.35 if v >= 0 else -0.45), f"{v:+.1f}%".replace("-", "\u2212"), ha="center",
               va="bottom" if v >= 0 else "top", fontsize=fs - 1, color=INK)
    b.text(len(vals) - 0.6, 12.3, "shaded: \u00b12% run-to-run noise", ha="right", va="top", fontsize=fs - 1.8, color=INK2)
    b.set_xticks(range(len(vals)))
    b.set_xticklabels(labels, fontsize=fs - 1)
    b.tick_params(axis="x", length=0)
    b.set_ylim(-3.6, 12.5)
    b.set_ylabel("change vs shipped drafter (%)")
    b.grid(axis="y", color=GRID, lw=0.6)
    b.set_axisbelow(True)
    panel_label(a, "(a)", -0.13 if stacked else -0.17)
    panel_label(b, "(b)", -0.13 if stacked else -0.2)
    fig.tight_layout(h_pad=1.6 if stacked else None)
    return fig


# ---------------- figure 3: long context ----------------
def fig3(stacked):
    fig, ax = plt.subplots(figsize=(5.0, 3.5) if stacked else (6.6, 2.6))
    fs = plt.rcParams["font.size"]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.plot(CTX, COLD, color=INK2, lw=1.2, ls=(0, (4, 2.5)), marker="o", ms=3.2, mfc="white", mew=0.9,
            label="cold: first read of the document")
    ax.plot(CTX, CACHED, color=INK, lw=1.7, marker="o", ms=3.6, label="cached: follow-up question, same document")
    ax.errorbar([32000], [1.5], yerr=[[0.2], [0.2]], color=INK2, capsize=2, lw=0.8)
    ax.errorbar([32000], [0.1175], yerr=[[0.0275], [0.0275]], color=INK, capsize=2, lw=0.8)
    ax.axvline(190000, color=LIGHT, lw=0.8, ls=(0, (1, 1.6)))
    ax.text(205000, 1.0, "long-context\nconfiguration \u2192", fontsize=fs - 1.6, color=INK2, va="center")
    ax.text(178000, 1.0, "\u2190 shipping\nconfiguration", fontsize=fs - 1.6, color=INK2, ha="right", va="center")
    for x, y, va, dy in ((1040027, 290.4, "bottom", 3), (1040027, 0.387, "bottom", 3), (128000, 8.1, "bottom", 2)):
        ax.annotate(f"{y:g} s", (x, y), xytext=(-4, dy), textcoords="offset points",
                    ha="right", va=va, fontsize=fs - 1, color=INK)
    ax.set_xticks(CTX)
    ax.set_xticklabels(["1k", "8k", "32k", "128k", "262k", "524k", "1.04M"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("prompt length (tokens)")
    ax.set_ylabel("time to first token (s, log scale)")
    ax.set_ylim(0.04, 700)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(axis="y", color=GRID, lw=0.6, which="major")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=fs - 1, loc="upper left")
    fig.tight_layout()
    return fig


def csp_clean(path):
    """Turn style="..." into presentation attributes and drop <style>, so the SVG renders under a strict CSP."""
    s = open(path, encoding="utf-8").read()
    s = re.sub(r"<defs>\s*<style[^>]*>.*?</style>\s*</defs>", "", s, count=1, flags=re.S)

    def attrs(m):
        out = []
        for d in m.group(1).split(";"):
            if ":" in d:
                k, v = d.split(":", 1)
                out.append(f'{k.strip()}="{v.strip()}"')
        return " ".join(out)

    s = re.sub(r'style="([^"]*)"', attrs, s)
    s = s.replace('<g id="figure_1">', '<g id="figure_1" stroke-linejoin="round" stroke-linecap="butt">', 1)
    assert "style" not in s, path
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(s)


def main():
    log = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
    out = sys.argv[2]
    os.makedirs(os.path.join(out, "paper"), exist_ok=True)
    os.makedirs(os.path.join(out, "web"), exist_ok=True)
    meta = {"Date": None, "Creator": None}

    plt.rcParams["font.size"] = 8.5
    for name, f in (("fig1_concurrency", fig1(False)), ("fig2_acceptance", fig2(False, log)), ("fig3_long_context", fig3(False))):
        f.savefig(os.path.join(out, "paper", name + ".png"), dpi=220)
        plt.close(f)

    plt.rcParams["font.size"] = 10
    for name, f in (("fig1-concurrency", fig1(True)), ("fig2-acceptance", fig2(True, log)), ("fig3-long-context", fig3(True))):
        f.savefig(os.path.join(out, "web", name + ".svg"), metadata=meta)
        csp_clean(os.path.join(out, "web", name + ".svg"))
        f.savefig(os.path.join(out, "web", name + ".png"), dpi=260)  # 5.0 in x 260 = 1,300 px: 2x the 650 px column
        plt.close(f)
    print("figs ok")


if __name__ == "__main__":
    main()
