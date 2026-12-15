"""Figures of the EAJ revision.  Usage: python tools/rev_figures.py [--out paper/eaj/figures]
backtest_h1.pdf: one-year error at nine valuation dates, all claims and excluding annuities (inputs as tools/rev_tables.py backtest).
"""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

R = "results/rev"
# categorical slots 1-4 of the validated reference palette (blue, orange, aqua, yellow) + neutral ink for the chain ladder
COL = {"forest": "#2a78d6", "bf": "#eb6834", "glm": "#1baf7a", "cl3": "#eda100"}
INK, MUTED = "#0b0b0b", "#52514e"


def backtest(out):
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import rev_tables
    d = rev_tables._nine()
    series = [("h1_hs_paper", "Horizon forest (heuristic rule)", COL["forest"], "o", "-"),
              ("h1_bf", "Bornhuetter–Ferguson", COL["bf"], "s", "--"),
              ("h1_glm", "GLM, two-part, per DY", COL["glm"], "^", "-."),
              ("h1_pd_paper", "Per-DY forest (heuristic rule)", COL["cl3"], "D", ":")]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0), sharey=True)
    for ax, pop, title in zip(axes, ("all", "no_annuity"), ("(a) All claim types", "(b) Excluding annuity claims")):
        x = d[pop]
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(10.5, color="#c3c2b7", lw=0.8, ls=(0, (2, 2)))
        for col, lab, c, m, ls in series:
            ax.plot(x.index, x[col], color=c, marker=m, ms=4.5, lw=1.8, ls=ls, label=lab)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xticks(range(6, 15)); ax.set_xlabel("Valuation year", fontsize=9, color=INK)
        ax.tick_params(labelsize=8, colors=MUTED)
        ax.grid(axis="y", color="#e6e5e0", lw=0.6)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        for s_ in ("left", "bottom"):
            ax.spines[s_].set_color("#c3c2b7")
    axes[0].set_ylabel("One-year error (%)", fontsize=9, color=INK)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, frameon=False, handlelength=3.5)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.savefig(f"{out}/backtest_h1.pdf")
    fig.savefig(f"{out}/backtest_h1.png", dpi=150)
    print("wrote", f"{out}/backtest_h1.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="paper/eaj/figures")
    backtest(ap.parse_args().out)
