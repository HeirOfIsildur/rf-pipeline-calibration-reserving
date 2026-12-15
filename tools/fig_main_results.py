#!/usr/bin/env python3
"""Main-text figures of the EAJ revision (15 Dec 2026), drawn from the LaTeX tables themselves so that they cannot
disagree with them.

  fig_grid.pdf      Figure 1, from Table 3 (tables/table_grid.tex): mean absolute error over the 83 windows, one year
                    and run-off, for all claims, the split over three types, Material and Bodily.
  fig_backtest.pdf  Figure 2, from Table 2 (tables/table_backtest.tex): one-year error at the nine valuation dates,
                    claims with a payment and all reported claims.

Encoding: the forests carry the first three categorical slots (blue, orange, aqua); the benchmarks are greys with
distinct marker shapes, so identity never rests on colour alone (print, CVD).  Usage: python tools/fig_main_results.py
"""
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "paper", "eaj", "tables")
FIG = os.path.join(ROOT, "paper", "eaj", "figures")

TEXT, GRID = "#191919", "#d9d9d9"
STYLE = {  # entity -> (colour, marker, linestyle)
    "Horizon forest": ("#257de0", "o", "-"),
    "Horizon + case r.": ("#f47230", "D", "-"),
    "Per-DY forest": ("#00b894", "s", "-"),
    "GLM, no history": ("#4d4d4d", "^", "--"),
    "GLM, history": ("#4d4d4d", "v", ":"),
    "Open/closed": ("#808080", "P", "-."),
    "Bornhuetter--Ferguson": ("#191919", "X", "--"),
    "CL, last 3 diag.": ("#a6a6a6", "*", ":"),
}
LABEL = {"Bornhuetter--Ferguson": "Bornhuetter–Ferguson"}

plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": "#808080", "axes.linewidth": 0.6,
                     "xtick.color": TEXT, "ytick.color": TEXT, "axes.labelcolor": TEXT, "text.color": TEXT,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})


def num(s):
    s = s.replace("\\textbf{", "").replace("}", "").replace("$", "").strip()
    return None if s in ("--", "") else float(s)


def rows(path):
    out = []
    for line in open(path, encoding="utf-8"):
        if "&" in line and line.rstrip().endswith("\\\\") and not line.lstrip().startswith(("%", "\\multicolumn", " &")):
            cells = [c.strip() for c in line.rstrip().rstrip("\\").split("&")]
            out.append(cells)
        elif line.lstrip().startswith("\\multicolumn"):
            out.append(["#panel", re.sub(r".*\\emph\{(.*?)\}.*", r"\1", line.strip())])
    return out


def grid_table():
    cols = ["Horizon forest", "Horizon + case r.", "Per-DY forest", "GLM, no history", "GLM, history", "Open/closed",
            "Bornhuetter--Ferguson", "CL, last 3 diag."]
    data, panel = {}, None
    for r in rows(os.path.join(TAB, "table_grid.tex")):
        if r[0] == "#panel":
            panel = "One year" if r[1].startswith("One year") else "Run-off"
            continue
        if r[0].startswith("\\textbf") or panel is None:
            continue
        data[(panel, r[0])] = dict(zip(cols, map(num, r[1:])))
    return data


def backtest_table():
    data, panel = {}, None
    for r in rows(os.path.join(TAB, "table_backtest.tex")):
        if r[0] == "#panel":
            panel = r[1]
            continue
        if panel is None or r[0].startswith("\\textbf") or r[0].startswith("Truth"):
            continue
        data[(panel, r[0])] = [num(c) for c in r[1:10]]
    return data


def fig_grid():
    d = grid_table()
    show = ["Horizon forest", "Horizon + case r.", "Per-DY forest", "GLM, no history", "Open/closed",
            "Bornhuetter--Ferguson", "CL, last 3 diag."]
    cats = [("All claims", "All claims"), ("Split, 3 types", "Split (3 types)"), ("Material", "Material"),
            ("Bodily", "Bodily")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.55), sharey=True)
    offs = {m: (i - (len(show) - 1) / 2) * 0.1 for i, m in enumerate(show)}
    for ax, panel in zip(axes, ["One year", "Run-off"]):
        for j, (key, _) in enumerate(cats):
            y = len(cats) - 1 - j
            ax.axhspan(y - 0.42, y + 0.42, color="#f4f4f4", zorder=0, lw=0)
            for m in show:
                v = d[(panel, key)][m]
                if v is None:
                    continue
                c, mk, _ = STYLE[m]
                ax.plot(v, y + offs[m], marker=mk, color=c, ms=5.2 if mk != "*" else 7, ls="none", zorder=3,
                        mec="white", mew=0.5)
        ax.set_title(panel, fontsize=8.5, loc="left")
        ax.set_xlim(0, 60)
        ax.set_xlabel("Mean absolute error over the windows (%)")
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(cats)))
    axes[0].set_yticklabels([lab for _, lab in cats][::-1])
    axes[0].set_ylim(-0.5, len(cats) - 0.5)
    handles = [Line2D([], [], marker=STYLE[m][1], color=STYLE[m][0], ls="none", ms=5.5 if STYLE[m][1] != "*" else 7.5,
                      label=LABEL.get(m, m)) for m in show]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02),
               handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    p = os.path.join(FIG, "fig_grid.pdf")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def fig_backtest():
    d = backtest_table()
    years = list(range(6, 15))
    pan = [("All claims with a payment", "Claims with a payment"),
           ("All reported claims incl.\\ never paid (grid windows 1/6--1/10, 2/10--5/10, common cells)",
            "All reported claims")]
    series = [("Horizon, heuristic", "Horizon forest"), ("Per-DY, heuristic", "Per-DY forest"),
              ("GLM, two-part", "GLM, no history"), ("Bornh.--Ferguson", "Bornhuetter--Ferguson"),
              ("CL, last 3 diag.", "CL, last 3 diag.")]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.55), sharey=True)
    for ax, (pkey, title) in zip(axes, pan):
        ax.axvspan(10.5, 14.5, color="#f4f4f4", lw=0, zorder=0)
        ax.axhline(0, color="#808080", lw=0.6, zorder=1)
        if pkey.startswith("All claims"):
            v = d[(pkey, "Horizon, uncal.")]
            ax.plot(years, v, color="#257de0", lw=1.0, ls=(0, (1, 1.5)), zorder=2)
            ax.annotate("Horizon forest, uncalibrated", (6.1, v[0] + 4), fontsize=7, color="#257de0")
        for rk, ent in series:
            c, mk, ls = STYLE[ent]
            ax.plot(years, d[(pkey, rk)], color=c, lw=1.4 if "forest" in ent else 1.0, ls=ls, marker=mk,
                    ms=4 if mk != "*" else 6, mec="white", mew=0.4, zorder=3)
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.set_xticks(years)
        ax.set_xlim(5.5, 14.5)
        ax.set_xlabel("Valuation year")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.text(12.5, 52, "added after the\ndesign was fixed", ha="center", va="top", fontsize=6.5, color="#666666")
    axes[0].set_ylabel("One-year error (%)")
    axes[0].set_ylim(-80, 55)
    handles = [Line2D([], [], color=STYLE[e][0], ls=STYLE[e][2], marker=STYLE[e][1], ms=4.5 if STYLE[e][1] != "*" else 6,
                      lw=1.2, label=LABEL.get(e, e)) for _, e in series]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02),
               handletextpad=0.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    p = os.path.join(FIG, "fig_backtest.pdf")
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    for p in (fig_grid(), fig_backtest()):
        print("Saved:", p)
