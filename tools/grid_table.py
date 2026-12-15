"""Tables of the start x end grid for the EAJ revision (main Table 'tab:grid' and SI Table 'tab:s_grid').

Reads results/rev/grid/eval_capped/grid_long.csv (tools/grid_eval.py) and writes
  paper/eaj/tables/table_grid.tex      mean absolute error over all windows [share of windows within 25 %], h1 and run-off
  paper/eaj/tables/table_s_grid.tex    the same for every horizon, with median and maximum
  results/rev/grid/eval_capped/grid_numbers.txt   every number quoted in the text
Every window of the grid enters; nothing is selected.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from popcfg import EVAL as EV  # noqa: E402  (R6: main population, default grid_np4)
TAB = os.path.join(ROOT, "paper", "eaj", "tables")
METH = [("hs_heur", "Horizon\\\\forest"), ("hscr_heur", "Horizon\\\\+ case r."), ("pd_heur", "Per-DY\\\\forest"), ("glm_2part", "GLM\\\\no h."),
        ("glm_2part_hsmall", "GLM\\\\hist."), ("oc_last3", "Open/\\\\closed"), ("bf", "BF"),
        ("cl_last3", "CL\\\\last 3"), ("cl_all", "CL\\\\all")]
GROUPS = [("all", "All claims"), ("Material+Bodily+Technical", "No annuities"), ("Material", "Material"),
          ("Bodily", "Bodily"), ("Technical", "Technical"), ("Annuity", "Annuity")]
HN = {"h1": "one year", "h2": "second year", "h3plus": "third year on", "total": "run-off"}
SPLITS = [(["Material", "Bodily", "Technical"], "Split, 3 types"), (["Material", "Bodily", "Technical", "Annuity"], "Split, 4 types")]


UM = None


def agg_table(d, sub, hor):
    x = d[(d.subset == sub) & (d.hor == hor)]
    return x.pivot_table(index=["FY", "V"], columns="method", values="err_agg").abs()


def split_table(d, types, hor):
    """Type-level error: sum over the types of |predicted - true| / total truth, from the single-type rows (all methods)."""
    s = d[d.subset.isin(types) & (d.hor == hor)].copy()
    s["ae"] = (s.err_agg / 100 * s.truth_M).abs()
    g = s.groupby(["FY", "V", "method"]).agg(ae=("ae", "sum"), tr=("truth_M", "sum"), n=("subset", "size")).reset_index()
    g = g[g.n == len(types)]
    return (100 * g.ae / g.tr).to_frame("e").join(g[["FY", "V", "method"]]).pivot_table(index=["FY", "V"], columns="method", values="e")


def horizon_split(d, sub):
    """Sum over the horizons 1, 2 and 3+ of the absolute error of each horizon's reserve, divided by the total truth; only
    windows in which all three horizons are observed (R6, referee round 6)."""
    s = d[(d.subset == sub) & d.hor.isin(["h1", "h2", "h3plus"])].copy()
    s["ae"] = (s.err_agg / 100 * s.truth_M).abs()
    g = s.groupby(["FY", "V", "method"]).agg(ae=("ae", "sum"), tr=("truth_M", "sum"), n=("hor", "size")).reset_index()
    g = g[g.n == 3]
    return (100 * g.ae / g.tr).to_frame("e").join(g[["FY", "V", "method"]]).pivot_table(index=["FY", "V"], columns="method", values="e")


def cell(a, m, best):
    if m not in a or a[m].isna().all():
        return "--"
    v = a[m].dropna()
    s = f"{v.mean():.1f}"   # medians in Table S18 (the main table must fit the text width)
    return f"\\textbf{{{s}}}" if s == best else s   # ties at the displayed precision are all bold


def row(label, a):
    means = {m: a[m].mean() for m, _ in METH if m in a and a[m].notna().any()}
    best = f"{min(means.values()):.1f}"
    return label + " & " + " & ".join(cell(a, m, best) for m, _ in METH) + " \\\\"


def main():
    global METH
    full = METH
    METH = [m for m in full if m[0] != "cl_all"]   # R6: main table without the all-years chain ladder (in Table S15)
    d = pd.read_csv(os.path.join(EV, "grid_long.csv"))
    global UM
    umf = os.path.join(os.path.dirname(EV), "eval_um", "grid_long_combined.csv")
    UM = pd.read_csv(umf) if (os.path.exists(umf) and "grid_np4" in EV) else None
    n_win = d[["FY", "V"]].drop_duplicates().shape[0]
    lines, nums = [], []
    head = " & " + " & ".join(f"\\textbf{{\\shortstack{{{h}}}}}" for _, h in METH) + " \\\\"
    for hor in ("h1", "total"):
        lines.append(f"\\midrule\n\\multicolumn{{9}}{{l}}{{\\emph{{{HN[hor].capitalize()}: error of the aggregate}}}} \\\\")
        for sub, lab in GROUPS:
            a = agg_table(d, sub, hor)
            lines.append(row(lab, a))
            for m in a.columns:
                nums.append((hor, sub, m, len(a), a[m].mean(), a[m].median(), (a[m] <= 25).mean() * 100, a[m].max()))
        if UM is not None:   # R6: untyped claims scored with Material, as they are modelled under the first type rule
            lines.append(row("Material + untyped", agg_table(UM, "Material", hor)))
            lines.append(row("Split + untyped", split_table(UM, ["Material", "Bodily", "Technical"], hor)))
        for types, lab in SPLITS:
            a = split_table(d, types, hor)
            lines.append(row(lab, a))
            for m in a.columns:
                nums.append((hor, "split:" + "+".join(types), m, len(a), a[m].mean(), a[m].median(), (a[m] <= 25).mean() * 100, a[m].max()))
            for m in a.columns:
                if m != "hs_heur":
                    nums.append((hor, "split-wins:" + "+".join(types), m, len(a), 100 * (a["hs_heur"] < a[m]).mean(), np.nan, np.nan, np.nan))
        if hor == "total":   # R6: horizon split, no netting across the horizons 1, 2, 3+ (windows with all three observed)
            for sub, lab in (("all", "Hor. split, all"), ("Material+Bodily+Technical", "Hor. split, no ann.")):
                a = horizon_split(d, sub)
                lines.append(row(lab, a))
                for m in a.columns:
                    nums.append(("hsplit", sub, m, len(a), a[m].mean(), a[m].median(), np.nan, a[m].max()))
    body = "\n".join(lines)
    tex = rf"""\begin{{table}}[htbp]
\centering
\caption{{Repeated back-tests over {n_win} windows: mean absolute error over the windows in per cent of the RBNS reserve of the
reported claims, including those never paid (the main analysis: claim type of a claim unknown until its first payment;
Table~\ref{{tab:npaid_main}} gives the other type rules and the claims with a payment only).  A window is ten consecutive accident years of the
updated data with the valuation date at its year 5 to~10; every window whose next calendar year is observed enters, and the
whole pipeline and every benchmark are refitted in each.  \emph{{One year}}: payments of the next calendar year.
\emph{{Run-off}}: payments inside the ten-year square up to the last observed calendar year.  Every method is scored on the
cells that all methods predict: accident years from the second, development years with a per-DY model, calendar years
up to the last observed one.  \emph{{Split}}: the sum over the
claim types of the absolute error of each type's reserve, divided by the total; it is zero only if every type is right, and
cannot be reduced by errors that offset between types.  Horizon and per-DY: forests with log target and two-stage zero handling
under the heuristic rule; Horizon + case r.: the horizon-specific forests with the case-reserve features of Section~S17.  BF: Bornhuetter--Ferguson; CL: cohort chain ladder on the last three diagonals (all years in Table~S15).
\emph{{Split, 3 types}}: Material, Bodily, Technical. \emph{{Horizon split}}: the sum over the horizons 1, 2 and 3+ of the
absolute error of each horizon's reserve, divided by the total, so that errors cannot offset between horizons (78 windows in
which all three are observed; the cohort methods give no second-year forecast).  GLM: two-part per development year, without payment history (no h.) or with four history covariates (hist.)
(log cumulative paid, log paid in the previous year, any prior payment, number of years with a payment).  Open/closed:
next-year payment per reported claim by claim type, development year and status at the valuation date (open case reserve or
not), estimated from the last three calendar years; it uses the case reserves, which otherwise only the forests of the column Horizon + case r.\ use, and is given at one
year only.  The cohort methods and the open/closed method are fitted on each type's own claims for the type rows and the
split.  The smallest mean in each row is in bold; means over the windows (the paired comparisons average within valuation
years first).  Every horizon, the median and the
maximum are in Table~S15, paired comparisons in Tables~S18, S18b and~S20.}}
\label{{tab:grid}}
\scriptsize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lrrrrrrrr}}
\toprule
{head}
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    open(os.path.join(TAB, "table_grid.tex"), "w").write(tex)

    METH = full
    head = " & " + " & ".join(f"\\textbf{{\\shortstack{{{h}}}}}" for _, h in METH) + " \\\\"
    # SI: every horizon, mean / median / max for the aggregate
    sl = []
    for sub, lab in GROUPS:
        sl.append(f"\\midrule\n\\multicolumn{{10}}{{l}}{{\\emph{{{lab}}}}} \\\\")
        for hor in ("h1", "h2", "h3plus", "total"):
            a = agg_table(d, sub, hor)
            cells = []
            for m, _ in METH:
                if m in a and a[m].notna().any():
                    v = a[m].dropna()
                    cells.append(f"{v.mean():.0f}/{v.median():.0f}/{v.max():.0f}")
                else:
                    cells.append("--")
            sl.append(f"\\quad {HN[hor]} & " + " & ".join(cells) + " \\\\")
    stex = rf"""\begin{{table}}[ht]
\centering
\caption{{Repeated back-tests over {n_win} windows (Table~3 of the main text), every horizon: mean / median / maximum of
the absolute error of the aggregate RBNS reserve in per cent.  The cohort methods give the next year and the run-off only.
Horizons that end after the last observed calendar year are evaluated up to it, so that later horizons enter fewer windows
(second year 81, third year on 78).}}
\label{{tab:s_grid}}
\tiny
\setlength{{\tabcolsep}}{{2pt}}
\begin{{tabular}}{{lrrrrrrrrr}}
\toprule
{head}
{chr(10).join(sl)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    open(os.path.join(TAB, "table_s_grid.tex"), "w").write(stex)

    nd = pd.DataFrame(nums, columns=["hor", "subset", "method", "windows", "mean", "median", "within25", "max"])
    with open(os.path.join(EV, "grid_numbers.txt"), "w") as f:
        f.write(nd.round(1).to_string(index=False))
    print(open(os.path.join(TAB, "table_grid.tex")).read())


if __name__ == "__main__":
    main()
