"""Main-text table of the worked example (EAJ revision, MP call 7 Dec 2026: methodology paper, worked example on data
with at least two lines of business; the full evidence is the 83-window grid and its per-window tables).

R6 (8 Dec 2026): main population = reported claims incl. those never paid (tools/popcfg.py).  Panel A: the window selected
by a stated criterion -- smallest max(Material/Bodily split error at one year, over the run-off) of the horizon-specific
forests among the 83 windows -- window 5/6 (complete run-off).  Panel B: the main valuation date, window 1/10, which is not
selected.  Reads <main population>/eval_final/grid_long.csv, writes paper/eaj/tables/table_showcase.tex.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from popcfg import EVAL as EV  # noqa: E402  (R6: main population, default grid_np4)
TAB = os.path.join(ROOT, "paper", "eaj", "tables")
WINDOWS = [(2, 6, "A"), (1, 10, "B")]  # R6 9 Dec evening: np3 main population, selection among the 30 complete-square windows -> 2/6
METH = [("hs_heur", "Horizon forests"), ("hs_uncal", "\\quad uncalibrated"), ("pd_heur", "Per-DY forests"),
        ("glm_2part", "GLM, no history"), ("glm_2part_hsmall", "GLM, history"),
        ("oc_last3", "Open/closed"), ("bf", "BF"), ("cl_last3", "CL, last 3"),
        ("cl_all", "CL, all")]
COLS = [("Material+Bodily", "h1"), ("Material+Bodily", "total"), ("Material", "h1"), ("Material", "total"), ("Bodily", "h1"), ("Bodily", "total"),
        ("split", "h1"), ("split", "total"), ("all", "h1"), ("all", "total")]


def ordinal(k):
    return f"{k}{'th' if 10 <= k % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th')}"


def f(v, bold, unsigned=False):
    if pd.isna(v):
        return "--"
    s = (f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}") if unsigned else (f"{v:+.0f}" if abs(v) >= 100 else f"{v:+.1f}").replace("-", "$-$")
    return f"\\textbf{{{s}}}" if bold else s


def split_err(d, hor, method=None):
    """Material/Bodily split error per window: (|pred_M - true_M| + |pred_B - true_B|) / (true_M + true_B), per cent."""
    s_ = d[d.subset.isin(["Material", "Bodily"]) & (d.hor == hor)].copy()
    if method is not None:
        s_ = s_[s_.method == method]
    s_["ae"] = (s_.err_agg / 100 * s_.truth_M).abs()
    g = s_.groupby(["FY", "V", "method"]).agg(ae=("ae", "sum"), tr=("truth_M", "sum"), n=("subset", "size"))
    g = g[g.n == 2]
    return (100 * g.ae / g.tr).rename("e").reset_index()


def panel(d, FY, V, tag):
    w = d[(d.FY == FY) & (d.V == V)]
    vals, truth = {}, {}
    for c in COLS:
        if c[0] == "split":
            e = split_err(w, c[1])
            vals[c] = e.set_index("method").e
            truth[c] = w[(w.subset == "Material+Bodily") & (w.hor == c[1])].truth_M.iloc[0]
        else:
            vals[c] = w[(w.subset == c[0]) & (w.hor == c[1])].set_index("method").err_agg
            truth[c] = w[(w.subset == c[0]) & (w.hor == c[1])].truth_M.iloc[0]
    # the open/closed method is defined per claim type: its Material+Bodily error is the sum of the two types' predictions
    for hor in ("h1", "total"):
        c = ("Material+Bodily", hor)
        if pd.isna(vals[c].get("oc_last3", np.nan)):
            parts = [w[(w.subset == t) & (w.hor == hor) & (w.method == "oc_last3")] for t in ("Material", "Bodily")]
            if all(len(p) for p in parts):
                pred = sum(p.truth_M.iloc[0] * (1 + p.err_agg.iloc[0] / 100) for p in parts)
                tru = sum(p.truth_M.iloc[0] for p in parts)
                vals[c] = vals[c].copy()
                vals[c]["oc_last3"] = 100 * (pred / tru - 1)
    cand = [m for m, _ in METH if m != "hs_uncal"]
    best = {c: vals[c].reindex(cand).abs().idxmin() for c in COLS}
    rows = []
    for m, lab in METH:
        rows.append(lab + " & " + " & ".join(f(vals[c].get(m, np.nan), best[c] == m, c[0] == "split") for c in COLS) + r" \\")
    tr = "True reserve (million) & " + " & ".join(f"{truth[c]:.1f}" for c in COLS) + r" \\"
    return rows, tr


def main():
    d = pd.read_csv(os.path.join(EV, "grid_long.csv"))
    # selection: smallest max(split error at one year, over the run-off) of the horizon-specific forests
    e1 = split_err(d, "h1", "hs_heur").set_index(["FY", "V"]).e
    et = split_err(d, "total", "hs_heur").set_index(["FY", "V"]).e
    assert len(e1) == 83 and len(et) == 83
    score = pd.concat([e1, et], axis=1).max(axis=1)
    score = score[score.index.get_level_values("FY") <= 5]  # whole ten-year square observed (30 windows)
    sel = score.idxmin()
    assert sel == (WINDOWS[0][0], WINDOWS[0][1]), sel
    rk = {k: {h: int((e < e.loc[k]).sum()) + 1 for h, e in (("h1", e1), ("total", et))} for k in [(a, b) for a, b, _ in WINDOWS]}
    body = []
    for FY, V, tag in WINDOWS:
        rows, tr = panel(d, FY, V, tag)
        lab = (f"Panel A: window {FY - 0}/{V}, selected" if tag == "A" else f"Panel B: window {FY - 0}/{V}, the main valuation date (not selected)")
        body.append(f"\\midrule\n\\multicolumn{{11}}{{l}}{{\\emph{{{lab}}}}} \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\midrule\n" + tr)
    (a1, b1, _), (a2, b2, _) = WINDOWS
    rA, rB = rk[(a1, b1)], rk[(a2, b2)]
    tex = rf"""\begin{{table}}[ht]
\centering
\caption{{Worked example: signed error of the RBNS reserve in per cent, reported claims including those never paid.
Panel~A: window {a1 - 0}/{b1}, selected as favourable to the method (Section~\ref{{sec:res:example}}).  Panel~B: window {a2 - 0}/{b2}, the main valuation date of the original data, not selected; it is on the updated data
with the never-paid claims restored, so its numbers differ from valuation year~10 in the first panel of Table~\ref{{tab:backtest}} (original
data, claims with a payment).  Horizons: next year (1), run-off (all); M and B: Material and Bodily together.  \emph{{Split}}: $(|\text{{error}}_{{\mathrm{{M}}}}|+|\text{{error}}_{{\mathrm{{B}}}}|)$ over the Material and Bodily
reserve, unsigned.  The cohort methods are fitted separately on each set of claims shown (M and B together, Material, Bodily, all claims), so
their M and B forecast is not the sum of their Material and Bodily forecasts, and their split uses the separate Material and
Bodily fits; they give the next year and the run-off only.  The open/closed method is defined per claim type and given at
one year.  BF: Bornhuetter--Ferguson; CL: cohort chain ladder; GLM: two-part per development year.  Smallest absolute error in each
column (excluding the uncalibrated forests) in bold.}}
\label{{tab:showcase}}
\scriptsize
\setlength{{\tabcolsep}}{{1.8pt}}
\begin{{tabular}}{{lrrrrrrrrrr}}
\toprule
 & \multicolumn{{2}}{{c}}{{M and B}} & \multicolumn{{2}}{{c}}{{Material}} & \multicolumn{{2}}{{c}}{{Bodily}} & \multicolumn{{2}}{{c}}{{Split}} & \multicolumn{{2}}{{c}}{{All claims}} \\
\cmidrule(lr){{2-3}}\cmidrule(lr){{4-5}}\cmidrule(lr){{6-7}}\cmidrule(lr){{8-9}}\cmidrule(l){{10-11}}
\textbf{{Method}} & 1 & all & 1 & all & 1 & all & 1 & all & 1 & all \\
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""
    open(os.path.join(TAB, "table_showcase.tex"), "w").write(tex)
    print(tex)


if __name__ == "__main__":
    main()
