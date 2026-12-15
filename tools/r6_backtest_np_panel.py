"""R6 (8 Dec 2026, referee round 6): adds to Table 2 (paper/eaj/tables/table_backtest.tex, written by tools/rev_tables.py)
a third panel with the nine valuation dates on all reported claims including those never paid -- the windows 1/6..1/10 and
2/10..5/10 of the 83-window grid (results/rev/grid_np4/eval_final/grid_long.csv, updated data, common cells).
Idempotent: the panel sits between %R6-NP-BEGIN and %R6-NP-END."""
import os, re
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "paper", "eaj", "tables", "table_backtest.tex")
import sys
sys.path.insert(0, os.path.join(ROOT, "tools"))
from popcfg import EVAL  # noqa: E402  (R6: main population)
d = pd.read_csv(os.path.join(EVAL, "grid_long.csv"))
d = d[(d.subset == "all") & (d.hor == "h1")]
nine = [(1, v) for v in range(6, 11)] + [(fy, 10) for fy in range(2, 6)]
R = [("pd_heur", "Per-DY, heuristic"), ("pd_cred", "Per-DY, credibility"), ("hs_heur", "Horizon, heuristic"),
     ("hs_cred", "Horizon, credibility"), ("glm_2part", "GLM, two-part"), ("glm_2part_hsmall", "GLM, history"),
     ("oc_last3", "Open/closed"), ("bf", "Bornh.--Ferguson"), ("cl_last3", "CL, last 3 diag.")]
def f(v):
    return "--" if pd.isna(v) else f"${v:+.1f}$"
truth = [d[(d.FY == a) & (d.V == b)].truth_M.iloc[0] for a, b in nine]
lines = ["%R6-NP-BEGIN", r"\midrule",
         r"\multicolumn{12}{l}{\emph{All reported claims incl.\ never paid (grid windows 1/6--1/10, 2/10--5/10, common cells)}} \\",
         "Truth (M) & " + " & ".join(f"{t:.1f}" for t in truth) + r" & & \\"]
for m, lab in R:
    v = [d[(d.FY == a) & (d.V == b) & (d.method == m)].err_agg.iloc[0] for a, b in nine]
    lines.append(lab + " & " + " & ".join(f(x) for x in v) + f" & {np.mean(np.abs(v[:5])):.1f} & {np.mean(np.abs(v[5:])):.1f}" + r" \\")
lines.append("%R6-NP-END")
s = open(TAB).read()
s = re.sub(r"%R6-NP-BEGIN.*?%R6-NP-END\n", "", s, flags=re.S)
s = s.replace("\\bottomrule\n\\end{tabular}", "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}", 1)
old = "for four benchmarks on the same reported claims."
if old in s:
    s = s.replace(old, "for four benchmarks on the same claims.  The first two panels are on the claims with a payment\n(Sections~\\ref{sec:res:rbns} and~\\ref{sec:res:backtest}); the third is on all reported claims including those never paid, from the\n83 windows of Section~\\ref{sec:res:grid} (updated data, its common cells and its truth), with the open/closed method and the GLM\nwith four history covariates added.")
open(TAB, "w").write(s)
print("\n".join(lines))
