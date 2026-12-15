"""R6 (9 Dec 2026, referee round 8): Table S108 -- both forest structures under both calibration rules, three type rules and
on the claims with a payment: mean absolute error over the 83 windows at one year, in the second year and over the observed
run-off, on all claims and on the Material/Bodily/Technical split.  Same grid files and common cells as Tables 3 and 4."""
import os, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from grid_table import agg_table, split_table  # noqa: E402
POPS = [("grid_np3", "All reported claims, type unknown until the first payment (main analysis)"),
        ("grid_np2", "All reported claims, type as recorded in the extract (no liability set at closure; optimistic scenario)"),
        ("grid_np4", "All reported claims, no-liability claims pooled with Material"),
        ("grid", "Claims with a payment only")]
ROWS = [("hs_heur", "Horizon, heuristic"), ("pd_heur", "Per-DY, heuristic"), ("hs_cred", "Horizon, credibility"),
        ("pd_cred", "Per-DY, credibility")]
lines = []
for pop, lab in POPS:
    d = pd.read_csv(os.path.join(ROOT, "results/rev", pop, "eval_final", "grid_long.csv"))
    cols = [agg_table(d, "all", "h1"), agg_table(d, "all", "h2"), agg_table(d, "all", "total"),
            split_table(d, ["Material", "Bodily", "Technical"], "h1"), split_table(d, ["Material", "Bodily", "Technical"], "total")]
    lines.append(r"\midrule" + "\n" + r"\multicolumn{6}{l}{\emph{" + lab + r"}} \\")
    for m, rl in ROWS:
        vals = [c[m].mean() for c in cols]
        lines.append(rl + " & " + " & ".join(f"{v:.1f}" for v in vals) + r" \\")
    n = [len(c[ROWS[0][0]].dropna()) for c in cols]
lines.append(r"\midrule" + "\n" + "Windows & " + " & ".join(str(x) for x in n) + r" \\")
tex = r"""\begin{table}[ht]
\centering
\caption{Forest structures under both calibration rules (heuristic weight, credibility weights; Section~4.3 of the main text),
the three type rules of Table~S19 and on the claims with a payment: mean absolute error in per cent over the windows of main-text Table~3, on the
cells common to all methods.  One year, second year and observed run-off of all claims; split: the type-level error over the
Material, Bodily and Technical claims.  Horizon and per-DY forests differ both in aligning the histories with the horizon and
in pooling the development years.}
\label{tab:s_structure}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrr}
\toprule
 & \textbf{All, 1 yr} & \textbf{All, 2nd yr} & \textbf{All, run-off} & \textbf{Split, 1 yr} & \textbf{Split, run-off} \\
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(os.path.join(ROOT, "paper", "eaj", "tables", "table_s_structure.tex"), "w").write(tex)
print(tex)
