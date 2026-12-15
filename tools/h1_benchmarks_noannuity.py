"""One-year (h = 1) error on the same RBNS claims, all claims vs excluding annuities (EAJ revision, C1 checks).

Methods: leading forest (paper heuristic arm, Buhlmann-Straub arm, uncalibrated), per-DY GLMs of tools/glm_benchmark.py
(branch eaj-rev-glm), and the chain-ladder family of analysis_h152/a4_benchmarks.py on the report-cohort triangle
(CL, CL on the last 3 diagonals, Cape Cod, Bornhuetter-Ferguson, Berquist-Sherman-style), valuation years 6..10.

Usage: python tools/h1_benchmarks_noannuity.py <forest_root> <glm_panel: s5|v1> <out.csv>
  forest_root holds val<V>/predictions__random_forest__per_dy__log1p__two_stage.csv
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
ROOT, PANEL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
H152 = os.environ.get("H152_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis_h152"))
GLM = os.environ.get("GLM_DIR", os.path.join("results/rev", "glm", "private"))
sys.path.insert(0, H152)
sys.argv = ["x"]
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import lib  # noqa: E402
import a4_benchmarks as a4  # noqa: E402

LEAD = "random_forest__per_dy__log1p__two_stage"
cl_all = lib.claims().copy()
tx_all = lib.txn().copy()
types = cl_all.set_index("claim_no").claim_type
rows = []
for V in range(6, 11):
    f = pd.read_csv(f"{ROOT}/val{V}/predictions__{LEAD}.csv",
                    usecols=["claim_no", "accident_year", "dev_lag", "true_incremental_payment",
                             "pred__none", "pred__paper", "pred__cv_dy", "pred__cv_dy_bs1", "pred__cv_type_bs1"])
    g = pd.read_csv(f"{GLM}/predictions_vy{V}_{PANEL}.csv.gz")
    for pop in ["all", "no_annuity", "annuity"]:
        def keep(d):
            t = d.claim_no.map(types)
            return d if pop == "all" else (d[t != "Annuity"] if pop == "no_annuity" else d[t == "Annuity"])
        ff = keep(f)
        ff = ff[(ff.accident_year + ff.dev_lag - 1 - V == 1) & ff.pred__paper.notna()]
        T = ff.true_incremental_payment.sum()
        r = dict(V=V, pop=pop, h1_truth_M=T / 1e6)
        for a in ["none", "paper", "cv_dy", "cv_dy_bs1", "cv_type_bs1"]:
            r[f"forest_{a}"] = 100 * (ff[f"pred__{a}"].sum() / T - 1)
        gg = keep(g)
        gg = gg[gg.accident_year + gg.dev_lag - 1 - V == 1]
        for m in ["fs_nohist_per_dy", "fs_hist_per_dy", "tw_nohist_per_dy", "po_nohist_per_dy", "fs_nohist_single", "fs_hist_single"]:
            x = gg[gg[m].notna()]
            r["glm_" + m] = 100 * (x[m].sum() / x.true_incremental_payment.sum() - 1)
        if pop != "annuity":
            lib._claims = cl_all if pop == "all" else cl_all[cl_all.claim_type != "Annuity"]
            lib._txn = tx_all if pop == "all" else tx_all[tx_all.claim_type != "Annuity"]
            d = a4.run(V)
            d = d[d.population == "RBNS cohort"].set_index("method")
            r["cl_truth_M"] = d.truth_h1_M.iloc[0]
            for m in ["CL", "CL last 3 diag", "Cape Cod", "Bornhuetter-Ferguson", "Berquist-Sherman-style CL"]:
                r[m] = d.loc[m, "next_year_err_pct"]
        rows.append(r)
        print(V, pop, flush=True)
o = pd.DataFrame(rows)
o.to_csv(OUT, index=False)
pd.set_option("display.width", 300)
print(o.round(1).to_string(index=False))
num = [c for c in o.columns if c not in ("V", "pop", "h1_truth_M", "cl_truth_M")]
print("\nmean |h=1 error| over V = 6..10")
print(o.groupby("pop")[num].agg(lambda s: s.abs().mean()).round(1).T.to_string())
