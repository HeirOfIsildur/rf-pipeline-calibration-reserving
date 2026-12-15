"""Back-tests on shifted ten-year windows (valuation at the end of the window's last year, I = 10): error by horizon of
the horizon-specific forests, the forests per development year, the per-DY two-part GLM without payment history and the
chain-ladder family on the report-cohort triangle, on the same reported claims, all claims and excluding annuities.

Usage: python tools/window_eval.py <out.csv> <label>=<data_dir>,<ms_dir>,<perdy_dir>,<glm_predictions.csv.gz> [...]
  ms_dir / perdy_dir hold predictions__random_forest__{multi_step,per_dy}__log1p__two_stage.csv
One process per window is spawned for the chain-ladder helpers (analysis_h152 reads RESERVING_DATA_DIR at import).
"""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MS = "random_forest__multi_step__log1p__two_stage"
PD_ = "random_forest__per_dy__log1p__two_stage"
ARMS = {"none": "uncalibrated", "paper": "heuristic", "cv_type_bs1": "credibility"}
I = 10

CL_CODE = r"""
import sys, json, os
sys.path.insert(0, os.path.join(sys.argv[1], "analysis_h152")); sys.argv = ["x"]
import lib, a4_benchmarks as a4
cl_all, tx_all = lib.claims().copy(), lib.txn().copy(); out = {}
for pop in ("all", "no_annuity"):
    lib._claims = cl_all if pop == "all" else cl_all[cl_all.claim_type != "Annuity"]
    lib._txn = tx_all if pop == "all" else tx_all[tx_all.claim_type != "Annuity"]
    d = a4.run(10); d = d[d.population == "RBNS cohort"].set_index("method")
    out[pop] = {m: [float(d.loc[m, "next_year_err_pct"]), float(d.loc[m, "reserve_err_pct"])] for m in ["CL", "CL last 3 diag", "Bornhuetter-Ferguson"]}
print(json.dumps(out))
"""


def errs(pred, y, h):
    def e(k):
        return 100 * (pred[k].sum() / y[k].sum() - 1) if y[k].sum() > 0 else np.nan
    return dict(h1=e(h == 1), h2=e(h == 2), h3plus=e(h >= 3), total=e(h >= 1))


def main():
    out, rows = sys.argv[1], []
    for spec in sys.argv[2:]:
        label, rest = spec.split("=", 1)
        data, msd, pdd, glm = rest.split(",")
        ty = pd.read_csv(os.path.join(data, "claims_individual.csv")).set_index("claim_no").claim_type
        m = pd.read_csv(os.path.join(msd, f"predictions__{MS}.csv"))
        p = pd.read_csv(os.path.join(pdd, f"predictions__{PD_}.csv"))
        keys = ["claim_no", "accident_year", "dev_lag"]
        m = m.merge(p[keys + [f"pred__{a}" for a in ARMS]].rename(columns={f"pred__{a}": f"pd__{a}" for a in ARMS}), on=keys, how="left")
        if glm and os.path.exists(glm):
            g = pd.read_csv(glm, usecols=keys + ["fs_nohist_per_dy"])
            m = m.merge(g, on=keys, how="left")
        m["h"] = m.accident_year + m.dev_lag - 1 - I
        m = m[m.h >= 1].copy()
        m["type"] = m.claim_no.map(ty)
        common = m.pred__none.notna() & m.pd__none.notna()
        cl = json.loads(subprocess.run([sys.executable, "-c", CL_CODE, ROOT], capture_output=True, text=True, check=True,
                                       env={**os.environ, "RESERVING_DATA_DIR": os.path.abspath(data)}).stdout.strip().splitlines()[-1])
        for pop, pm in (("all", pd.Series(True, index=m.index)), ("no_annuity", m.type != "Annuity")):
            x = m[common & pm]
            y, h = x.true_incremental_payment, x.h
            base = dict(window=label, pop=pop, cells=len(x), truth_h1_M=y[h == 1].sum() / 1e6, truth_h2_M=y[h == 2].sum() / 1e6,
                        truth_h3plus_M=y[h >= 3].sum() / 1e6, truth_total_M=y.sum() / 1e6)
            for a, nm in ARMS.items():
                rows.append({**base, "method": f"horizon-specific forests, {nm}", **errs(x[f"pred__{a}"], y, h)})
            for a, nm in ARMS.items():
                rows.append({**base, "method": f"forests per DY, {nm}", **errs(x[f"pd__{a}"], y, h)})
            if "fs_nohist_per_dy" in x:
                k = x.fs_nohist_per_dy.notna()
                rows.append({**base, "method": "GLM two-part per DY, no history", **errs(x.fs_nohist_per_dy[k], y[k], h[k])})
            for mth, (e1, et) in cl[pop].items():
                rows.append({**base, "method": f"cohort {mth}", "h1": e1, "h2": np.nan, "h3plus": np.nan, "total": et})
    o = pd.DataFrame(rows)
    o.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    for pop in ("all", "no_annuity"):
        for col in ("h1", "h2", "h3plus", "total"):
            t = o[o["pop"] == pop].pivot(index="method", columns="window", values=col).round(1)
            t["mean_abs"] = t.abs().mean(axis=1).round(1)
            print(f"\n{col} error %, {pop}"); print(t.to_string())


if __name__ == "__main__":
    main()
