"""NEVER-PAID ROBUSTNESS COPY (Dec 2026) of tools/grid_eval.py: data data/windows_np/w<FY> (data/convert_data_np.py,
reported claims never paid restored), forest fits results/rev/grid_np/ms/ (Chimera results_grid_np_ms/), GLM fits
results/rev/grid_np/glm/. R6 (8 Dec 2026): with GRID_NP_PD=1 the per-DY forests (Chimera results_grid_np{3,4}_pd/, copied to
<GRID_NP_DIR>/pd/) enter as pd_* with the original notna filter, and every point needs both fits; without it the pd_* methods
are dropped; at V = 10 the GLM tool gets the horizon-forest file as its (comparison-only) --forest-csv. Every other rule unchanged.

Start x end grid (exploratory; every grid point is written out, nothing is selected here).

Grid point (FY, V): ten-year window of the data to calendar year 23 starting in calendar year FY, valuation at the end of year V of the
window (calendar FY+V-1). For every grid point with both forest fits present, this computes the error of every method on
every subset of the four claim types (Material, Bodily, Technical, Annuity; 15 subsets plus 'all'), by horizon, both as the
aggregate error of the subset and as the payment-weighted type-level error (sum over the subset's types of |error|).

Methods: horizon-specific forests and forests per DY (log target, two-stage; uncalibrated / heuristic / credibility),
two-part, Poisson and Tweedie GLMs per DY with and without payment history (tools/glm_benchmark.py, s5 panel), and the cohort
chain ladder (all diagonals / last three) and Bornhuetter-Ferguson (analysis_h152/a4_benchmarks.py; h1 and total only).

Run-off horizons stop at the last calendar year of the data (23): for windows starting after 5 the ten-year square is
incomplete, and cells after 23 are left out for every method (the cohort methods are projected to the last observed DY).

Usage: python tools/grid_eval.py <outdir> [--jobs N]
  forest fits: results/rev/grid/{ms,pd}/s<FY>_v<V>/predictions__random_forest__{multi_step,per_dy}__log1p__two_stage.csv
  GLM fits are made here on first use into results/rev/grid/glm/s<FY>_v<V>/ (5-10 s each).
"""
import itertools
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRID = os.environ.get("GRID_NP_DIR", os.path.join(ROOT, "results/rev", "grid_np"))  # results/rev/grid_np2: type_Unspecified re-run
MS = "predictions__random_forest__multi_step__log1p__two_stage.csv"
PD_ = "predictions__random_forest__per_dy__log1p__two_stage.csv"
USE_PD = os.environ.get("GRID_NP_PD", "0") == "1"
SCORE_UNSPEC = os.environ.get("GRID_NP_SCORE_UNSPEC", "")  # e.g. "Material"
K = ["claim_no", "accident_year", "dev_lag"]
ARMS = {"none": "uncal", "paper": "heur", "cv_type_bs1": "cred"}
GLMS = {"fs_nohist_per_dy": "glm_2part", "po_nohist_per_dy": "glm_pois", "tw_nohist_per_dy": "glm_tw",
        "fs_hist_per_dy": "glm_2part_hist", "po_hist_per_dy": "glm_pois_hist", "tw_hist_per_dy": "glm_tw_hist",
        "fs_hsmall_per_dy": "glm_2part_hsmall", "po_hsmall_per_dy": "glm_pois_hsmall", "tw_hsmall_per_dy": "glm_tw_hsmall"}
LOBS = ["Material", "Bodily", "Technical", "Annuity"]
SUBSETS = {"all": None}
for r in range(1, 5):
    for c in itertools.combinations(LOBS, r):
        SUBSETS["+".join(c)] = list(c)
LAST = 23  # last calendar year of the payment data
HOR = {"h1": (1, 1), "h2": (2, 2), "h3plus": (3, 99), "total": (1, 99)}

CL_CODE = r"""
import sys, json, os
import numpy as np
root, I, subsets, PMAX = sys.argv[1], int(sys.argv[2]), json.loads(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, os.path.join(root, "analysis_h152")); sys.argv = ["x"]
import lib, a4_benchmarks as a4
_orig = a4.methods_for
def methods_capped(cum, E, I, a, pc=None, recent=3):
    # run-off only to the last development year observed in the data (calendar period PMAX of the window); next year unchanged
    out = _orig(cum, E, I, a, pc, recent)
    k, d = I - a + 1, min(10, PMAX - a + 1)
    if d >= 10:
        return out
    f = lib.cl_factors(cum)
    p = a4.project_path(cum, f, a, I)
    out["CL"] = (out["CL"][0], p[d] - p[k])
    fr = f.copy()
    for j in range(9):
        mm = np.array([(b + j > I - recent) and (b + j <= I) for b in range(1, I + 1)])
        mm &= ~np.isnan(cum[:, j]) & ~np.isnan(cum[:, j + 1])
        if mm.any() and cum[mm, j].sum() > 0:
            fr[j] = cum[mm, j + 1].sum() / cum[mm, j].sum()
    p = a4.project_path(cum, fr, a, I)
    out[f"CL last {recent} diag"] = (out[f"CL last {recent} diag"][0], p[d] - p[k])
    u = a4.cdf_to_ult(f); pct = 1.0 / u
    nxt, res = out["Bornhuetter-Ferguson"]
    full = 1 - pct[k - 1]
    out["Bornhuetter-Ferguson"] = (nxt, res * (pct[d - 1] - pct[k - 1]) / full if full > 0 else 0.0)
    return out
a4.methods_for = methods_capped
cl_all, tx_all = lib.claims().copy(), lib.txn().copy(); out = {}
import os as _os
_su = _os.environ.get("GRID_NP_SCORE_UNSPEC", "")
if _su:
    cl_all["claim_type"] = cl_all["claim_type"].replace({"Unspecified": _su}); tx_all["claim_type"] = tx_all["claim_type"].replace({"Unspecified": _su})
for nm, ts in subsets.items():
    try:
        lib._claims = cl_all if ts is None else cl_all[cl_all.claim_type.isin(ts)]
        lib._txn = tx_all if ts is None else tx_all[tx_all.claim_type.isin(ts)]
        d = a4.run(I); d = d[d.population == "RBNS cohort"].set_index("method")
        out[nm] = {m: [float(d.loc[m, "next_year_err_pct"]), float(d.loc[m, "reserve_err_pct"])] for m in ["CL", "CL last 3 diag", "Bornhuetter-Ferguson"]}
    except Exception as e:
        out[nm] = {"error": repr(e)}
print(json.dumps(out))
"""


def point(args):
    FY, V = args
    tag = f"s{FY}_v{V}"
    data = os.path.join(ROOT, "data", "windows_np", f"w{FY}")
    msf = os.path.join(GRID, "ms", tag, MS)
    gdir = os.path.join(GRID, "glm", tag)
    gpred = os.path.join(gdir, "private", f"predictions_vy{V}_s5.csv.gz")
    env = {**os.environ, "RESERVING_DATA_DIR": data, "GLM_OUT": gdir}
    env.pop("RESERVING_VALUATION_YEAR", None)
    if not os.path.exists(gpred):
        os.makedirs(gdir, exist_ok=True)
        with open(os.path.join(gdir, "glm.log"), "w") as log:
            subprocess.run([sys.executable, os.path.join(ROOT, "tools", "glm_benchmark.py"), "--valuation-year", str(V), "--panels", "s5",
                            "--structures", "per_dy", "--no-a6"] + (["--forest-csv", msf] if V == 10 else []), env=env, stdout=log, stderr=subprocess.STDOUT, check=True, cwd=ROOT)
    m = pd.read_csv(msf, usecols=K + ["true_incremental_payment"] + [f"pred__{a}" for a in ARMS]).rename(
        columns={f"pred__{a}": f"hs_{n}" for a, n in ARMS.items()})
    g = pd.read_csv(gpred, usecols=K + list(GLMS)).rename(columns=GLMS)
    if USE_PD:
        p = pd.read_csv(os.path.join(GRID, "pd", tag, PD_), usecols=K + [f"pred__{a}" for a in ARMS]).rename(
            columns={f"pred__{a}": f"pd_{n}" for a, n in ARMS.items()})
        m = m.merge(p, on=K)
    m = m.merge(g, on=K, how="left")
    m["h"] = m.accident_year + m.dev_lag - 1 - V
    # the data end in calendar year LAST: cells after it have no observed truth and are left out for every method
    m = m[FY + m.accident_year + m.dev_lag - 2 <= LAST]
    # common cells: at V < 10 the GLM tool leaves out the tail of accident year 1, so that tail is dropped for every method
    m = m[(m.h >= 1) & m.hs_uncal.notna() & m.glm_2part.notna() & (m.pd_uncal.notna() if USE_PD else True)].copy()
    m["type"] = m.claim_no.map(pd.read_csv(os.path.join(data, "claims_individual.csv")).set_index("claim_no").claim_type)
    if SCORE_UNSPEC:   # R6: score the untyped claims with the type they are modelled with (Material under the first rule)
        m["type"] = m["type"].replace({"Unspecified": SCORE_UNSPEC})
    meth = [f"{s_}_{n}" for s_ in (("hs", "pd") if USE_PD else ("hs",)) for n in ARMS.values()] + list(GLMS.values())
    rows = []
    for sn, ts in SUBSETS.items():
        a = m if ts is None else m[m.type.isin(ts)]
        for hn, (h0, h1) in HOR.items():
            x = a[a.h.between(h0, h1)]
            y = x.true_incremental_payment.sum()
            if y <= 0:
                continue
            base = dict(FY=FY, V=V, E=FY + V - 1, subset=sn, n_types=0 if ts is None else len(ts), hor=hn, truth_M=y / 1e6, cells=len(x))
            byt = x.groupby("type")[["true_incremental_payment"] + meth].sum()
            for k in meth:
                ok = x[k].notna()
                agg = 100 * (x.loc[ok, k].sum() / x.loc[ok, "true_incremental_payment"].sum() - 1) if ok.mean() > 0.999 else np.nan
                tl = 100 * (byt[k] - byt.true_incremental_payment).abs().sum() / y if ok.mean() > 0.999 else np.nan
                rows.append({**base, "method": k, "err_agg": agg, "err_typelevel": tl})
    res = json.loads(subprocess.run([sys.executable, "-c", CL_CODE, ROOT, str(V), json.dumps(SUBSETS), str(LAST - FY + 1)], capture_output=True, text=True,
                                    check=True, env=env).stdout.strip().splitlines()[-1])
    cl = []
    for sn, d in res.items():
        for mth, v in d.items():
            if mth == "error":
                continue
            nm = {"CL": "cl_all", "CL last 3 diag": "cl_last3", "Bornhuetter-Ferguson": "bf"}[mth]
            for hn, e in (("h1", v[0]), ("total", v[1])):
                cl.append(dict(FY=FY, V=V, E=FY + V - 1, subset=sn, hor=hn, method=nm, err_agg=e))
    return rows, cl


def main(out, jobs):
    os.makedirs(out, exist_ok=True)
    pts = []
    for FY in range(1, 15):
        for V in range(5, 11):
            tag = f"s{FY}_v{V}"
            if os.path.exists(os.path.join(GRID, "ms", tag, MS)) and (not USE_PD or os.path.exists(os.path.join(GRID, "pd", tag, PD_))):
                pts.append((FY, V))
    print(f"{len(pts)} grid points with the horizon-forest fit", flush=True)
    R, C = [], []
    with ProcessPoolExecutor(jobs) as ex:
        for (FY, V), (r, c) in zip(pts, ex.map(point, pts)):
            R += r; C += c
            print(f"s{FY}_v{V} done", flush=True)
    r = pd.DataFrame(R)
    c = pd.DataFrame(C)
    # cohort methods carry only the aggregate error; attach truth from the forest rows of the same cell
    c = c.merge(r[r.method == "hs_heur"][["FY", "V", "subset", "hor", "truth_M", "n_types", "cells"]], on=["FY", "V", "subset", "hor"], how="left")
    long = pd.concat([r, c], ignore_index=True)
    long.to_csv(os.path.join(out, "grid_long.csv"), index=False)
    print("rows:", len(long))


if __name__ == "__main__":
    j = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 4
    main(sys.argv[1], j)
