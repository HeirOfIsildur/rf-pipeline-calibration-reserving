"""Public replication (freclaimset2motor): errors of every method in every window (adapted from tools/grid_eval.py).

Window (FY, V): accident years FY..FY+9 of the French motor-damage data (data/freclaim/w<FY>, tools/freclaim_convert.py),
valuation at the end of year V of the window (calendar FY+V-1).  Payments are observed to calendar year 2014 (LAST), so
every window with FY+V-1 <= 2013 has an observed next year; run-off cells after 2014 are left out for every method
(the cohort methods are projected to the last observed development year, as in grid_eval.py).

Methods (aggregate error of the RBNS reserve, %): horizon-specific forests (hs_) and forests per DY (pd_), log target,
two-stage, arms uncalibrated / heuristic ('paper') / credibility ('cv_type_bs1'); the GLMs per DY of
tools/freclaim_glm.py = tools/glm_benchmark.py with negative training responses clipped at 0 (s5 panel; two-part / Poisson / Tweedie, without and with payment history); the cohort chain
ladders (all diagonals / last three) and Bornhuetter-Ferguson of analysis_h152/a4_benchmarks.py (h1 and run-off only).
Common cells for the forests and GLMs: reserve cells of accident years >= 2 (the GLM tool leaves out accident year 1).

Usage: python tools/freclaim_eval.py <outdir> --fits <root> [--jobs N]
  <root>/ms/s<FY>_v<V>/predictions__random_forest__multi_step__log1p__two_stage.csv
  <root>/pd/s<FY>_v<V>/predictions__random_forest__per_dy__log1p__two_stage.csv
  GLM fits are made on first use into <root>/glm/s<FY>_v<V>/.
Writes <outdir>/freclaim_long.csv (window x method x horizon), freclaim_windows.csv (one row per window and method:
h1 and run-off error), freclaim_summary.csv and freclaim_summary.txt (mean absolute error, share within +-25 %).
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from grid_eval import CL_CODE  # noqa: E402  (the capped cohort chain ladder / BF code, unchanged)

MS = "predictions__random_forest__multi_step__log1p__two_stage.csv"
PD_ = "predictions__random_forest__per_dy__log1p__two_stage.csv"
K = ["claim_no", "accident_year", "dev_lag"]
ARMS = {"none": "uncal", "paper": "heur", "cv_type_bs1": "cred"}
GLMS = {"fs_nohist_per_dy": "glm_2part", "po_nohist_per_dy": "glm_pois", "tw_nohist_per_dy": "glm_tw",
        "fs_hist_per_dy": "glm_2part_hist", "po_hist_per_dy": "glm_pois_hist", "tw_hist_per_dy": "glm_tw_hist"}
LAST = 2014
HOR = {"h1": (1, 1), "h2": (2, 2), "h3plus": (3, 99), "total": (1, 99)}
FYS, VS = (1995, 1998, 2001, 2004), range(5, 11)
FITS = None


def point(args):
    FY, V, fits = args
    tag = f"s{FY}_v{V}"
    data = os.path.join(ROOT, "data", "freclaim", f"w{FY}")
    msf, pdf = os.path.join(fits, "ms", tag, MS), os.path.join(fits, "pd", tag, PD_)
    gdir = os.path.join(fits, "glm", tag)
    gpred = os.path.join(gdir, "private", f"predictions_vy{V}_s5.csv.gz")
    env = {**os.environ, "RESERVING_DATA_DIR": data, "GLM_OUT": gdir}
    env.pop("RESERVING_VALUATION_YEAR", None)
    if not os.path.exists(gpred):
        os.makedirs(gdir, exist_ok=True)
        with open(os.path.join(gdir, "glm.log"), "w") as log:
            subprocess.run([sys.executable, os.path.join(ROOT, "tools", "freclaim_glm.py"), "--valuation-year", str(V), "--panels", "s5",
                            "--structures", "per_dy", "--no-a6"] + (["--forest-csv", pdf] if V == 10 else []), env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True, cwd=ROOT)
    m = pd.read_csv(msf, usecols=K + ["true_incremental_payment"] + [f"pred__{a}" for a in ARMS]).rename(
        columns={f"pred__{a}": f"hs_{n}" for a, n in ARMS.items()})
    p = pd.read_csv(pdf, usecols=K + ["true_incremental_payment"] + [f"pred__{a}" for a in ARMS]).rename(
        columns={f"pred__{a}": f"pd_{n}" for a, n in ARMS.items()} | {"true_incremental_payment": "true_pd"})
    g = pd.read_csv(gpred, usecols=K + ["true_incremental_payment"] + list(GLMS)).rename(
        columns=GLMS | {"true_incremental_payment": "true_glm"})
    n_ms, n_pd = len(m), len(p)
    m = m.merge(p, on=K).merge(g, on=K, how="left")
    assert len(m) == n_ms == n_pd, (len(m), n_ms, n_pd)
    m["h"] = m.accident_year + m.dev_lag - 1 - V
    m = m[FY + m.accident_year + m.dev_lag - 2 <= LAST]
    m = m[(m.h >= 1) & m.hs_uncal.notna() & m.pd_uncal.notna() & m.glm_2part.notna()].copy()
    assert np.allclose(m.true_incremental_payment, m.true_pd) and np.allclose(m.true_incremental_payment, m.true_glm)
    meth = [f"{s}_{n}" for s in ("hs", "pd") for n in ARMS.values()] + list(GLMS.values())
    rows = []
    for hn, (h0, h1) in HOR.items():
        x = m[m.h.between(h0, h1)]
        y = x.true_incremental_payment.sum()
        base = dict(FY=FY, V=V, E=FY + V - 1, hor=hn, truth_M=y / 1e6, cells=len(x), claims=x.claim_no.nunique())
        for k in meth:
            ok = x[k].notna()
            agg = 100 * (x.loc[ok, k].sum() / x.loc[ok, "true_incremental_payment"].sum() - 1) if (ok.mean() > 0.999 and y > 0) else np.nan
            rows.append({**base, "method": k, "pred_M": x.loc[ok, k].sum() / 1e6, "err_agg": agg})
    res = json.loads(subprocess.run([sys.executable, "-c", CL_CODE, ROOT, str(V), json.dumps({"all": None}), str(LAST - FY + 1)],
                                    capture_output=True, text=True, check=True, env=env).stdout.strip().splitlines()[-1])
    cl = []
    for mth, v in res["all"].items():
        if mth == "error":
            raise RuntimeError(f"{tag}: cohort methods failed: {v}")
        nm = {"CL": "cl_all", "CL last 3 diag": "cl_last3", "Bornhuetter-Ferguson": "bf"}[mth]
        for hn, e in (("h1", v[0]), ("total", v[1])):
            cl.append(dict(FY=FY, V=V, E=FY + V - 1, hor=hn, method=nm, err_agg=e))
    return rows, cl


SHOWN = [("hs_heur", "horizon forest, heuristic"), ("hs_cred", "horizon forest, credibility"), ("hs_uncal", "horizon forest, uncalibrated"),
         ("pd_heur", "per-DY forest, heuristic"), ("pd_cred", "per-DY forest, credibility"), ("pd_uncal", "per-DY forest, uncalibrated"),
         ("glm_2part", "GLM two-part per DY (no history)"), ("glm_2part_hist", "GLM two-part per DY (with history)"),
         ("glm_tw", "GLM Tweedie per DY (no history)"), ("bf", "Bornhuetter-Ferguson (cohort)"),
         ("cl_last3", "CL last 3 diagonals (cohort)"), ("cl_all", "CL all years (cohort)")]


def summarise(long, out):
    w = long[long.hor.isin(["h1", "total"])].pivot_table(index=["FY", "V", "E", "method"], columns="hor", values="err_agg").reset_index()
    w = w.rename(columns={"h1": "err_h1_pct", "total": "err_runoff_pct"})
    tr = long[(long.method == "hs_heur")].pivot_table(index=["FY", "V"], columns="hor", values="truth_M").reset_index()
    tr = tr.rename(columns={c: f"truth_{c}_M" for c in HOR})
    w = w.merge(tr, on=["FY", "V"], how="left").sort_values(["method", "FY", "V"])
    w.to_csv(os.path.join(out, "freclaim_windows.csv"), index=False)
    rows = []
    for k, lab in SHOWN:
        x = w[w.method == k]
        if x.empty:
            continue
        r = dict(method=k, label=lab, windows=len(x))
        for c, n in (("err_h1_pct", "h1"), ("err_runoff_pct", "runoff")):
            e = x[c].dropna()
            r[f"mae_{n}"] = e.abs().mean()
            r[f"within25_{n}"] = (e.abs() <= 25).mean()
            r[f"mean_{n}"] = e.mean()
            r[f"median_abs_{n}"] = e.abs().median()
            r[f"max_abs_{n}"] = e.abs().max()
            r[f"n_{n}"] = len(e)
        rows.append(r)
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(out, "freclaim_summary.csv"), index=False)
    # paired comparisons over windows: horizon forest (heuristic / credibility) vs each benchmark
    pw = w.pivot_table(index=["FY", "V"], columns="method", values=["err_h1_pct", "err_runoff_pct"])
    lines = ["Public replication: freclaimset2motor (CASdatasets), French motor damage claims",
             f"windows: {w[['FY', 'V']].drop_duplicates().shape[0]} (window starts {sorted(int(x) for x in w.FY.unique())}, valuation years {sorted(int(x) for x in w.V.unique())}; "
             f"valuation end {w.E.min()}-{w.E.max()}; run-off scored to {LAST})", "",
             "Mean absolute aggregate error over windows, % (share of windows within +-25 %; mean signed error)",
             f"{'method':<40s} {'one-year':>9s} {'within':>7s} {'mean':>7s}   {'run-off':>9s} {'within':>7s} {'mean':>7s}"]
    for _, r in s.iterrows():
        lines.append(f"{r.label:<40s} {r.mae_h1:9.1f} {100 * r.within25_h1:6.0f}% {r.mean_h1:+7.1f}   {r.mae_runoff:9.1f} {100 * r.within25_runoff:6.0f}% {r.mean_runoff:+7.1f}")
    lines += ["", "Paired over windows: windows in which the forest's |error| is smaller than the benchmark's (and mean |error| difference, pp)"]
    for f in ("hs_heur", "hs_cred"):
        for b in ("pd_heur", "pd_cred", "glm_2part", "bf", "cl_last3", "cl_all"):
            for c, n in (("err_h1_pct", "one-year"), ("err_runoff_pct", "run-off")):
                if (c, f) in pw and (c, b) in pw:
                    a_, b_ = pw[(c, f)].abs(), pw[(c, b)].abs()
                    ok = a_.notna() & b_.notna()
                    lines.append(f"  {f} vs {b:<10s} {n:<9s}: {int((a_[ok] < b_[ok]).sum())}/{int(ok.sum())} windows, "
                                 f"mean |err| diff {(a_[ok] - b_[ok]).mean():+.1f} pp")
    txt = "\n".join(lines)
    with open(os.path.join(out, "freclaim_summary.txt"), "w") as fh:
        fh.write(txt + "\n")
    print(txt)


def main(out, fits, jobs):
    os.makedirs(out, exist_ok=True)
    pts = [(FY, V, fits) for FY in FYS for V in VS
           if os.path.exists(os.path.join(fits, "ms", f"s{FY}_v{V}", MS)) and os.path.exists(os.path.join(fits, "pd", f"s{FY}_v{V}", PD_))]
    print(f"{len(pts)} windows with both forest fits", flush=True)
    R, C = [], []
    with ProcessPoolExecutor(jobs) as ex:
        for (FY, V, _), (r, c) in zip(pts, ex.map(point, pts)):
            R += r
            C += c
            print(f"s{FY}_v{V} done", flush=True)
    r, c = pd.DataFrame(R), pd.DataFrame(C)
    c = c.merge(r[r.method == "hs_heur"][["FY", "V", "hor", "truth_M", "cells", "claims"]], on=["FY", "V", "hor"], how="left")
    long = pd.concat([r, c], ignore_index=True)
    long.to_csv(os.path.join(out, "freclaim_long.csv"), index=False)
    summarise(long, out)


if __name__ == "__main__":
    a = sys.argv
    if "--summary-only" in a:
        summarise(pd.read_csv(os.path.join(a[1], "freclaim_long.csv")), a[1])
    else:
        main(a[1], os.path.abspath(a[a.index("--fits") + 1]), int(a[a.index("--jobs") + 1]) if "--jobs" in a else 4)
