"""Evaluate the horizon-aligned GLM (results/rev/grid/glm_h) against the horizon forest (pred__paper) and per-DY GLMs.
Cells: common to all four methods, h >= 1, calendar <= 23, accident year >= 2 (as tools/grid_eval.py)."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = sys.argv[1]
GRID = os.path.join(ROOT, "results/rev", "grid")
OUT = os.path.join(GRID, os.environ.get("GLM_H_DIR", "glm_h"))   # glm_h2: with the penalty-selected variant (Dec 2026)
HCV = os.environ.get("GLM_H_DIR", "glm_h") == "glm_h2"
K = ["claim_no", "accident_year", "dev_lag"]
MS = "predictions__random_forest__multi_step__log1p__two_stage.csv"
PD_ = "predictions__random_forest__per_dy__log1p__two_stage.csv"
SUB = {"all": None, "Material": ["Material"], "Bodily": ["Bodily"], "Material+Bodily+Technical": ["Material", "Bodily", "Technical"]}
HOR = {"h1": (1, 1), "h2": (2, 2), "h3plus": (3, 99), "total": (1, 99)}
METH = ["hs_forest", "glm_h_hsmall", "glm_h_nohist", "glm_dy_hsmall", "glm_dy_nohist"] + (["glm_h_hcv"] if HCV else [])
strict_pd = "--with-pd" in sys.argv  # also require the per-DY forest (exact cell set of tools/grid_eval.py)

pts = [tuple(map(int, l.split()[:2])) for l in open(os.path.join(ROOT, "revision_eaj/chimera/grid_list.txt")).read().splitlines()[83:166]]
rows, nan_share = [], []
for FY, V in pts:
    tag = f"s{FY}_v{V}"
    m = pd.read_csv(os.path.join(GRID, "ms", tag, MS), usecols=K + ["true_incremental_payment", "pred__paper", "pred__none"]).rename(
        columns={"pred__paper": "hs_forest"})
    g = pd.read_csv(os.path.join(GRID, "glm", tag, "private", f"predictions_vy{V}_s5.csv.gz"),
                    usecols=K + ["fs_hsmall_per_dy", "fs_nohist_per_dy"]).rename(
        columns={"fs_hsmall_per_dy": "glm_dy_hsmall", "fs_nohist_per_dy": "glm_dy_nohist"})
    gh = pd.read_csv(os.path.join(OUT, tag, "private", "predictions.csv.gz"), usecols=K + ["true_incremental_payment", "fs_hsmall_h", "fs_nohist_h"] + (["fs_hsmall_hcv"] if HCV else [])).rename(
        columns={"fs_hsmall_h": "glm_h_hsmall", "fs_nohist_h": "glm_h_nohist", "fs_hsmall_hcv": "glm_h_hcv", "true_incremental_payment": "t_gh"})
    m = m.merge(g, on=K, how="left").merge(gh, on=K, how="left")
    if strict_pd:
        p = pd.read_csv(os.path.join(GRID, "pd", tag, PD_), usecols=K + ["pred__none"]).rename(columns={"pred__none": "pd_uncal"})
        m = m.merge(p, on=K, how="left")
    m["h"] = m.accident_year + m.dev_lag - 1 - V
    m = m[(FY + m.accident_year + m.dev_lag - 2 <= 23) & (m.h >= 1)]
    base = m[m.pred__none.notna() & m.glm_dy_nohist.notna()]   # the cell set of tools/grid_eval.py (without the pd forest)
    if strict_pd:
        base = base[base.pd_uncal.notna()]
    nan_share.append(dict(FY=FY, V=V, cells=len(base), glm_h_missing=int(base.glm_h_hsmall.isna().sum()),
                          glm_h_missing_truth_M=base.loc[base.glm_h_hsmall.isna(), "true_incremental_payment"].sum() / 1e6,
                          truth_M=base.true_incremental_payment.sum() / 1e6))
    x0 = base[base[METH].notna().all(axis=1)].copy()
    assert np.allclose(x0.t_gh, x0.true_incremental_payment, atol=1e-6), tag
    x0["type"] = x0.claim_no.map(pd.read_csv(os.path.join(ROOT, "data", "windows", f"w{FY}", "claims_individual.csv")).set_index("claim_no").claim_type)
    for sn, ts in SUB.items():
        a = x0 if ts is None else x0[x0.type.isin(ts)]
        for hn, (h0, h1) in HOR.items():
            x = a[a.h.between(h0, h1)]
            y = x.true_incremental_payment.sum()
            if y <= 0:
                continue
            for k in METH:
                rows.append(dict(FY=FY, V=V, subset=sn, hor=hn, method=k, cells=len(x), truth_M=y / 1e6, err_agg=100 * (x[k].sum() / y - 1)))
    # type split over Material, Bodily, Technical
    b = x0[x0.type.isin(["Material", "Bodily", "Technical"])]
    for hn, (h0, h1) in HOR.items():
        x = b[b.h.between(h0, h1)]
        y = x.true_incremental_payment.sum()
        if y <= 0:
            continue
        byt = x.groupby("type")[["true_incremental_payment"] + METH].sum()
        for k in METH:
            rows.append(dict(FY=FY, V=V, subset="split M/B/T", hor=hn, method=k, cells=len(x), truth_M=y / 1e6,
                             err_agg=100 * (byt[k] - byt.true_incremental_payment).abs().sum() / y))

d = pd.DataFrame(rows)
sfx = "_withpd" if strict_pd else ""
d.to_csv(os.path.join(OUT, f"eval{sfx}.csv"), index=False)
ns = pd.DataFrame(nan_share)
ns.to_csv(os.path.join(OUT, f"coverage{sfx}.csv"), index=False)
s = d.assign(abs=d.err_agg.abs()).groupby(["subset", "hor", "method"]).agg(windows=("abs", "size"), mean_abs=("abs", "mean"),
                                                                             median_abs=("abs", "median"), mean_signed=("err_agg", "mean")).reset_index()
s["subset"] = pd.Categorical(s.subset, list(SUB) + ["split M/B/T"]); s["hor"] = pd.Categorical(s.hor, list(HOR)); s["method"] = pd.Categorical(s.method, METH)
s = s.sort_values(["subset", "hor", "method"])
wide = s.pivot_table(index=["subset", "hor"], columns="method", values="mean_abs", observed=True).round(1)
with open(os.path.join(OUT, f"summary{sfx}.txt"), "w") as f:
    f.write("Mean absolute aggregate error over windows (%); 'split M/B/T' = sum_types |error| / truth over Material, Bodily, Technical.\n")
    f.write("Cells common to all methods, h >= 1, calendar <= 23, AY >= 2" + (", per-DY forest present" if strict_pd else "") + ".\n")
    f.write("hs_forest = horizon forest (pred__paper, heuristic calibration); glm_h_* = horizon-aligned two-part GLM (uncalibrated);\n")
    f.write("glm_dy_* = per-DY two-part GLM (uncalibrated).\n\n")
    f.write(wide.to_string() + "\n\n")
    f.write(f"glm_h coverage of the grid_eval cell set: {int(ns.glm_h_missing.sum()):,} of {int(ns.cells.sum()):,} cells unpredicted, "
            f"truth share {100*ns.glm_h_missing_truth_M.sum()/ns.truth_M.sum():.3f}%\n\n")
    f.write(s.round(2).to_string(index=False) + "\n")
print(open(os.path.join(OUT, f"summary{sfx}.txt")).read()[:4000])
