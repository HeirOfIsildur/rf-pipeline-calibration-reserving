"""Inference for the 83-window grid that respects the overlap of the windows (EAJ revision; mock-referee requests).

The windows share claims and payments; their valuation dates fall on 18 calendar years (paper labels 5..22).  For each
comparison the paired difference of absolute errors, |err_forest| - |err_benchmark|, is averaged within each valuation
calendar year, and the mean over the calendar years gets a 95 % interval from a bootstrap that resamples whole calendar
years (moving blocks of length 2 and 3 as a check for serial dependence).  Negative = the forest is closer.
Run-off comparisons are also given on the 30 windows with a complete ten-year square (window start <= 5).
The split error is the type-level error over Material, Bodily, Technical (tools/grid_table.py split_table).

Usage: python tools/grid_inference.py [grid_long.csv]   -> results/rev/grid/inference/inference.csv and printout
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from grid_table import split_table  # noqa: E402
from popcfg import GRID_DIR, PAID_DIR  # noqa: E402

RNG = np.random.default_rng(20261206)
B = 20000


def block_boot(x, L):
    n = len(x)
    if L == 1:
        idx = RNG.integers(0, n, size=(B, n))
        return x[idx].mean(axis=1)
    starts = RNG.integers(0, n - L + 1, size=(B, int(np.ceil(n / L))))
    idx = (starts[:, :, None] + np.arange(L)).reshape(B, -1)[:, :n]
    return x[idx].mean(axis=1)


def compare(a, f, b):
    """a: frame indexed by (FY, V, E) with method columns of absolute errors.  The bootstrap stream is reseeded for every
    comparison, so the same comparison gives the same interval in every table."""
    global RNG
    RNG = np.random.default_rng(20261206)
    x = (a[f] - a[b]).dropna()
    byE = x.groupby(level="E").mean().sort_index().values
    res = dict(windows=len(x), years=len(byE), mean_diff=byE.mean(), forest_mean=a[f].mean(), bench_mean=a[b].mean(),
               share_years_forest_closer=float((byE < 0).mean()))
    for L in (1, 2, 3):
        bt = block_boot(byE, L)
        res[f"lo_L{L}"], res[f"hi_L{L}"] = np.quantile(bt, [0.025, 0.975])
    return res


def main(path):
    d = pd.read_csv(path)
    rows = []
    for hor in ("h1", "total"):
        for sub in ("all", "Material", "Material+Bodily+Technical", "Bodily"):
            a = d[(d.subset == sub) & (d.hor == hor)].pivot_table(index=["FY", "V", "E"], columns="method", values="err_agg").abs()
            for full in (False, True):
                if full and hor == "h1":
                    continue
                aa = a[a.index.get_level_values("FY") <= 5] if full else a
                for b in ("glm_2part", "glm_2part_hsmall", "bf", "cl_last3"):
                    if b in aa:
                        rows.append(dict(hor=hor, subset=sub, metric="aggregate", windows_set="complete square" if full else "all",
                                         forest="hs_heur", bench=b, **compare(aa, "hs_heur", b)))
        sp = split_table(d, ["Material", "Bodily", "Technical"], hor)
        sp.index = sp.index.set_names(["FY", "V"])
        sp["E"] = sp.index.get_level_values("FY") + sp.index.get_level_values("V") - 1
        sp = sp.set_index("E", append=True)
        for full in (False, True):
            if full and hor == "h1":
                continue
            ss = sp[sp.index.get_level_values("FY") <= 5] if full else sp
            for b in ("glm_2part", "glm_2part_hsmall", "bf", "cl_last3"):
                rows.append(dict(hor=hor, subset="Material+Bodily+Technical", metric="split",
                                 windows_set="complete square" if full else "all", forest="hs_heur", bench=b,
                                 **compare(ss, "hs_heur", b)))
    out = pd.DataFrame(rows)
    od = os.path.join(GRID_DIR, "inference")
    os.makedirs(od, exist_ok=True)
    out.to_csv(os.path.join(od, "inference.csv"), index=False)
    cols = ["hor", "subset", "metric", "windows_set", "bench", "windows", "years", "forest_mean", "bench_mean", "mean_diff",
            "lo_L1", "hi_L1", "lo_L3", "hi_L3", "share_years_forest_closer"]
    print(out[cols].round(1).to_string(index=False))


def decisive(path_long, path_nohist):
    """Paired comparisons for the decisive benchmarks: forest without history, GLM with four history covariates,
    open/closed-claim method (one year only for the last)."""
    d = pd.read_csv(path_long)
    nh = pd.read_csv(path_nohist)
    rows = []
    for hor in ("h1", "total"):
        for sub in ("Material", "Material+Bodily+Technical", "all", "Bodily"):
            a = d[(d.subset == sub) & (d.hor == hor)].pivot_table(index=["FY", "V", "E"], columns="method", values="err_agg").abs()
            for b in ("glm_2part_hsmall", "oc_last3"):
                if b in a and a[b].notna().sum() > 0:
                    rows.append(dict(hor=hor, subset=sub, metric="aggregate", windows_set="all", forest="hs_heur", bench=b,
                                     **compare(a, "hs_heur", b)))
            x = nh[(nh.subset == sub) & (nh.hor == hor)].copy()
            if len(x):
                x["E"] = x.FY + x.V - 1
                x = x.set_index(["FY", "V", "E"])[["forest_hist", "forest_nohist"]].abs()
                rows.append(dict(hor=hor, subset=sub, metric="aggregate", windows_set="all", forest="forest_hist",
                                 bench="forest_nohist", **compare(x, "forest_hist", "forest_nohist")))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(GRID_DIR, "eval_final", "grid_long.csv")
    main(path)
    dd = decisive(path, os.path.join(PAID_DIR, "nohist_eval.csv"))
    dd.to_csv(os.path.join(GRID_DIR, "inference", "inference_decisive.csv"), index=False)
    print(dd[["hor", "subset", "bench", "windows", "forest_mean", "bench_mean", "mean_diff", "lo_L1", "hi_L1", "lo_L3", "hi_L3",
              "share_years_forest_closer"]].round(1).to_string(index=False))


def sensitivity(path_long):
    """Referee request (Dec 2026): for the headline comparisons, the intervals with blocks of 1, 2 and 3 valuation years,
    the range of the mean difference when each valuation year is left out in turn, and the share of years with the forest
    closer.  Writes results/rev/grid/inference/inference_sensitivity.csv and the year-level differences."""
    d = pd.read_csv(path_long)
    rows, years = [], []
    spec = [("h1", "Material+Bodily+Technical", "split", False, b) for b in ("glm_2part", "glm_2part_hsmall", "bf", "cl_last3")]
    spec += [("total", "Material+Bodily+Technical", "split", True, b) for b in ("glm_2part", "glm_2part_hsmall", "bf", "cl_last3")]
    spec += [("h1", "Material", "aggregate", False, b) for b in ("glm_2part", "glm_2part_hsmall", "bf")]
    spec += [("total", "Bodily", "aggregate", True, b) for b in ("glm_2part", "bf")]
    spec += [("h1", "all", "aggregate", False, b) for b in ("glm_2part", "bf")]
    for hor, sub, met, full, b in spec:
        if met == "split":
            a = split_table(d, ["Material", "Bodily", "Technical"], hor)
            a.index = a.index.set_names(["FY", "V"])
            a["E"] = a.index.get_level_values("FY") + a.index.get_level_values("V") - 1
            a = a.set_index("E", append=True)
        else:
            a = d[(d.subset == sub) & (d.hor == hor)].pivot_table(index=["FY", "V", "E"], columns="method",
                                                                  values="err_agg").abs()
        if full:
            a = a[a.index.get_level_values("FY") <= 5]
        x = (a["hs_heur"] - a[b]).dropna()
        byE = x.groupby(level="E").mean().sort_index()
        r = compare(a, "hs_heur", b)
        loo = [byE.drop(e).mean() for e in byE.index]
        rows.append(dict(hor=hor, subset=sub, metric=met, complete_square=full, bench=b, years=len(byE),
                         mean_diff=byE.mean(), lo_L1=r["lo_L1"], hi_L1=r["hi_L1"], lo_L2=r["lo_L2"], hi_L2=r["hi_L2"],
                         lo_L3=r["lo_L3"], hi_L3=r["hi_L3"], loo_min=min(loo), loo_max=max(loo),
                         share_years_forest_closer=float((byE < 0).mean())))
        for e, v in byE.items():
            years.append(dict(hor=hor, subset=sub, metric=met, complete_square=full, bench=b, E=e, diff=v))
    od = os.path.join(GRID_DIR, "inference")
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(od, "inference_sensitivity.csv"), index=False)
    pd.DataFrame(years).to_csv(os.path.join(od, "inference_by_year.csv"), index=False)
    return out
