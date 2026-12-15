"""Horizon-specific forests (structure multi_step): one-year and by-horizon errors, all claims / excluding annuities /
by type, on all fitted cells and on the cells for which the per-DY forest also has a model.

Usage: python tools/ms_eval.py <ms_root> <perdy_root> <out_prefix> [config]
"""
import sys
import numpy as np
import pandas as pd

ms_root, pd_root, out = sys.argv[1], sys.argv[2], sys.argv[3]
cfg = sys.argv[4] if len(sys.argv) > 4 else "random_forest__multi_step__log1p__two_stage"
LEAD = "random_forest__per_dy__log1p__two_stage"
ty = pd.read_csv("data/converted/claims_individual.csv").set_index("claim_no").claim_type
ARMS = ["none", "paper", "cv_dy", "cv_dy_bs1", "cv_type_bs1"]
rows, byh = [], []
for V in range(6, 11):
    m = pd.read_csv(f"{ms_root}/val{V}/predictions__{cfg}.csv")
    m["h"] = m.accident_year + m.dev_lag - 1 - V
    m = m[m.h >= 1].copy()
    m["type"] = m.claim_no.map(ty)
    p = pd.read_csv(f"{pd_root}/val{V}/predictions__{LEAD}.csv", usecols=["claim_no", "accident_year", "dev_lag", "pred__paper", "pred__none", "pred__cv_dy_bs1", "pred__cv_type_bs1"])
    m = m.merge(p.rename(columns={"pred__paper": "pd_paper", "pred__none": "pd_none", "pred__cv_dy_bs1": "pd_bs", "pred__cv_type_bs1": "pd_bst"}), on=["claim_no", "accident_year", "dev_lag"], how="left")
    y = m.true_incremental_payment
    for cells, cm in (("ms_fitted", m.pred__none.notna()), ("common", m.pred__none.notna() & m.pd_paper.notna())):
        for pop, pm in (("all", pd.Series(True, index=m.index)), ("no_annuity", m.type != "Annuity"), ("annuity", m.type == "Annuity"), ("bodily", m.type == "Bodily")):
            k = cm & pm
            h1 = k & (m.h == 1); h2 = k & (m.h == 2); h12 = k & (m.h <= 2); h3 = k & (m.h >= 3)
            r = dict(V=V, cells=cells, pop=pop, h1_truth_M=y[h1].sum() / 1e6, h2_truth_M=y[h2].sum() / 1e6, h3_truth_M=y[h3].sum() / 1e6, total_truth_M=y[k].sum() / 1e6)
            for a in ARMS:
                c = m[f"pred__{a}"]
                r[f"h1_{a}"] = 100 * (c[h1].sum() / y[h1].sum() - 1)
                r[f"h2_{a}"] = 100 * (c[h2].sum() / y[h2].sum() - 1) if y[h2].sum() > 0 else np.nan
                r[f"h12_{a}"] = 100 * (c[h12].sum() / y[h12].sum() - 1)
                r[f"h3_{a}"] = 100 * (c[h3].sum() / y[h3].sum() - 1) if y[h3].sum() > 0 else np.nan
                r[f"h1M_{a}"] = (c[h1].sum() - y[h1].sum()) / 1e6
                r[f"tot_{a}"] = 100 * (c[k].sum() / y[k].sum() - 1)
            if cells == "common":
                for a in ("pd_paper", "pd_bs", "pd_bst"):
                    r[f"h1_{a}"] = 100 * (m[a][h1].sum() / y[h1].sum() - 1)
                    r[f"h2_{a}"] = 100 * (m[a][h2].sum() / y[h2].sum() - 1) if y[h2].sum() > 0 else np.nan
                    r[f"h12_{a}"] = 100 * (m[a][h12].sum() / y[h12].sum() - 1)
                    r[f"h3_{a}"] = 100 * (m[a][h3].sum() / y[h3].sum() - 1) if y[h3].sum() > 0 else np.nan
                    r[f"h1M_{a}"] = (m[a][h1].sum() - y[h1].sum()) / 1e6
                    r[f"tot_{a}"] = 100 * (m[a][k].sum() / y[k].sum() - 1)
            rows.append(r)
    k = m.pred__none.notna()
    g = m[k].groupby("h")
    for a in ARMS:
        e = 100 * (g[f"pred__{a}"].sum() / g.true_incremental_payment.sum() - 1)
        for h, v in e.items():
            byh.append(dict(V=V, arm=a, h=h, err_pct=v, truth_M=g.true_incremental_payment.sum()[h] / 1e6))
o = pd.DataFrame(rows); o.to_csv(out + "_summary.csv", index=False)
pd.DataFrame(byh).to_csv(out + "_by_h.csv", index=False)
pd.set_option("display.width", 250)
for cells in ("ms_fitted", "common"):
    for pop in ("all", "no_annuity", "annuity", "bodily"):
        x = o[(o.cells == cells) & (o["pop"] == pop)].set_index("V")
        cols = [c for c in x.columns if c.startswith("h1_") and c != "h1_truth_M"]
        t = x[cols].T.round(1); t["mean_abs"] = t.abs().mean(axis=1).round(1)
        print(f"\nh=1 error %, {cells}, {pop}"); print(t.to_string())
x = o[(o.cells == "common") & (o["pop"] == "all")].set_index("V")
for pre in ("h2_", "h12_", "tot_"):
    cols = [c for c in x.columns if c.startswith(pre) and "truth" not in c]
    t = x[cols].T.round(1); t["mean_abs"] = t.abs().mean(axis=1).round(1)
    print(f"\n{pre} error %, common cells, all claims"); print(t.to_string())
