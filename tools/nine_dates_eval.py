"""Nine valuation dates (end of 6..14): errors by horizon of the horizon-specific forests and the forests per
development year, with and without the case-reserve features, on the cells common to all four fits at a date.

Dates 6..10: accident years 1..V of the paper's window; 11..14: shifted ten-year windows (data to calendar year 23).
Usage: python tools/nine_dates_eval.py <out.csv>      (reads results/rev/{ms,recfast}, results/rev/windows/{ms,recfast,cr_ms,cr_pd})
"""
import os
import sys

import numpy as np
import pandas as pd

MS = "predictions__random_forest__multi_step__log1p__two_stage.csv"
PD_ = "predictions__random_forest__per_dy__log1p__two_stage.csv"
ARMS = {"none": "uncalibrated", "paper": "heuristic", "cv_type_bs1": "credibility"}
K = ["claim_no", "accident_year", "dev_lag"]


def main(out):
    rows = []
    for V in range(6, 15):
        if V <= 10:
            I, data = V - 0, "data/converted_23"
            src = {"hs": f"results/rev/ms/val{I}/{MS}", "pd": f"results/rev/recfast/val{I}/{PD_}"}
        else:
            I, data = 10, f"data/windows/w{V - 9}"
            src = {"hs": f"results/rev/windows/ms/w{V - 9}/{MS}", "pd": f"results/rev/windows/recfast/w{V - 9}/{PD_}"}
        src["hs_cr"] = f"results/rev/windows/cr_ms/v{V}/{MS}"
        src["pd_cr"] = f"results/rev/windows/cr_pd/v{V}/{PD_}"
        have = {k: p for k, p in src.items() if os.path.exists(p)}
        ty = pd.read_csv(data + "/claims_individual.csv").set_index("claim_no").claim_type
        m = None
        for k, p in have.items():
            d = pd.read_csv(p, usecols=K + ["true_incremental_payment"] + [f"pred__{a}" for a in ARMS])
            d = d.rename(columns={f"pred__{a}": f"{k}__{a}" for a in ARMS})
            m = d if m is None else m.merge(d.drop(columns="true_incremental_payment"), on=K, how="inner")
        m["h"] = m.accident_year + m.dev_lag - 1 - I
        ok = m.h >= 1
        for k in have:
            ok &= m[f"{k}__none"].notna()
        m = m[ok].copy()
        m["type"] = m.claim_no.map(ty)
        for pop, x in (("all", m), ("no_annuity", m[m.type != "Annuity"]), ("annuity", m[m.type == "Annuity"])):
            y, h = x.true_incremental_payment, x.h
            for k in have:
                for a, nm in ARMS.items():
                    p = x[f"{k}__{a}"]
                    e = lambda s: 100 * (p[s].sum() / y[s].sum() - 1) if y[s].sum() > 0 else np.nan
                    rows.append(dict(V=V, pop=pop, fit=k, arm=nm, cells=len(x), fits_at_date=len(have), h1=e(h == 1), h2=e(h == 2),
                                     h3plus=e(h >= 3), total=e(h >= 1), truth_h1_M=y[h == 1].sum() / 1e6, truth_total_M=y.sum() / 1e6))
    o = pd.DataFrame(rows)
    o.to_csv(out, index=False)
    names = {"hs": "horizon-specific", "hs_cr": "horizon-specific + case reserve", "pd": "per DY", "pd_cr": "per DY + case reserve"}
    o["method"] = o.fit.map(names) + ", " + o.arm
    pd.set_option("display.width", 250)
    for pop in ("all", "no_annuity"):
        for c in ("h1", "h2", "h3plus", "total"):
            t = o[o["pop"] == pop].pivot(index="method", columns="V", values=c).round(1)
            t["mean_abs"] = t.abs().mean(axis=1).round(1)
            t["new4"] = t[[11, 12, 13, 14]].abs().mean(axis=1, skipna=False).round(1)
            print(f"\n{c} error %, {pop}"); print(t.to_string())


if __name__ == "__main__":
    main(sys.argv[1])
