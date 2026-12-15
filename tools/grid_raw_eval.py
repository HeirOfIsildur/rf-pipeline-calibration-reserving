"""Raw-target horizon-specific forests over the 83-window grid (EAJ revision, Dec 2026; mock-referee request).

Raw-target forests (--objectives mse_raw; Chimera job 39998595, revision_eaj/chimera/run_grid_raw.sh), uncalibrated and with
credibility weights, against the log-target horizon forests (heuristic rule) on the common cells (run-off to calendar year 23).
Output: results/rev/grid/raw_eval.csv and a printed summary (mean absolute error; split = type-level error over M, B, T).
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = os.path.join(ROOT, "results/rev", "grid")
K = ["claim_no", "accident_year", "dev_lag"]
RAW = "predictions__random_forest__multi_step__raw__two_stage.csv"
LOG = "predictions__random_forest__multi_step__log1p__two_stage.csv"
TYPES = ["Material", "Bodily", "Technical"]


def main():
    rows = []
    for tag in sorted(os.listdir(os.path.join(G, "raw"))):
        FY, V = int(tag[1:5]), int(tag.split("_v")[1])
        r = pd.read_csv(os.path.join(G, "raw", tag, RAW), usecols=K + ["true_incremental_payment", "pred__none", "pred__cv_type_bs1"])
        l = pd.read_csv(os.path.join(G, "ms", tag, LOG), usecols=K + ["pred__paper", "pred__none"])
        g = pd.read_csv(os.path.join(G, "glm", tag, "private", f"predictions_vy{V}_s5.csv.gz"), usecols=K + ["fs_nohist_per_dy"])
        m = r.merge(l, on=K, suffixes=("_raw", "_log")).merge(g, on=K, how="left")
        m["hh"] = m.accident_year + m.dev_lag - 1 - V
        m = m[(m.hh >= 1) & m.fs_nohist_per_dy.notna() & (FY + m.accident_year + m.dev_lag - 2 <= 23)]
        ty = pd.read_csv(os.path.join(ROOT, "data", "windows", f"w{FY}", "claims_individual.csv"),
                         usecols=["claim_no", "claim_type"]).set_index("claim_no").claim_type
        m["type"] = m.claim_no.map(ty)
        cols = {"pred__none_raw": "raw_uncal", "pred__cv_type_bs1": "raw_cred", "pred__paper": "log_heur", "pred__none_log": "log_uncal"}
        for hor, (lo, hi) in [("h1", (1, 1)), ("total", (1, 99))]:
            x = m[m.hh.between(lo, hi)]
            for sub, ts in [("all", None), ("Material", ["Material"]), ("Material+Bodily+Technical", TYPES)]:
                a = x if ts is None else x[x.type.isin(ts)]
                y = a.true_incremental_payment.sum()
                rows.append(dict(FY=FY, V=V, subset=sub, hor=hor, metric="aggregate",
                                 **{nm: 100 * (a[c].sum() / y - 1) for c, nm in cols.items()}))
            b = x[x.type.isin(TYPES)].groupby("type")[["true_incremental_payment"] + list(cols)].sum()
            y = b.true_incremental_payment.sum()
            rows.append(dict(FY=FY, V=V, subset="split M+B+T", hor=hor, metric="split",
                             **{nm: 100 * (b[c] - b.true_incremental_payment).abs().sum() / y for c, nm in cols.items()}))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(G, "raw_eval.csv"), index=False)
    s = d.groupby(["subset", "hor"])[["log_uncal", "log_heur", "raw_uncal", "raw_cred"]].agg(lambda v: np.abs(v).mean()).round(1)
    print(s.to_string())
    x = d[(d.subset == "all") & (d.hor == "h1")]
    print("raw uncalibrated, all claims h1: signed mean", round(x.raw_uncal.mean(), 1), "range", round(x.raw_uncal.min(), 1), round(x.raw_uncal.max(), 1))


if __name__ == "__main__":
    main()
