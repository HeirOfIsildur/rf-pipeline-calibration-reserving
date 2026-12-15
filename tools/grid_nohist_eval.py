"""Payment-history ablation over the 83-window grid (EAJ revision, Dec 2026).

Horizon-specific forests refitted without any payment-history feature (RESERVING_EXCLUDE_HISTORY=1; Chimera job 39998470,
revision_eaj/chimera/run_grid_nohist.sh) against the same forests with history and the two-part GLM without history, on
the cells common to all three (run-off up to calendar year 23, as tools/grid_eval.py).  Heuristic rule ('paper' arm).
Inputs: results/rev/grid/{nohist,ms}/<tag>/predictions..., results/rev/grid/glm/<tag>/private/...
Output: results/rev/grid/nohist_eval.csv (signed aggregate errors per window) and a printed summary.
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = os.path.join(ROOT, "results/rev", "grid")
MS = "predictions__random_forest__multi_step__log1p__two_stage.csv"
K = ["claim_no", "accident_year", "dev_lag"]


def main():
    rows = []
    for tag in sorted(os.listdir(os.path.join(G, "nohist"))):
        FY, V = int(tag[1:5]), int(tag.split("_v")[1])
        nh = pd.read_csv(os.path.join(G, "nohist", tag, MS), usecols=K + ["true_incremental_payment", "pred__paper"])
        h = pd.read_csv(os.path.join(G, "ms", tag, MS), usecols=K + ["pred__paper"])
        g = pd.read_csv(os.path.join(G, "glm", tag, "private", f"predictions_vy{V}_s5.csv.gz"), usecols=K + ["fs_nohist_per_dy"])
        m = nh.merge(h, on=K, suffixes=("_nh", "_h")).merge(g, on=K, how="left")
        m["hh"] = m.accident_year + m.dev_lag - 1 - V
        m = m[(m.hh >= 1) & m.fs_nohist_per_dy.notna() & (FY + m.accident_year + m.dev_lag - 2 <= 23)]
        ty = pd.read_csv(os.path.join(ROOT, "data", "windows", f"w{FY}", "claims_individual.csv"),
                         usecols=["claim_no", "claim_type"]).set_index("claim_no").claim_type
        m["type"] = m.claim_no.map(ty)
        for sub, ts in [("all", None), ("Material", ["Material"]), ("Bodily", ["Bodily"]), ("Technical", ["Technical"]),
                        ("Material+Bodily+Technical", ["Material", "Bodily", "Technical"])]:
            a = m if ts is None else m[m.type.isin(ts)]
            for hor, (lo, hi) in [("h1", (1, 1)), ("total", (1, 99))]:
                x = a[a.hh.between(lo, hi)]
                y = x.true_incremental_payment.sum()
                if y <= 0:
                    continue
                r = dict(FY=FY, V=V, subset=sub, hor=hor)
                for c, nm in [("pred__paper_nh", "forest_nohist"), ("pred__paper_h", "forest_hist"), ("fs_nohist_per_dy", "glm_nohist")]:
                    r[nm] = 100 * (x[c].sum() / y - 1)
                rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(G, "nohist_eval.csv"), index=False)
    s = d.groupby(["subset", "hor"])[["forest_hist", "forest_nohist", "glm_nohist"]].agg(lambda v: v.abs().mean()).round(1)
    print(s.to_string())


if __name__ == "__main__":
    main()
