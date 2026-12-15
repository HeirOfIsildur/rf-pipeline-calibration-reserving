"""Claim-status benchmark and mechanism diagnostic over the 83-window grid (EAJ revision; mock-referee requests, Dec 2026).

Open/closed-claim benchmark (one year ahead).  A reported claim is open at the end of calendar period p if its cumulative
case reserve through p exceeds 1 (the rule of src/feature_engineering's claim_open_prior).  From the history only
(calendar periods q <= V), the mean payment in period q per claim reported by q-1 is estimated by claim type, development
year k = q - a + 1 and status at the end of q-1; the next-year forecast of a claim reported by V is the rate of its type,
development year V - a + 2 and status at V.  Two variants: all history ('oc_all') and the last three calendar periods
('oc_last3'); a (type, DY, status) group with fewer than 10 claims falls back to the rate pooled over types.

Mechanism diagnostic: one-year error of the horizon-specific forest (heuristic rule) and of the two-part GLM without
history on the Material claims, split by status at the valuation date.

Cells: claims reported by V, accident years >= 2 (the grid's common cells), payments in period V + 1.
Writes results/rev/grid/status/{status_bench.csv, mechanism.csv}.  Usage: python tools/grid_status_bench.py [--jobs N]
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = os.path.join(ROOT, "results/rev", "grid")
OUT = os.path.join(G, "status")
TYPES = ["Material", "Bodily", "Technical", "Annuity"]
MS = "predictions__random_forest__multi_step__log1p__two_stage.csv"
# Restored population (never-paid reported claims, Table S19): STATUS_DATA=windows_np and a type rule,
# STATUS_TYPE_RULE=material (untyped pooled with Material, type known at notification) or unknown (no type before the
# first payment).  Type rows are scored on the recorded type; the mechanism diagnostic is skipped.
DATA = os.environ.get("STATUS_DATA", "windows")
RULE = os.environ.get("STATUS_TYPE_RULE", "")
SCORE_UNSPEC = os.environ.get("STATUS_SCORE_UNSPEC", "")  # R6: e.g. Material
if os.environ.get("STATUS_OUT"):
    OUT = os.path.join(ROOT, os.environ["STATUS_OUT"])


def window(args):
    FY, V = args
    d = os.path.join(ROOT, "data", DATA, f"w{FY}")
    c = pd.read_csv(os.path.join(d, "claims_individual.csv"), usecols=["claim_no", "accident_year", "report_dy", "claim_type"])
    c["rep"] = c.accident_year + c.report_dy - 1                      # calendar period of reporting
    c = c[c.rep <= V + 1]
    t = pd.read_csv(os.path.join(d, "transactions_individual.csv"), usecols=["claim_no", "payment_period", "payment_size"])
    pay = t[t.payment_period <= V + 1].pivot_table(index="claim_no", columns="payment_period", values="payment_size",
                                                   aggfunc="sum").reindex(columns=range(1, V + 2)).fillna(0.0)
    r = pd.read_csv(os.path.join(d, "reserves_individual.csv"))
    res = (r[r.payment_period <= V].pivot_table(index="claim_no", columns="payment_period", values="reserve_change",
                                                aggfunc="sum").reindex(columns=range(1, V + 1)).fillna(0.0).cumsum(axis=1))
    c = c.set_index("claim_no")
    pay = pay.reindex(c.index).fillna(0.0)
    res = res.reindex(c.index).fillna(0.0)
    cum = pay.cumsum(axis=1)

    def gtype(idx, through):
        t = c.claim_type.loc[idx]
        if RULE == "material":
            return t.replace({"Unspecified": "Material"}).values
        if RULE == "unknown":
            return np.where(cum.loc[idx, through].values > 0, t.values, "Unknown")
        return t.values
    # history panel: (claim, q) with q = 2..V, claim reported by q-1, accident year <= q-1 (k >= 2)
    rows = []
    for q in range(2, V + 1):
        m = (c.rep <= q - 1) & (c.accident_year <= q - 1) & (q - c.accident_year + 1 <= 10)
        sub = c[m]
        rows.append(pd.DataFrame({"type": gtype(sub.index, q - 1), "k": (q - sub.accident_year + 1).values,
                                  "open": (res.loc[sub.index, q - 1].values > 1.0), "q": q,
                                  "y": pay.loc[sub.index, q].values}))
    H = pd.concat(rows, ignore_index=True)
    # prediction cells
    m = (c.rep <= V) & (c.accident_year >= 2) & (V - c.accident_year + 2 <= 10)
    P = pd.DataFrame({"claim_no": c.index[m], "type": gtype(c.index[m], V), "rtype": c.claim_type[m].values, "k": (V - c.accident_year[m] + 2).values,
                      "open": res.loc[c.index[m], V].values > 1.0, "y": pay.loc[c.index[m], V + 1].values})
    for name, h in (("oc_all", H), ("oc_last3", H[H.q > V - 3])):
        g = h.groupby(["type", "k", "open"]).y.agg(["mean", "size"])
        gp = h.groupby(["k", "open"]).y.mean()
        key = list(zip(P.type, P.k, P.open))
        rate = np.array([g.loc[x, "mean"] if (x in g.index and g.loc[x, "size"] >= 10) else gp.get((x[1], x[2]), 0.0)
                         for x in key])
        P[name] = rate
    out = []
    for sn, ts in [("all", None)] + [(x, [x]) for x in TYPES] + [("Material+Bodily+Technical", TYPES[:3])]:
        rt = P.rtype.replace({"Unspecified": SCORE_UNSPEC}) if SCORE_UNSPEC else P.rtype   # R6: score untyped as modelled
        a = P if ts is None else P[rt.isin(ts)]
        y = a.y.sum()
        for mth in ("oc_all", "oc_last3"):
            out.append(dict(FY=FY, V=V, E=FY + V - 1, subset=sn, hor="h1", method=mth, truth_M=y / 1e6,
                            err_agg=100 * (a[mth].sum() / y - 1) if y > 0 else np.nan))
    if DATA != "windows":
        return out, []
    # mechanism diagnostic on Material
    tag = f"s{FY}_v{V}"
    f = pd.read_csv(os.path.join(G, "ms", tag, MS), usecols=["claim_no", "accident_year", "dev_lag", "pred__paper"])
    f = f[f.accident_year + f.dev_lag - 1 - V == 1][["claim_no", "pred__paper"]]
    gl = pd.read_csv(os.path.join(G, "glm", tag, "private", f"predictions_vy{V}_s5.csv.gz"))
    gl = gl[gl.accident_year + gl.dev_lag - 1 - V == 1][["claim_no", "fs_nohist_per_dy"]]
    mm = P[P.type == "Material"].merge(f, on="claim_no", how="left").merge(gl, on="claim_no", how="left")
    mech = []
    for st, b in mm.groupby("open"):
        mech.append(dict(FY=FY, V=V, E=FY + V - 1, open=bool(st), n=len(b), truth_M=b.y.sum() / 1e6,
                         forest_M=b.pred__paper.sum() / 1e6, glm_M=b.fs_nohist_per_dy.sum() / 1e6,
                         oc_all_M=b.oc_all.sum() / 1e6, share_claims=len(b) / len(mm)))
    return out, mech


def main(jobs):
    os.makedirs(OUT, exist_ok=True)
    pts = [(FY, V) for FY in range(1, 15) for V in range(5, 11)
           if os.path.exists(os.path.join(G, "ms", f"s{FY}_v{V}", MS))]
    R, M = [], []
    with ProcessPoolExecutor(jobs) as ex:
        for (o, m) in ex.map(window, pts):
            R += o
            M += m
    pd.DataFrame(R).to_csv(os.path.join(OUT, "status_bench.csv"), index=False)
    if M:
        pd.DataFrame(M).to_csv(os.path.join(OUT, "mechanism.csv"), index=False)
    print(f"{len(pts)} windows written to {OUT}")


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 4)
