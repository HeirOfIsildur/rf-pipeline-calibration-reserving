"""R6 (8 Dec 2026): extra numbers for the restored main population (results/rev/grid_np4) requested in referee round 6.
- nine dates on the restored population: grid windows 1/6..1/10 and 2/10..5/10 (valuation years 6..14)
- horizon split: (|e1 T1| + |e2 T2| + |e3+ T3+|) / T over the horizons 1, 2, 3+ (no netting across horizons)
- credibility rule over the 83 windows
- share of the observed lower-triangle truth that is scored (common cells) and reserve placed on claims without a type
Writes results/rev/grid_np4/r6_extra.json and prints."""
import json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from popcfg import GRID_DIR as G  # noqa: E402  (R6: main population)
d = pd.read_csv(os.path.join(G, "eval_final", "grid_long.csv"))
out = {}
M = ["hs_heur", "hs_cred", "pd_heur", "pd_cred", "glm_2part", "glm_2part_hsmall", "oc_last3", "bf", "cl_last3", "cl_all"]
nine = [(1, v) for v in range(6, 11)] + [(fy, 10) for fy in range(2, 6)]
x = d[(d.subset == "all") & (d.hor == "h1")].set_index(["FY", "V"])
rows = {}
for fy, v in nine:
    w = x.loc[(fy, v)].set_index("method").err_agg
    rows[f"{fy-0}/{v} (val {fy-1+v})"] = {m: round(float(w.get(m, np.nan)), 1) for m in M}
out["nine_dates_h1_all"] = rows
print(pd.DataFrame(rows).T.to_string())
nn = d[(d.subset == "Material+Bodily+Technical") & (d.hor == "h1")].set_index(["FY", "V"])
rows = {}
for fy, v in nine:
    w = nn.loc[(fy, v)].set_index("method").err_agg
    rows[f"{fy-0}/{v}"] = {m: round(float(w.get(m, np.nan)), 1) for m in M}
out["nine_dates_h1_noann"] = rows
print(pd.DataFrame(rows).T.to_string())
# horizon split
for sub in ("all", "Material+Bodily+Technical"):
    s = d[(d.subset == sub) & d.hor.isin(["h1", "h2", "h3plus"])].copy()
    s["ae"] = (s.err_agg / 100 * s.truth_M).abs()
    g = s.groupby(["FY", "V", "method"]).agg(ae=("ae", "sum"), tr=("truth_M", "sum"), n=("hor", "size")).reset_index()
    g = g[g.n == 3]
    hs = (100 * g.ae / g.tr).groupby(g.method).mean()
    out[f"horizon_split_{sub}"] = {m: round(float(hs[m]), 1) for m in M if m in hs}
    print("horizon split", sub, out[f"horizon_split_{sub}"], "windows", g[["FY", "V"]].drop_duplicates().shape[0])
# credibility rule means
sys.path.insert(0, os.path.join(ROOT, "tools"))
from grid_table import agg_table, split_table
cred = {}
for hor in ("h1", "total"):
    a = agg_table(d, "all", hor); sp = split_table(d, ["Material", "Bodily", "Technical"], hor)
    cred[hor] = {m: [round(float(a[m].mean()), 1), round(float(sp[m].mean()), 1)] for m in ("hs_heur", "hs_cred", "pd_heur", "pd_cred")}
out["cred_vs_heur_all_split"] = cred
print("cred", cred)
json.dump(out, open(os.path.join(G, "r6_extra.json"), "w"), indent=1)
