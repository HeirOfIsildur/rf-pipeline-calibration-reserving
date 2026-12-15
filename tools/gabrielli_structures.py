"""Per-DY vs horizon-specific forests on subsamples of the Gabrielli-Wuthrich simulator (LoB 1, valuation year 12).

Each subsample directory pair <root>/<tag>_ms and <root>/<tag>_pd holds the predictions of tools/gabrielli_rev.py
(--structures multi_step / per_dy, same --frac, same subsample seed) and chain_ladder_cells.csv.
Usage: python tools/gabrielli_structures.py <root> <out.csv> tag_ms:tag_pd [tag_ms:tag_pd ...]
Errors in per cent by horizon band (h = 1, h = 2, h >= 3, total) on the cells fitted by both structures.
"""
import sys
import pandas as pd

root, out, pairs = sys.argv[1], sys.argv[2], sys.argv[3:]
V = 12
rows = []
for i, pr in enumerate(pairs):
    ms, pdy = pr.split(":")
    a = pd.read_csv(f"{root}/{ms}/predictions__random_forest__multi_step__log1p__two_stage.csv.gz")
    b = pd.read_csv(f"{root}/{pdy}/predictions__random_forest__per_dy__log1p__two_stage.csv.gz")
    keep = ["claim_no", "accident_year", "dev_lag", "pred__none", "pred__paper", "pred__cv_type_bs1"]
    m = a.merge(b[keep], on=keep[:3], suffixes=("", "_pd"))
    m["h"] = m.accident_year + m.dev_lag - 1 - V
    m = m[(m.h >= 1) & m.pred__paper.notna() & m.pred__paper_pd.notna()]
    cl = pd.read_csv(f"{root}/{ms}/chain_ladder_cells.csv"); cl["h"] = cl.accident_year + cl.dev_lag - 1 - V
    y = m.true_incremental_payment
    bands = {"h1": m.h == 1, "h2": m.h == 2, "h3p": m.h >= 3, "total": m.h >= 1}
    clb = {"h1": cl.h == 1, "h2": cl.h == 2, "h3p": cl.h >= 3, "total": cl.h >= 1}
    for lab, col in (("Horizon forest, uncalibrated", "pred__none"), ("Horizon forest, heuristic rule", "pred__paper"),
                     ("Horizon forest, credibility weights", "pred__cv_type_bs1"), ("Per-DY forest, uncalibrated", "pred__none_pd"),
                     ("Per-DY forest, heuristic rule", "pred__paper_pd"), ("Per-DY forest, credibility weights", "pred__cv_type_bs1_pd")):
        rows.append(dict(sample=i + 1, method=lab, **{k: 100 * (m[col][v].sum() / y[v].sum() - 1) for k, v in bands.items()}))
    rows.append(dict(sample=i + 1, method="Chain ladder", **{k: 100 * (cl.pred[v].sum() / cl["true"][v].sum() - 1) for k, v in clb.items()}))
    rows.append(dict(sample=i + 1, method="True payments (M)", **{k: y[v].sum() / 1e6 for k, v in bands.items()}))
o = pd.DataFrame(rows)
o.to_csv(out, index=False)
pd.set_option("display.width", 220)
print(o.pivot_table(index="method", columns="sample", values=["h1", "h2", "h3p", "total"], sort=False).round(1).to_string())
x = o[o.method != "True payments (M)"]
print("\nmean over subsamples (and mean absolute):")
print(pd.concat([x.groupby("method", sort=False)[["h1", "h2", "h3p", "total"]].mean().round(1),
                 x.groupby("method", sort=False)[["h1", "h2", "h3p", "total"]].agg(lambda s: s.abs().mean()).round(1).add_suffix("_abs")], axis=1).to_string())
