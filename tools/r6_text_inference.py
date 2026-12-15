"""R6 (9 Dec 2026): paired comparisons quoted in the main text for the main population (tools/popcfg.py), with the
block bootstrap of tools/grid_inference.py (same seed per comparison): the split by type, the case-reserve forests (hscr_*)
against the open/closed method and the horizon-specific forests, and horizon-specific against per-DY forests.
Writes <GRID_DIR>/inference/inference_text.csv and prints it."""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from grid_inference import compare  # noqa: E402
from grid_table import split_table  # noqa: E402
from popcfg import EVAL, GRID_DIR  # noqa: E402

d = pd.read_csv(os.path.join(EVAL, "grid_long.csv"))


def agg(sub, hor):
    return d[(d.subset == sub) & (d.hor == hor)].pivot_table(index=["FY", "V", "E"], columns="method", values="err_agg").abs()


def split(hor):
    sp = split_table(d, ["Material", "Bodily", "Technical"], hor)
    sp.index = sp.index.set_names(["FY", "V"])
    sp["E"] = sp.index.get_level_values("FY") + sp.index.get_level_values("V") - 1
    return sp.set_index("E", append=True)


SPEC = [("h1", "split", "hs_heur", b) for b in ("oc_last3", "bf", "glm_2part", "glm_2part_hsmall", "pd_heur")]
SPEC += [("h1", "split", "hscr_heur", b) for b in ("oc_last3", "hs_heur", "bf")]
SPEC += [("total", "split", "hs_heur", b) for b in ("bf", "glm_2part", "glm_2part_hsmall", "pd_heur", "cl_last3")]
SPEC += [("total", "split", "hscr_heur", b) for b in ("hs_heur", "bf")]
SPEC += [("h1", "all", "hs_heur", b) for b in ("glm_2part", "bf", "oc_last3", "pd_heur")]
SPEC += [("h1", "all", "hscr_heur", b) for b in ("oc_last3", "glm_2part", "hs_heur")]
SPEC += [("h2", "all", "hs_heur", b) for b in ("pd_heur",)] + [("h2", "all", "hs_cred", "pd_cred")]
SPEC += [("total", "all", "hs_heur", b) for b in ("glm_2part", "bf", "glm_2part_hsmall", "pd_heur")]
SPEC += [("total", "all", "hs_cred", "pd_cred"), ("total", "all", "hscr_heur", "hs_heur"), ("total", "all", "hscr_heur", "glm_2part")]
SPEC += [("h1", "Material", "hs_heur", b) for b in ("glm_2part_hsmall", "oc_last3", "bf", "pd_heur")]
SPEC += [("h1", "Material", "hscr_heur", "oc_last3")]
SPEC += [("total", "Material", "hs_heur", b) for b in ("bf", "glm_2part", "pd_heur")]
SPEC += [("h1", "Bodily", "hs_heur", "oc_last3"), ("h1", "Bodily", "hscr_heur", "oc_last3"), ("h1", "Bodily", "hscr_heur", "bf")]
SPEC += [("total", "Bodily", "hscr_heur", "bf")]
SPEC += [("total", "Bodily", "hs_heur", b) for b in ("bf", "glm_2part", "glm_2part_hsmall")]
SPEC += [("total", "Material+Bodily+Technical", "hs_heur", "bf")]
rows = []
for full in (False, True):
    for hor, sub, f, b in SPEC:
        if full and hor != "total":
            continue
        a = split(hor) if sub == "split" else agg(sub, hor)
        if full:
            a = a[a.index.get_level_values("FY") <= 5]
        if f in a and b in a:
            rows.append(dict(hor=hor, subset=sub, windows_set="complete square" if full else "all", forest=f, bench=b,
                             **compare(a, f, b)))
out = pd.DataFrame(rows)
os.makedirs(os.path.join(GRID_DIR, "inference"), exist_ok=True)
out.to_csv(os.path.join(GRID_DIR, "inference", "inference_text.csv"), index=False)
print(out[["hor", "subset", "windows_set", "forest", "bench", "windows", "forest_mean", "bench_mean", "mean_diff", "lo_L1",
           "hi_L1", "lo_L3", "hi_L3"]].round(1).to_string(index=False))
