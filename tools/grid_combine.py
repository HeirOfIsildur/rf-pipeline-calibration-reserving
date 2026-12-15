"""Combine the grid evaluation (tools/grid_eval.py) with the claim-status benchmark (tools/grid_status_bench.py) into
results/rev/grid/eval_final/grid_long.csv, the input of tools/grid_table.py and tools/grid_inference.py.
R6: GRID_DIR=results/rev/grid_np4 GRID_EVAL=eval_pd combines the never-paid-restored population the same way."""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = os.environ.get("GRID_DIR", os.path.join(ROOT, "results/rev", "grid"))
g = pd.read_csv(os.path.join(G, os.environ.get("GRID_EVAL", "eval_capped2"), "grid_long.csv"))
s = pd.read_csv(os.path.join(G, "status", "status_bench.csv"))
key = g[g.method == "hs_heur"][["FY", "V", "subset", "hor", "n_types", "cells"]]
s = s.merge(key, on=["FY", "V", "subset", "hor"], how="left")
out = pd.concat([g, s], ignore_index=True)
os.makedirs(os.path.join(G, "eval_final"), exist_ok=True)
out.to_csv(os.path.join(G, "eval_final", "grid_long.csv"), index=False)
print(len(out), "rows;", out.method.nunique(), "methods")
