"""Fixed-in-advance selection (R2.1): at valuation year V choose the (configuration, calibration rule) with the smallest
mean |one-year error| in the back-tests at the earlier valuation years, then score it at V.

Usage: python tools/selection_rule.py results/rev/backtest_summary/backtest_by_arm.csv <panel> <out.csv>
"""
import sys
import pandas as pd

d = pd.read_csv(sys.argv[1])
d = d[d.panel == sys.argv[2]].copy()
d["config"] = d.config.str.replace("random_forest__", "")
ARMS = ["none", "paper", "cv_dy", "cv_dy_heur", "cv_dy_bs1", "cv_dy_zcv", "cv_global", "cv_type_bs1"]
d = d[d.arm.isin(ARMS)]
rows = []
for scope, sub in (("all 8 configurations", d), ("two-stage configurations", d[d.config.str.contains("two_stage")])):
    w = sub.pivot_table(index=["config", "arm"], columns="vy", values="h1_err_pct")
    t = sub.pivot_table(index=["config", "arm"], columns="vy", values="total_err_pct")
    for V in range(7, 11):
        past = w[[v for v in w.columns if v < V]].abs().mean(axis=1)
        best = past.idxmin()
        rows.append(dict(scope=scope, V=V, chosen_config=best[0], chosen_arm=best[1], past_mean_abs_h1=past[best],
                         h1_err_at_V=w.loc[best, V], total_err_at_V=t.loc[best, V],
                         best_possible_abs_h1_at_V=w[V].abs().min(), median_abs_h1_at_V=w[V].abs().median()))
o = pd.DataFrame(rows)
o.to_csv(sys.argv[3], index=False)
pd.set_option("display.width", 250)
print(o.round(1).to_string(index=False))
