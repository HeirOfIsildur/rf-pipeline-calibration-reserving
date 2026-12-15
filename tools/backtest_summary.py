"""Summarise the W1 back-tests (EAJ revision, R1.2 / R2.1).

Usage:
    python tools/backtest_summary.py <root> [<root> ...] --out <dir>

Each <root> holds val<V>/ subdirectories written by `main.py --results-dir` (one per valuation year V;
V = 10 is the full-data run).  For every valuation year x configuration x correction arm it reports, on the
lower-triangle cells with a fitted prediction (`notna()`; the unfitted share is reported, never zero-filled):
  total error, one-year (h = 1) error, error by horizon h and by development year, and the
  DY 2-6 / DY 7-10 split that the reviewers quote.
The horizon of cell (i, k) at valuation year V is h = i + k - 1 - V.

Outputs: <out>/backtest_by_arm.csv (one row per root x V x config x arm),
         <out>/backtest_by_h.csv and <out>/backtest_by_dy.csv (long format).
"""
import argparse
import glob
import os
import re

import pandas as pd

ARM_COLS_PREFIX = "pred__"


def summarise_file(path, root_label, vy):
    cfg_name = re.sub(r"^predictions__|\.csv$", "", os.path.basename(path))
    df = pd.read_csv(path)
    df["h"] = df["accident_year"] + df["dev_lag"] - 1 - vy
    df = df[df["h"] >= 1]  # lower triangle only (defensive)
    arms = [c for c in df.columns if c.startswith(ARM_COLS_PREFIX)]
    rows, by_h, by_dy = [], [], []
    y_all = df["true_incremental_payment"]
    for a in arms:
        fitted = df[a].notna()
        d = df.loc[fitted]
        y, p = d["true_incremental_payment"], d[a]
        err = p - y
        h1 = d["h"] == 1
        early = d["dev_lag"].between(2, 6)
        late = d["dev_lag"].between(7, 10)
        rows.append(dict(
            panel=root_label, vy=vy, config=cfg_name, arm=a[len(ARM_COLS_PREFIX):],
            n_cells=len(df), n_unfitted=int((~fitted).sum()),
            unfitted_truth_share_pct=100 * y_all[~fitted].sum() / y_all.sum() if y_all.sum() else float("nan"),
            truth_M=y.sum() / 1e6, pred_M=p.sum() / 1e6,
            total_err_pct=100 * err.sum() / y.sum(),
            h1_truth_M=y[h1].sum() / 1e6, h1_pred_M=p[h1].sum() / 1e6,
            h1_err_pct=100 * err[h1].sum() / y[h1].sum(),
            dy2_6_err_M=err[early].sum() / 1e6, dy7_10_err_M=err[late].sum() / 1e6,
            abs_dy_err_M=err.groupby(d["dev_lag"]).sum().abs().sum() / 1e6,
            abs_h_err_M=err.groupby(d["h"]).sum().abs().sum() / 1e6,
        ))
        for key, store in (("h", by_h), ("dev_lag", by_dy)):
            g = d.groupby(key).agg(truth=("true_incremental_payment", "sum"), pred=(a, "sum"))
            for k, r in g.iterrows():
                store.append(dict(panel=root_label, vy=vy, config=cfg_name, arm=a[len(ARM_COLS_PREFIX):],
                                  **{key: int(k)}, truth_M=r.truth / 1e6, pred_M=r.pred / 1e6,
                                  err_pct=100 * (r.pred - r.truth) / r.truth if r.truth else float("nan")))
    return rows, by_h, by_dy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    R, H, D = [], [], []
    for root in args.roots:
        label = os.path.basename(os.path.normpath(root))
        for vdir in sorted(glob.glob(os.path.join(root, "val*"))):
            vy = int(re.search(r"val(\d+)", vdir).group(1))
            for f in sorted(glob.glob(os.path.join(vdir, "predictions__*.csv"))):
                r, h, d = summarise_file(f, label, vy)
                R += r; H += h; D += d
                print(f"{label} val{vy} {os.path.basename(f)}: {len(r)} arms", flush=True)
    pd.DataFrame(R).to_csv(os.path.join(args.out, "backtest_by_arm.csv"), index=False)
    pd.DataFrame(H).to_csv(os.path.join(args.out, "backtest_by_h.csv"), index=False)
    pd.DataFrame(D).to_csv(os.path.join(args.out, "backtest_by_dy.csv"), index=False)


if __name__ == "__main__":
    main()
