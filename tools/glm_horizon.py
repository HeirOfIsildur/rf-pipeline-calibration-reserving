"""Horizon-aligned two-part GLM with payment history (EAJ revision, Dec 2026): the GLM counterpart of the horizon-specific
forests (src/train.py _run_multi_step).

For each horizon h = 1..9 one two-part GLM (logistic P(Y>0) x Gamma-log E[Y | Y>0], tools/glm_benchmark.fit_model, ridge
alpha = 1e-4, same winsorising/standardisation) is fitted on the observed cells (claim, k) of the s5 panel with k >= h + 1
and the claim reported by the freeze date (report_dy <= k - h), whose history covariates are frozen h years before the
target (src.feature_engineering.horizon_shifted_features(df, h)), pooling development years -- exactly the training cells
of the horizon forests (train + validation of their final fit).  It predicts the lower-triangle cells at horizon
h = a + k - 1 - I (accident years >= 2, DY <= 10), whose history is frozen at the valuation date.

Covariates (HDesign below): accident year numeric (clipped to the training range, so later accident years are not
extrapolated; the forests see AY as a numeric feature too), log notification delay, claim type, development year as a
factor, DY x claim type; variant hsmall adds the four history covariates of glm_benchmark (log1p cum_paid_prior, log1p
paid_in_prev_dy, has_prior_payments, num_active_dys_prior) and DY x log1p(paid in previous DY), DY x log1p(cumulative
paid), as in glm_benchmark's single-model design; variant nohist has no history.  A DY level absent from the training cells
of a horizon is not predicted (NaN), as in glm_benchmark.  Predictions are capped at the largest training payment of the
observed panel.  Uncalibrated (GLMs with an intercept).

Variant fs_hsmall_hcv (7 Dec 2026, referee request): as fs_hsmall_h, but the ridge penalty of each horizon is selected on
the training cells alone -- fitted on the training cells of calendar years <= I-1 and scored on those of calendar year I
(their histories frozen h years before, as at prediction), by the absolute error of the total of that calendar year, over
ALPHA_GRID; the model is then refitted on all training cells with the selected penalty.  Falls back to 1e-4 when the
held-out year has no positive payment.  cells.csv records the selected penalty and the held-out errors.

Usage: RESERVING_DATA_DIR=data/windows/w<FY> python tools/glm_horizon.py --valuation-year V --out DIR
Writes DIR/private/predictions.csv.gz (claim level, confidential) and DIR/cells.csv (cells per horizon and variant).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def make_hdesign(Design):
    class HDesign(Design):
        """Design with DY as a factor (pooled over DYs) but accident year numeric, clipped to the training range."""

        def __init__(self, hist):
            super().__init__(single=True, hist=hist)

        def _prep(self, F):
            G = F.copy()
            G["ay_num"] = G["ay"].astype(float).clip(self.ay_min, self.ay_max)
            return G

        def fit(self, F):
            self.ay_min, self.ay_max = float(F["ay"].min()), float(F["ay"].max())
            self.num = ["ay_num"] + [c for c in F.columns if c not in ("ay", "dy", "ct")]
            G = self._prep(F)
            self.lo = {c: float(np.nanquantile(G[c], 0.001)) for c in self.num}
            self.hi = {c: float(np.nanquantile(G[c], 0.999)) for c in self.num}
            G = self._clip(G)
            self.mu = {c: float(G[c].mean()) for c in self.num}
            self.sd = {c: float(G[c].std()) for c in self.num}
            self.num = [c for c in self.num if self.sd[c] > 1e-12]
            self.dy_lv = sorted(F["dy"].unique())
            lv = sorted(set(F["ct"]))
            self.ct_lv = (["Material"] if "Material" in lv else []) + [t for t in lv if t != "Material"]
            return self

        def transform(self, F):
            G = self._clip(self._prep(F))
            cols = [(G[c].values - self.mu[c]) / self.sd[c] for c in self.num]
            ct_d = [(G["ct"].values == t).astype(float) for t in self.ct_lv[1:]]
            cols += ct_d
            dy_d = [(G["dy"].values == d).astype(float) for d in self.dy_lv[1:]]
            cols += dy_d
            cols += [a * b for a in dy_d for b in ct_d]                      # DY x claim type
            if self.hist:
                for c in ("l_paid_in_prev_dy", "l_cum_paid_prior"):
                    if c in self.num:
                        z = (G[c].values - self.mu[c]) / self.sd[c]
                        cols += [a * z for a in dy_d]                         # DY x history slope
            return np.column_stack(cols)
    return HDesign


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--valuation-year", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    I = args.valuation_year
    if I != 10:
        os.environ["RESERVING_VALUATION_YEAR"] = str(I)
    else:
        os.environ.pop("RESERVING_VALUATION_YEAR", None)
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # glm_benchmark next to this file
    import src.config as cfg
    import glm_benchmark as gb
    from src.data_prep import prepare_data
    from src.feature_engineering import engineer_features, horizon_shifted_features
    HDesign = make_hdesign(gb.Design)
    assert gb.ALPHA == 1e-4

    t0 = time.time()
    claim_dy, _, txn_obs, _ = prepare_data()
    claim_dy, _, _ = engineer_features(claim_dy, txn_obs)
    assert cfg.MAX_ACCIDENT_YEAR == I, (cfg.MAX_ACCIDENT_YEAR, I)
    print(f"data ready in {time.time()-t0:.0f}s", flush=True)

    # s5 panel: observed pre-reporting cells removed (as glm_benchmark.run_panel and src/train.py)
    obs = (claim_dy["accident_year"] + claim_dy["dev_lag"] - 1) <= I
    pre = obs & (claim_dy["dev_lag"] < claim_dy["report_dy"])
    df = claim_dy.loc[~pre].reset_index(drop=True)
    obs = ((df["accident_year"] + df["dev_lag"] - 1) <= I).values
    y_cap = float(df.loc[obs, "incremental_payment"].max())
    cell_h = (df["accident_year"] + df["dev_lag"] - 1 - I).values
    test_all = (~obs) & (df["accident_year"].values >= 2) & (df["dev_lag"].values <= cfg.MAX_DEV_LAG)
    print(f"panel {len(df):,} cells, pre-reporting removed {int(pre.sum()):,}, observed {int(obs.sum()):,}, "
          f"reserve cells {int(test_all.sum()):,}, cap {y_cap:,.0f}", flush=True)

    keys = ["claim_no", "accident_year", "dev_lag", "true_incremental_payment"]
    out = df.loc[test_all, keys].copy()
    out["h"] = cell_h[test_all]
    variants = {"fs_hsmall_h": "small", "fs_nohist_h": False, "fs_hsmall_hcv": "small"}
    ALPHA_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    for v in variants:
        out[v] = np.nan
    info = []
    for h in range(1, cfg.MAX_DEV_LAG):
        usable = (df["dev_lag"].values >= h + 1) & (df["report_dy"].values <= df["dev_lag"].values - h)
        df_h = horizon_shifted_features(df, h)
        assert len(df_h) == len(df) and (df_h["claim_no"].values == df["claim_no"].values).all() \
            and (df_h["dev_lag"].values == df["dev_lag"].values).all()
        tr = obs & usable
        te_full = test_all & (cell_h == h)
        train, test = df_h[tr], df_h[te_full]
        for v, hist in variants.items():
            row = dict(h=h, variant=v, n_train=int(tr.sum()), n_test=int(te_full.sum()),
                       train_dy=f"{int(train.dev_lag.min()) if len(train) else 0}-{int(train.dev_lag.max()) if len(train) else 0}",
                       n_pos=0, n_test_predicted=0, n_capped=0, insample_ratio=np.nan)
            if len(train) == 0 or len(test) == 0:
                info.append(row)
                print(f"  h={h} {v}: skipped (train {len(train):,}, test {len(test):,})", flush=True)
                continue
            Ftr, Fte = gb.base_frame(train, hist, False), gb.base_frame(test, hist, False)
            mte = np.isin(test["dev_lag"].values, train["dev_lag"].unique())   # unseen DY levels: not predicted
            ytr = train["incremental_payment"].values.astype(float)
            alpha = None
            if v.endswith("_hcv"):
                cal = (train["accident_year"].values + train["dev_lag"].values - 1)
                fi, va = cal <= I - 1, cal == I
                alpha, errs = 1e-4, {}
                if fi.sum() > 0 and va.sum() > 0 and ytr[va].sum() > 0 and (ytr[fi] > 0).sum() >= 30:
                    Ffi, Fva = Ftr[fi], Ftr[va]
                    mva = np.isin(train["dev_lag"].values[va], train["dev_lag"].values[fi])
                    dfi = HDesign(hist).fit(Ffi)
                    Xfi, Xva = dfi.transform(Ffi), dfi.transform(Fva[mva]) if mva.any() else None
                    for a in ALPHA_GRID:
                        try:
                            f_a, _ = gb.fit_model("fs", Xfi, ytr[fi], alpha=a)
                            pv = np.minimum(f_a(Xva), y_cap) if Xva is not None else np.zeros(0)
                            errs[a] = abs(pv.sum() - ytr[va][mva].sum()) / ytr[va].sum()
                        except Exception as e:  # noqa: BLE001 -- a failed fit is recorded, not fatal
                            errs[a] = np.inf
                    if errs and np.isfinite(min(errs.values())):
                        alpha = min(errs, key=errs.get)
                row.update(alpha=alpha, cv_err=";".join(f"{a:g}:{e:.3f}" for a, e in errs.items()))
            des = HDesign(hist).fit(Ftr)
            Xtr = des.transform(Ftr)
            fn, inf = gb.fit_model("fs", Xtr, ytr, alpha=alpha)
            fit_tr = fn(Xtr)
            p = np.full(len(test), np.nan)
            if mte.any():
                p[mte] = fn(des.transform(Fte[mte]))
            row["n_capped"] = int(np.nansum(p > y_cap))
            p = np.minimum(p, y_cap)
            out.loc[test.index, v] = p   # df_h has df's index (reset), out has df's index
            row.update(n_pos=inf["n_pos"], n_test_predicted=int(mte.sum()), insample_ratio=float(fit_tr.sum() / ytr.sum()))
            info.append(row)
            print(f"  h={h} {v}: train {len(train):,} (DY {row['train_dy']}, positive {inf['n_pos']:,}), "
                  f"test {len(test):,} (predicted {int(mte.sum()):,}), in-sample {row['insample_ratio']:.4f}, "
                  f"pred {np.nansum(p)/1e6:.2f}M vs true {test['true_incremental_payment'].values[mte].sum()/1e6:.2f}M",
                  flush=True)

    os.makedirs(os.path.join(args.out, "private"), exist_ok=True)
    out.to_csv(os.path.join(args.out, "private", "predictions.csv.gz"), index=False)
    pd.DataFrame(info).to_csv(os.path.join(args.out, "cells.csv"), index=False)
    print(f"wrote {args.out} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
