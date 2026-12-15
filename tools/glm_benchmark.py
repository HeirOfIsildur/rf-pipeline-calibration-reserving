"""GLM benchmarks on the paper's RBNS claim x DY cells (EAJ revision, task T2.1-glm; Reviewer 1, comments 1 and 5).

Question (R1.1): a canonical-link GLM with an intercept is balanced in-sample (sum of fitted = sum of observed on the
training cells).  Does that balance transfer to the lower-triangle reserve cells?  (R1.5): how much of the result is
segmentation (claim type, DY, AY) and how much is individual payment history?

Models (sklearn, one-hot factors, ridge penalty fixed in advance, no tuning on the reserve cells)
  fs  logistic P(Y>0) x Gamma GLM (log link) for E[Y | Y>0]          (two-part; logistic is canonical, Gamma-log is not)
  tw  Tweedie GLM, log link, power p chosen on a grid {1.2,1.4,1.6,1.8} by training D^2 = 1 - D/D_null
  po  Poisson GLM (= Tweedie p = 1), log link: the canonical-link case, exactly balanced in-sample
Each in two feature variants
  nohist  static claim features + claim type + DY only: AY, log notification delay, claim type, DY, DY x claim type
          (+ a pre-reporting indicator dev_lag < report_dy when the pre-reporting cells are kept in the panel)
  hsmall  nohist + four history covariates: log1p(cumulative paid), log1p(paid in previous DY), any prior payment,
          number of DYs with a payment (added Dec 2026)
  hist    nohist + the payment-history features of src/feature_engineering (log1p of the monetary ones), plus
          DY x log1p(paid in previous DY) and DY x log1p(cumulative paid) in the single model
and two structures
  single  one model over all DYs, DY as a factor (AY as a factor)
  per_dy  one model per DY (AY numeric, clipped to the training range, so it is not extrapolated)
Numeric features are winsorised at the training 0.1/99.9 % quantiles (test values clipped to the same bounds) and
standardised on the training cells.  Penalty: alpha = 1e-4 on the mean deviance with y scaled to mean 1 (logistic:
C = 1 / (alpha n)); intercepts are not penalised, so the intercept score equation (and the Poisson balance) holds.
Predictions are capped at the largest observed training payment, as for the forests (src/train.py).

Cells.  src.data_prep.prepare_data() + src.feature_engineering.engineer_features(), exactly as the forests.  Training cells
= every observed claim x DY cell (AY + DY - 1 <= I) of the panel (= train + validation of the forests' final fit).
Reserve cells = the lower triangle AY + DY - 1 > I, DY <= 10, of the RBNS claims.  Panels:
  s5  pre-reporting cells (dev_lag < report_dy) removed from the observed panel  (code default since 9 Sep 2026; a6_glm.py)
  v1  pre-reporting cells kept (the first-submission forests in results/, RESERVING_KEEP_PREREPORT=1)
A model that cannot be fitted for a DY (no training cells at that DY, e.g. DY 10 at I <= 9) predicts NaN; sums run over
notna() cells and the unfitted share of the truth is reported.

Comparators: the paper's leading forest (results/full_data_predictions__random_forest__per_dy__log1p__two_stage.csv at I=10,
or --forest-csv), the standard chain ladder on the observed triangle (compared with the RBNS truth, as Table 5 of the paper)
and the report-cohort-consistent chain ladder (like-for-like RBNS), both projected cell by cell with the helpers of
analysis_h152/lib.py (HONZA-152, commit 7dc726a).  Reproduction check: a6_glm.py's per-DY two-part fit (raw forest features,
C=1, alpha=1e-3, s5 panel) is rerun uncalibrated as method `a6_repro` and should give out/a6_glm_vy<I>.csv's first row.

Usage (from the worktree root; project interpreter):
    python tools/glm_benchmark.py \
        [--valuation-year 10] [--panels s5 v1] [--structures single per_dy] [--forest-csv PATH] [--no-a6]
Outputs (aggregates only) in results/rev/glm/:
    summary_vy<I>[_alpha<a>].csv        one row per (panel, method): in-sample balance, reserve total / h=1 / DY bands, unfitted share
    by_dy_vy<I>.csv          predicted, true, error per DY             (long; panel, method, dev_lag)
    by_h_vy<I>.csv           predicted, true, error per horizon h      (long; panel, method, h)
    insample_vy<I>.csv       in-sample balance per DY, claim type, accident year and calendar year (training cells)
    tweedie_grid_vy<I>.csv   training D^2 per power
Claim-level predictions (confidential) go to results/rev/glm/private/ (gitignored).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
H152 = os.environ.get("H152_DIR", os.path.join(ROOT, "analysis_h152"))

import src.config as cfg  # noqa: E402  (imported before lib/a6 so that this worktree's src is the one used)

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*lbfgs failed to converge.*")

from sklearn.linear_model import GammaRegressor, LogisticRegression, TweedieRegressor  # noqa: E402

OUT = os.environ.get("GLM_OUT") or os.path.join(ROOT, "results/rev", "glm")
PRIV = os.path.join(OUT, "private")
FOREST = "random_forest__per_dy__log1p__two_stage"
ALPHA = 1e-4  # default; --alpha overrides (module global, set in main)
TW_GRID = (1.2, 1.4, 1.6, 1.8)

HIST_LOG = ["cum_paid_prior", "num_payments_prior", "avg_payment_prior", "max_payment_prior", "paid_in_prev_dy",
            "paid_in_prev2_dy", "ewma_payment", "std_dy_payments_prior", "cum_paid_per_active_dy"]
HIST_SLOG = ["payment_trend", "payment_acceleration"]
HIST_RAW = ["has_prior_payments", "num_active_dys_prior", "payment_velocity", "payment_decay_rate",
            "fraction_paid_vs_avg_ultimate"]
# small history set (EAJ revision, Dec 2026; GPT-6 mock referee): four interpretable history covariates
HIST_SMALL_LOG = ["cum_paid_prior", "paid_in_prev_dy"]
HIST_SMALL_RAW = ["has_prior_payments", "num_active_dys_prior"]


def _lib():
    sys.path.insert(1, H152)
    import lib  # noqa: E402
    return lib


# ---------------------------------------------------------------------------------------------------------------------
# design matrices
# ---------------------------------------------------------------------------------------------------------------------
def base_frame(df: pd.DataFrame, hist: bool, keep_pre: bool) -> pd.DataFrame:
    """Raw (pre-encoding) covariates: factors as str/int columns, numerics as floats."""
    f = pd.DataFrame(index=df.index)
    f["ay"] = df["accident_year"].astype(int)
    f["dy"] = df["dev_lag"].astype(int)
    f["ct"] = df["claim_type"].astype(str)
    if os.environ.get("RESERVING_MASK_TYPE_UNPAID", "0") == "1":   # valuation-time type: none without a prior payment
        f.loc[(df["cum_paid_prior"].astype(float) <= 0).values, "ct"] = "Unknown"
    if os.environ.get("RESERVING_UNSPEC_AS_MATERIAL", "0") == "1":  # never-paid restoration, type known from notification:
        f.loc[f["ct"] == "Unspecified", "ct"] = "Material"           # no level of its own (it marks never-paid claims), as the
                                                                     # forests, whose untyped claims have no type indicator
    f["log_notidel"] = np.log1p(df["notidel"].astype(float))
    if keep_pre:
        f["pre_report"] = (df["dev_lag"] < df["report_dy"]).astype(float)
    if hist == "small":
        for c in HIST_SMALL_LOG:
            f["l_" + c] = np.log1p(np.maximum(df[c].astype(float), 0.0))
        for c in HIST_SMALL_RAW:
            f[c] = df[c].astype(float)
    elif hist:
        for c in HIST_LOG:
            f["l_" + c] = np.log1p(np.maximum(df[c].astype(float), 0.0))
        for c in HIST_SLOG:
            x = df[c].astype(float)
            f["s_" + c] = np.sign(x) * np.log1p(np.abs(x))
        for c in HIST_RAW:
            f[c] = df[c].astype(float)
        f["pos_prev"] = (df["paid_in_prev_dy"] > 0).astype(float)
    return f


class Design:
    """Fit-on-train encoder: one-hot factors (first level dropped), winsorised + standardised numerics, interactions."""

    def __init__(self, single: bool, hist: bool):
        self.single, self.hist = single, hist

    def fit(self, F: pd.DataFrame):
        self.num = [c for c in F.columns if c not in ("ay", "dy", "ct")]
        if not self.single:
            self.num = ["ay_num"] + self.num
        G = self._prep(F)
        self.lo = {c: float(np.nanquantile(G[c], 0.001)) for c in self.num}
        self.hi = {c: float(np.nanquantile(G[c], 0.999)) for c in self.num}
        G = self._clip(G)
        self.mu = {c: float(G[c].mean()) for c in self.num}
        self.sd = {c: float(G[c].std()) for c in self.num}
        self.num = [c for c in self.num if self.sd[c] > 1e-12]      # drop constants (e.g. pre_report among positives)
        self.ay_lv = sorted(F["ay"].unique())
        self.dy_lv = sorted(F["dy"].unique())
        lv = sorted(set(F["ct"]))                                   # every claim type its own level; baseline Material
        self.ct_lv = (["Material"] if "Material" in lv else []) + [t for t in lv if t != "Material"]
        return self

    def _prep(self, F):
        G = F.copy()
        if not self.single:
            G["ay_num"] = G["ay"].astype(float)
        return G

    def _clip(self, G):
        for c in self.num:
            G[c] = G[c].clip(self.lo[c], self.hi[c])
        return G

    def transform(self, F: pd.DataFrame) -> np.ndarray:
        G = self._clip(self._prep(F))
        cols = [(G[c].values - self.mu[c]) / self.sd[c] for c in self.num]
        ct_d = [(G["ct"].values == t).astype(float) for t in self.ct_lv[1:]]
        cols += ct_d
        if self.single:
            cols += [(G["ay"].values == a).astype(float) for a in self.ay_lv[1:]]
            dy_d = [(G["dy"].values == d).astype(float) for d in self.dy_lv[1:]]
            cols += dy_d
            cols += [a * b for a in dy_d for b in ct_d]                 # DY x claim type
            if self.hist:
                for c in ("l_paid_in_prev_dy", "l_cum_paid_prior"):
                    if c in self.num:
                        z = (G[c].values - self.mu[c]) / self.sd[c]
                        cols += [a * z for a in dy_d]                    # DY x history slope
        return np.column_stack(cols) if cols else np.zeros((len(F), 0))


# ---------------------------------------------------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------------------------------------------------
def fit_model(kind, X, y, power=None, alpha=None):
    """Return (predict_fn, info).  y is scaled to mean 1 inside, predictions are rescaled.  alpha: ridge penalty
    (default ALPHA; the training-period selection of tools/glm_horizon.py passes its own)."""
    n = len(y)
    ALPHA_ = ALPHA if alpha is None else alpha
    if kind == "fs":
        pos = y > 0
        if pos.all() or not pos.any():
            p0 = float(pos.mean()); clf = None
        else:
            clf = LogisticRegression(C=1.0 / (ALPHA_ * n), max_iter=2000).fit(X, pos.astype(int))
        s = float(y[pos].mean()) if pos.any() else 1.0
        reg = GammaRegressor(alpha=ALPHA_, solver="newton-cholesky", max_iter=500).fit(X[pos], y[pos] / s) \
            if pos.sum() >= 30 else None
        mu0 = s

        def pred(Z):
            p = clf.predict_proba(Z)[:, 1] if clf is not None else np.full(len(Z), p0)
            m = reg.predict(Z) * s if reg is not None else np.full(len(Z), mu0)
            return p * m
        return pred, {"n_pos": int(pos.sum())}
    p = 1.0 if kind == "po" else power
    s = float(y.mean()) if y.mean() > 0 else 1.0
    m = TweedieRegressor(power=p, link="log", alpha=ALPHA, solver="newton-cholesky", max_iter=500).fit(X, y / s)
    return (lambda Z: m.predict(Z) * s), {"power": p, "D2": float(m.score(X, y / s))}


# ---------------------------------------------------------------------------------------------------------------------
# chain ladder cells (lib.py helpers) and the forest
# ---------------------------------------------------------------------------------------------------------------------
def _increments(cum, f, a, I):
    k = I - a + 1
    c = cum[a - 1, k - 1]
    out = {}
    for j in range(k - 1, 9):
        nxt = c * f[j]
        out[j + 2] = nxt - c
        c = nxt
    return out


def cl_cells(lib, I):
    sq = lib.observed_inc(I, lambda x: x.payment_period <= I)
    cum = lib.observed_cum(sq, I)
    f_std = lib.cl_factors(cum)
    rows = []
    for a in range(2, I + 1):
        std = _increments(cum, f_std, a, I)
        k = I - a + 1
        cum_c = lib.observed_cum(lib.observed_inc(I, lambda x, cc=k: (x.payment_period <= I) & (x.report_dy <= cc)), I)
        coh = _increments(cum_c, lib.cl_factors(cum_c), a, I)
        for d in std:   # no age-to-age factor reaches DY d > I (no accident year observed there): unfitted, as the models
            na = d > I
            rows.append(dict(accident_year=a, dev_lag=d, cl_standard=np.nan if na else std[d],
                             cl_cohort=np.nan if na else coh[d]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------------------------------------------------------
def summarise(test: pd.DataFrame, col: str, I: int) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    t = test["true_incremental_payment"].values
    p = test[col].values
    ok = np.isfinite(p)
    d = pd.DataFrame({"dev_lag": test["dev_lag"].values, "h": test["accident_year"].values + test["dev_lag"].values - 1 - I,
                      "pred": np.where(ok, p, 0.0), "true": t, "true_fitted": np.where(ok, t, 0.0)})
    T, P, Tf = t.sum(), d.pred.sum(), d.true_fitted.sum()
    h1 = d[d.h == 1]
    lo, hi = d[d.dev_lag.between(2, 6)], d[d.dev_lag >= 7]
    s = dict(pred_M=P / 1e6, true_M=T / 1e6, err_M=(P - T) / 1e6, total_pct=100 * (P / T - 1),
             total_fitted_pct=100 * (P / Tf - 1) if Tf > 0 else np.nan, unfitted_true_share_pct=100 * (1 - Tf / T),
             h1_pred_M=h1.pred.sum() / 1e6, h1_true_M=h1.true.sum() / 1e6,
             h1_pct=100 * (h1.pred.sum() / h1.true.sum() - 1),
             dy2_6_err_M=(lo.pred.sum() - lo.true.sum()) / 1e6, dy7_10_err_M=(hi.pred.sum() - hi.true.sum()) / 1e6)
    g = lambda key: d.groupby(key).agg(pred=("pred", "sum"), true=("true", "sum")).reset_index().assign(
        err_M=lambda x: (x.pred - x.true) / 1e6, err_pct=lambda x: 100 * (x.pred / x.true - 1),
        pred_M=lambda x: x.pred / 1e6, true_M=lambda x: x.true / 1e6).drop(columns=["pred", "true"])
    return s, g("dev_lag"), g("h")


def insample(train: pd.DataFrame, fitted: np.ndarray, y: np.ndarray):
    d = pd.DataFrame({"dev_lag": train["dev_lag"].values, "ct": train["claim_type"].values, "p": fitted, "y": y,
                      "cy": train["accident_year"].values + train["dev_lag"].values - 1, "ay": train["accident_year"].values})
    ok = np.isfinite(d.p)
    d = d[ok]
    tot = float(d.p.sum() / d.y.sum())
    rows = [dict(level="total", group="all", fitted_M=d.p.sum() / 1e6, observed_M=d.y.sum() / 1e6, ratio=tot)]
    for lev, key in (("dev_lag", "dev_lag"), ("claim_type", "ct"), ("accident_year", "ay"), ("calendar_year", "cy")):
        for k, gg in d.groupby(key):
            rows.append(dict(level=lev, group=str(k), fitted_M=gg.p.sum() / 1e6, observed_M=gg.y.sum() / 1e6,
                             ratio=float(gg.p.sum() / gg.y.sum()) if gg.y.sum() > 0 else np.nan))
    return tot, rows


# ---------------------------------------------------------------------------------------------------------------------
def run_panel(claim_dy, I, panel, structures, do_a6, lib):
    keep_pre = panel == "v1"
    obs = (claim_dy["accident_year"] + claim_dy["dev_lag"] - 1) <= I
    pre = obs & (claim_dy["dev_lag"] < claim_dy["report_dy"])
    df = claim_dy if keep_pre else claim_dy.loc[~pre]
    obs = (df["accident_year"] + df["dev_lag"] - 1) <= I
    train = df[obs]
    test = df[~obs & (df["accident_year"] >= 2)].copy()
    y_cap = float(train["incremental_payment"].max())
    print(f"[{panel}] training cells {len(train):,} (pre-reporting removed: {0 if keep_pre else int(pre.sum()):,}), "
          f"reserve cells {len(test):,}, cap {y_cap:,.0f}", flush=True)

    summ, bydy, byh, ins, grid = [], [], [], [], []
    for structure in structures:
        single = structure == "single"
        for hist in (False, True, "small"):
            var = "hsmall" if hist == "small" else ("hist" if hist else "nohist")
            Ftr = base_frame(train, hist, keep_pre)
            Fte = base_frame(test, hist, keep_pre)
            groups = [None] if single else sorted(test["dev_lag"].unique())
            for kind in ("fs", "po", "tw"):
                name = f"{kind}_{var}_{structure}"
                t0 = time.time()
                fit_tr = np.full(len(train), np.nan)
                pred_te = np.full(len(test), np.nan)
                infos = {}
                for g in groups:
                    mtr = np.ones(len(train), bool) if g is None else (train["dev_lag"].values == g)
                    mte = np.ones(len(test), bool) if g is None else (test["dev_lag"].values == g)
                    if mtr.sum() == 0:
                        continue                                        # unfitted DY (NaN predictions)
                    if g is None:                                       # unseen DY levels cannot be predicted
                        mte &= np.isin(test["dev_lag"].values, train["dev_lag"].unique())
                    des = Design(single, hist).fit(Ftr[mtr])
                    Xtr, Xte = des.transform(Ftr[mtr]), des.transform(Fte[mte])
                    ytr = train["incremental_payment"].values[mtr]
                    power = None
                    if kind == "tw":
                        best = None
                        for pw in TW_GRID:
                            _, inf = fit_model("tw", Xtr, ytr, pw)
                            grid.append(dict(panel=panel, structure=structure, variant=var, dev_lag=g or "all",
                                             power=pw, D2_train=inf["D2"]))
                            if best is None or inf["D2"] > best[1]:
                                best = (pw, inf["D2"])
                        power = best[0]
                    fn, inf = fit_model(kind, Xtr, ytr, power)
                    infos[g or "all"] = inf
                    fit_tr[mtr] = fn(Xtr)
                    pred_te[mte] = fn(Xte)
                n_cap = int(np.sum(pred_te > y_cap))
                pred_te = np.minimum(pred_te, y_cap)
                test[name] = pred_te
                ratio, rows = insample(train, fit_tr, train["incremental_payment"].values)
                for r in rows:
                    ins.append(dict(panel=panel, method=name, **r))
                s, a, b = summarise(test, name, I)
                pw = sorted({v.get("power") for v in infos.values() if v.get("power") is not None})
                summ.append(dict(panel=panel, method=name, family=kind, variant=var, structure=structure,
                                 insample_ratio=ratio, n_capped=n_cap, tweedie_power="/".join(f"{x:g}" for x in pw), **s))
                bydy.append(a.assign(panel=panel, method=name))
                byh.append(b.assign(panel=panel, method=name))
                print(f"  {name:<22s} in-sample {ratio:.4f}  total {s['total_pct']:+7.1f}%  h1 {s['h1_pct']:+7.1f}%  "
                      f"DY2-6 {s['dy2_6_err_M']:+7.1f}M  DY7-10 {s['dy7_10_err_M']:+7.1f}M  unfitted {s['unfitted_true_share_pct']:.1f}%"
                      f"  cap {n_cap}  {time.time()-t0:.0f}s", flush=True)

    if do_a6 and panel == "s5":                       # reproduction of analysis_h152/a6_glm.py (uncalibrated)
        sys.path.insert(1, H152)
        import a6_glm  # noqa: E402
        feats_dy = claim_dy.attrs["feats_dy"]
        name = "a6_repro"
        test[name] = np.nan
        for dy in sorted(test["dev_lag"].unique()):
            mtr, mte = train["dev_lag"].values == dy, test["dev_lag"].values == dy
            if mtr.sum() == 0:
                continue
            m = a6_glm.fit_two_part(train.loc[mtr, feats_dy].values.astype(float), train["incremental_payment"].values[mtr])
            test.loc[mte, name] = a6_glm.predict_two_part(m, test.loc[mte, feats_dy].values.astype(float))
        s, a, b = summarise(test, name, I)
        summ.append(dict(panel=panel, method=name, family="fs", variant="hist(raw forest features)", structure="per_dy", **s))
        bydy.append(a.assign(panel=panel, method=name)); byh.append(b.assign(panel=panel, method=name))
        print(f"  {name:<22s} total {s['total_pct']:+7.1f}%  h1 {s['h1_pct']:+7.1f}%", flush=True)
    return test, summ, bydy, byh, ins, grid


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--valuation-year", type=int, default=10)
    ap.add_argument("--panels", nargs="+", default=["s5", "v1"], choices=["s5", "v1"])
    ap.add_argument("--structures", nargs="+", default=["single", "per_dy"], choices=["single", "per_dy"])
    ap.add_argument("--forest-csv", default=None, help="claim-level forest predictions at this valuation year "
                    "(default at I=10: results/full_data_predictions__<leading config>.csv)")
    ap.add_argument("--no-a6", action="store_true", help="skip the a6_glm.py reproduction")
    ap.add_argument("--alpha", type=float, default=1e-4, help="ridge penalty (default 1e-4); a non-default value "
                    "adds the suffix _alpha<value> to every output file")
    args = ap.parse_args()
    global ALPHA
    ALPHA = args.alpha
    I = args.valuation_year
    sfx = f"_vy{I}" + ("" if ALPHA == 1e-4 else f"_alpha{ALPHA:g}")
    if I != 10:
        os.environ["RESERVING_VALUATION_YEAR"] = str(I)
    os.makedirs(PRIV, exist_ok=True)
    lib = _lib()

    from src.data_prep import prepare_data
    from src.feature_engineering import engineer_features
    t0 = time.time()
    claim_dy, _, txn_obs, _ = prepare_data()
    claim_dy, _, feats_dy = engineer_features(claim_dy, txn_obs)
    claim_dy.attrs["feats_dy"] = feats_dy
    assert cfg.MAX_ACCIDENT_YEAR == I, (cfg.MAX_ACCIDENT_YEAR, I)
    print(f"data ready in {time.time()-t0:.0f}s", flush=True)

    # comparators (same cells)
    keys = ["claim_no", "accident_year", "dev_lag"]
    obs = (claim_dy["accident_year"] + claim_dy["dev_lag"] - 1) <= I
    cells = claim_dy.loc[~obs & (claim_dy["accident_year"] >= 2), keys + ["true_incremental_payment"]].copy()
    fpath = args.forest_csv or (os.path.join(ROOT, "results", f"full_data_predictions__{FOREST}.csv") if I == 10 else None)
    comp_summ, comp_dy, comp_h = [], [], []
    if fpath:
        fr = pd.read_csv(fpath)
        m = cells.merge(fr[keys + ["true_incremental_payment", "predicted_payment"]], on=keys, how="left",
                        suffixes=("", "_forest"), indicator=True)
        assert len(m) == len(cells) and (m["_merge"] == "both").all() and len(fr) == len(cells), \
            f"forest file does not cover the same cells ({len(fr):,} vs {len(cells):,})"
        dmax = float(np.abs(m["true_incremental_payment"] - m["true_incremental_payment_forest"]).max())
        print(f"forest file: same {len(cells):,} cells; max |truth difference| = {dmax:.3g}", flush=True)
        assert dmax < 1e-6
        m = m.rename(columns={"predicted_payment": "forest"})
        s, a, b = summarise(m, "forest", I)
        comp_summ.append(dict(panel="v1", method=f"forest:{FOREST}", **s))
        comp_dy.append(a.assign(panel="v1", method=f"forest:{FOREST}"))
        comp_h.append(b.assign(panel="v1", method=f"forest:{FOREST}"))
    cl = cl_cells(lib, I)
    agg = cells.groupby(["accident_year", "dev_lag"], as_index=False)["true_incremental_payment"].sum()
    clm = agg.merge(cl, on=["accident_year", "dev_lag"], how="outer").fillna({"true_incremental_payment": 0.0})
    for c, lab in (("cl_standard", "chain_ladder_standard(vs RBNS truth)"), ("cl_cohort", "chain_ladder_cohort_rbns")):
        s, a, b = summarise(clm, c, I)
        comp_summ.append(dict(panel="-", method=lab, **s))
        comp_dy.append(a.assign(panel="-", method=lab)); comp_h.append(b.assign(panel="-", method=lab))
    for r in comp_summ:
        print(f"  {r['method']:<40s} total {r['total_pct']:+7.1f}%  h1 {r['h1_pct']:+7.1f}%  "
              f"DY2-6 {r['dy2_6_err_M']:+7.1f}M  DY7-10 {r['dy7_10_err_M']:+7.1f}M", flush=True)

    S, D, H, IN, GR = list(comp_summ), list(comp_dy), list(comp_h), [], []
    for panel in args.panels:
        test, s, d, h, ins, grid = run_panel(claim_dy, I, panel, args.structures, not args.no_a6, lib)
        S += s; D += d; H += h; IN += ins; GR += grid
        cols = keys + ["true_incremental_payment"] + [c for c in test.columns if c.endswith(("_single", "_per_dy")) or c == "a6_repro"]
        test[cols].to_csv(os.path.join(PRIV, f"predictions{sfx}_{panel}.csv.gz"), index=False)

    order = ["panel", "method"]
    pd.DataFrame(S).to_csv(os.path.join(OUT, f"summary{sfx}.csv"), index=False)
    pd.concat(D)[order + ["dev_lag", "pred_M", "true_M", "err_M", "err_pct"]].to_csv(os.path.join(OUT, f"by_dy{sfx}.csv"), index=False)
    pd.concat(H)[order + ["h", "pred_M", "true_M", "err_M", "err_pct"]].to_csv(os.path.join(OUT, f"by_h{sfx}.csv"), index=False)
    pd.DataFrame(IN).to_csv(os.path.join(OUT, f"insample{sfx}.csv"), index=False)
    pd.DataFrame(GR).to_csv(os.path.join(OUT, f"tweedie_grid{sfx}.csv"), index=False)
    print(f"wrote {OUT}/*{sfx}.csv in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
