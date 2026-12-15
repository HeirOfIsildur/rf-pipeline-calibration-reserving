"""HONZA-152 review analyses: shared helpers (calibration re-application, truth, chain ladder family).

Everything here works on aggregates computed from the confidential claim-level data; nothing written to a
tracked path contains claim-level rows.  Raw per-run outputs live in analysis_h152/runs/ (gitignored).
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("RESERVING_DATA_DIR") or os.path.join(ROOT, "data", "converted")
RUNS = os.path.join(ROOT, "analysis_h152", "runs")
FLAG = "random_forest__per_dy__log1p__two_stage"
CLIP = (0.5, 5.0)
MIN_GROUP_N = 10


# ---------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------
_claims = None
_txn = None


def claims():
    global _claims
    if _claims is None:
        _claims = pd.read_csv(os.path.join(DATA, "claims_individual.csv"))
    return _claims


def txn():
    global _txn
    if _txn is None:
        t = pd.read_csv(os.path.join(DATA, "transactions_individual.csv"),
                        usecols=["claim_no", "accident_year", "dev_lag", "payment_period", "payment_size"])
        _txn = t.merge(claims()[["claim_no", "report_dy", "claim_type"]], on="claim_no", how="left")
    return _txn


def load_run(tag, name=FLAG):
    d = os.path.join(RUNS, tag, "partial")
    pred = pd.read_csv(os.path.join(d, f"predictions__{name}.csv"))
    rec = rec_fwd = None
    p = os.path.join(d, f"calibration_record__{name}.csv")
    if os.path.exists(p):
        rec = pd.read_csv(p)
    p = os.path.join(d, f"calibration_record_forward__{name}.csv")
    if os.path.exists(p):
        rec_fwd = pd.read_csv(p)
    ct = claims().set_index("claim_no")["claim_type"]
    pred["claim_type"] = pred["claim_no"].map(ct)
    if rec is not None:
        rec["claim_type"] = rec["claim_id"].map(ct)
    if rec_fwd is not None:
        rec_fwd["claim_type"] = rec_fwd["claim_id"].map(ct)
    return pred, rec, rec_fwd


# ---------------------------------------------------------------------------------------------------------------
# calibration (re-implementation of src/corrections.paper_factors with explicit knobs)
# ---------------------------------------------------------------------------------------------------------------
def _ratio(y, p):
    d = np.nansum(p)
    return float(np.nansum(y) / d) if d > 0 else np.nan


def fold_ratios(y, p, fid):
    out = []
    for f in np.unique(fid[fid >= 0]):
        m = fid == f
        r = _ratio(y[m], p[m])
        if np.isfinite(r):
            out.append(r)
    return np.asarray(out)


def heuristic_Z(n_eff, s2, floor=50):
    s2 = 0.0 if not np.isfinite(s2) else float(s2)
    n_rel = max(int(n_eff * s2), floor)
    return float(min(n_eff / n_rel, 1.0)) if n_rel > 0 else 1.0


def dy_summary(rec_dy):
    """Raw cross-fitted statistics of one development year's record (a DataFrame)."""
    y, p, f = rec_dy["y"].values, rec_dy["oos_pred"].values, rec_dy["fold_id"].values
    fr = fold_ratios(y, p, f)
    return dict(n=len(y), n_eff=int((y > 0).sum()), raw=_ratio(y, p), fold_ratios=fr,
                s2=float(np.var(fr, ddof=1)) if len(fr) > 1 else np.nan, K=len(fr))


def factors_dy(rec_dy, floor=50, fixedZ=None, clip=CLIP, per_type=True):
    """({type|'__global__': factor}, Z, summary) for one development year, as in corrections.paper_factors.

    fixedZ: use this Z instead of the heuristic (the same Z for the global factor and every type)."""
    s = dy_summary(rec_dy)
    s2 = s["s2"] if s["K"] > 1 else 0.0
    Z = heuristic_Z(s["n_eff"], s2, floor) if fixedZ is None else float(fixedZ)

    def shrunk(y, p):
        raw = _ratio(y, p)
        raw = 1.0 if not np.isfinite(raw) else raw
        return float(np.clip(1.0 + Z * (raw - 1.0), *clip))

    y, p = rec_dy["y"].values, rec_dy["oos_pred"].values
    out = {"__global__": shrunk(y, p)}
    if per_type:
        ct = rec_dy["claim_type"].values
        types = np.unique(ct)
        if len(types) > 1:
            for t in types:
                m = ct == t
                out[t] = shrunk(y[m], p[m]) if m.sum() >= MIN_GROUP_N else out["__global__"]
    return out, Z, s


def calibrate(pred, rec, **kw):
    """Apply the heuristic calibration to the uncorrected test predictions; returns (Series, info)."""
    out = pd.Series(np.nan, index=pred.index)
    info = {}
    for dy, g in pred.groupby("dev_lag"):
        base = g["pred__none"].values
        r = rec[rec["dev_lag"] == dy] if rec is not None else None
        if r is None or len(r) == 0 or g["pred__none"].isna().all():
            out.loc[g.index] = base            # no record: identity (NaN where no model was fitted)
            continue
        f, Z, s = factors_dy(r, **kw)
        info[int(dy)] = (f, Z, s)
        mult = np.array([f.get(t, f["__global__"]) for t in g["claim_type"].values])
        out.loc[g.index] = base * mult
    return out, info


# ---------------------------------------------------------------------------------------------------------------
# error summaries
# ---------------------------------------------------------------------------------------------------------------
def with_h(pred, I):
    pred = pred.copy()
    pred["h"] = pred["accident_year"] + pred["dev_lag"] - 1 - I
    return pred


def err_pct(p, t):
    return 100.0 * (p / t - 1.0) if t > 0 else np.nan


def summarize(pred, col, I=10):
    """Total, one-year, DY groups and per-horizon errors (%) of column `col` (NaN predictions counted as 0)."""
    d = with_h(pred, I)
    d["p"] = d[col].fillna(0.0)
    t = d["true_incremental_payment"]
    out = dict(total_pct=err_pct(d.p.sum(), t.sum()), truth_M=t.sum() / 1e6, pred_M=d.p.sum() / 1e6)
    h1 = d[d.h == 1]
    out["h1_pct"] = err_pct(h1.p.sum(), h1.true_incremental_payment.sum())
    out["h1_truth_M"] = h1.true_incremental_payment.sum() / 1e6
    out["h1_err_M"] = (h1.p.sum() - h1.true_incremental_payment.sum()) / 1e6
    lo = d[d.dev_lag.between(2, 6)]
    hi = d[d.dev_lag >= 7]
    out["dy2_6_err_M"] = (lo.p.sum() - lo.true_incremental_payment.sum()) / 1e6
    out["dy7_10_err_M"] = (hi.p.sum() - hi.true_incremental_payment.sum()) / 1e6
    for h, g in d.groupby("h"):
        out[f"h{int(h)}_pct"] = err_pct(g.p.sum(), g.true_incremental_payment.sum())
    return out


# ---------------------------------------------------------------------------------------------------------------
# chain ladder family at valuation year I
# ---------------------------------------------------------------------------------------------------------------
def observed_inc(I, mask_fn=None):
    """Incremental payment square (I x 10) of accident years <= I from the transactions that pass mask_fn."""
    t = txn()
    t = t[t.accident_year <= I]
    if mask_fn is not None:
        t = t[mask_fn(t)]
    g = t.groupby(["accident_year", "dev_lag"])["payment_size"].sum()
    sq = np.zeros((I, 10))
    for (a, k), v in g.items():
        if 1 <= k <= 10:
            sq[int(a) - 1, int(k) - 1] = v
    return sq


def observed_cum(sq, I):
    cum = np.cumsum(sq, axis=1).astype(float)
    for a in range(1, I + 1):
        for k in range(1, 11):
            if a + k - 1 > I:
                cum[a - 1, k - 1] = np.nan
    return cum


def cl_factors(cum):
    n = cum.shape[1]
    f = np.ones(n - 1)
    for j in range(n - 1):
        m = ~np.isnan(cum[:, j]) & ~np.isnan(cum[:, j + 1])
        if m.any() and cum[m, j].sum() > 0:
            f[j] = cum[m, j + 1].sum() / cum[m, j].sum()
    return f


def mack_sigma2(cum, f):
    """Mack (1993) sigma_j^2; undefined ones by the log-linear extrapolation min(s_{j-1}^2/s_{j-2}, ...)."""
    n = cum.shape[1]
    s2 = np.full(n - 1, np.nan)
    for j in range(n - 1):
        m = ~np.isnan(cum[:, j]) & ~np.isnan(cum[:, j + 1]) & (cum[:, j] > 0)
        k = int(m.sum())
        if k >= 2:
            s2[j] = np.sum(cum[m, j] * (cum[m, j + 1] / cum[m, j] - f[j]) ** 2) / (k - 1)
    for j in range(n - 1):
        if np.isnan(s2[j]):
            prev = [x for x in s2[:j] if np.isfinite(x)]
            if len(prev) >= 2:
                s2[j] = min(prev[-1] ** 2 / prev[-2], prev[-1], prev[-2])
            elif prev:
                s2[j] = prev[-1]
            else:
                s2[j] = 0.0
    return s2


def cl_next_year(cum, I, a, f=None):
    """Projected next-calendar-year payment of AY a (>=2), Mack's s.e. of it, and the ultimate reserve."""
    f = cl_factors(cum) if f is None else f
    s2 = mack_sigma2(cum, f)
    k = I - a + 1                      # latest observed age (1-based)
    c = cum[a - 1, k - 1]
    if not np.isfinite(c) or k >= 10:
        return dict(next=0.0, se=0.0, reserve=0.0)
    nxt = c * (f[k - 1] - 1.0)
    S = np.nansum(cum[~np.isnan(cum[:, k]), k - 1])         # volume of the rows observed at ages k and k+1
    msep = s2[k - 1] * c + (s2[k - 1] * c * c / S if S > 0 else 0.0)
    ult = c
    for j in range(k - 1, 9):
        ult *= f[j]
    return dict(next=nxt, se=float(np.sqrt(msep)), reserve=ult - c)


def standard_and_cohort_cl(I):
    """Standard CL (total triangle) and report-cohort-consistent CL (RBNS cohort) at valuation year I.

    One row per accident year a = 2..I: next-year projection, Mack s.e., ultimate reserve for both, plus the
    truths (total / RBNS) in currency units.  Payments of calendar year <= I are 'observed'."""
    t = txn()
    tt = t[t.accident_year <= I]
    sq_tot = observed_inc(I, lambda x: x.payment_period <= I)
    cum_tot = observed_cum(sq_tot, I)
    f_std = cl_factors(cum_tot)
    rows = []
    for a in range(2, I + 1):
        std = cl_next_year(cum_tot, I, a, f_std)
        k = I - a + 1
        sq_c = observed_inc(I, lambda x, cc=k: (x.payment_period <= I) & (x.report_dy <= cc))
        cum_c = observed_cum(sq_c, I)
        coh = cl_next_year(cum_c, I, a)
        ta = tt[tt.accident_year == a]
        after = ta[(ta.payment_period > I) & (ta.dev_lag <= 10)]   # the 10 x 10 square, as the thesis
        h1 = ta[ta.payment_period == I + 1]
        rows.append(dict(
            accident_year=a, std_next=std["next"], std_se=std["se"], std_res=std["reserve"],
            coh_next=coh["next"], coh_se=coh["se"], coh_res=coh["reserve"],
            true_total_h1=h1.payment_size.sum(), true_total_res=after.payment_size.sum(),
            true_rbns_h1=h1[h1.report_dy <= k].payment_size.sum(),
            true_rbns_res=after[after.report_dy <= k].payment_size.sum()))
    return pd.DataFrame(rows)
