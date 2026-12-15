"""Items 4 (chain-ladder part) and 6 (benchmarks): CL + Mack s.e., CL on recent diagonals, Cape Cod, Bornhuetter-Ferguson
(claim counts as exposure) and a Berquist-Sherman-style payment-speed adjustment, at valuation years I = 7..10.

Two populations per valuation year:
  total  : all claims (RBNS + IBNR), standard triangle, truth = payments after calendar year I (10 x 10 square);
  cohort : report-cohort-consistent RBNS (Schnieper 1991): accident year a is projected from the triangle of claims
           reported within c = I - a + 1 years, truth = payments of those claims.
For every accident year a >= 2 we compute the next-calendar-year payment (h = 1) and the ultimate reserve (to DY 10).
Aggregates only.  usage: python a4_benchmarks.py [I ...]
"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib
from texutil import to_tex

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
VYS = [int(x) for x in sys.argv[1:]] or [7, 8, 9, 10]


def _cum_mask(cnt, I):
    cum = np.cumsum(cnt, axis=1)
    for a in range(1, I + 1):
        for k in range(1, 11):
            if a + k - 1 > I:
                cum[a - 1, k - 1] = np.nan
    return cum


def count_tri(I):
    """Cumulative reported-claim count triangle (I x 10), NaN beyond calendar year I."""
    c = lib.claims()
    c = c[c.accident_year <= I]
    cnt = np.zeros((I, 10))
    for (a, k), v in c.groupby(["accident_year", "report_dy"]).size().items():
        if k <= 10:
            cnt[a - 1, k - 1] = v
    return _cum_mask(cnt, I)


def paidcount_tri(I, mask_fn=None):
    """Cumulative number of claims with >= 1 payment by age k (I x 10), observed part only."""
    t = lib.txn()
    t = t[(t.accident_year <= I) & (t.payment_period <= I)]
    if mask_fn is not None:
        t = t[mask_fn(t)]
    first = t.groupby(["claim_no", "accident_year"]).dev_lag.min().reset_index()
    cnt = np.zeros((I, 10))
    for (a, k), v in first.groupby(["accident_year", "dev_lag"]).size().items():
        if k <= 10:
            cnt[a - 1, k - 1] = v
    return _cum_mask(cnt, I)


def project_path(cum, f, a, I):
    """Cumulative path of AY a (1-based) from its latest observed age to DY 10 under factors f."""
    k = I - a + 1
    path = {k: cum[a - 1, k - 1]}
    for j in range(k, 10):
        path[j + 1] = path[j] * f[j - 1]
    return path


def cdf_to_ult(f):
    """u_k = product_{j>=k} f_j for k = 1..10 (u_10 = 1), 0-based index k-1."""
    u = np.ones(10)
    for k in range(8, -1, -1):
        u[k] = u[k + 1] * f[k]
    return u


def methods_for(cum, E, I, a, pc=None, recent=3):
    """All methods for AY a on triangle `cum` with exposure vector E (len I).
    Returns {method: (next_year, reserve)}; pc = paid-claim-count triangle for the BS-style adjustment."""
    out = {}
    k = I - a + 1
    c_a = cum[a - 1, k - 1]
    f = lib.cl_factors(cum)
    p = project_path(cum, f, a, I)
    out["CL"] = (p[k + 1] - p[k] if k < 10 else 0.0, p[10] - p[k])
    # --- CL on the last `recent` calendar diagonals only (link j -> j+1 of AY b ends on diagonal b + j)
    fr = f.copy()
    for j in range(9):
        mm = np.array([(b + j > I - recent) and (b + j <= I) for b in range(1, I + 1)])
        mm &= ~np.isnan(cum[:, j]) & ~np.isnan(cum[:, j + 1])
        if mm.any() and cum[mm, j].sum() > 0:
            fr[j] = cum[mm, j + 1].sum() / cum[mm, j].sum()
    p = project_path(cum, fr, a, I)
    out[f"CL last {recent} diag"] = (p[k + 1] - p[k] if k < 10 else 0.0, p[10] - p[k])
    # --- exposure-based methods on the CL payment pattern
    u = cdf_to_ult(f)
    pct = 1.0 / u                                # share of ultimate paid by age k (0-based k-1)
    used = [b for b in range(1, a + 1) if E[b - 1] > 0]
    num = sum(cum[b - 1, I - b] for b in used)   # latest observed cumulative of AY b: age I-b+1 (0-based I-b)
    den = sum(E[b - 1] * pct[I - b] for b in used)
    elr_cc = num / den if den > 0 else np.nan
    nxt = lambda elr: elr * E[a - 1] * (pct[k] - pct[k - 1]) if k < 10 else 0.0
    res = lambda elr: elr * E[a - 1] * (1 - pct[k - 1])
    out["Cape Cod"] = (nxt(elr_cc), res(elr_cc))
    prior_ays = [b for b in range(1, min(3, a - 1) + 1) if E[b - 1] > 0] or [1]
    elr_bf = np.mean([cum[b - 1, I - b] * u[I - b] / E[b - 1] for b in prior_ays])
    out["Bornhuetter-Ferguson"] = (nxt(elr_bf), res(elr_bf))
    # --- Berquist-Sherman-style: settlement-rate (paid-claim disposal rate) adjustment of cumulative paid
    if pc is not None:
        rate = pc / E[:, None]
        adj = cum.copy()
        for kk in range(1, 11):
            rows = [b for b in range(1, I + 1) if not np.isnan(cum[b - 1, kk - 1]) and rate[b - 1, kk - 1] > 0 and cum[b - 1, kk - 1] > 0]
            if len(rows) < 3:
                continue
            b_latest = max(rows)
            x = np.log([rate[b - 1, kk - 1] for b in rows])
            yv = np.log([cum[b - 1, kk - 1] / E[b - 1] for b in rows])
            if np.ptp(x) < 1e-9:
                continue
            beta = float(np.clip(np.polyfit(x, yv, 1)[0], 0.0, 3.0))
            tgt = rate[b_latest - 1, kk - 1]
            for b in rows:
                adj[b - 1, kk - 1] = cum[b - 1, kk - 1] * (tgt / rate[b - 1, kk - 1]) ** beta
        fa = lib.cl_factors(adj)
        pa = project_path(adj, fa, a, I)         # projected pattern of the speed-adjusted triangle ...
        ult_adj = c_a * (pa[10] / pa[k])         # ... applied to the actual latest paid amount of AY a
        nxt_adj = c_a * (pa[k + 1] / pa[k] - 1.0) if k < 10 else 0.0
        out["Berquist-Sherman-style CL"] = (nxt_adj, ult_adj - c_a)
    return out


def _collect(per_method, I, population, th1, tres, rows):
    for m, lst in per_method.items():
        n_ = sum(x[0] for x in lst); r_ = sum(x[1] for x in lst)
        rows.append(dict(vy=I, population=population, method=m, next_year_M=n_ / 1e6, truth_h1_M=th1 / 1e6,
                         next_year_err_pct=100 * (n_ / th1 - 1), reserve_M=r_ / 1e6, truth_res_M=tres / 1e6,
                         reserve_err_pct=100 * (r_ / tres - 1)))


def run(I):
    t = lib.txn()
    tt = t[t.accident_year <= I]
    rows = []
    # ----- total population: exposure = CL-projected ultimate claim count
    cum_tot = lib.observed_cum(lib.observed_inc(I, lambda x: x.payment_period <= I), I)
    ct = count_tri(I)
    f_cnt = lib.cl_factors(ct)
    E_tot = np.array([ct[b - 1, I - b] * np.prod(f_cnt[I - b:]) for b in range(1, I + 1)])
    pc_tot = paidcount_tri(I)
    per_method, truth, se2_std = {}, {}, 0.0
    for a in range(2, I + 1):
        ta = tt[tt.accident_year == a]
        truth[a] = (ta[ta.payment_period == I + 1].payment_size.sum(),
                    ta[(ta.payment_period > I) & (ta.dev_lag <= 10)].payment_size.sum())
        for m, v in methods_for(cum_tot, E_tot, I, a, pc_tot).items():
            per_method.setdefault(m, []).append(v)
        se2_std += lib.cl_next_year(cum_tot, I, a)["se"] ** 2
    _collect(per_method, I, "total (RBNS+IBNR)", sum(v[0] for v in truth.values()), sum(v[1] for v in truth.values()), rows)
    std_mack = np.sqrt(se2_std)
    # ----- RBNS cohort population: per target AY a, its own cohort triangle
    per_method, truth, se2_c = {}, {}, 0.0
    cl_ = lib.claims(); cl_ = cl_[cl_.accident_year <= I]
    for a in range(2, I + 1):
        k = I - a + 1
        cum_c = lib.observed_cum(lib.observed_inc(I, lambda x, kk=k: (x.payment_period <= I) & (x.report_dy <= kk)), I)
        cc = cl_[cl_.report_dy <= k]
        E_c = np.array([float((cc.accident_year == b).sum()) for b in range(1, I + 1)])
        pc_c = paidcount_tri(I, lambda x, kk=k: x.report_dy <= kk)
        ta = tt[(tt.accident_year == a) & (tt.report_dy <= k)]
        truth[a] = (ta[ta.payment_period == I + 1].payment_size.sum(),
                    ta[(ta.payment_period > I) & (ta.dev_lag <= 10)].payment_size.sum())
        for m, v in methods_for(cum_c, E_c, I, a, pc_c).items():
            per_method.setdefault(m, []).append(v)
        se2_c += lib.cl_next_year(cum_c, I, a)["se"] ** 2
    _collect(per_method, I, "RBNS cohort", sum(v[0] for v in truth.values()), sum(v[1] for v in truth.values()), rows)
    df = pd.DataFrame(rows)
    mack = {"total (RBNS+IBNR)": std_mack / 1e6, "RBNS cohort": np.sqrt(se2_c) / 1e6}
    df["mack_se_next_year_M"] = np.where(df.method == "CL", df.population.map(mack), np.nan)
    df["z_realised_vs_CL"] = np.where(df.method == "CL", (df.truth_h1_M - df.next_year_M) / df.mack_se_next_year_M, np.nan)
    return df


if __name__ == "__main__":
    allr = []
    for I in VYS:
        d = run(I)
        print(f"=== valuation year {I}")
        print(d.round(2).to_string(index=False))
        allr.append(d)
    allr = pd.concat(allr)
    allr.to_csv(os.path.join(OUT, "a4_benchmarks.csv"), index=False)
    to_tex(allr[["vy", "population", "method", "next_year_M", "truth_h1_M", "next_year_err_pct", "reserve_err_pct", "mack_se_next_year_M"]],
           os.path.join(OUT, "tab_benchmarks.tex"), nd=1,
           header=["VY", "Population", "Method", "Next year (M)", "Truth (M)", "Err. \\%", "Ultimate err. \\%", "Mack s.e. (M)"],
           colfmt="rllrrrrr")
