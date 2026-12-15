"""Public replication (freclaimset2motor): three matched comparisons asked for by the referee (EAJ revision, Dec 2026).

Same 24 windows (window start FY in {1995, 1998, 2001, 2004} x valuation year V = 5..10), same cells and the same scoring as
tools/freclaim_eval.py (aggregate error of the RBNS reserve on the reserve cells of accident years >= 2 that every
forest/GLM predicts; one-year = calendar period V + 1, run-off = all observed later periods up to 2014).

  1  hs_nohist   horizon-specific forests refitted with RESERVING_EXCLUDE_HISTORY=1 (revision_eaj/chimera/run_freclaim_nohist.sh;
                 heuristic 'paper' and credibility 'cv_type_bs1' arms, as hs_heur / hs_cred).
  2  glm_hsmall  two-part GLM per DY with the four small-history covariates of tools/glm_benchmark.py (variant 'hsmall':
                 log1p cumulative paid, log1p paid in the previous DY, any prior payment, number of DYs with a payment),
                 fitted with tools/freclaim_glm.py (negative training responses clipped at 0) into <fits>/glm_hs/.
                 The Poisson / Tweedie hsmall variants are fitted too and kept in the per-window file.
  3  oc          open/closed-claim benchmark (one year only), from the raw status by management year (not from the
                 converter's type labels).  Raw ClaimStatus values -> status:
                     closed  <- 'fully closed', 'closed without further action'
                     open    <- 'on-going', 'partially closed', 'reopened'
                 Status of a reported claim at the end of calendar period p = status of its last record with ManagYear <= p
                 (a claim with no record in year p keeps its previous status; gaps occur for about 1 % of transitions).
                 From the history only (calendar periods q <= V): mean payment in period q per claim reported by q-1
                 (report period = period of the first record), accident period <= q-1, by development year k = q - a + 1
                 and status at the end of q-1, pooled over claims (the data have no other claim type); last three calendar
                 periods q in {V-2, V-1, V} ('oc_last3', the requested method) and all periods ('oc_all', sensitivity).
                 A (k, status) group with fewer than 10 claims falls back to the mean at k over both statuses.
                 Forecast of a claim reported by V: the rate of its (k = V - a + 2, status at V).  Payments are the raw
                 increments of the cumulative paid amount, negative ones included (in the rates and in the truth).
                 Sensitivity 'oc3_last3': three statuses (closed / partially closed / on-going or reopened).
                 Check: claim-level truth equals the forests' one-year truth in every window.

Modes
  python tools/freclaim_extra.py glm <FY> <V> --fits <root>         fit the GLMs (incl. hsmall) into <root>/glm_hs/s<FY>_v<V>/
  python tools/freclaim_extra.py eval <outdir> --fits <root> [--jobs N] [--raw data/freclaim/raw/claimset.csv]
        -> <outdir>/extra_long.csv (window x method x horizon), extra_checks.csv
  python tools/freclaim_extra.py summary <outdir> --base results/rev/freclaim2/freclaim_windows.csv
        -> <outdir>/extra_windows.csv, extra_summary.csv, summary.txt (adds BF / CL from the base file and checks that
           the reproduced hs_heur / pd_heur / glm_2part errors equal the base file's)
<root>: ms/, nohist_ms/, pd/ (forest claim-level predictions per window), glm_hs/ (GLM claim-level predictions).
"""
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

MS = "predictions__random_forest__multi_step__log1p__two_stage.csv"
PD_ = "predictions__random_forest__per_dy__log1p__two_stage.csv"
K = ["claim_no", "accident_year", "dev_lag"]
LAST = 2014
KMAX = 10
HOR = {"h1": (1, 1), "h2": (2, 2), "h3plus": (3, 99), "total": (1, 99)}
FYS, VS = (1995, 1998, 2001, 2004), range(5, 11)
CLOSED = {"fully closed", "closed without further action"}
OPEN = {"on-going", "partially closed", "reopened"}
ST3 = {"fully closed": 0, "closed without further action": 0, "partially closed": 1, "on-going": 2, "reopened": 2}
GLMS = {"fs_nohist_per_dy": "glm_2part", "fs_hsmall_per_dy": "glm_2part_hsmall", "po_hsmall_per_dy": "glm_pois_hsmall",
        "tw_hsmall_per_dy": "glm_tw_hsmall", "fs_hist_per_dy": "glm_2part_hist"}
ARMS = {"paper": "heur", "cv_type_bs1": "cred"}


# ---------------------------------------------------------------------------------------------------------------------
def fit_glm(FY, V, fits):
    data = os.path.join(ROOT, "data", "freclaim", f"w{FY}")
    gdir = os.path.join(fits, "glm_hs", f"s{FY}_v{V}")
    os.makedirs(gdir, exist_ok=True)
    env = {**os.environ, "RESERVING_DATA_DIR": data, "GLM_OUT": gdir}
    env.pop("RESERVING_VALUATION_YEAR", None)
    with open(os.path.join(gdir, "glm.log"), "w") as log:
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "freclaim_glm.py"), "--valuation-year", str(V), "--panels", "s5",
                            "--structures", "per_dy", "--no-a6"]
                           + (["--forest-csv", os.path.join(fits, "pd", f"s{FY}_v{V}", PD_)] if V == 10 else []), env=env, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    print(f"s{FY}_v{V}: GLM exit code {r.returncode} ({gdir}/glm.log)", flush=True)
    sys.exit(r.returncode)


# ---------------------------------------------------------------------------------------------------------------------
def raw_window(raw, FY):
    """Raw records of window FY with the converter's claim numbers (same steps as tools/freclaim_convert.convert_window)."""
    from freclaim_convert import load_records
    d, _ = load_records(raw)
    w = d[(d.OccurYear >= FY) & (d.OccurYear <= FY + KMAX - 1)].copy()
    w["accident_year"] = w.OccurYear - FY + 1
    first = w.groupby("ClaimID", sort=False).first()
    late = first.index[first.dy > KMAX]
    w = w[~w.ClaimID.isin(late) & (w.dy <= KMAX)].copy()
    first = first.drop(index=late).sort_values(["accident_year"], kind="stable")
    ids = pd.Series(np.arange(1, len(first) + 1), index=first.index, name="claim_no")
    w = w.join(ids, on="ClaimID")
    w["period"] = w.accident_year + w.dy - 1          # window calendar period of the record
    return w


def status_bench(w, FY, V):
    """Open/closed benchmark of window (FY, V): claim-level forecasts and truth of period V + 1."""
    c = w.groupby("claim_no").agg(a=("accident_year", "first"), rep=("period", "min"))
    P = V + 1
    pay = w[w.period <= P].pivot_table(index="claim_no", columns="period", values="inc", aggfunc="sum").reindex(
        index=c.index, columns=range(1, P + 1)).fillna(0.0)
    s5 = w[w.period <= V].pivot_table(index="claim_no", columns="period", values="ClaimStatus", aggfunc="last").reindex(
        index=c.index, columns=range(1, V + 1))
    s5 = s5.ffill(axis=1)                              # status carried forward through years without a record
    is_open = s5.isin(OPEN) & s5.notna()
    st3 = s5.apply(lambda col: col.map(ST3))
    rows = []
    for q in range(2, V + 1):
        m = (c.rep <= q - 1) & (c.a <= q - 1) & (q - c.a + 1 <= KMAX)
        idx = c.index[m]
        assert s5.loc[idx, q - 1].notna().all()
        rows.append(pd.DataFrame({"k": (q - c.a[m] + 1).values, "open": is_open.loc[idx, q - 1].values,
                                  "st3": st3.loc[idx, q - 1].values.astype(int), "q": q, "y": pay.loc[idx, q].values}))
    H = pd.concat(rows, ignore_index=True)
    m = (c.rep <= V) & (c.a >= 2) & (V - c.a + 2 <= KMAX)
    idx = c.index[m]
    Pr = pd.DataFrame({"claim_no": idx, "accident_year": c.a[m].values, "k": (V - c.a[m] + 2).values,
                       "open": is_open.loc[idx, V].values, "st3": st3.loc[idx, V].values.astype(int), "y_oc": pay.loc[idx, P].values})
    info = {}
    for name, h, scol in (("oc_last3", H[H.q > V - 3], "open"), ("oc_all", H, "open"), ("oc3_last3", H[H.q > V - 3], "st3")):
        g = h.groupby(["k", scol]).y.agg(["mean", "size"])
        gk = h.groupby("k").y.mean()
        key = list(zip(Pr.k, Pr[scol]))
        fb = [x not in g.index or g.loc[x, "size"] < 10 for x in key]
        Pr[name] = [gk.get(x[0], 0.0) if f else g.loc[x, "mean"] for x, f in zip(key, fb)]
        info[f"{name}_fallback_claims"] = int(np.sum(fb))
        if name == "oc_last3":
            info["rates_last3"] = "; ".join(f"k{k}/{'open' if o else 'closed'}: {r['mean']:.1f} (n={int(r['size'])})"
                                            for (k, o), r in g.iterrows())
    info["open_share_at_V"] = float(Pr.open.mean())
    info["hist_negative_y"] = float(H.y[H.y < 0].sum())
    return Pr, info


def point(args):
    FY, V, fits, raw = args
    tag = f"s{FY}_v{V}"
    cols = K + ["true_incremental_payment"] + [f"pred__{a}" for a in ARMS]
    m = pd.read_csv(os.path.join(fits, "ms", tag, MS), usecols=cols).rename(columns={f"pred__{a}": f"hs_{n}" for a, n in ARMS.items()})
    n = pd.read_csv(os.path.join(fits, "nohist_ms", tag, MS), usecols=cols).rename(
        columns={f"pred__{a}": f"hsnh_{n}" for a, n in ARMS.items()} | {"true_incremental_payment": "true_nh"})
    p = pd.read_csv(os.path.join(fits, "pd", tag, PD_), usecols=cols).rename(
        columns={f"pred__{a}": f"pd_{n}" for a, n in ARMS.items()} | {"true_incremental_payment": "true_pd"})
    g = pd.read_csv(os.path.join(fits, "glm_hs", tag, "private", f"predictions_vy{V}_s5.csv.gz"),
                    usecols=K + ["true_incremental_payment"] + list(GLMS)).rename(columns=GLMS | {"true_incremental_payment": "true_glm"})
    n_ms = len(m)
    assert len(n) == n_ms and len(p) == n_ms, (len(n), len(p), n_ms)
    m = m.merge(n, on=K).merge(p, on=K).merge(g, on=K, how="left")
    assert len(m) == n_ms
    m["h"] = m.accident_year + m.dev_lag - 1 - V
    m = m[FY + m.accident_year + m.dev_lag - 2 <= LAST]
    m = m[(m.h >= 1) & m.hs_heur.notna() & m.pd_heur.notna() & m.hsnh_heur.notna() & m.glm_2part.notna()].copy()
    for t in ("true_nh", "true_pd", "true_glm"):
        assert np.allclose(m.true_incremental_payment, m[t]), t
    chk = dict(FY=FY, V=V, cells=len(m))
    for k in GLMS.values():
        chk[f"nan_cells_{k}"] = int(m[k].isna().sum())
        chk[f"nan_truth_share_{k}"] = float(m.loc[m[k].isna(), "true_incremental_payment"].sum() / m.true_incremental_payment.sum())
    # open/closed benchmark: h = 1 cells
    w = raw_window(raw, FY)
    cl = pd.read_csv(os.path.join(ROOT, "data", "freclaim", f"w{FY}", "claims_individual.csv"),
                     usecols=["claim_no", "accident_year", "report_dy", "first_status"])
    cc = w.groupby("claim_no").agg(a=("accident_year", "first"), rd=("dy", "first"), fs=("ClaimStatus", "first"))
    cl = cl.set_index("claim_no").loc[cc.index]
    assert (cl.accident_year.values == cc.a.values).all() and (cl.report_dy.values == cc.rd.values).all() and \
        (cl.first_status.values == cc.fs.values).all(), "claim numbering differs from the converter"
    Pr, info = status_bench(w, FY, V)
    chk.update(info)
    h1 = m[m.h == 1]
    mm = h1.merge(Pr, on=["claim_no", "accident_year"], how="outer", indicator=True)
    chk["oc_cells_only_forest"] = int((mm._merge == "left_only").sum())
    chk["oc_cells_only_oc"] = int((mm._merge == "right_only").sum())
    chk["oc_truth_only_oc_M"] = float(mm.loc[mm._merge == "right_only", "y_oc"].sum() / 1e6)
    both = mm[mm._merge == "both"]
    chk["oc_truth_maxabs_diff"] = float(np.abs(both.y_oc - both.true_incremental_payment).max())
    chk["oc_truth_forest_M"] = float(h1.true_incremental_payment.sum() / 1e6)
    chk["oc_truth_oc_M"] = float(Pr.y_oc.sum() / 1e6)
    chk["oc_dev_lag_match"] = bool((both.dev_lag == both.k).all())
    meth = ["hs_heur", "hs_cred", "hsnh_heur", "hsnh_cred", "pd_heur", "pd_cred"] + list(GLMS.values())
    rows = []
    for hn, (h0, h1_) in HOR.items():
        x = m[m.h.between(h0, h1_)]
        y = x.true_incremental_payment.sum()
        base = dict(FY=FY, V=V, E=FY + V - 1, hor=hn, truth_M=y / 1e6, cells=len(x))
        for k in meth:
            ok = x[k].notna()
            agg = 100 * (x.loc[ok, k].sum() / x.loc[ok, "true_incremental_payment"].sum() - 1) if (ok.mean() > 0.999 and y > 0) else np.nan
            rows.append({**base, "method": k, "pred_M": x.loc[ok, k].sum() / 1e6, "err_agg": agg, "fitted_share": ok.mean()})
    y = Pr.y_oc.sum()
    for k in ("oc_last3", "oc_all", "oc3_last3"):
        rows.append(dict(FY=FY, V=V, E=FY + V - 1, hor="h1", truth_M=y / 1e6, cells=len(Pr), method=k, pred_M=Pr[k].sum() / 1e6,
                         err_agg=100 * (Pr[k].sum() / y - 1), fitted_share=1.0))
    return rows, chk


def evaluate(out, fits, jobs, raw):
    os.makedirs(out, exist_ok=True)
    pts = [(FY, V, fits, raw) for FY in FYS for V in VS]
    R, C = [], []
    with ProcessPoolExecutor(jobs) as ex:
        for (FY, V, _, _), (r, c) in zip(pts, ex.map(point, pts)):
            R += r
            C.append(c)
            print(f"s{FY}_v{V} done", flush=True)
    pd.DataFrame(R).to_csv(os.path.join(out, "extra_long.csv"), index=False)
    pd.DataFrame(C).to_csv(os.path.join(out, "extra_checks.csv"), index=False)


# ---------------------------------------------------------------------------------------------------------------------
SHOWN = [("hs_heur", "horizon forest, with history, heuristic"), ("hs_cred", "horizon forest, with history, credibility"),
         ("hsnh_heur", "horizon forest, NO history, heuristic"), ("hsnh_cred", "horizon forest, NO history, credibility"),
         ("pd_heur", "per-DY forest, heuristic"), ("glm_2part", "GLM two-part per DY, no history"),
         ("glm_2part_hsmall", "GLM two-part per DY, small history"), ("glm_pois_hsmall", "GLM Poisson per DY, small history"),
         ("glm_tw_hsmall", "GLM Tweedie per DY, small history"), ("glm_2part_hist", "GLM two-part per DY, full history"),
         ("oc_last3", "open/closed method, last 3 periods"), ("oc_all", "open/closed method, all periods"),
         ("oc3_last3", "3-status method, last 3 periods"),
         ("bf", "Bornhuetter-Ferguson (cohort)"), ("cl_last3", "CL last 3 diagonals (cohort)"), ("cl_all", "CL all years (cohort)")]
PAIRS = ["hsnh_heur", "pd_heur", "glm_2part", "glm_2part_hsmall", "oc_last3", "oc_all", "bf", "cl_last3", "cl_all"]


NOTES = """
Definitions and caveats
  - History ablation: RESERVING_EXCLUDE_HISTORY=1 leaves AY, occurrence period/month, reporting delay, DY terms and the
    first-record status labels (type_*); every payment-history feature is dropped.  Same tuning (50 trials), same arms.
  - Open/closed method: closed = 'fully closed' or 'closed without further action'; open = 'on-going', 'partially closed',
    'reopened'; status at the end of period p = last record with ManagYear <= p (carried forward through years without a
    record).  Rates by (DY, status) pooled over claims, history q <= V only; one year only.  Unlike the forests and GLMs it
    uses the CURRENT status at V, which the pipeline's features do not contain (they see only the first-record status).
  - Negative increments (recoveries / corrections of the cumulative paid amount) stay in the truth and in the open/closed
    rates; the forests and GLMs clip negative training responses at 0.
  - GLM Tweedie (small or full history) and two-part GLM with the full history are numerically unstable here (in-sample
    ratios far from 1, many predictions at the cap); listed for completeness.  Specification: tools/glm_benchmark.py
    (ridge alpha 1e-4 on the scaled deviance, winsorised/standardised numerics, Tweedie power by training D^2 on
    {1.2,1.4,1.6,1.8}, predictions capped at the largest training payment) via tools/freclaim_glm.py (y clipped at 0).
  - BF / CL errors are copied from results/rev/freclaim2/freclaim_windows.csv (cohort methods, independent of the cells).
"""


def summarise(out, base):
    long = pd.read_csv(os.path.join(out, "extra_long.csv"))
    chk = pd.read_csv(os.path.join(out, "extra_checks.csv"))
    w = long[long.hor.isin(["h1", "total"])].pivot_table(index=["FY", "V", "E", "method"], columns="hor", values="err_agg").reset_index()
    w = w.rename(columns={"h1": "err_h1_pct", "total": "err_runoff_pct"})
    if "err_runoff_pct" not in w:
        w["err_runoff_pct"] = np.nan
    b = pd.read_csv(base)
    # reproduction check against the base evaluation (same cells, same files)
    rep = w.merge(b, on=["FY", "V", "method"], suffixes=("", "_base"))
    repmax = {k: float(np.nanmax(np.abs(np.r_[x.err_h1_pct - x.err_h1_pct_base, x.err_runoff_pct - x.err_runoff_pct_base])))
              for k, x in rep.groupby("method")}
    w = pd.concat([w, b[b.method.isin(["bf", "cl_last3", "cl_all"])][["FY", "V", "E", "method", "err_h1_pct", "err_runoff_pct"]]],
                  ignore_index=True)
    tr = long[(long.method == "hs_heur")].pivot_table(index=["FY", "V"], columns="hor", values="truth_M").reset_index()
    w = w.merge(tr.rename(columns={c: f"truth_{c}_M" for c in HOR}), on=["FY", "V"], how="left").sort_values(["method", "FY", "V"])
    w.to_csv(os.path.join(out, "extra_windows.csv"), index=False)
    pw = w.pivot_table(index=["FY", "V"], columns="method", values=["err_h1_pct", "err_runoff_pct"])
    rows = []
    for k, lab in SHOWN:
        x = w[w.method == k]
        if x.empty:
            continue
        r = dict(method=k, label=lab)
        for c, nm in (("err_h1_pct", "h1"), ("err_runoff_pct", "runoff")):
            e = x[c].dropna()
            r[f"n_{nm}"] = len(e)
            r[f"mae_{nm}"] = e.abs().mean() if len(e) else np.nan
            r[f"median_abs_{nm}"] = e.abs().median() if len(e) else np.nan
            r[f"mean_{nm}"] = e.mean() if len(e) else np.nan
            r[f"max_abs_{nm}"] = e.abs().max() if len(e) else np.nan
            if k != "hs_heur" and ("err_h1_pct", k) in pw and (c, k) in pw:
                a_, b_ = pw[(c, "hs_heur")].abs(), pw[(c, k)].abs()
                ok = a_.notna() & b_.notna()
                r[f"hs_closer_{nm}"] = f"{int((a_[ok] < b_[ok]).sum())}/{int(ok.sum())}" if ok.any() else ""
        rows.append(r)
    s = pd.DataFrame(rows).fillna({"hs_closer_h1": "", "hs_closer_runoff": ""})
    s.to_csv(os.path.join(out, "extra_summary.csv"), index=False)
    f = lambda v: "   -" if pd.isna(v) else f"{v:5.1f}"  # noqa: E731
    L = ["Public replication (freclaimset2motor): history ablation, small-history GLM, open/closed-claim benchmark",
         f"24 windows (starts {list(FYS)} x V 5..10); same cells and scoring as tools/freclaim_eval.py; run-off scored to {LAST}.",
         "Aggregate RBNS reserve error, %: mean |error| over windows, median |error|, mean signed error; 'hs closer' = windows in which",
         "the horizon forest with history (heuristic rule) has the smaller |error|.", "",
         f"{'method':<44s} {'one-year':>8s} {'median':>7s} {'mean':>7s} {'hs closer':>10s}   {'run-off':>8s} {'median':>7s} {'mean':>7s} {'hs closer':>10s}"]
    for _, r in s.iterrows():
        L.append(f"{r.label:<44s} {f(r.mae_h1):>8s} {f(r.median_abs_h1):>7s} {r.mean_h1:+7.1f} {str(r.get('hs_closer_h1', '') or ''):>10s}   "
                 f"{f(r.mae_runoff):>8s} {f(r.median_abs_runoff):>7s} "
                 f"{'      -' if pd.isna(r.mean_runoff) else format(r.mean_runoff, '+7.1f')} {str(r.get('hs_closer_runoff', '') or '') if not pd.isna(r.mae_runoff) else '':>10s}")
    L += ["", "Paired: horizon forest WITHOUT history (heuristic) vs the benchmarks (windows in which it has the smaller |error|; mean |error| difference)"]
    for bm in ("pd_heur", "glm_2part", "glm_2part_hsmall", "oc_last3", "bf", "cl_last3", "cl_all"):
        for c, nm in (("err_h1_pct", "one-year"), ("err_runoff_pct", "run-off")):
            if (c, "hsnh_heur") in pw and (c, bm) in pw:
                a_, b_ = pw[(c, "hsnh_heur")].abs(), pw[(c, bm)].abs()
                ok = a_.notna() & b_.notna()
                if ok.any():
                    L.append(f"  hsnh_heur vs {bm:<17s} {nm:<9s}: {int((a_[ok] < b_[ok]).sum())}/{int(ok.sum())}, {(a_[ok] - b_[ok]).mean():+.1f} pp")
    L += ["", "Paired: horizon forest WITH history (heuristic) vs the rest: mean |error| difference (pp)"]
    for bm in PAIRS:
        for c, nm in (("err_h1_pct", "one-year"), ("err_runoff_pct", "run-off")):
            if (c, bm) in pw:
                a_, b_ = pw[(c, "hs_heur")].abs(), pw[(c, bm)].abs()
                ok = a_.notna() & b_.notna()
                if ok.any():
                    L.append(f"  hs_heur vs {bm:<17s} {nm:<9s}: {int((a_[ok] < b_[ok]).sum())}/{int(ok.sum())}, {(a_[ok] - b_[ok]).mean():+.1f} pp")
    L += ["", "Checks",
          "  reproduction of the base evaluation (max |difference| of window errors, pp): "
          + ", ".join(f"{k} {v:.2g}" for k, v in repmax.items()),
          f"  open/closed truth = forests' one-year truth: max claim-level |diff| {chk.oc_truth_maxabs_diff.max():.3g}; "
          f"cells only in forest file {int(chk.oc_cells_only_forest.sum())}, only in open/closed {int(chk.oc_cells_only_oc.sum())} "
          f"(truth {chk.oc_truth_only_oc_M.abs().sum():.3g} M); max |aggregate truth diff| "
          f"{(chk.oc_truth_forest_M - chk.oc_truth_oc_M).abs().max():.3g} M; DY match {bool(chk.oc_dev_lag_match.all())}",
          f"  share of claims open at V (prediction cells): {chk.open_share_at_V.min():.3f}-{chk.open_share_at_V.max():.3f}; "
          f"fallback claims (oc_last3) max {int(chk.oc_last3_fallback_claims.max())} per window",
          f"  negative increments in the open/closed history panels: {chk.hist_negative_y.min() / 1e6:.3f} to {chk.hist_negative_y.max() / 1e6:.3f} M per window"]
    for k in GLMS.values():
        nc = chk[f"nan_cells_{k}"]
        L.append(f"  {k}: unfitted (NaN) reserve cells {int(nc.sum())} in {int((nc > 0).sum())} windows; max truth share {chk[f'nan_truth_share_{k}'].max():.2g}")
    txt = "\n".join(L) + "\n" + NOTES
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    a = sys.argv
    opt = lambda k, d=None: a[a.index(k) + 1] if k in a else d  # noqa: E731
    if a[1] == "glm":
        fit_glm(int(a[2]), int(a[3]), os.path.abspath(opt("--fits")))
    elif a[1] == "eval":
        evaluate(a[2], os.path.abspath(opt("--fits")), int(opt("--jobs", 4)),
                 os.path.abspath(opt("--raw", os.path.join(ROOT, "data", "freclaim", "raw", "claimset.csv"))))
    elif a[1] == "summary":
        summarise(a[2], opt("--base", os.path.join(ROOT, "results/rev", "freclaim2", "freclaim_windows.csv")))
