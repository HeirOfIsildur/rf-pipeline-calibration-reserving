#!/usr/bin/env python3
"""EAJ revision, task T2.3: two descriptive analyses (R1.7 ten-year truncation; R2.2 calibration by DY).

Part A  (Reviewer 1, comment 7) -- payments beyond development year 10.
    The transactions file holds every payment up to calendar year 20 (AY a is followed to DY 21 - a), although
    the paper's square stops at DY 10.  For each accident year and claim type: paid in DY 1-10, paid after DY 10
    (all observed tail DYs, and the common window DY 11 only), the tail as a share of the DY 1-10 payments and of
    the eventual size, and the number / share of claims still paying after DY 10.  Pooled tables use the AYs
    whose tail window is at least DY 11-16 (AY 1-5) so that types are compared on the same window.
    The Sec 5.2 statement (paid to date = 99.1/96.0/93.1% of eventual size for AY 1-3) is reproduced with its
    own definition (reported claims at valuation year I, paid by calendar year I over claim_size) and split into
    the part that lies inside the 10x10 square and the part beyond DY 10.

Part B  (Reviewer 2, comment 2) -- calibration of the leading configuration by development year, for one
    reproducible fit whose cross-fitted calibration record was dumped (RESERVING_DUMP_CALIB_RECORD=1).
    Per DY: calibration cells, positive cells, sum y, sum of out-of-fold predictions, raw cross-fitted ratio, the
    three fold ratios, s^2, heuristic Z, heuristic (global, clipped) factor, Buhlmann-Straub Z / factor toward 1
    (delta-method variance), and on the lower triangle the truth and the predictions of the arms none / heuristic
    (per-type, as deployed) / unshrunk per-DY / BS per-DY.  Per DY x type: the heuristic per-type factors that the
    paper actually applies.  All statistics are recomputed from the record with src/corrections.py and checked
    against the calibration table the pipeline wrote in the same run.

Usage
    python tools/rev_descriptives.py --part A [--valuation-year 10]
    python tools/rev_descriptives.py --part B --run-dir <run dir with partial/calibration_record__...csv> \
        [--tag keep0] [--valuation-year 10] [--compare NAME=path/to/calibration__<cfg>.csv ...]
    python tools/rev_descriptives.py --part all ...       (both)
Outputs go to results/rev/descriptives/ (suffix _vy<I> when I != 10).  Data: cfg.DATA_DIR only.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import src.config as cfg  # noqa: E402
from src import corrections as C  # noqa: E402

OUT = os.path.join(ROOT, "results/rev", "descriptives")
FLAG = "random_forest__per_dy__log1p__two_stage"
TYPES = ["Material", "Technical", "Bodily", "Annuity", "Remaining", "Lost"]
MAIN_CHECKOUT = os.environ.get("RESERVING_MAIN_CHECKOUT", ROOT)
DEFAULT_RUN = os.path.join(MAIN_CHECKOUT, "analysis_h152", "runs", "vy10_pd_log1p_ts_keep0")


def _sfx(I):
    return "" if I == 10 else f"_vy{I}"


def load():
    c = pd.read_csv(os.path.join(cfg.DATA_DIR, "claims_individual.csv"))
    t = pd.read_csv(os.path.join(cfg.DATA_DIR, "transactions_individual.csv"))
    t = t.merge(c[["claim_no", "claim_type", "report_dy"]], on="claim_no", how="left")
    assert t.claim_type.notna().all()
    return c, t


# ---------------------------------------------------------------------------------------------------------------
# Part A
# ---------------------------------------------------------------------------------------------------------------
def tail_rows(t, c, keys):
    """Aggregate tail statistics over the groups `keys` of the transactions/claims."""
    t = t.copy()
    t["in10"] = np.where(t.dev_lag <= 10, t.payment_size, 0.0)
    t["tail"] = np.where(t.dev_lag > 10, t.payment_size, 0.0)
    t["dy11"] = np.where(t.dev_lag == 11, t.payment_size, 0.0)
    g = t.groupby(keys).agg(paid_dy1_10=("in10", "sum"), paid_after_dy10=("tail", "sum"), paid_dy11=("dy11", "sum"),
                            max_dy_paid=("dev_lag", "max"))
    per_claim = t.groupby(keys + ["claim_no"]).agg(pay10=("in10", "sum"), late=("tail", "sum"),
                                                     n_late=("dev_lag", lambda s: int((s > 10).sum())))
    per_claim["paying_after10"] = per_claim.n_late > 0
    pc = per_claim.groupby(keys).agg(claims_with_payment=("pay10", "size"),
                                     claims_paying_after_dy10=("paying_after10", "sum"))
    nc = c.groupby(keys).size().rename("claims")
    out = g.join(pc).join(nc).reset_index()
    out["eventual"] = out.paid_dy1_10 + out.paid_after_dy10
    out["tail_over_dy1_10"] = out.paid_after_dy10 / out.paid_dy1_10
    out["tail_over_eventual"] = out.paid_after_dy10 / out.eventual
    out["dy11_over_dy1_10"] = out.paid_dy11 / out.paid_dy1_10
    out["share_claims_paying_after_dy10"] = out.claims_paying_after_dy10 / out.claims
    out["share_paying_claims_paying_after_dy10"] = out.claims_paying_after_dy10 / out.claims_with_payment
    for col in ("paid_dy1_10", "paid_after_dy10", "paid_dy11", "eventual"):
        out[col + "_M"] = out.pop(col) / 1e6
    return out


def part_a(I):
    c, t = load()
    max_cy = int(t.payment_period.max())
    print(f"[A] transactions to calendar year {max_cy}; max DY {int(t.dev_lag.max())}; claims {len(c):,}")
    c_all = c.assign(claim_type_all="All")
    t_all = t.assign(claim_type_all="All")

    # 1. by AY x type (and AY x All)
    by_ay_type = pd.concat([tail_rows(t, c, ["accident_year", "claim_type"]),
                            tail_rows(t_all, c_all, ["accident_year", "claim_type_all"]).rename(
                                columns={"claim_type_all": "claim_type"})], ignore_index=True)
    by_ay_type["last_observed_dy"] = max_cy - by_ay_type.accident_year + 1
    by_ay_type = by_ay_type.sort_values(["accident_year", "claim_type"]).reset_index(drop=True)

    # 2. pooled by type over AY 1-5 (tail window at least DY 11-16) and over all AYs
    pooled = []
    for label, ays in (("AY1-5 (window >= DY11-16)", range(1, 6)), ("AY1-10 (window DY11..21-AY)", range(1, 11)),
                       ("AY1 (DY11-20, full runoff)", [1])):
        tt, cc = t[t.accident_year.isin(ays)], c[c.accident_year.isin(ays)]
        p = pd.concat([tail_rows(tt, cc, ["claim_type"]),
                       tail_rows(tt.assign(claim_type="All"), cc.assign(claim_type="All"), ["claim_type"])])
        p.insert(0, "pool", label)
        pooled.append(p)
    pooled = pd.concat(pooled, ignore_index=True)

    # 3. tail payments by development year (11..20) and type, all AYs
    tl = t[t.dev_lag > 10].groupby(["dev_lag", "claim_type"]).payment_size.sum().unstack(fill_value=0.0) / 1e6
    tl["All"] = tl.sum(axis=1)
    tl["n_accident_years_observed"] = [int(((max_cy - np.arange(1, 11) + 1) >= d).sum()) for d in tl.index]
    tl = tl.reset_index()

    # 4. Sec 5.2 check: paid to date / eventual for AY 1-3, three definitions
    chk = []
    for a in range(1, 11):
        rep = c[(c.accident_year == a) & ((c.accident_year + c.report_dy - 1) <= I)]
        ta = t[(t.accident_year == a) & t.claim_no.isin(rep.claim_no)]
        paid_by_I = ta.loc[ta.payment_period <= I, "payment_size"].sum()
        dy10 = ta.loc[ta.dev_lag <= 10, "payment_size"].sum()
        ev = rep.claim_size.sum()
        chk.append(dict(accident_year=a, reported_claims=len(rep), dy_observed_at_I=I - a + 1,
                        paper_q_cum_paid_observed_over_claim_size=rep.cum_paid_observed.sum() / ev if I == 10 else np.nan,
                        q_paid_by_cy_I_over_eventual=paid_by_I / ev, q_paid_by_cy_I_over_dy1_10=paid_by_I / dy10,
                        q_dy1_10_over_eventual=dy10 / ev,
                        gap_inside_square_pct=100 * (dy10 - paid_by_I) / ev, gap_beyond_dy10_pct=100 * (ev - dy10) / ev,
                        eventual_M=ev / 1e6))
    chk = pd.DataFrame(chk)

    # 5. the tail in reserve terms: claims reported by calendar year I (the RBNS set), payments after I
    #    inside the square (DY <= 10, the paper's RBNS truth) vs beyond DY 10 (observed up to CY max_cy)
    rep_ids = c.loc[(c.accident_year <= I) & ((c.accident_year + c.report_dy - 1) <= I), "claim_no"]
    tr = t[t.claim_no.isin(rep_ids) & (t.payment_period > I)]
    rv = []
    for typ, g in list(tr.groupby("claim_type")) + [("All", tr)]:
        ins = g.loc[g.dev_lag <= 10, "payment_size"].sum()
        beyond = g.loc[g.dev_lag > 10, "payment_size"].sum()
        rv.append(dict(claim_type=typ, rbns_truth_dy_le10_M=ins / 1e6, paid_beyond_dy10_M=beyond / 1e6,
                       beyond_over_rbns_truth=beyond / ins if ins > 0 else np.nan,
                       share_of_type_in_beyond=np.nan))
    rv = pd.DataFrame(rv)
    tot_beyond = rv.loc[rv.claim_type == "All", "paid_beyond_dy10_M"].iloc[0]
    rv["share_of_type_in_beyond"] = rv.paid_beyond_dy10_M / tot_beyond

    s = _sfx(I)
    os.makedirs(OUT, exist_ok=True)
    rv.to_csv(os.path.join(OUT, f"a_tail_vs_rbns_reserve{s}.csv"), index=False)
    print(rv.to_string(index=False, float_format="%.4f"))
    by_ay_type.to_csv(os.path.join(OUT, f"a_tail_by_ay_type{s}.csv"), index=False)
    pooled.to_csv(os.path.join(OUT, f"a_tail_by_type_pooled{s}.csv"), index=False)
    tl.to_csv(os.path.join(OUT, f"a_tail_by_dy_type{s}.csv"), index=False)
    chk.to_csv(os.path.join(OUT, f"a_paid_to_date_check{s}.csv"), index=False)

    pd.set_option("display.width", 220)
    cols = ["pool", "claim_type", "claims", "paid_dy1_10_M", "paid_after_dy10_M", "tail_over_dy1_10",
            "claims_paying_after_dy10", "share_claims_paying_after_dy10"]
    print(pooled[cols].to_string(index=False, float_format="%.4f"))
    print(chk.head(4).to_string(index=False, float_format="%.4f"))


# ---------------------------------------------------------------------------------------------------------------
# Part B
# ---------------------------------------------------------------------------------------------------------------
def part_b(run_dir, tag, I, compare):
    c, _ = load()
    ct = c.set_index("claim_no")["claim_type"]
    pdir = os.path.join(run_dir, "partial")
    rec = pd.read_csv(os.path.join(pdir, f"calibration_record__{FLAG}.csv"))
    rec["claim_type"] = rec.claim_id.map(ct)
    pred = pd.read_csv(os.path.join(pdir, f"predictions__{FLAG}.csv"))
    pred["claim_type"] = pred.claim_no.map(ct)
    tab = pd.read_csv(os.path.join(pdir, f"calibration__{FLAG}.csv"))
    tab = tab[tab.level == "dy"].copy()
    tab["group"] = tab.group.astype(int)

    records, rows, trows = {}, [], []
    for dy, g in rec.groupby("dev_lag"):
        r = {"y": g.y.values.astype(float), "oos_pred": g.oos_pred.values.astype(float),
             "fold_id": g.fold_id.values.astype(int), "claim_type": g.claim_type.values,
             "claim_id": g.claim_id.values}
        records[int(dy)] = r
        fr = C.fold_ratios(r["y"], r["oos_pred"], r["fold_id"])
        s2 = C.between_fold_variance(fr) if len(fr) > 1 else 0.0
        n_eff = int((r["y"] > 0).sum())
        Z = C.heuristic_Z(n_eff, s2)
        raw = C.ratio(r["y"], r["oos_pred"])
        fac = C.paper_factors(r)
        rows.append(dict(dev_lag=int(dy), n_cells=len(g), n_positive=n_eff, n_claims=g.claim_id.nunique(),
                         n_accident_years=g.accident_year.nunique(), sum_y_M=r["y"].sum() / 1e6,
                         sum_oos_pred_M=r["oos_pred"].sum() / 1e6, raw_ratio=raw,
                         fold1=fr[0] if len(fr) > 0 else np.nan, fold2=fr[1] if len(fr) > 1 else np.nan,
                         fold3=fr[2] if len(fr) > 2 else np.nan, K=len(fr), s2=s2,
                         n_eff_s2=n_eff * s2, Z_heur=Z, factor_heur_global=fac[C.GLOBAL_CALIB_KEY],
                         heur_clipped=not bool(np.isclose(1 + Z * (raw - 1), fac[C.GLOBAL_CALIB_KEY])),
                         meets_10_positive_rule=n_eff >= cfg.CALIB_MIN_GROUP_POS))
        for tname in TYPES:
            m = r["claim_type"] == tname
            if not m.any():
                continue
            rr = C.ratio(r["y"][m], r["oos_pred"][m])
            trows.append(dict(dev_lag=int(dy), claim_type=tname, n_cells=int(m.sum()),
                              n_positive=int((r["y"][m] > 0).sum()), raw_ratio=rr, Z_heur=Z,
                              factor_applied=fac.get(tname, fac[C.GLOBAL_CALIB_KEY]),
                              rule=("global fallback (<10 rows)" if m.sum() < cfg.CALIB_MIN_GROUP_N else
                                    "clipped" if (np.isfinite(rr) and fac[tname] in C.CALIB_CLIP) else
                                    "ratio 1 (no prediction)" if not np.isfinite(rr) else "")))
    by_dy = pd.DataFrame(rows)

    # Buhlmann-Straub toward 1 across the DY groups, as the pipeline computes it (combine_global_rows -> credibility)
    cred = C.credibility_table(C.combine_global_rows(records))
    cred = cred[cred.group != C.GLOBAL_CALIB_KEY].rename(columns={"group": "dev_lag"})
    cred["dev_lag"] = cred.dev_lag.astype(int)
    by_dy = by_dy.merge(cred[["dev_lag", "v_cv", "Z_bs1", "a_bs1", "factor_cv_bs1"]], on="dev_lag", how="left")
    by_dy["factor_unshrunk"] = by_dy.raw_ratio
    # DYs below the 10-positive rule get no per-DY factor in the arms (factor 1)
    by_dy["factor_unshrunk_applied"] = np.where(by_dy.meets_10_positive_rule, by_dy.raw_ratio, 1.0)
    by_dy["factor_bs1_applied"] = np.where(by_dy.meets_10_positive_rule, by_dy.factor_cv_bs1, 1.0)

    # check against the table written by the pipeline in the same run
    m = by_dy.merge(tab, left_on="dev_lag", right_on="group", suffixes=("", "_run"))
    chk = {"raw_ratio": np.nanmax(np.abs(m.raw_ratio - m.alpha_cv)),
           "Z_heur": np.nanmax(np.abs(m.Z_heur - m.Z_heur_run)),
           "Z_bs1": np.nanmax(np.abs(m.Z_bs1 - m.Z_bs1_run)),
           "factor_cv_bs1": np.nanmax(np.abs(m.factor_cv_bs1 - m.factor_cv_bs1_run)),
           "n_eff": np.nanmax(np.abs(m.n_positive - m.n_eff)), "dys_in_run_table": sorted(tab.group.tolist())}
    print(f"[B] recomputed vs run table (max abs diff): {chk}")

    # lower triangle by DY: truth and arm predictions (sum over notna only, unfitted share reported)
    pred["h"] = pred.accident_year + pred.dev_lag - 1 - I
    arms = {"none": "pred__none", "heuristic": "pred__paper", "unshrunk_dy": "pred__cv_dy", "bs1_dy": "pred__cv_dy_bs1"}
    lt = []
    for dy, g in pred.groupby("dev_lag"):
        ok = g.pred__none.notna()
        d = dict(dev_lag=int(dy), n_test_cells=len(g), n_test_positive=int((g.true_incremental_payment > 0).sum()),
                 unfitted_share_of_truth=g.loc[~ok, "true_incremental_payment"].sum() / g.true_incremental_payment.sum()
                 if g.true_incremental_payment.sum() > 0 else np.nan,
                 truth_M=g.true_incremental_payment.sum() / 1e6,
                 truth_h1_M=g.loc[g.h == 1, "true_incremental_payment"].sum() / 1e6)
        for a, col in arms.items():
            d[f"pred_{a}_M"] = g.loc[ok, col].sum() / 1e6
            d[f"err_{a}_M"] = d[f"pred_{a}_M"] - g.loc[ok, "true_incremental_payment"].sum() / 1e6
            d[f"pred_{a}_h1_M"] = g.loc[ok & (g.h == 1), col].sum() / 1e6
        d["realised_ratio_truth_over_none"] = (g.loc[ok, "true_incremental_payment"].sum() / g.loc[ok, "pred__none"].sum()
                                               if g.loc[ok, "pred__none"].sum() > 0 else np.nan)
        lt.append(d)
    lt = pd.DataFrame(lt)
    tot = {k: lt[k].sum() for k in lt.columns if k.endswith("_M")}
    tot.update(dev_lag="total", n_test_cells=lt.n_test_cells.sum(), n_test_positive=lt.n_test_positive.sum())
    lt = pd.concat([lt, pd.DataFrame([tot])], ignore_index=True)
    for a in arms:
        lt[f"err_{a}_pct"] = 100 * lt[f"err_{a}_M"] / lt.truth_M
        lt[f"err_{a}_h1_pct"] = 100 * (lt[f"pred_{a}_h1_M"] / lt.truth_h1_M - 1)

    s = f"_{tag}{_sfx(I)}"
    os.makedirs(OUT, exist_ok=True)
    by_dy.to_csv(os.path.join(OUT, f"b_calibration_by_dy{s}.csv"), index=False)
    pd.DataFrame(trows).to_csv(os.path.join(OUT, f"b_calibration_by_dy_type{s}.csv"), index=False)
    lt.to_csv(os.path.join(OUT, f"b_lower_triangle_by_dy{s}.csv"), index=False)
    pd.set_option("display.width", 250)
    print(by_dy[["dev_lag", "n_cells", "n_positive", "raw_ratio", "s2", "Z_heur", "factor_heur_global", "Z_bs1",
                 "factor_cv_bs1"]].to_string(index=False, float_format="%.3f"))
    print(lt[["dev_lag", "truth_M"] + [f"err_{a}_pct" for a in arms]].to_string(index=False, float_format="%.1f"))

    if compare:
        comp = by_dy[["dev_lag", "raw_ratio", "Z_heur", "factor_heur_global"]].rename(
            columns=lambda x: x if x == "dev_lag" else f"{x}__{tag}")
        for spec in compare:
            name, path = spec.split("=", 1)
            o = pd.read_csv(path)
            o = o[o.level == "dy"][["group", "n", "n_eff", "alpha_cv", "Z_heur", "factor_cv_heur"]].copy()
            o["group"] = o.group.astype(int)
            o.columns = ["dev_lag"] + [f"{x}__{name}" for x in ("n", "n_eff", "raw_ratio", "Z_heur", "factor_heur_global")]
            comp = comp.merge(o, on="dev_lag", how="outer")
        comp.sort_values("dev_lag").to_csv(os.path.join(OUT, f"b_ratio_stability_across_runs{_sfx(I)}.csv"), index=False)
        print(comp.sort_values("dev_lag").to_string(index=False, float_format="%.3f"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["A", "B", "all"], default="all")
    ap.add_argument("--valuation-year", type=int, default=int(os.environ.get("RESERVING_VALUATION_YEAR", 10)))
    ap.add_argument("--run-dir", default=DEFAULT_RUN)
    ap.add_argument("--tag", default="keep0")
    ap.add_argument("--compare", nargs="*", default=[])
    a = ap.parse_args()
    if a.part in ("A", "all"):
        part_a(a.valuation_year)
    if a.part in ("B", "all"):
        part_b(a.run_dir, a.tag, a.valuation_year, a.compare)


if __name__ == "__main__":
    main()
