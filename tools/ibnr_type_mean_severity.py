#!/usr/bin/env python3
"""IBNR severity: the paper's severity forest against a claim-type mean benchmark (EAJ R2 comment 4).

Question (Reviewer 2, comment 4).  Table 8: the IBNR count model over-predicts the number of IBNR claims
(981.7 vs 879) yet the reserve is under-predicted (66.7m vs 75.4m).  What does the severity forest add over
the mean paid-to-date severity by claim type?

What this script does
  1. Reproduces the paper's IBNR run by importing ibnr_model.py (unchanged): count triangle + windowed CL
     (window 5), late-reporter type mix, severity forest trained on the mature accident years (AY <= I-7 at
     I = 10, i.e. AYs 1-3; target log1p(paid to date), never claim_size), Optuna 25 trials, per-type ratio
     calibration, and M = 200 synthetic-claim draws with the seeds RANDOM_STATE + draw.  Stops (exit 2) when
     the reproduced counts or forest reserve differ from results/ibnr_reserves_by_ay.csv (I = 10 only).
  2. Benchmark: on the SAME synthetic claims (same counts, types, delays, draws), replaces each forest
     prediction by the mean paid-to-date of its claim type over the same training sample.  Pooling rule:
     a type with fewer than --n-min training claims is sparse; the sparse types are pooled together, and
     while the pool still has fewer than --n-min claims the smallest non-sparse type is added to it.
     Primary --n-min 10 (pools Lost + Remaining; Annuity, 24 training claims, keeps its own mean).
     Sensitivities: n_min = 0 (no pooling), 30 (Annuity pooled with Lost + Remaining) and "overall" (one
     mean for all types, i.e. no type information).
  3. Truth: payments of the claims reported after the valuation date inside the evaluation square
     (dev_lag <= 10), the paper's convention; the claim-level ultimate is reported alongside.
  4. Gap decomposition (exact): with N = count, p_t = type share, s_t = mean severity of type t,
       pred - true = (N_hat - N) * s_true                      [count error, at the true mean severity]
                   + N_hat * sum_t (p_hat_t - p_t) * s_t        [type-mix error, at the true type severities]
                   + N_hat * sum_t p_hat_t * (s_hat_t - s_t)     [severity error, at the predicted counts]
     with N_hat, p_hat_t and s_hat_t the Monte Carlo means (expected count per type and expected predicted
     amount per type divided by it).  For a type with no true IBNR claim s_t is undefined; its severity
     term is then set to 0 and its whole predicted amount is attributed to the mix term (flagged in the CSV).
     The decomposition is given in total and by accident year (same formula within the AY).
  5. In-sample check: mean calibrated forest prediction on the training claims, by type, against the type
     mean -- separates what the forest does in-sample from its extrapolation in the AY / delay coordinates.

Usage (worktree root; no venv in worktrees):
    python tools/ibnr_type_mean_severity.py
    ... --valuation-year 9          # back-test (claims AY <= I, IBNR = reported after CY I, paid to date = CY <= I)
    ... --n-draws 200 --n-trials 25 --n-min 10 --n-jobs 3
Outputs: results/rev/ibnr_severity/  (suffix _val<I> for I != 10)
  reproduction.csv, type_means.csv, by_ay.csv, by_type.csv, by_ay_type.csv, total.csv, decomposition.csv,
  pooling_sensitivity.csv, draws.csv, insample_by_type.csv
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

import ibnr_model as im  # noqa: E402
from sklearn.ensemble import RandomForestRegressor as _RF  # noqa: E402

DEV_SQUARE = 10  # evaluation square: development years 1..10
TYPES_ORDER = ["Material", "Bodily", "Technical", "Annuity", "Remaining", "Lost"]


def cap_jobs(n_jobs: int) -> None:
    """Cap the forests' n_jobs (Mac shared with other jobs).  Forest results do not depend on n_jobs."""

    def capped_rf(**kw):
        if kw.get("n_jobs", None) in (None, -1) or kw["n_jobs"] > n_jobs:
            kw["n_jobs"] = n_jobs
        return _RF(**kw)

    im.RandomForestRegressor = capped_rf  # ibnr_model only ever calls RandomForestRegressor(**params)


# ---------------------------------------------------------------------------- data
def load_claims(I: int):
    """Claims at valuation year I with paid to date (CY <= I) and in-square truth per claim."""
    claims = pd.read_csv(os.path.join(im.DATA_DIR, "claims_individual.csv"))
    txn = pd.read_csv(os.path.join(im.DATA_DIR, "transactions_individual.csv"),
                      usecols=["claim_no", "dev_lag", "payment_period", "payment_size"])
    claims = claims[claims["accident_year"] <= I].copy()
    claims["ibnr_flag_file"] = claims["ibnr_flag"]
    claims["ibnr_flag"] = ((claims["accident_year"] + claims["report_dy"] - 1) > I).astype(int)
    paid = txn[txn["payment_period"] <= I].groupby("claim_no")["payment_size"].sum()
    claims["paid_to_date"] = claims["claim_no"].map(paid).fillna(0.0)
    insq = txn[txn["dev_lag"] <= DEV_SQUARE].groupby("claim_no")["payment_size"].sum()
    claims["paid_in_square"] = claims["claim_no"].map(insq).fillna(0.0)
    if I == 10:
        # The paper (ibnr_model.load_claims) uses the file's flag, derived from the notification delay; two AY-10
        # claims are reported within CY 10 by the calendar rule but flagged IBNR (Table 8 footnote).  Keep it.
        n_diff = int((claims["ibnr_flag"] != claims["ibnr_flag_file"]).sum())
        print(f"  calendar-rule vs file IBNR flag: {n_diff} claims differ; using the file flag (paper)")
        claims["ibnr_flag"] = claims["ibnr_flag_file"]
        assert np.allclose(claims["paid_to_date"], claims["cum_paid_observed"], atol=1e-3), "paid to date differs"
    claims["cum_paid_observed"] = claims["paid_to_date"]  # what ibnr_model trains on
    rbns = claims[claims["ibnr_flag"] == 0].copy()
    ibnr = claims[claims["ibnr_flag"] == 1].copy()
    return claims, rbns, ibnr


# ---------------------------------------------------------------------------- benchmark
def type_mean_table(train: pd.DataFrame, n_min: int | str) -> pd.DataFrame:
    """Mean paid to date by claim type with the pooling rule; n_min='overall' gives one mean."""
    g = train.groupby("claim_type")["cum_paid_observed"].agg(n="size", mean="mean", total="sum")
    g = g.reindex([t for t in TYPES_ORDER if t in g.index] + [t for t in g.index if t not in TYPES_ORDER])
    g["group"] = g.index
    if n_min == "overall":
        g["group"] = "ALL"
    elif n_min and n_min > 0:
        sparse = list(g.index[g["n"] < n_min])
        if sparse:
            pool = set(sparse)
            rest = g.loc[~g.index.isin(pool)].sort_values("n")
            while g.loc[list(pool), "n"].sum() < n_min and len(rest):
                pool.add(rest.index[0])
                rest = rest.iloc[1:]
            g.loc[list(pool), "group"] = "POOL(" + "+".join(t for t in g.index if t in pool) + ")"
    grp = g.groupby("group").agg(group_n=("n", "sum"), group_total=("total", "sum"))
    g = g.join(grp, on="group")
    g["benchmark_severity"] = g["group_total"] / g["group_n"]
    g.index.name = "claim_type"
    return g.reset_index()


# ---------------------------------------------------------------------------- decomposition
def decompose(n_hat_t: pd.Series, a_hat_t: pd.Series, n_t: pd.Series, a_t: pd.Series) -> dict:
    """Exact count / mix / severity split of sum(a_hat_t) - sum(a_t) (see module docstring)."""
    types = sorted(set(n_hat_t.index) | set(n_t.index))
    n_hat_t, a_hat_t = n_hat_t.reindex(types, fill_value=0.0), a_hat_t.reindex(types, fill_value=0.0)
    n_t, a_t = n_t.reindex(types, fill_value=0.0), a_t.reindex(types, fill_value=0.0)
    N_hat, N = n_hat_t.sum(), n_t.sum()
    if N == 0:
        return dict(count=a_hat_t.sum(), mix=0.0, severity=0.0, no_true_types="all")
    s_true = a_t.sum() / N
    count = (N_hat - N) * s_true
    mix = sev = 0.0
    no_true = []
    for t in types:
        p_hat, p = n_hat_t[t] / N_hat if N_hat else 0.0, n_t[t] / N
        if n_t[t] > 0:
            s_t = a_t[t] / n_t[t]
            s_hat_t = a_hat_t[t] / n_hat_t[t] if n_hat_t[t] > 0 else 0.0
            mix += N_hat * (p_hat - p) * s_t
            sev += N_hat * p_hat * (s_hat_t - s_t)
        else:  # type predicted but absent from the truth: whole amount -> mix
            mix += a_hat_t[t]
            if n_hat_t[t] > 0:
                no_true.append(t)
    total = a_hat_t.sum() - a_t.sum()
    assert abs(count + mix + sev - total) < 1e-6 * max(1.0, abs(total)), (count, mix, sev, total)
    return dict(count=count, mix=mix, severity=sev, no_true_types="+".join(no_true))


# ---------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--valuation-year", type=int, default=int(os.environ.get("RESERVING_VALUATION_YEAR", 10)))
    ap.add_argument("--n-trials", type=int, default=25)
    ap.add_argument("--n-draws", type=int, default=200)
    ap.add_argument("--cl-window", type=int, default=5)
    ap.add_argument("--min-dev", type=int, default=8)
    ap.add_argument("--n-min", type=int, default=10, help="pooling threshold for the primary benchmark")
    ap.add_argument("--n-jobs", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/rev", "ibnr_severity"))
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    I = args.valuation_year
    im.MAX_ACCIDENT_YEAR = I  # ibnr_model reads the module global
    cap_jobs(args.n_jobs)
    suffix = "" if I == 10 else f"_val{I}"
    os.makedirs(args.out, exist_ok=True)
    out = lambda name: os.path.join(args.out, name.replace(".csv", f"{suffix}.csv"))  # noqa: E731
    t0 = time.time()

    claims, rbns, ibnr = load_claims(I)
    print(f"[I={I}] claims {len(claims):,}  RBNS {len(rbns):,}  IBNR {len(ibnr):,}")

    # --- 1. the paper's pipeline, via ibnr_model -------------------------------------------------------
    _, full_cum, obs_cum = im.build_count_triangle(claims)
    _, ibnr_counts, _, _, observed_counts = im.cl_frequency(obs_cum, full_cum, window=args.cl_window or None)
    type_props = im.estimate_late_reporter_mix(rbns)
    mature = rbns["accident_year"] <= I - args.min_dev + 1
    sev_train = rbns[mature].copy()
    if len(sev_train) == 0:
        raise SystemExit(f"no mature accident years at I={I} with --min-dev {args.min_dev}")
    y_train = np.log1p(sev_train["cum_paid_observed"].values)
    feat_df, feature_cols, unique_types = im.prepare_severity_features(sev_train)
    X_train = feat_df[feature_cols].values
    print(f"severity sample: {len(sev_train):,} claims, AY <= {I - args.min_dev + 1}")
    best = im.tune_severity_model(X_train, y_train, args.n_trials, quick=False)
    forest = im.train_severity_model(X_train, y_train, best)
    calib = im.compute_calibration_factors(X_train, y_train, best, claim_types=sev_train["claim_type"].values,
                                           accident_years=sev_train["accident_year"].values)
    print("calibration factors:", {k: round(v, 4) for k, v in calib.items()})

    # --- 2. benchmark tables ---------------------------------------------------------------------------
    variants = {"n_min_0": 0, f"n_min_{args.n_min}": args.n_min, "n_min_30": 30, "overall": "overall"}
    tm = {k: type_mean_table(sev_train, v) for k, v in variants.items()}
    primary = f"n_min_{args.n_min}"
    rows = []
    for k, t in tm.items():
        t = t.copy()
        t.insert(0, "variant", k)
        t["primary"] = k == primary
        rows.append(t)
    pd.concat(rows).to_csv(out("type_means.csv"), index=False)
    sev_map = {k: dict(zip(t["claim_type"], t["benchmark_severity"])) for k, t in tm.items()}

    # --- 3. same synthetic claims, both predictors -----------------------------------------------------
    long = []  # per draw x AY x type: count, forest amount, benchmark amounts
    for draw in range(args.n_draws):
        rng = np.random.RandomState(im.RANDOM_STATE + draw)
        syn = im.generate_ibnr_claims(ibnr_counts, type_props, rbns, rng, joint=False)
        if len(syn) == 0:
            continue
        syn = im.predict_ibnr_severity(forest, syn, feature_cols, unique_types, calibration_factors=calib)
        for k, m in sev_map.items():
            syn[f"bm_{k}"] = syn["claim_type"].map(m).astype(float)
        assert syn[[f"bm_{k}" for k in sev_map]].notna().all().all(), "synthetic type without a benchmark mean"
        agg = syn.groupby(["accident_year", "claim_type"]).agg(
            n=("predicted_claim_size", "size"), forest=("predicted_claim_size", "sum"),
            **{f"bm_{k}": (f"bm_{k}", "sum") for k in sev_map}).reset_index()
        agg.insert(0, "draw", draw)
        long.append(agg)
    long = pd.concat(long, ignore_index=True)
    amt_cols = ["n", "forest"] + [f"bm_{k}" for k in sev_map]

    # per-draw totals by AY (zeros where a draw has no claim of that AY) -> intervals and means
    ays = list(range(1, I + 1))
    per_draw_ay = (long.groupby(["draw", "accident_year"])[amt_cols].sum()
                   .reindex(pd.MultiIndex.from_product([range(args.n_draws), ays], names=["draw", "accident_year"]),
                            fill_value=0.0).reset_index())
    per_draw_ay.to_csv(out("draws.csv"), index=False)
    M = args.n_draws
    exp_ay_type = long.groupby(["accident_year", "claim_type"])[amt_cols].sum() / M  # expectations over draws

    # --- 4. truth --------------------------------------------------------------------------------------
    tr = ibnr.groupby(["accident_year", "claim_type"]).agg(
        true_n=("claim_no", "size"), true_in_square=("paid_in_square", "sum"),
        true_ultimate=("claim_size", "sum"))

    # --- 5. reproduction check (I = 10) ----------------------------------------------------------------
    rep = pd.DataFrame({"accident_year": ays, "pred_ibnr_claims": ibnr_counts,
                        "pred_ibnr_reserve": [per_draw_ay.loc[per_draw_ay.accident_year == a, "forest"].mean()
                                              for a in ays]})
    if I == 10:
        ref = pd.read_csv(os.path.join(ROOT, "results", "ibnr_reserves_by_ay.csv"))
        rep = rep.merge(ref[["accident_year", "pred_ibnr_claims", "pred_ibnr_reserve"]], on="accident_year",
                        suffixes=("", "_paper"))
        rep["diff_claims"] = rep["pred_ibnr_claims"] - rep["pred_ibnr_claims_paper"]
        rep["diff_reserve"] = rep["pred_ibnr_reserve"] - rep["pred_ibnr_reserve_paper"]
        rep.to_csv(out("reproduction.csv"), index=False)
        dc, dr = rep["diff_claims"].abs().max(), rep["diff_reserve"].abs().max()
        print(f"reproduction: total claims {rep.pred_ibnr_claims.sum():.2f} (paper {rep.pred_ibnr_claims_paper.sum():.2f}),"
              f" reserve {rep.pred_ibnr_reserve.sum():,.0f} (paper {rep.pred_ibnr_reserve_paper.sum():,.0f});"
              f" max |diff| claims {dc:.2e}, reserve {dr:.2f}")
        if dc > 1e-6 or dr > 1.0:
            print("REPRODUCTION FAILED", file=sys.stderr)
            sys.exit(2)
    else:
        rep.to_csv(out("reproduction.csv"), index=False)

    # --- 6. tables -------------------------------------------------------------------------------------
    full = exp_ay_type.join(tr, how="outer").fillna(0.0).reset_index()
    full = full.rename(columns={"n": "sim_n"})
    bm_cols = [f"bm_{k}" for k in sev_map]
    full.to_csv(out("by_ay_type.csv"), index=False)

    def summarise(df: pd.DataFrame, key: str | None) -> pd.DataFrame:
        g = df.groupby(key) if key else [("Total", df)]
        recs = []
        for kval, d in g:
            r = {key or "level": kval, "cl_pred_n": (ibnr_counts[int(kval) - 1] if key == "accident_year"
                                                     else (ibnr_counts.sum() if key is None else np.nan)),
                 "sim_n": d["sim_n"].sum(), "true_n": d["true_n"].sum(),
                 "forest": d["forest"].sum(), **{c: d[c].sum() for c in bm_cols},
                 "true_in_square": d["true_in_square"].sum(), "true_ultimate": d["true_ultimate"].sum()}
            for c in ["forest"] + bm_cols:
                r[f"{c}_err_pct"] = 100 * (r[c] / r["true_in_square"] - 1) if r["true_in_square"] > 0 else np.nan
                r[f"{c}_mean_sev"] = r[c] / r["sim_n"] if r["sim_n"] > 0 else np.nan
            r["true_mean_sev"] = r["true_in_square"] / r["true_n"] if r["true_n"] > 0 else np.nan
            recs.append(r)
        return pd.DataFrame(recs)

    by_ay = summarise(full, "accident_year")
    by_ay = by_ay[(by_ay.sim_n > 0) | (by_ay.true_n > 0)]
    by_type = summarise(full, "claim_type")
    by_type["claim_type"] = pd.Categorical(by_type["claim_type"], [t for t in TYPES_ORDER if t in set(by_type.claim_type)])
    by_type = by_type.sort_values("claim_type")
    # per-type contributions to the total mix and severity terms of decompose() (they sum to the Total row)
    N_hat_tot, N_tot = by_type["sim_n"].sum(), by_type["true_n"].sum()
    s_true_tot = by_type["true_in_square"].sum() / N_tot
    for c in ["forest"] + bm_cols:
        has = by_type["true_n"] > 0
        s_t = by_type["true_in_square"] / by_type["true_n"].where(has)
        p_hat, p = by_type["sim_n"] / N_hat_tot, by_type["true_n"] / N_tot
        by_type[f"{c}_mix_term"] = np.where(has, N_hat_tot * (p_hat - p) * s_t, by_type[c])
        by_type[f"{c}_severity_term"] = np.where(has, by_type["sim_n"] * (by_type[f"{c}_mean_sev"] - s_t), 0.0)
    by_type["count_term_share"] = (N_hat_tot - N_tot) * s_true_tot * by_type["true_in_square"] / by_type["true_in_square"].sum()
    total = summarise(full, None)
    by_ay.to_csv(out("by_ay.csv"), index=False)
    by_type.to_csv(out("by_type.csv"), index=False)
    total.to_csv(out("total.csv"), index=False)

    # pooling sensitivity: totals per variant
    sens = []
    for k in sev_map:
        c = f"bm_{k}"
        sens.append({"variant": k, "primary": k == primary, "pred_total": full[c].sum(),
                     "true_in_square": full["true_in_square"].sum(),
                     "err_pct": 100 * (full[c].sum() / full["true_in_square"].sum() - 1),
                     "annuity_severity": sev_map[k].get("Annuity", np.nan)})
    sens.append({"variant": "forest", "primary": False, "pred_total": full["forest"].sum(),
                 "true_in_square": full["true_in_square"].sum(),
                 "err_pct": 100 * (full["forest"].sum() / full["true_in_square"].sum() - 1)})
    pd.DataFrame(sens).to_csv(out("pooling_sensitivity.csv"), index=False)

    # decomposition: total and per AY, for the forest and every benchmark variant
    dec = []
    for level, d in [("Total", full)] + [(f"AY{a}", full[full.accident_year == a]) for a in ays]:
        if d["sim_n"].sum() == 0 and d["true_n"].sum() == 0:
            continue
        nh = d.groupby("claim_type")["sim_n"].sum()
        nt = d.groupby("claim_type")["true_n"].sum()
        at = d.groupby("claim_type")["true_in_square"].sum()
        for c in ["forest"] + bm_cols:
            ah = d.groupby("claim_type")[c].sum()
            r = decompose(nh, ah, nt, at)
            dec.append({"level": level, "method": c, "pred": ah.sum(), "true_in_square": at.sum(),
                        "gap": ah.sum() - at.sum(), "count_error": r["count"], "mix_error": r["mix"],
                        "severity_error": r["severity"], "types_without_true_claims": r["no_true_types"],
                        "sim_n": nh.sum(), "true_n": nt.sum()})
    pd.DataFrame(dec).to_csv(out("decomposition.csv"), index=False)

    # --- 7. in-sample: calibrated forest on its training claims vs type mean -------------------------
    ins = sev_train[["accident_year", "notidel", "claim_type", "cum_paid_observed"]].copy()
    ins = im.predict_ibnr_severity(forest, ins, feature_cols, unique_types, calibration_factors=calib)
    ins_t = ins.groupby("claim_type").agg(n=("claim_type", "size"), paid_mean=("cum_paid_observed", "mean"),
                                          forest_mean=("predicted_claim_size", "mean")).reset_index()
    ins_t["benchmark_primary"] = ins_t["claim_type"].map(sev_map[primary])
    ins_t["forest_over_paid"] = ins_t["forest_mean"] / ins_t["paid_mean"]
    syn_mean = (full.groupby("claim_type")[["sim_n", "forest"]].sum())
    ins_t["ibnr_forest_mean_sev"] = ins_t["claim_type"].map(syn_mean["forest"] / syn_mean["sim_n"])
    ins_t["ibnr_forest_over_benchmark"] = ins_t["ibnr_forest_mean_sev"] / ins_t["benchmark_primary"]
    ins_t.to_csv(out("insample_by_type.csv"), index=False)

    # --- 8. evaluation-only diagnostic (uses hindsight; NOT available at the valuation date) -----------
    # mean in-square severity by accident year and type over all claims (RBNS + IBNR), and of the RBNS claims
    # of the training AYs by reporting delay (report_dy 1 vs >= 2): is the severity gap an AY trend or a delay effect?
    tr_ay = claims.groupby(["claim_type", "accident_year"]).agg(
        n=("claim_no", "size"), n_ibnr=("ibnr_flag", "sum"), mean_in_square=("paid_in_square", "mean")).reset_index()
    tr_ay.to_csv(out("severity_trend_by_ay_type_EVALONLY.csv"), index=False)
    dl = sev_train.assign(late=(sev_train["report_dy"] >= 2).astype(int)).groupby(["claim_type", "late"]).agg(
        n=("claim_no", "size"), mean_paid_to_date=("cum_paid_observed", "mean")).reset_index()
    dl.to_csv(out("training_severity_by_delay.csv"), index=False)

    # --- print summary ---------------------------------------------------------------------------------
    pd.set_option("display.width", 200)
    f = lambda x: f"{x / 1e6:,.2f}"  # noqa: E731
    T = total.iloc[0]
    print(f"\nTOTAL  CL count {T.cl_pred_n:.1f} | sim {T.sim_n:.1f} | true {int(T.true_n)}")
    print(f"       forest {f(T.forest)}  benchmark({primary}) {f(T[f'bm_{primary}'])}  "
          f"truth {f(T.true_in_square)} (ultimate {f(T.true_ultimate)})")
    print(pd.DataFrame(dec).query("level=='Total'")[["method", "pred", "gap", "count_error", "mix_error",
                                                     "severity_error"]].to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s; outputs in {args.out}")


if __name__ == "__main__":
    main()
