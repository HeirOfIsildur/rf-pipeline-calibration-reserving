"""Calibration under accident-year drift (EAJ revision, T5.1): offline prototype.

The cross-fitted calibration record is grouped by accident year (GroupKFold), so the out-of-fold prediction of
accident year a comes from forests that never saw a.  The per-accident-year ratios

    r_{k,a} = sum_i Y_{i,k} / sum_i Yhat^(-)_{i,k}      (claims i of accident year a, development year k)

therefore measure how the pipeline misses an accident year it was not trained on, which is exactly the situation
of the prediction cells.  The pooled ratio of the paper weights all accident years alike; if r_{k,a} drifts with a,
the newest accident years (the ones next to the prediction cells) carry the relevant information.  This script
recomputes the factors from the dumped record (RESERVING_DUMP_CALIB_RECORD=1) under several rules and applies them
to the uncalibrated predictions (pred__none) of the same run:

  all        pooled ratio over all accident years (= the paper's unshrunk per-DY ratio; sanity check vs pred__cv_dy)
  last<m>    pooled ratio over the m most recent accident years of the record
  ew<lam>    exponentially weighted pooled ratio, weight lam^(a_max - a)
  trend      weighted log-linear trend of r_{k,a} in a, extrapolated ONE accident year ahead (clipped)
Each rule is computed per development year ("dy") and per development year x claim type ("type", with fallback to
the dy-level factor of the same rule when the type has < MIN_POS positive record cells in the window).
All factors are clipped to [0.5, 5] as in the paper.

Usage: python tools/trend_calibration.py --root <dir with val*/> --out <dir> [--config NAME]
Outputs: <out>/trend_arms.csv (V x rule x level x population: h=1 and total error), <out>/trend_factors.csv,
         <out>/ratios_by_ay.csv (the per-accident-year ratios, the diagnostic table).
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

CLIP = (0.5, 5.0)
MIN_POS = 10
LEAD = "random_forest__per_dy__log1p__two_stage"


def pooled(g, w=None):
    w = np.ones(len(g)) if w is None else w
    den = (g.sp * w).sum()
    return (g.sy * w).sum() / den if den > 0 else np.nan


KF_Q = {"kf": 0.0, "kf0.1": 0.1, "kf0.2": 0.2, "kf0.3": 0.3, "kf0.5": 0.5}


def add_var(rec, keys):
    """Per-accident-year sums and the variance of the per-AY ratio under the pooled ratio of the group
    (delta method; one cell per claim within a development year, so cells are independent)."""
    grp = rec.groupby(keys)
    rbar = grp.y.transform("sum") / grp.oos_pred.transform("sum")
    d = rec.assign(e2=(rec.y - rbar * rec.oos_pred) ** 2)
    g = d.groupby(keys + ["a"]).agg(sy=("y", "sum"), sp=("oos_pred", "sum"), npos=("pos", "sum"), se2=("e2", "sum")).reset_index()
    g["v"] = g.se2 / g.sp ** 2
    return g


def kalman(g, q):
    """Evolutionary credibility (local-level model) of the per-AY ratios r_a = sy/sp with known observation
    variances v_a: theta_a = theta_{a-1} (1 + eps_a), sd(eps) = q.  q = 0 gives the precision-weighted pooled ratio,
    q -> infinity the ratio of the newest accident year.  Returns (one-step-ahead level for a_max + 1, its
    variance, Gaussian prediction-error log-likelihood)."""
    g = g[(g.sp > 0) & np.isfinite(g.v) & (g.v > 0)]
    if g.empty:
        return np.nan, np.nan, 0.0
    r = (g.sy / g.sp).values; v = g.v.values
    th, P, ll = r[0], v[0], 0.0
    for t in range(1, len(r)):
        Pp = P + (q * th) ** 2
        F = Pp + v[t]
        ll += -0.5 * (np.log(2 * np.pi * F) + (r[t] - th) ** 2 / F)
        K = Pp / F
        th, P = th + K * (r[t] - th), (1 - K) * Pp
    return th, P + (q * th) ** 2, ll


def fit_q(groups, grid=np.round(np.arange(0, 1.01, 0.05), 2)):
    """Common relative drift q by maximum prediction-error likelihood over the development-year groups."""
    best, bq = -np.inf, 0.0
    for q in grid:
        ll = sum(kalman(g, q)[2] for g in groups)
        if ll > best:
            best, bq = ll, float(q)
    return bq


def rule_factor(g, rule):
    """g: per-AY sums (a, sy, sp, npos) of one group, sorted by a.  Returns (factor, positives used)."""
    if g.empty or g.sp.sum() <= 0:
        return np.nan, 0
    amax = g.a.max()
    if rule == "all":
        return pooled(g), int(g.npos.sum())
    if rule.startswith("last"):
        m = int(rule[4:])
        w = g[g.a > amax - m]
        return pooled(w), int(w.npos.sum())
    if rule.startswith("ew"):
        lam = float(rule[2:])
        return pooled(g, lam ** (amax - g.a.values)), int(g.npos.sum())
    if rule.startswith("kf"):
        q = KF_Q[rule]
        th, P, _ = kalman(g, q)
        return th, int(g.npos.sum())
    if rule == "trend":
        ok = g[(g.sy > 0) & (g.sp > 0)]
        if len(ok) < 3:
            return pooled(g), int(g.npos.sum())
        x = ok.a.values.astype(float)
        y = np.log(ok.sy.values / ok.sp.values)
        w = ok.npos.values.astype(float)
        xb = np.average(x, weights=w)
        yb = np.average(y, weights=w)
        sxx = np.sum(w * (x - xb) ** 2)
        b = np.sum(w * (x - xb) * (y - yb)) / sxx if sxx > 0 else 0.0
        b = float(np.clip(b, -0.25, 0.25))                 # at most ~28 % per accident year
        # level: pooled ratio re-centred to the weighted mean AY, then moved to a_max + 1
        base = pooled(g)
        return base * np.exp(b * (amax + 1 - xb)), int(g.npos.sum())
    raise ValueError(rule)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=LEAD)
    ap.add_argument("--data", default="data/converted/claims_individual.csv")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cl = pd.read_csv(args.data)[["claim_no", "accident_year", "claim_type"]]
    ay = cl.set_index("claim_no").accident_year
    ty = cl.set_index("claim_no").claim_type
    rules = ["all", "last1", "last2", "last3", "ew0.5", "ew0.7", "trend", "kf", "kf0.1", "kf0.2", "kf0.3", "kf0.5"]
    arms, facs, rat, qs = [], [], [], []
    for vdir in sorted(glob.glob(os.path.join(args.root, "val*"))):
        V = int(re.search(r"val(\d+)", vdir).group(1))
        rp = os.path.join(vdir, "partial", f"calibration_record__{args.config}.csv")
        pp = os.path.join(vdir, f"predictions__{args.config}.csv")
        if not (os.path.exists(rp) and os.path.exists(pp)):
            print("missing", V); continue
        rec = pd.read_csv(rp)
        rec = rec[rec.fold_id >= 0]
        rec["a"] = rec.claim_id.map(ay); rec["type"] = rec.claim_id.map(ty)
        rec["pos"] = (rec.y > 0).astype(int)
        gdy = add_var(rec, ["dev_lag"])
        gty = add_var(rec, ["dev_lag", "type"])
        q_hat = fit_q([g.sort_values("a") for _, g in gdy.groupby("dev_lag") if g.npos.sum() >= MIN_POS])
        q_type = {}
        for t, gt in gty.groupby("type"):
            grp = [g.sort_values("a") for _, g in gt.groupby("dev_lag") if g.npos.sum() >= MIN_POS]
            if grp:
                q_type[t] = fit_q(grp)
        qs.append(dict(V=V, q_hat=q_hat, **{f"q_{t}": q for t, q in q_type.items()}))
        KF_Q["kf"] = q_hat
        rat.append(gdy.assign(V=V, type="__all__")); rat.append(gty.assign(V=V))
        pred = pd.read_csv(pp, usecols=["claim_no", "accident_year", "dev_lag", "true_incremental_payment",
                                        "pred__none", "pred__paper", "pred__cv_dy", "pred__cv_dy_bs1"])
        pred["h"] = pred.accident_year + pred.dev_lag - 1 - V
        pred = pred[(pred.h >= 1) & pred.pred__none.notna()].copy()
        pred["type"] = pred.claim_no.map(ty)
        cols = {"none": pred.pred__none.values, "paper": pred.pred__paper.values,
                "cv_dy": pred.pred__cv_dy.values, "cv_dy_bs1": pred.pred__cv_dy_bs1.values}
        for rule in rules:
            fdy = {}
            for k, g in gdy.groupby("dev_lag"):
                f, n = rule_factor(g.sort_values("a"), rule)
                fdy[k] = float(np.clip(f, *CLIP)) if np.isfinite(f) and n >= MIN_POS else np.nan
            # dy-level fallback chain: rule -> pooled all-AY -> 1
            fall = {k: rule_factor(g.sort_values("a"), "all")[0] for k, g in gdy.groupby("dev_lag")}
            f_dy = {k: (fdy[k] if np.isfinite(fdy.get(k, np.nan)) else
                        (float(np.clip(fall[k], *CLIP)) if np.isfinite(fall.get(k, np.nan)) else 1.0)) for k in fall}
            fty = {}
            for (k, t), g in gty.groupby(["dev_lag", "type"]):
                if rule == "kf":
                    KF_Q["kf"] = q_type.get(t, q_hat)      # type-specific drift, estimated on the type's own ratios
                f, n = rule_factor(g.sort_values("a"), rule)
                fty[(k, t)] = float(np.clip(f, *CLIP)) if np.isfinite(f) and n >= MIN_POS else f_dy.get(k, 1.0)
            KF_Q["kf"] = q_hat
            v_dy = pred.dev_lag.map(f_dy).fillna(1.0).values
            v_ty = np.array([fty.get((k, t), f_dy.get(k, 1.0)) for k, t in zip(pred.dev_lag.values, pred.type.values)])
            cols[f"{rule}@dy"] = pred.pred__none.values * v_dy
            cols[f"{rule}@type"] = pred.pred__none.values * v_ty
            for k, f in f_dy.items():
                facs.append(dict(V=V, rule=rule, level="dy", dev_lag=k, type="__all__", factor=f))
            for (k, t), f in fty.items():
                facs.append(dict(V=V, rule=rule, level="type", dev_lag=k, type=t, factor=f))
        # --- the paper's heuristic rule re-applied from the record (sanity check against pred__paper), and the same rule
        #     with the fallback triggered by the number of POSITIVE cells of the type (Reviewer 2, comment 2)
        for tag, need_pos in (("heur_rows@type", False), ("heur_pos@type", True)):
            fac = {}
            for k, rk in rec.groupby("dev_lag"):
                fr = [g.y.sum() / g.oos_pred.sum() for _, g in rk.groupby("fold_id") if g.oos_pred.sum() > 0]
                s2 = float(np.var(fr, ddof=1)) if len(fr) > 1 else 0.0
                n_eff = int((rk.y > 0).sum())
                Z = min(n_eff / max(int(n_eff * s2), 50), 1.0)
                sh = lambda g: float(np.clip(1 + Z * ((g.y.sum() / g.oos_pred.sum() if g.oos_pred.sum() > 0 else 1.0) - 1), *CLIP))
                fac[(k, None)] = sh(rk)
                for t, g in rk.groupby("type"):
                    ok = (g.pos.sum() >= MIN_POS) if need_pos else (len(g) >= 10)
                    fac[(k, t)] = sh(g) if ok else fac[(k, None)]
            cols[tag] = pred.pred__none.values * np.array(
                [fac.get((k, t), fac.get((k, None), 1.0)) for k, t in zip(pred.dev_lag.values, pred.type.values)])
        y = pred.true_incremental_payment.values
        ann = (pred.type == "Annuity").values
        h1 = (pred.h == 1).values
        for name, p in cols.items():
            for pop, m in (("all", np.ones(len(pred), bool)), ("no_annuity", ~ann), ("bodily", (pred.type == "Bodily").values)):
                arms.append(dict(V=V, arm=name, pop=pop,
                                 h1_err_pct=100 * (p[m & h1].sum() / y[m & h1].sum() - 1),
                                 total_err_pct=100 * (p[m].sum() / y[m].sum() - 1),
                                 h1_truth_M=y[m & h1].sum() / 1e6))
        print("done", V, flush=True)
    A = pd.DataFrame(arms)
    A.to_csv(os.path.join(args.out, "trend_arms.csv"), index=False)
    pd.DataFrame(facs).to_csv(os.path.join(args.out, "trend_factors.csv"), index=False)
    pd.DataFrame(qs).to_csv(os.path.join(args.out, "kf_q.csv"), index=False); print(pd.DataFrame(qs).to_string(index=False))
    R = pd.concat(rat); R["ratio"] = R.sy / R.sp
    R.to_csv(os.path.join(args.out, "ratios_by_ay.csv"), index=False)
    pd.set_option("display.width", 220)
    for pop in ["all", "no_annuity", "bodily"]:
        t = A[A["pop"] == pop].pivot_table(index="arm", columns="V", values="h1_err_pct", sort=False).round(1)
        t["mean_abs"] = t.abs().mean(axis=1).round(1)
        print(f"\nh=1 error %, {pop}"); print(t.to_string())
    t = A[A["pop"] == "all"].pivot_table(index="arm", columns="V", values="total_err_pct", sort=False).round(1)
    print("\ntotal error %, all"); print(t.to_string())


if __name__ == "__main__":
    main()
