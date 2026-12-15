"""LaTeX tables of the EAJ revision, generated from the CSVs under results/rev/ (no number is typed by hand).

Usage: python tools/rev_tables.py [--out paper/eaj/tables] [name ...]
Names: tail glm gabrielli backtest configs calib_dy horizon   (default: all whose inputs exist)
"""
import argparse
import os

import numpy as np
import pandas as pd

R = "results/rev"


def pct(x, nd=1):
    if x is None or not np.isfinite(x):
        return "---"
    return f"${x:+.{nd}f}$"


def num(x, nd=1):
    return "---" if x is None or not np.isfinite(x) else f"{x:,.{nd}f}".replace(",", "\\,")


def write(path, s):
    with open(path, "w") as f:
        f.write(s)
    print("wrote", path)


# ----------------------------------------------------------------------------------------------------------------
def tail(out):
    d = pd.read_csv(f"{R}/descriptives/a_tail_vs_rbns_reserve.csv").set_index("claim_type")
    p = pd.read_csv(f"{R}/descriptives/a_tail_by_type_pooled.csv")
    p = p[p.pool.str.startswith("AY1-10")].set_index("claim_type")
    rows = []
    for t, lab in [("Annuity", "Annuity"), ("Bodily", "Bodily"), ("Technical", "Technical"), ("Material", "Material"), ("All", "All types")]:
        r = d.loc[t]
        k = p.loc[t]
        rows.append(f"{lab} & {int(k.claims):,} & {int(k.claims_paying_after_dy10)} & {num(r.rbns_truth_dy_le10_M)} & "
                    f"{num(r.paid_beyond_dy10_M, 2 if r.paid_beyond_dy10_M < 10 else 1)} & {num(100 * r.beyond_over_rbns_truth)} & "
                    f"{num(100 * r.share_of_type_in_beyond)} \\\\".replace(",", "\\,"))
    s = r"""\begin{table}[ht]
\centering
\caption{Payments beyond development year~10 by claim type.  Claims and claims paying after development year~10: all
accident years.  Reserve columns: claims reported by calendar year~10; in-square RBNS truth (payments after calendar
year~10 at development years up to~10) against the payments of the same claims after development year~10, observed to
calendar year~20 (a lower bound, since the later accident years are observed for fewer tail years).  Amounts in millions.
\emph{Remaining} and \emph{Lost} have no payments after development year~10.}
\label{tab:tail}
\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lrrrrrr}
\toprule
 & & \textbf{Paying} & \textbf{In-square} & \textbf{Beyond} & \textbf{Beyond /} & \textbf{Share of} \\
\textbf{Type} & \textbf{Claims} & \textbf{after DY 10} & \textbf{RBNS} & \textbf{DY 10} & \textbf{in-square \%} & \textbf{tail \%} \\
\midrule
""" + "\n".join(rows[:-1]) + "\n\\midrule\n" + rows[-1] + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write(os.path.join(out, "table_s_tail.tex"), s)


# ----------------------------------------------------------------------------------------------------------------
GLM_LAB = {"po": "Poisson", "fs": r"logistic $\times$ Gamma", "tw": "Tweedie"}


def glm(out):
    d = pd.read_csv(f"{R}/glm/summary_vy10.csv")
    d = d[d.panel.isin(["v1", "-"])].set_index("method")
    rows = []

    def row(lab, m, bal=True):
        r = d.loc[m]
        b = f"{r.insample_ratio:.3f}" if bal and np.isfinite(r.insample_ratio) else "---"
        rows.append(f"{lab} & {b} & {pct(r.h1_pct)} & {pct(r.total_pct)} & {pct(r.dy2_6_err_M)} & {pct(r.dy7_10_err_M)} \\\\")

    row("Forest (leading configuration, calibrated)", "forest:random_forest__per_dy__log1p__two_stage", False)
    row("Chain ladder, cohort-consistent", "chain_ladder_cohort_rbns", False)
    for struct, slab in (("single", "single model"), ("per_dy", "per development year")):
        for hist, hlab in (("nohist", "no payment history"), ("hist", "with payment history")):
            rows.append(f"\\multicolumn{{6}}{{l}}{{\\emph{{GLM, {slab}, {hlab}}}}} \\\\")
            for fam in ("po", "fs", "tw"):
                row("\\quad " + GLM_LAB[fam], f"{fam}_{hist}_{struct}")
    s = r"""\begin{table}[ht]
\centering
\caption{Generalised linear models on the forests' RBNS cells at valuation year~10 (training panel of the main run).
In-sample balance is the ratio of fitted to observed payments on the training cells; errors are on the lower triangle:
one-year ($h = 1$) and total error in per cent, and net errors in millions by development-year band.  ``No payment
history'' uses accident year, notification delay, claim type and development year only.  The Poisson GLM with canonical
link is balanced on the training cells by construction.}
\label{tab:glm}
\small
\begin{tabular}{lrrrrr}
\toprule
\textbf{Model} & \textbf{In-sample balance} & $\boldsymbol{h=1}$\,\textbf{\%} & \textbf{Total\,\%} & \textbf{DY 2--6 (M)} & \textbf{DY 7--10 (M)} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write(os.path.join(out, "table_s_glm.tex"), s)


# ----------------------------------------------------------------------------------------------------------------
CFG = [("per_dy__log1p__two_stage", "per\\_dy + log1p + two\\_stage"), ("per_dy__raw__two_stage", "per\\_dy + raw + two\\_stage"),
       ("single_model__log1p__two_stage", "single + log1p + two\\_stage"), ("single_model__raw__two_stage", "single + raw + two\\_stage"),
       ("per_dy__raw__include_zeros", "per\\_dy + raw + incl.\\ zeros"), ("single_model__raw__include_zeros", "single + raw + incl.\\ zeros"),
       ("per_dy__log1p__include_zeros", "per\\_dy + log1p + incl.\\ zeros"), ("single_model__log1p__include_zeros", "single + log1p + incl.\\ zeros")]


def gabrielli(out):
    d = pd.read_csv(f"{R}/gabrielli/cov/summary.csv")
    d["method"] = d.method.str.replace("random_forest__", "")
    rows = []
    cl = d[d.method == "chain_ladder"].iloc[0]
    rows.append(f"Chain ladder & {pct(cl.h1_err_pct)} & {pct(cl.total_err_pct)} & --- & --- & --- & --- \\\\")
    rows.append("\\midrule")
    for key, lab in CFG:
        x = d[d.method == key].set_index("arm")
        rows.append(f"RF {lab} & {pct(x.loc['none'].h1_err_pct)} & {pct(x.loc['none'].total_err_pct)} & "
                    f"{pct(x.loc['paper'].h1_err_pct)} & {pct(x.loc['paper'].total_err_pct)} & "
                    f"{pct(x.loc['cv_dy_bs1'].h1_err_pct)} & {pct(x.loc['cv_dy_bs1'].total_err_pct)} \\\\")
    s = r"""\begin{table}[ht]
\centering
\caption{The eight forest configurations on line of business~1 of the individual-claims simulator of Gabrielli and
W\"uthrich (248\,550 claims, twelve accident and development years, valuation at year~12, all simulator covariates):
one-year ($h = 1$) and total RBNS error in per cent, uncalibrated, with the heuristic rule of the main text and with
B\"uhlmann--Straub weights per development year.  The chain ladder is the volume-weighted chain ladder on the same
claims (all claims are reported at the valuation date, so it is like-for-like).}
\label{tab:gabrielli_sim}
\small
\begin{tabular}{lrrrrrr}
\toprule
 & \multicolumn{2}{c}{\textbf{Uncalibrated}} & \multicolumn{2}{c}{\textbf{Heuristic rule}} & \multicolumn{2}{c}{\textbf{B\"uhlmann--Straub}} \\
\textbf{Method} & $h{=}1$ & Total & $h{=}1$ & Total & $h{=}1$ & Total \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write(os.path.join(out, "table_s_gabrielli.tex"), s)


def configs(out):
    """Supplement: h = 1 error of the eight configurations at V = 6..10, three calibration rules, both panels."""
    d = pd.read_csv(f"{R}/backtest_summary/backtest_by_arm.csv")
    d["config"] = d.config.str.replace("random_forest__", "")
    blocks = []
    for panel, plab in (("results_bt_keeppre", "Training panel of the main run"), ("results_bt", "Reporting-consistent panel (pre-reporting cells excluded)")):
        rows = [f"\\multicolumn{{8}}{{l}}{{\\emph{{{plab}}}}} \\\\"]
        for key, lab in CFG:
            for arm, alab in (("none", "uncalibrated"), ("paper", "heuristic rule"), ("cv_dy_bs1", "B\\\"uhlmann--Straub")):
                if "raw" in key and arm == "paper":
                    continue                      # identical to the uncalibrated row (raw targets are not calibrated by the rule)
                x = d[(d.panel == panel) & (d.config == key) & (d.arm == arm)].set_index("vy").h1_err_pct
                cells = " & ".join(pct(x.get(v, np.nan)) for v in range(6, 11))
                rows.append(f"{lab if arm == 'none' else ''} & {alab} & {cells} & {num(x.abs().mean())} \\\\")
        blocks.append("\n".join(rows))
    s = r"""\begin{table}[ht]
\centering
\caption{One-year ($h = 1$) RBNS error in per cent of the eight forest configurations at valuation years 6 to~10,
uncalibrated, with the heuristic rule of the main text (log-target configurations only; the rule leaves raw-target
forests uncalibrated) and with B\"uhlmann--Straub weights per development year; all claims.  The last column is the mean
absolute error over the five dates.  The B\"uhlmann--Straub rows of the two raw-target per-DY forests equal their
uncalibrated rows: their per-DY ratios lie close to one, the estimated variance between development years is zero, and
every weight is zero.  The rows of the training panel of the main run are a refit of every configuration in the back-test
run (revision code, retuned at each date) on that panel, not the first-submission fit itself, which reads $-1.0\%$ at
valuation year~10 for the leading configuration (Section~\ref{S:arms}).}
\label{tab:configs_bt}
\footnotesize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{llrrrrrr}
\toprule
\textbf{Configuration} & \textbf{Calibration} & \textbf{6} & \textbf{7} & \textbf{8} & \textbf{9} & \textbf{10} & \textbf{Mean abs.} \\
\midrule
""" + "\n\\midrule\n".join(blocks) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write(os.path.join(out, "table_s_configs.tex"), s)


def configs_total(out):
    """Supplement: run-off total error of the eight configurations at V = 6..10, three calibration rules, reporting-consistent panel."""
    d = pd.read_csv(f"{R}/backtest_summary/backtest_by_arm.csv")
    d["config"] = d.config.str.replace("random_forest__", "")
    d = d[d.panel == "results_bt"]
    rows = []
    for key, lab in CFG:
        for arm, alab in (("none", "uncalibrated"), ("paper", "heuristic rule"), ("cv_dy_bs1", "B\\\"uhlmann--Straub")):
            if "raw" in key and arm == "paper":
                continue
            x = d[(d.config == key) & (d.arm == arm)].set_index("vy").total_err_pct
            cells = " & ".join(pct(x.get(v, np.nan)) for v in range(6, 11))
            rows.append(f"{lab if arm == 'none' else ''} & {alab} & {cells} & {num(x.abs().mean())} \\\\")
    sh = d[(d.config == "per_dy__log1p__two_stage") & (d.arm == "none")].set_index("vy").unfitted_truth_share_pct
    s = r"""\begin{table}[ht]
\centering
\caption{Run-off total of the RBNS reserve inside the square: error in per cent of the eight forest configurations at
valuation years 6 to~10 under the three calibration rules of Table~\ref{tab:configs_bt}, reporting-consistent panel, all
claims; the companion of Table~\ref{tab:configs_bt}.  The heuristic rule leaves raw-target forests uncalibrated, so
they have no row for it.  At valuation year~$V<10$ the per-DY structure has no model beyond
development year~$V$, and the per-DY configurations are scored on the cells they can predict (the cells left out carry """ + \
        f"{sh.loc[[6, 7, 8, 9]].min():.0f}\\% to {sh.loc[[6, 7, 8, 9]].max():.0f}\\%" + r""" of the truth at years 6 to~9).  Every total is a net across
horizons (main text, Section~5.4).}
\label{tab:configs_total}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{llrrrrrr}
\toprule
\textbf{Configuration} & \textbf{Calibration} & \textbf{6} & \textbf{7} & \textbf{8} & \textbf{9} & \textbf{10} & \textbf{Mean abs.} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write(os.path.join(out, "table_s_configs_total.tex"), s)


def calib_dy(out, root=f"{R}/c1_invest/val10"):
    """Supplement (R2.2): calibration by development year for the valuation-year-10 back-test fit (50 trials, main-run panel)."""
    lead = "random_forest__per_dy__log1p__two_stage"
    c = pd.read_csv(f"{root}/calibration_factors.csv")
    c = c[(c.name == lead) & (c.level == "dy") & (c.group != "__global__")].copy()
    c["dy"] = c.group.astype(int)
    c = c.set_index("dy").sort_index()
    p = pd.read_csv(f"{root}/predictions__{lead}.csv")
    p = p[(p.accident_year + p.dev_lag - 1 - 10 == 1) & p.pred__none.notna()]
    g = p.groupby("dev_lag").agg(y=("true_incremental_payment", "sum"), none=("pred__none", "sum"), paper=("pred__paper", "sum"),
                                 cv=("pred__cv_dy", "sum"), bs=("pred__cv_dy_bs1", "sum"))
    rows = []
    for k in range(2, 11):
        gg = g.loc[k]
        if k in c.index and np.isfinite(c.loc[k].alpha_cv):
            r = c.loc[k]
            left = (f"{k} & {int(r.n):,} & {int(r.n_eff):,} & {r.alpha_cv:.2f} & {r.s2:.2f} & {r.Z_heur:.2f} & {r.factor_cv_heur:.2f} & "
                    + (f"{r.Z_bs1:.2f} & {r.factor_cv_bs1:.2f}" if np.isfinite(r.Z_bs1) else "--- & 1.00")).replace(",", "\\,")
        else:
            why = "one accident year: no ratio, factor 1" if k == 10 else \
                "under ten positive cells; BS factor 1"
            left = f"{k} & \\multicolumn{{8}}{{l|}}{{({why})}}"
        rows.append(left + f" & {num(gg.y / 1e6)} & {gg.y / gg.none:.2f} & {pct(100 * (gg.paper / gg.y - 1))} & {pct(100 * (gg.cv / gg.y - 1))} & {pct(100 * (gg.bs / gg.y - 1))} \\\\")
    t = g.sum()
    rows.append("\\midrule")
    rows.append(f"All & & & & & & & & & {num(t.y / 1e6)} & {t.y / t.none:.2f} & {pct(100 * (t.paper / t.y - 1))} & {pct(100 * (t.cv / t.y - 1))} & {pct(100 * (t.bs / t.y - 1))} \\\\")
    s = r"""\begin{table}[ht]
\centering
\caption{Calibration by development year for one reproducible fit: the leading configuration at valuation year~10 in the
fit of the main text (25 tuning trials per development year, reporting-consistent panel).  Left: the cross-fitted record of each development
year---cells, cells with a positive payment, raw ratio, between-fold variance $s^2_\alpha$, the heuristic weight~$Z$ and
factor (per development year; the deployed factors are per claim type with the same~$Z$), and the B\"uhlmann--Straub
weight and factor (one factor per development year, so the BS column is not the per-type credibility forecast of
main-text Table~2).  Right: the next-year ($h = 1$) cells of the same development year---true payments in millions, the
ratio that would have been needed (truth over uncalibrated prediction), and the error in per cent under the deployed
heuristic rule, the unshrunk ratio and the B\"uhlmann--Straub factor.}
\label{tab:calib_dy}
\scriptsize
\setlength{\tabcolsep}{1.8pt}
\begin{tabular}{rrrrrrrrr|rrrrr}
\toprule
 & \multicolumn{8}{c|}{\textbf{Cross-fitted record}} & \multicolumn{5}{c}{\textbf{Next-year cells}} \\
\textbf{DY} & \textbf{Cells} & \textbf{Positive} & \textbf{Ratio} & $\boldsymbol{s^2_\alpha}$ & $\boldsymbol{Z}$ & \textbf{Factor} & $\boldsymbol{Z_{\mathrm{BS}}}$ & \textbf{Factor}
 & \textbf{Truth} & \textbf{Needed} & \textbf{Heur.} & \textbf{Unshr.} & \textbf{BS} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write(os.path.join(out, "table_s_calib_dy.tex"), s)


NEW4 = f"{R}/windows/new4_with_benchmarks.csv"
DATES = list(range(6, 15))  # valuation years 6..10: accident years 1..V; 11..14: ten-year windows ending in that year


def _nine(bench=f"{R}/c1_invest/checks/h1_benchmarks_s5.csv", ms=f"{R}/ms_eval_s5_summary.csv", new=NEW4):
    """One frame per population, indexed by valuation year 6..14, with the same columns for the five dates of the
    original window (tools/ms_eval.py, tools/h1_benchmarks_noannuity.py) and the four shifted windows (tools/window_eval.py)."""
    b = pd.read_csv(bench)
    m = pd.read_csv(ms)
    m = m[m.cells == "common"]
    n = pd.read_csv(new)
    n["V"] = n.window.str[1:].astype(int) - 0
    out = {}
    for pop in ("all", "no_annuity"):
        bb = b[b["pop"] == pop].set_index("V")
        mm = m[m["pop"] == pop].set_index("V")
        assert np.allclose(bb.h1_truth_M, mm.h1_truth_M), "per-DY and per-horizon rows must share their cells"
        old = pd.DataFrame(index=mm.index)
        for pre, t in (("h1_", "h1_truth_M"), ("h2_", "h2_truth_M"), ("h3_", "h3_truth_M"), ("tot_", "total_truth_M")):
            old[pre + "truth"] = mm[t]
            for a in ("none", "paper", "cv_type_bs1"):
                old[pre + "hs_" + a] = mm[pre + a]
            old[pre + "pd_paper"] = mm[pre + "pd_paper"]
            old[pre + "pd_cv_type_bs1"] = mm[pre + "pd_bst"]
        old["h1_pd_none"] = bb.forest_none
        assert np.allclose(old.h1_pd_paper, bb.forest_paper) and np.allclose(old.h1_pd_cv_type_bs1, bb.forest_cv_type_bs1)
        old["h1_glm"], old["h1_bf"], old["h1_cl3"], old["h1_cl"] = bb.glm_fs_nohist_per_dy, bb["Bornhuetter-Ferguson"], bb["CL last 3 diag"], bb["CL"]
        nn = n[n["pop"] == pop]
        new_ = pd.DataFrame(index=sorted(nn.V.unique()))
        g = nn.drop_duplicates("V").set_index("V")
        for pre, t, c in (("h1_", "truth_h1_M", "h1"), ("h2_", "truth_h2_M", "h2"), ("h3_", "truth_h3plus_M", "h3plus"), ("tot_", "truth_total_M", "total")):
            new_[pre + "truth"] = g[t]
            for a, nm in (("none", "uncalibrated"), ("paper", "heuristic"), ("cv_type_bs1", "credibility")):
                new_[pre + "hs_" + a] = nn[nn.method == f"horizon-specific forests, {nm}"].set_index("V")[c]
                new_[pre + "pd_" + a] = nn[nn.method == f"forests per DY, {nm}"].set_index("V")[c]
        for col, mth in (("h1_glm", "GLM two-part per DY, no history"), ("h1_bf", "cohort Bornhuetter-Ferguson"),
                         ("h1_cl3", "cohort CL last 3 diag"), ("h1_cl", "cohort CL")):
            new_[col] = nn[nn.method == mth].set_index("V")["h1"]
        out[pop] = pd.concat([old, new_[old.columns]]).loc[DATES]
    return out


def _cells(ser, fmt=pct):
    return " & ".join(fmt(ser[v]) for v in DATES) + f" & {num(ser.loc[6:10].abs().mean())} & {num(ser.loc[11:14].abs().mean())}"


_HEAD = (r"\textbf{Val.\ year} & " + " & ".join(f"\\textbf{{{v}}}" for v in DATES)
         + r" & \textbf{6--10} & \textbf{11--14} \\")


def backtest(out):
    """Main text: one-year error at nine valuation dates, all claims and excluding annuities (common cells)."""
    d = _nine()
    blocks = []
    for pop, plab in (("all", "All claims with a payment"), ("no_annuity", "Excluding annuity claims")):
        x = d[pop]
        rows = [f"\\multicolumn{{12}}{{l}}{{\\emph{{{plab}}}}} \\\\",
                "Truth (M) & " + " & ".join(num(x.h1_truth[v]) for v in DATES) + " & & \\\\"]
        for lab, col in (("Per-DY, uncal.", "h1_pd_none"), ("Per-DY, heuristic", "h1_pd_paper"),
                         ("Per-DY, credibility", "h1_pd_cv_type_bs1"), ("Horizon, uncal.", "h1_hs_none"),
                         ("Horizon, heuristic", "h1_hs_paper"), ("Horizon, credibility", "h1_hs_cv_type_bs1"),
                         ("GLM, two-part", "h1_glm"), ("Bornh.--Ferguson", "h1_bf"),
                         ("CL, last 3 diag.", "h1_cl3"), ("CL, all years", "h1_cl")):
            rows.append(f"{lab} & {_cells(x[col])} \\\\")
        blocks.append("\n".join(rows))
    s = r"""\begin{table}[htbp]
\centering
\caption{Back-tests at nine valuation dates: error of the one-year ($h = 1$) RBNS reserve in per cent, for the per-DY
forests of the leading configuration and for the horizon-specific forests (log target, two-stage), each uncalibrated and
under the two calibration rules of Section~\ref{sec:shrinkage} (heuristic weight and B\"uhlmann--Straub credibility weights, both
with per-type factors; rows Per-DY and Horizon; uncal.\\ = uncalibrated), and for four benchmarks on the same reported claims.  Valuation years 6 to~10 use accident
years 1 to the valuation year; valuation years 11 to~14 use the ten accident years ending in the valuation year and
were added after the design was fixed.  The last two columns are the mean absolute errors over the two groups of dates.
The benchmarks are those of Section~\ref{sec:res:cl} on the report-cohort-consistent triangle and the two-part GLM
without payment history of Section~S9.  Every method is refitted at each date on the data up to that date, and all
rows are evaluated on the same cells.}
\label{tab:backtest}
\scriptsize
\setlength{\tabcolsep}{1.4pt}
\begin{tabular}{lrrrrrrrrrrr}
\toprule
 & & & & & & & & & & \multicolumn{2}{c}{\textbf{Mean abs.}} \\
""" + _HEAD + r"""
\midrule
""" + "\n\\midrule\n".join(blocks) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write(os.path.join(out, "table_backtest.tex"), s)


def horizon(out):
    """Main text: per-DY vs horizon-specific forests by horizon band (common cells), all claims and excluding annuities."""
    d = _nine()
    rows = []
    for pop, plab, methods in (("all", "All claims with a payment", (("Per-DY forest, heuristic", "pd_paper"), ("Horizon forest, heuristic", "hs_paper"),
                                                               ("Horizon forest, credibility", "hs_cv_type_bs1"))),
                               ("no_annuity", "Excluding annuity claims", (("Per-DY forest, heuristic", "pd_paper"), ("Horizon forest, heuristic", "hs_paper")))):
        x = d[pop]
        rows.append(f"\\multicolumn{{12}}{{l}}{{\\textbf{{{plab}}}}} \\\\")
        bands = (("One year ($h = 1$)", "h1_"), ("Second year ($h = 2$)", "h2_"), ("Third year and later ($h \\ge 3$)", "h3_"),
                 ("Whole run-off", "tot_"))
        for band, pre in (bands[1:] if pop == "all" else (bands[1], bands[3])):
            rows.append(f"\\multicolumn{{12}}{{l}}{{\\emph{{{band}}}}} \\\\")
            rows.append("True payments (M) & " + " & ".join(num(x[pre + "truth"][v]) for v in DATES) + " & & \\\\")
            for lab, col in methods:
                rows.append(f"{lab} & {_cells(x[pre + col])} \\\\")
        rows.append("\\midrule")
    s = r"""\begin{table}[ht]
\centering
\caption{Per-DY and horizon-specific forests by horizon at nine valuation dates: error in per cent of the RBNS payments
of the second year, of the third and later years and of the whole run-off inside the square, on the cells for which
both structures have a model, for all claims with a payment and excluding the annuity claims; the one-year errors are in
Table~\ref{tab:backtest}, whose dates and last two columns are used here.}
\label{tab:horizon}
\scriptsize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{lrrrrrrrrrrr}
\toprule
 & & & & & & & & & & \multicolumn{2}{c}{\textbf{Mean abs.}} \\
""" + _HEAD + r"""
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write(os.path.join(out, "table_horizon.tex"), s)
    return d


def casereserve(out, f=f"{R}/windows/nine_dates.csv"):
    """Supplement: forests with and without the case-reserve features, mean absolute errors over the nine dates."""
    o = pd.read_csv(f)
    o = o[o.arm == "heuristic"]
    assert (o.fits_at_date == 4).all()
    labs = (("pd", "Per-DY forest"), ("pd_cr", "Per-DY forest, with case reserve"), ("hs", "Horizon forest"), ("hs_cr", "Horizon forest, with case reserve"))
    rows = []
    for pop, plab in (("all", "All claims with a payment"), ("no_annuity", "Excluding annuity claims"), ("annuity", "Annuity claims only")):
        rows.append(f"\\multicolumn{{9}}{{l}}{{\\emph{{{plab}}}}} \\\\")
        for k, lab in labs:
            x = o[(o["pop"] == pop) & (o.fit == k)].set_index("V")
            cells = []
            for c in ("h1", "h2", "h3plus", "total"):
                cells += [num(x[c].loc[6:10].abs().mean()), num(x[c].loc[11:14].abs().mean())]
            rows.append(f"{lab} & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule")
    s = r"""\begin{table}[ht]
\centering
\caption{Forests with and without the case-reserve features (heuristic rule): mean absolute error in per cent over
valuation years 6 to~10 and over valuation years 11 to~14, by horizon, on the cells common to the four fits of a date.
For valuation years 6 to~10 the claim types are those of the updated data, in which four claims are classified as
bodily injury instead of annuity, so that the rows without annuity claims differ from Tables~3 and~4 of the main text
by a few tenths of a point.}
\label{tab:casereserve}
\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lrrrrrrrr}
\toprule
 & \multicolumn{2}{c}{\textbf{One year}} & \multicolumn{2}{c}{\textbf{Second year}} & \multicolumn{2}{c}{\textbf{Third and later}} & \multicolumn{2}{c}{\textbf{Run-off total}} \\
\textbf{Valuation years} & 6--10 & 11--14 & 6--10 & 11--14 & 6--10 & 11--14 & 6--10 & 11--14 \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write(os.path.join(out, "table_s_casereserve.tex"), s)


def drift(out, trend=f"{R}/trend_s5/trend_arms.csv", qf=f"{R}/trend_s5/kf_q.csv"):
    """Supplement: calibration rules that weight recent accident years, per-DY leading forest."""
    t = pd.read_csv(trend)
    lab = [("paper", "Heuristic rule (pooled, shrunk)"), ("all@type", "Pooled ratio, unshrunk"), ("last2@type", "Two newest accident years"),
           ("ew0.7@type", "Exponential weights, $\\lambda = 0.7$"), ("kf@type", "Evolutionary credibility, $\\hat q$ per type"),
           ("kf0.5@type", "Evolutionary credibility, $q = 0.5$")]
    blocks = []
    for pop, plab in (("all", "All claims with a payment"), ("no_annuity", "Excluding annuity claims"), ("bodily", "Bodily-injury claims")):
        rows = [f"\\multicolumn{{7}}{{l}}{{\\emph{{{plab}}}}} \\\\"]
        for arm, l in lab:
            ser = t[(t["pop"] == pop) & (t.arm == arm)].set_index("V").h1_err_pct
            rows.append(f"{l} & " + " & ".join(pct(ser[v]) for v in range(6, 11)) + f" & {num(ser.abs().mean())} \\\\")
        blocks.append("\n".join(rows))
    q = pd.read_csv(qf).set_index("V").sort_index()
    qrow = "\\midrule\n\\multicolumn{7}{l}{\\emph{Estimated drift parameter $\\hat q$}} \\\\\n" + "\n".join(
        f"{tl} & " + " & ".join(f"{q[c][v]:.2f}" for v in range(6, 11)) + " & \\\\"
        for c, tl in (("q_Bodily", "Bodily"), ("q_Material", "Material"), ("q_Technical", "Technical"), ("q_Annuity", "Annuity")))
    s = r"""\begin{table}[ht]
\centering
\caption{Calibration rules that weight the recent accident years of the cross-fitted record, applied to the per-DY forests
of the leading configuration: one-year ($h = 1$) RBNS error in per cent at five valuation dates and its mean absolute
value.  All rules are per development year and claim type, clipped to $[0.5, 5]$, with the per-development-year factor
of the same rule as the fallback for a type with fewer than ten positive cells.  Bottom: the drift parameter estimated
at each date for the four largest claim types.}
\label{tab:drift}
\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lrrrrrr}
\toprule
\textbf{Valuation year} & \textbf{6} & \textbf{7} & \textbf{8} & \textbf{9} & \textbf{10} & \textbf{Mean abs.} \\
\midrule
""" + "\n\\midrule\n".join(blocks) + "\n" + qrow + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write(os.path.join(out, "table_s_drift.tex"), s)


def freclaim(out, f=f"{R}/freclaim/pilot_table.csv"):
    d = pd.read_csv(f)
    d = d[d.run.str.fullmatch(r"val\d+_full")]
    rows = []
    for m, lab in (("forest:none", "Per-DY forest, uncalibrated"), ("forest:paper", "Per-DY forest, heuristic rule"),
                   ("forest:cv_dy_bs1", "Per-DY forest, B\\\"uhlmann--Straub"), ("cl_cohort", "Chain ladder, cohort-consistent"),
                   ("cl_all_years", "Chain ladder, all years")):
        x = d[d.method == m].set_index("valuation_year").h1_err_pct
        rows.append(f"{lab} & " + " & ".join(pct(x[v]) for v in range(6, 11)) + f" & {num(x.abs().mean())} \\\\")
    tr = d[d.method == "cl_cohort"].set_index("valuation_year").h1_true / 1e6
    s = r"""\begin{table}[ht]
\centering
\caption{Public data: one-year ($h = 1$) RBNS error in per cent on the French motor damage claims
(\texttt{freclaimset2motor}, accident years 1995--2004, 331\,424 claims) at five valuation dates, leading configuration
with five tuning trials, against the chain ladders on the same reported claims.}
\label{tab:freclaim}
\small
\setlength{\tabcolsep}{5pt}
\begin{tabular}{lrrrrrr}
\toprule
\textbf{Valuation year} & \textbf{6} & \textbf{7} & \textbf{8} & \textbf{9} & \textbf{10} & \textbf{Mean abs.} \\
\midrule
True next-year payments (M euro) & """ + " & ".join(num(tr[v], 2) for v in range(6, 11)) + " & \\\\\n" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write(os.path.join(out, "table_s_freclaim.tex"), s)


TABLES = {"tail": tail, "glm": glm, "gabrielli": gabrielli, "configs": configs, "calib_dy": calib_dy, "backtest": backtest, "horizon": horizon, "drift": drift, "freclaim": freclaim, "casereserve": casereserve}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--out", default="paper/eaj/tables")
    a = ap.parse_args()
    for n in (a.names or list(TABLES)):
        try:
            TABLES[n](a.out)
        except FileNotFoundError as e:
            print("skip", n, e)


if __name__ == "__main__":
    main()
