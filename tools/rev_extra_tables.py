"""Supplementary tables of the EAJ revision R3 added after the mock-referee round (Dec 2026); every number from result files.

  table_s_freclaim.tex    French public replication (results/rev/freclaim2/freclaim_windows.csv; tools/freclaim_eval.py)
  table_s_mech.tex        where the Material advantage comes from: history ablation, history GLM, open/closed benchmark,
                          raw target (results/rev/grid/{nohist_eval,raw_eval}.csv, eval_final/grid_long.csv, status/mechanism.csv)
  table_s_npaid.tex       reported claims never paid restored (results/rev/grid_np2/eval_capped/grid_long.csv vs the original grid)
  table_s_infer.tex       paired differences with valuation-year bootstrap intervals (results/rev/grid/inference/inference.csv)
Usage: python tools/rev_extra_tables.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results/rev")
sys.path.insert(0, os.path.join(ROOT, "tools"))
from popcfg import GRID_DIR, MAIN  # noqa: E402  (R6: main population, default grid_np4)
TAB = os.path.join(ROOT, "paper", "eaj", "tables")


def mm(v):
    v = pd.Series(v).dropna().abs()
    return f"{v.mean():.1f} ({v.median():.1f})"


def freclaim():
    d = pd.read_csv(os.path.join(R, "freclaim2", "extra", "extra_windows.csv"))   # superset of freclaim_windows.csv (tools/freclaim_extra.py)
    rows = [("hs_heur", "Horizon-specific forest"), ("hsnh_heur", "Horizon-specific forest, no history"), ("pd_heur", "Per-DY forest"),
            ("glm_2part", "Two-part GLM, no history"), ("glm_2part_hsmall", "Two-part GLM, four history covariates"),
            ("oc_last3", "Open/closed method, last 3 periods"), ("oc_all", "Open/closed method, all periods"),
            ("bf", "Bornhuetter--Ferguson"), ("cl_last3", "Chain ladder, last 3 diagonals"), ("cl_all", "Chain ladder, all years")]
    piv1 = d.pivot_table(index=["FY", "V"], columns="method", values="err_h1_pct")
    lines = []
    for m, lab in rows:
        x = d[d.method == m]
        win = "" if m == "hs_heur" else f"{int((piv1['hs_heur'].abs() < piv1[m].abs()).sum())}/{len(piv1)}"
        ro = mm(x.err_runoff_pct) if m not in ("oc_last3", "oc_all") else "--"
        lines.append(f"{lab} & {mm(x.err_h1_pct)} & {ro} & {win} \\\\")
    share = (d[d.method == "bf"].truth_h1_M / d[d.method == "bf"].truth_total_M)
    tex = r"""\begin{table}[ht]
\centering
\caption{Public replication on French motor damage claims (\texttt{freclaimset2motor}): mean absolute error in per cent of
the RBNS reserve over """ + f"{len(piv1)}" + r""" windows (median in parentheses), four window starts $\times$ valuation years 5 to~10,
every method refitted in each window with the full tuning budget.  Forests: log target, two-stage, heuristic rule; the forest
without history drops every payment-history feature.  The open/closed method forecasts each reported claim's next-year
payment by development year and its status at the valuation date (closed: fully closed or closed without further action);
it uses the current claim status, which the other methods do not see.  The last column counts the windows in which the horizon-specific forest is closer at one year.  The next calendar year carries
""" + f"{100 * share.min():.0f}\\% to {100 * share.max():.0f}\\%" + r""" of the run-off, so the run-off column adds little to the one-year one.}
\label{tab:freclaim}
\small
\begin{tabular}{lrrr}
\toprule
\textbf{Method} & \textbf{One year} & \textbf{Run-off} & \textbf{Forest closer} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(TAB, "table_s_freclaim.tex"), "w").write(tex)


def mech():
    nh = pd.read_csv(os.path.join(R, "grid", "nohist_eval.csv"))
    rw = pd.read_csv(os.path.join(R, "grid", "raw_eval.csv"))
    g = pd.read_csv(os.path.join(R, "grid", "eval_final", "grid_long.csv"))
    rows = []

    def gl(m, sub, hor):
        return g[(g.method == m) & (g.subset == sub) & (g.hor == hor)].err_agg

    for sub, lab in (("Material", "Material"), ("Bodily", "Bodily"), ("all", "All claims")):
        n = nh[nh.subset == sub]
        r1 = rw[(rw.subset == sub) & (rw.metric == "aggregate")] if sub != "Bodily" else None
        cells = [mm(n[n.hor == "h1"].forest_hist), mm(n[n.hor == "h1"].forest_nohist),
                 mm(r1[r1.hor == "h1"].raw_uncal) if r1 is not None else "--",
                 mm(gl("glm_2part", sub, "h1")), mm(gl("glm_2part_hsmall", sub, "h1")), mm(gl("oc_last3", sub, "h1"))]
        rows.append(f"{lab}, one year & " + " & ".join(cells) + " \\\\")
        cells = [mm(n[n.hor == "total"].forest_hist), mm(n[n.hor == "total"].forest_nohist),
                 mm(r1[r1.hor == "total"].raw_uncal) if r1 is not None else "--",
                 mm(gl("glm_2part", sub, "total")), mm(gl("glm_2part_hsmall", sub, "total")), "--"]
        rows.append(f"{lab}, run-off & " + " & ".join(cells) + " \\\\")
    mc = pd.read_csv(os.path.join(R, "grid", "status", "mechanism.csv"))
    tot = mc.groupby(["FY", "V"]).truth_M.transform("sum")
    mc["share_truth"] = mc.truth_M / tot
    cl = mc[~mc.open]
    op = mc[mc.open]
    mech_txt = (f"Material claims closed at the valuation date (no open case reserve): {100 * cl.share_claims.mean():.0f}\\% of the "
                f"reported Material claims and {100 * cl.share_truth.mean():.0f}\\% of their next-year payments on average; the forest "
                f"with history places {cl.forest_M.sum() / cl.truth_M.sum():.1f} times their next-year payments on them, the GLM without "
                f"history {cl.glm_M.sum() / cl.truth_M.sum():.1f} times.  On the open Material claims the forest is "
                f"${100 * (op.forest_M.sum() / op.truth_M.sum() - 1):+.0f}\\%$ and the GLM ${100 * (op.glm_M.sum() / op.truth_M.sum() - 1):+.0f}\\%$ "
                f"(sums over the 83 windows).")
    tex = r"""\begin{table}[ht]
\centering
\caption{Where the advantage on the Material claims comes from, on the reported claims with a payment only (83 windows; mean absolute error in per cent, median in
parentheses).  Horizon-specific forests (log target, two-stage, heuristic rule) with and without the payment-history
features (the forest without history has the covariates of the GLM without history), a raw-target horizon forest without
calibration, the two-part GLM without history and with four history covariates, and the open/closed-claim method, which uses
the insurer's case reserves (one year only).  All methods are scored on the same cells.  """ + mech_txt + r"""}
\label{tab:mech}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrr}
\toprule
 & \textbf{\shortstack{Forest,\\history}} & \textbf{\shortstack{Forest,\\no history}} & \textbf{\shortstack{Forest, raw\\target}} &
 \textbf{\shortstack{GLM, no\\history}} & \textbf{\shortstack{GLM,\\history}} & \textbf{\shortstack{Open/\\closed}} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(TAB, "table_s_mech.tex"), "w").write(tex)


def infer():
    d = pd.read_csv(os.path.join(GRID_DIR, "inference", "inference.csv"))
    # open/closed method (next year only): aggregate rows from inference_decisive.csv; its split row is computed with the
    # same functions of tools/grid_inference.py (same grid_long.csv, same reseeded bootstrap) and reproduces those rows
    dec = pd.read_csv(os.path.join(GRID_DIR, "inference", "inference_decisive.csv"))
    dec = dec[dec.bench == "oc_last3"]
    import sys
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import grid_inference as gi
    gl = pd.read_csv(os.path.join(GRID_DIR, "eval_final", "grid_long.csv"))
    sp = gi.split_table(gl, ["Material", "Bodily", "Technical"], "h1")
    sp.index = sp.index.set_names(["FY", "V"])
    sp["E"] = sp.index.get_level_values("FY") + sp.index.get_level_values("V") - 1
    sp = sp.set_index("E", append=True)
    oc_split = gi.compare(sp, "hs_heur", "oc_last3")
    for sub in ("all", "Material", "Bodily"):   # consistency with the saved decisive rows
        a = gl[(gl.subset == sub) & (gl.hor == "h1")].pivot_table(index=["FY", "V", "E"], columns="method", values="err_agg").abs()
        r0 = dec[(dec.hor == "h1") & (dec.subset == sub)].iloc[0]
        assert abs(gi.compare(a, "hs_heur", "oc_last3")["lo_L1"] - r0.lo_L1) < 1e-9
    sel = [("h1", "all", "aggregate", "all"), ("h1", "Material", "aggregate", "all"), ("h1", "Bodily", "aggregate", "all"),
           ("h1", "Material+Bodily+Technical", "split", "all"),
           ("total", "all", "aggregate", "all"), ("total", "Material", "aggregate", "all"),
           ("total", "Bodily", "aggregate", "all"), ("total", "Material+Bodily+Technical", "split", "all"),
           ("total", "all", "aggregate", "complete square"), ("total", "Material", "aggregate", "complete square"),
           ("total", "Bodily", "aggregate", "complete square"), ("total", "Material+Bodily+Technical", "split", "complete square")]
    names = {("h1", "all", "aggregate"): "All claims, one year", ("h1", "Material", "aggregate"): "Material, one year",
             ("h1", "Bodily", "aggregate"): "Bodily, one year",
             ("h1", "Material+Bodily+Technical", "split"): "Split (M, B, T), one year",
             ("total", "all", "aggregate"): "All claims, run-off", ("total", "Material", "aggregate"): "Material, run-off",
             ("total", "Bodily", "aggregate"): "Bodily, run-off",
             ("total", "Material+Bodily+Technical", "split"): "Split (M, B, T), run-off"}
    lines = []
    for hor, sub, met, ws in sel:
        x = d[(d.hor == hor) & (d.subset == sub) & (d.metric == met) & (d.windows_set == ws)]
        means, ivals = [], []
        for b in ("glm_2part", "glm_2part_hsmall", "bf", "cl_last3"):
            r = x[x.bench == b].iloc[0]
            means.append(f"${r.mean_diff:+.1f}$")
            ivals.append(f"$[{r.lo_L1:+.1f}, {r.hi_L1:+.1f}]$")
        if hor != "h1":
            means.append("--")
            ivals.append("")
        else:
            r = oc_split if met == "split" else dec[(dec.hor == hor) & (dec.subset == sub)].iloc[0]
            means.append(f"${r['mean_diff']:+.1f}$")
            ivals.append(f"$[{r['lo_L1']:+.1f}, {r['hi_L1']:+.1f}]$")
        nwin = int(x.iloc[0].windows)
        lines.append(f"{names[(hor, sub, met)]} ({nwin}) & " + " & ".join(means) + " \\\\")
        lines.append(" & " + " & ".join(ivals) + " \\\\[2pt]")
    tex = r"""\begin{table}[ht]
\centering
\caption{Paired comparison of the horizon-specific forest (heuristic rule) with five benchmarks over the windows of main-text
Table~3: mean over the valuation calendar years of the within-year mean difference of absolute errors (forest minus
benchmark, percentage points; negative = forest closer), with the 95\% interval (second line) from a bootstrap that resamples
whole valuation years (18 years; 10 for the windows whose whole ten-year square is observed).  Moving blocks of two and three years give
similar intervals, except that they exclude zero with the forest closer on the split over the run-off of the 30 windows
against Bornhuetter--Ferguson and (blocks of three) on the Material claims at one year against Bornhuetter--Ferguson,
exclude zero with the forest further off on all claims at one year against the GLM without history and the open/closed
method (blocks of three), and cover zero on the Material claims at one year against the open/closed method (blocks of
three), on bodily injury over the run-off of the 83 windows against Bornhuetter--Ferguson (blocks of two) and on the split over the run-off
against the chain ladder.
Run-off rows are given for all 83 windows (scored up to the last observed calendar year) and for the 30 windows whose
whole ten-year square is observed (number of windows in parentheses); the open/closed method gives the next year only.}
\label{tab:infer}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrr}
\toprule
 & \textbf{\shortstack[r]{GLM,\\no history}} & \textbf{\shortstack[r]{GLM,\\with history}} & \textbf{\shortstack[r]{Bornh.--\\Ferguson}} & \textbf{\shortstack[r]{CL, last\\3 diag.}} & \textbf{\shortstack[r]{Open/\\closed}} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(TAB, "table_s_infer.tex"), "w").write(tex)


def infer_extra():
    """Companion of Table S18: paired comparisons of the case-reserve forests and against the per-DY forests that the main
    text quotes (tools/r6_text_inference.py -> inference_text.csv; same bootstrap as Table S18)."""
    d = pd.read_csv(os.path.join(GRID_DIR, "inference", "inference_text.csv"))
    d = d[(d.forest.str.startswith("hscr") & ((d.windows_set == "all") | (d.subset != "Bodily")))
          | d.bench.str.startswith("pd")]
    lab = {"hs_heur": "Horizon forest", "hs_cred": "Horizon forest (cred.)", "hscr_heur": "Horizon + case r.",
           "pd_heur": "per-DY forest", "pd_cred": "per-DY forest (cred.)", "oc_last3": "open/closed",
           "bf": "B.--Ferguson", "glm_2part": "GLM, no history", "glm_2part_hsmall": "GLM, with history"}
    hl = {"h1": "one year", "h2": "second year", "total": "run-off"}
    sl = {"all": "All claims", "split": "Split (M, B, T)", "Material": "Material", "Bodily": "Bodily"}
    order = {"all": 0, "split": 1, "Material": 2, "Bodily": 3}
    d = d.assign(o1=d.subset.map(order), o2=d.hor.map({"h1": 0, "h2": 1, "total": 2}),
                 o3=d.forest.str.startswith("hscr").astype(int), o4=(d.windows_set != "all").astype(int))
    d = d.sort_values(["o3", "o1", "o2", "o4"]).drop_duplicates(["hor", "subset", "forest", "bench", "windows_set"])
    lines = []
    for _, r in d.iterrows():
        lines.append(f"{sl[r.subset]}, {hl[r.hor]} ({int(r.windows)}) & {lab[r.forest]} & {lab[r.bench]} & "
                     f"${r.forest_mean:.1f}$ & ${r.bench_mean:.1f}$ & ${r.mean_diff:+.1f}$ & "
                     f"$[{r.lo_L1:+.1f}, {r.hi_L1:+.1f}]$ & ${100 * r.share_years_forest_closer:.0f}$ \\\\")
    tex = r"""\begin{table}[ht]
\addtocounter{table}{-1}\renewcommand{\thetable}{S\arabic{table}b}\renewcommand{\theHtable}{S\arabic{table}b}
\centering
\caption{Paired comparisons quoted in the main text for the forests with case-reserve features and against the per-DY
forests, computed as in Table~\ref{tab:infer} (all reported claims, type unknown until the first payment; number of windows in
parentheses): mean error of the first and second method (\%), mean paired difference (first minus second, percentage points;
negative = first method closer; the differences are averaged within each valuation year first and therefore differ
from the difference of the two error columns), 95\% interval from the bootstrap over whole valuation years (20\,000 resamples), and the
share of valuation years in which the first method is closer (\%).  The second year has 81 windows because the latest
valuation date has no second calendar year; rows with 30 windows are restricted to the windows whose whole ten-year square
is observed.}
\label{tab:infer_cr}
\scriptsize
\setlength{\tabcolsep}{1.8pt}
\begin{tabular}{lllrrrrr}
\toprule
 & \textbf{First} & \textbf{Second} & \textbf{\shortstack[r]{Error,\\first}} & \textbf{\shortstack[r]{Error,\\second}} & \textbf{\shortstack[r]{Mean\\diff.}} & \textbf{95\% interval} & \textbf{\shortstack[r]{Years\\closer}} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(TAB, "table_s_infer_cr.tex"), "w").write(tex)


def npaid():
    """Table S22: the never-paid reported claims restored, under two hindsight-free rules for the claim type (Dec 2026).
    grid_np4: RESERVING_UNSPEC_AS_MATERIAL=1, claims without a recorded type get no type indicator and are calibrated with
    Material in the forests and pooled with Material in the GLMs -- the type of every other reported claim is taken as known
    from notification; grid_np3: RESERVING_MASK_TYPE_UNPAID=1, no cell without a prior payment carries a
    type (forests, calibration groups, GLM level).  R6 (9 Dec 2026): the data provider confirmed that the type,
    including 'no liability' (Unspecified), is recorded at notification, so grid_np2 (own indicator and calibration group) is
    the main analysis and grid_np4 a comparison."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from grid_table import split_table
    pops = [("All reported claims, type unknown until the first payment (main analysis)", os.path.join(R, "grid_np3", "eval_final", "grid_long.csv")),
            ("All reported claims, type as recorded in the extract (no liability set at closure; optimistic scenario)", os.path.join(R, "grid_np2", "eval_final", "grid_long.csv")),
            ("All reported claims, no-liability claims pooled with Material", os.path.join(R, "grid_np4", "eval_final", "grid_long.csv")),
            ("Reported claims with a payment only", os.path.join(R, "grid", "eval_final", "grid_long.csv"))]
    M = [("hs_heur", "Horizon\\\\forest"), ("pd_heur", "Per-DY\\\\forest"), ("glm_2part", "GLM,\\\\no hist."), ("glm_2part_hsmall", "GLM,\\\\hist."),
         ("oc_last3", "Open/\\\\closed"), ("bf", "BF"), ("cl_last3", "CL,\\\\last 3")]
    lines = []
    for plab, path in pops:
        d = pd.read_csv(path)
        # open/closed benchmark (one year only), tools/grid_status_bench.py on the same population and type rule
        lines.append(r"\multicolumn{8}{l}{\emph{" + plab + r"}} \\")
        for hor, hl in (("h1", "one year"), ("total", "run-off")):
            for sub, lab in (("all", "All claims"), ("Material", "Material"), ("Bodily", "Bodily"), (None, "Split (M, B, T)")):
                vals = []
                for m, _ in M:
                    if sub is None:
                        sp = split_table(d, ["Material", "Bodily", "Technical"], hor)
                        vals.append(sp[m].mean() if m in sp else np.nan)
                    else:
                        vals.append(d[(d.subset == sub) & (d.hor == hor) & (d.method == m)].err_agg.abs().mean())
                b = int(np.nanargmin(vals))
                cells = ["--" if np.isnan(v) else (f"\\textbf{{{v:.1f}}}" if f"{v:.1f}" == f"{vals[b]:.1f}" else f"{v:.1f}")
                         for k, v in enumerate(vals)]
                lines.append(f"\\quad {lab}, {hl} & " + " & ".join(cells) + " \\\\")
        # R6: signed mean error of the Material run-off (direction of the errors quoted in main-text Section 5.5)
        sv = [d[(d.subset == "Material") & (d.hor == "total") & (d.method == m)].err_agg.mean() for m, _ in M]
        lines.append("\\quad Material, run-off, signed & " + " & ".join("--" if np.isnan(v) else f"${v:+.1f}$" for v in sv) + " \\\\")
    tex = r"""\begin{table}[ht]
\centering
\caption{Reported claims that were never paid restored to the data (1\,832 to 6\,076 claims per window, from the
case-reserve records, most with the type ``no liability''): mean absolute error in per cent over the 83 windows, every method
refitted in every window, the true payments unchanged; the first rule is the main analysis of the paper.  In the extract
``no liability'' marks the claims closed without payment: no claim with this type is open at the end of the data, while
the never-paid claims with another type are almost all still open (Section~\ref{S:mech}).  Three rules:
\emph{type unknown until the first payment} (main analysis), every cell without a prior payment carrying no claim type in
every method that uses it (forest features, calibration groups, GLM level, open/closed groups), so that the type level of
the GLMs then tells whether a claim has been paid; \emph{type as recorded}, ``no liability'' a type of its own in every
method that uses the type (forest indicator and calibration group, GLM level, open/closed rates), an optimistic scenario that uses
the closure outcome; \emph{no-liability claims pooled with Material}, the recorded type but the ``no liability'' claims
given no indicator and the Material calibration group and GLM level.  The four other recorded types are used to score the type rows.  GLM: two-part,
without history (no hist.) or with four history covariates (hist.); open/closed: the claim-status method of main-text
Section~5.5 (one year only; it groups claims by the same type rule); BF: Bornhuetter--Ferguson; CL: cohort chain ladder on
the last three diagonals.  The cohort methods use the recorded type for the type rows under every rule, which favours them
under the first.  Per-DY forest: heuristic rule.  The last row of each population is the signed mean error of the Material
run-off.  Smallest mean in each row in bold.}
\label{tab:npaid}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrrr}
\toprule
 & """ + " & ".join(f"\\textbf{{\\shortstack{{{l}}}}}" for _, l in M) + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(TAB, "table_s_npaid.tex"), "w").write(tex)


def sens():
    """Table S23: sensitivity of the headline paired comparisons (tools/grid_inference.py sensitivity())."""
    d = pd.read_csv(os.path.join(GRID_DIR, "inference", "inference_sensitivity.csv"))
    lab = {"glm_2part": "GLM, no history", "glm_2part_hsmall": "GLM, with history", "bf": "Bornhuetter--Ferguson",
           "cl_last3": "CL, last 3 diag."}
    grp = {("h1", "Material+Bodily+Technical", False): "Split (M, B, T), one year",
           ("total", "Material+Bodily+Technical", True): "Split (M, B, T), run-off, 30 windows with the whole square observed",
           ("h1", "Material", False): "Material, one year",
           ("total", "Bodily", True): "Bodily, run-off, 30 windows with the whole square observed",
           ("h1", "all", False): "All claims, one year"}
    f1 = lambda v: f"{v:+.1f}".replace("+-", "-")
    lines, last = [], None
    for _, r in d.iterrows():
        g = grp[(r.hor, r.subset, bool(r.complete_square))]
        if g != last:
            lines.append(r"\multicolumn{7}{l}{\emph{" + g + f" ({int(r.years)} valuation years)" + r"}} \\")
            last = g
        lines.append(f"\\quad {lab[r.bench]} & ${f1(r.mean_diff)}$ & $[{f1(r.lo_L1)}, {f1(r.hi_L1)}]$ & "
                     f"$[{f1(r.lo_L2)}, {f1(r.hi_L2)}]$ & $[{f1(r.lo_L3)}, {f1(r.hi_L3)}]$ & "
                     f"$[{f1(r.loo_min)}, {f1(r.loo_max)}]$ & {r.share_years_forest_closer:.0%} \\\\".replace("%", r"\%"))
    tex = r"""\begin{table}[ht]
\centering
\caption{Sensitivity of the headline paired comparisons of Table~\ref{tab:infer} (horizon-specific forest minus benchmark,
mean over valuation years of the within-year mean difference of absolute errors, percentage points; negative = forest
closer): 95\% bootstrap intervals resampling single valuation years and moving blocks of two and three consecutive years,
the range of the mean when each valuation year is left out in turn, and the share of valuation years in which the forest is
closer.  The comparisons are exploratory: the windows share claims, the Material emphasis was chosen after the grid had
been computed, and several outcomes and benchmarks are compared.}
\label{tab:infer_sens}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrr}
\toprule
 & \textbf{Mean} & \textbf{Blocks of 1} & \textbf{Blocks of 2} & \textbf{Blocks of 3} & \textbf{Leave one year out} & \textbf{Years closer} \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(TAB, "table_s_infer_sens.tex"), "w").write(tex)

if __name__ == "__main__":
    freclaim()
    mech()
    infer()
    infer_extra()
    sens()
    npaid()
    print("wrote table_s_freclaim.tex, table_s_mech.tex, table_s_infer.tex, table_s_npaid.tex")


def npaid_main():
    """Main-text table: the population check of Table S19 in five rows per population (EAJ revision R5, referees' request
    to show the restored population next to the main results)."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    from grid_table import split_table
    # R6: the restored population with the type unknown until the first payment is the main analysis (tools/popcfg.py)
    pops = [("All reported claims, type unknown until the first payment (main analysis)", os.path.join(R, "grid_np3", "eval_final", "grid_long.csv")),
            ("All reported claims, type as recorded in the extract (no liability set at closure; optimistic scenario)", os.path.join(R, "grid_np2", "eval_final", "grid_long.csv")),
            ("All reported claims, no-liability claims pooled with Material", os.path.join(R, "grid_np4", "eval_final", "grid_long.csv")),
            ("Reported claims with a payment only", os.path.join(R, "grid", "eval_final", "grid_long.csv"))]
    M = [("hs_heur", "Horizon\\\\forest"), ("glm_2part", "GLM\\\\no h."), ("glm_2part_hsmall", "GLM\\\\hist."),
         ("oc_last3", "Open/\\\\closed"), ("bf", "BF"), ("cl_last3", "CL\\\\last 3")]
    ROWS = [("h1", "all", "All claims, one year"), ("h1", None, "Split, one year"), ("total", "all", "All claims, run-off"),
            ("total", None, "Split, run-off"), ("total", "Material", "Material, run-off")]
    lines = []
    for plab, path in pops:
        d = pd.read_csv(path)
        lines.append(r"\multicolumn{7}{l}{\emph{" + plab + r"}} \\")
        for hor, sub, lab in ROWS:
            vals = []
            for m, _ in M:
                if sub is None:
                    sp = split_table(d, ["Material", "Bodily", "Technical"], hor)
                    vals.append(sp[m].mean() if m in sp else np.nan)
                else:
                    vals.append(d[(d.subset == sub) & (d.hor == hor) & (d.method == m)].err_agg.abs().mean())
            b = int(np.nanargmin(vals))
            cells = ["--" if np.isnan(v) else (f"\\textbf{{{v:.1f}}}" if f"{v:.1f}" == f"{vals[b]:.1f}" else f"{v:.1f}") for k, v in enumerate(vals)]
            lines.append(f"\\quad {lab} & " + " & ".join(cells) + " \\\\")
    tex = r"""\begin{table}[htbp]
\centering
\caption{Population check over the 83 windows: mean absolute error in per cent on all reported claims with the claim type
unknown until the first payment (the main analysis, Table~\ref{tab:grid}), with the type as recorded in the extract, where
``no liability'' marks the claims closed without payment (an optimistic scenario that uses this outcome), and with the ``no
liability'' claims pooled with the Material claims, and on the claims with a payment only (all rows in Table~S19).  The truth is the same in all four.  Split: Material, Bodily and Technical.  The chain
ladders do not change; Bornhuetter--Ferguson uses the reported claim counts as exposure.  Smallest mean in each row in bold.}
\label{tab:npaid_main}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrr}
\toprule
 & """ + " & ".join(f"\\textbf{{\\shortstack{{{l}}}}}" for _, l in M) + r""" \\
\midrule
""" + "\n".join(lines) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(TAB, "table_npaid_main.tex"), "w").write(tex)


if __name__ == "__main__":  # defined after the main block above, so called here
    npaid_main()
