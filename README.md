# Random forests with pipeline calibration for RBNS reserving

Companion code for the paper *Random forests with pipeline calibration for RBNS reserving: back-tests of one-year and
run-off forecasts* by Jan Janoušek and Michal Pešta (Charles University, Department of Probability and Mathematical
Statistics; submitted, 2026).

- **Release v2.0** accompanies the revised version of the paper (this README).
- **Release v1.0** accompanied the first version (*Random forests with pipeline calibration for RBNS and IBNR
  reserving*); its scripts and deposits are still here, see [First version](#first-version-release-v10).

The paper's results were computed on an insurer's confidential data, which cannot be shared. The repository holds
the code and the **deposited summaries** the paper's tables and figures are generated from; a **synthetic
dataset** in `data/`, with the same structure and simulated from distributions fitted per claim type to the real
data, lets the pipeline run end to end on a clean clone, but it does not reproduce the paper's numbers (see [Data](#data)).

## What is in this repository

| Path | Content |
|---|---|
| `src/` | the pipeline: data preparation, feature engineering, random forests and tuning, pipeline calibration, chain ladder, evaluation |
| `main.py` | entry point of the RBNS pipeline (all configurations, calibration rules and forest structures) |
| `ibnr_model.py` | the IBNR extension (Supplementary Material S22): chain ladder on claim counts, random-forest severities, Monte Carlo draws |
| `plot_violin.py` | ensemble dispersion of the aggregate reserve (Supplementary Material S7) |
| `tools/` | evaluation over the windows and valuation dates, benchmarks, paired inference, and the scripts that generate every table and figure from the deposits |
| `results/rev/` | deposited summaries of the revised version (aggregates by window, claim type, horizon and method; inference results) |
| `results/` (top level) | deposited summaries of the first version |
| `analysis_h152/` | helpers for the recent-factor chain ladder, Bornhuetter–Ferguson and Cape Cod benchmarks |
| `src/gabrielli_*.py`, `run_gabrielli_nn.py` | the neural-network reference point of the first version, withdrawn in the revision (Supplementary Material S6) |
| `data/` | synthetic dataset and its converter |

## What the method does

Claims reserving estimates how much an insurer still owes on claims that have been reported but not yet fully paid
(RBNS). The traditional approach, the **chain ladder**, aggregates payments into a development triangle and projects
it with volume-weighted development factors; it cannot use claim-level information.

This code trains **random forests** on a claim-by-development-year panel to predict each claim's incremental payments
and sums the predictions into reserves. Two forest structures are compared:

- **per-DY forests**: one forest per development year, trained on the history up to the previous year; beyond one
  year they predict from histories frozen at the valuation date;
- **horizon-specific forests**: one forest per forecast horizon *h*, trained on histories that end *h* years before
  the target, exactly as at prediction time, and calibrated at that horizon.

The **pipeline calibration** addresses the downward bias of a forest trained on a `log1p` target: the back-transform
`expm1(mean(log1p(y)))` lies below the mean payment, and a two-stage (classify-then-regress) pipeline adds to it.

1. Refit the whole pipeline in three folds grouped by accident year and predict each fold out of sample (the
   cross-fitted record; the folds are cohort groups, not a forward-in-time split).
2. Compute the ratio `sum(y) / sum(y_pred)` on the record, overall and per claim type. The unshrunk ratio restores
   the *balance property* (Wüthrich, 2020) on the record.
3. Shrink it towards 1, either with the heuristic weight `Z = min(n_eff / K_hat, 1)`, `K_hat = max(n_eff * s2, 50)`
   (`s2` the between-fold variance of the fold ratios), clipped to [0.5, 5], or with Bühlmann–Straub credibility
   weights per claim type.
4. Multiply the predictions of the forest refitted on all training cells by the factor of each claim's type.

The paper back-tests the forecasts at nine valuation dates and over 83 overlapping ten-year windows against
GLMs, Bornhuetter–Ferguson, cohort chain ladders and an open/closed-claim method on the same claims.

## Code layout

```
main.py             Entry point for the RBNS pipeline
  ├─ prepare_data                 (src/data_prep.py)
  ├─ engineer_features            (src/feature_engineering.py)
  ├─ run_chain_ladder             (src/chain_ladder.py)   — baseline
  ├─ run_all_experiments          (src/train.py)          — tuning, fitting, calibration
  │    └─ tune_model / train_final_model / predict       (src/models.py)
  └─ build_comparison_table / plot_results / print_summary (src/evaluate.py)

src/config.py                Paths, experiment matrix, hyperparameter search spaces
src/data_prep.py             Raw CSV → claim × development-year panel
src/feature_engineering.py   34 features per claim × DY (35 with the unknown-type indicator, 30 for per-DY models)
src/chain_ladder.py          Volume-weighted chain ladder
src/models.py                Forests, Optuna tuning, cross-fitted calibration record
src/corrections.py           Calibration rules (heuristic, credibility, alternative correction arms)
src/train.py                 Experiment driver
src/evaluate.py              Metrics, comparison tables, plots
```

## Experiment matrix

| Dimension | Values |
|---|---|
| Model structure | `single_model` (one forest, development year as a feature) · `per_dy` (one forest per development year) · `multi_step` (horizon-specific forests) |
| Target | `raw` (the payment) · `log1p` |
| Zero handling | `include_zeros` (one regressor on all cells) · `two_stage` (classifier, then regressor on the positive cells) |

The calibration is applied to the `log1p` configurations. The eight configurations of the first version are
`uv run python main.py --methods random_forest --objectives mse_raw mse_log1p`; the horizon-specific forests are
`--objectives mse_log1p --structures multi_step --zero-handling two_stage`.

## Data

The pipeline reads from `data/converted/` (annual 10×10 triangle):

| File | Content |
|---|---|
| `claims_individual.csv` | one row per claim: `claim_no`, `accident_year`, `occurrence_period`, `notidel`, `report_dy`, `ibnr_flag`, `claim_type`, `claim_size`, `cum_paid_observed`, `cum_paid_full`, `reserve_true` |
| `transactions_individual.csv` | one row per payment: `claim_no`, `payment_period`, `payment_size`, `observed_flag`, `dev_lag` |
| `triangle_observed.csv`, `triangle_full.csv`, `triangle_incremental.csv` | paid-loss triangles (observed / true / incremental), indexed by accident year, columns `DY1..DY10` |
| `triangle_observed_rbns.csv`, `triangle_full_rbns.csv`, `triangle_incremental_rbns.csv` | the same, restricted to the RBNS claims |

`data/convert_raw_data.py` produces these files from `data/raw_claims.csv`. The data shipped in `data/` is a
synthetic dataset with the same structure as the insurer's data: claim-type mix, payments per claim, reporting and
payment delays and payment sizes are simulated per claim type from distributions fitted to the real data; no real
claim is included. The pipeline runs on it end to end, but it does not reproduce the results of the paper. Ground-truth columns (`cum_paid_full`, `reserve_true`,
`true_incremental_payment`) are kept for evaluation only and are excluded from the features by a guard in
`src/data_prep.py` and `src/feature_engineering.py`.

## Install

Python 3.12+, [uv](https://docs.astral.sh/uv/):

```bash
uv sync                                  # core; add --extra boosting (LightGBM) and --extra nn (neural reference)
```

## Run

```bash
uv run python main.py                    # full tuning
uv run python main.py --quick            # 5 Optuna trials, single_model only
uv run python main.py --no-plots         # skip figures
uv run python ibnr_model.py              # IBNR extension (defaults: --severity-train mature --min-dev 8)
uv run python plot_violin.py             # ensemble dispersion (after main.py)
```

Outputs land in `results/`.

## Revised version (release v2.0)

The revised paper evaluates the pipeline over 83 overlapping ten-year windows of updated data (start year
*s* = 1..14, valuation at the end of window year *V* = 5..10) and at nine valuation dates. It adds the
horizon-specific forests, a credibility rule for the calibration factor, the reported claims never paid (claim type
hidden until the first payment in the main analysis), case-reserve features, GLM, Bornhuetter–Ferguson, chain-ladder
and open/closed-claim benchmarks, paired intervals that resample valuation years, a simulated portfolio and the public
French motor book `freclaimset2motor` (CASdatasets).

**Calendar years.**  The insurer's data are not public and the paper names no calendar year. In the scripts and
deposits of the revision, years are relative: year 1 is the first accident year of the data, a window starting in
year *s* is valued at the end of calendar year *s* + *V* − 1, and the payment data end in calendar year 23. Years of
the French book are its real years.

**Window fits** (one per window and structure; 83 × 2 fits, run on a Slurm cluster):

```bash
# window starting in year s (data/windows_np/w<s>), valuation year V; main analysis: type hidden until the first payment
RESERVING_MASK_TYPE_UNPAID=1 RESERVING_DATA_DIR=data/windows_np/w<s> RESERVING_VALUATION_YEAR=<V> \
  RESERVING_DUMP_CALIB_RECORD=1 uv run python main.py --objectives mse_log1p --structures multi_step \
  --zero-handling two_stage --no-plots --results-dir results_grid_np3_ms/s<s>_v<V>      # per_dy for the per-DY forests
```

(`RESERVING_VALUATION_YEAR` is unset for *V* = 10; `RESERVING_UNSPEC_AS_MATERIAL=1` instead of the type mask gives
the comparison population of Table 4; without either the type is as recorded.)  The window data sets are built from
the insurer's raw files by a converter that is not published.

**Evaluation and inference** (`tools/`): `grid_eval_np.py` (every method, claim-type subset and horizon in every
window, `GRID_NP_DIR`, `GRID_NP_PD=1`), `grid_eval.py` (claims with a payment), `glm_horizon.py` /
`glm_horizon_eval.py` (horizon GLMs), `grid_status_bench.py` (open/closed-claim method and mechanism check),
`grid_raw_eval.py`, `grid_nohist_eval.py`, `nine_dates_eval.py`, `window_eval.py`, `grid_inference.py` and
`r6_text_inference.py` (paired block bootstrap over valuation years), `r6_extra_numbers.py`, `freclaim_eval.py` and
`freclaim_extra.py` (French book).  `tools/popcfg.py` selects the population (`GRID_MAIN`, default `grid_np3`).

**Tables and figures from the deposited summaries.**  Each script reads `results/rev/` and writes to
`paper/eaj/tables/` (create the directory first); every one of these tables is regenerated exactly from the deposits:

| Table or figure of the revised paper | Script | Deposits read |
|---|---|---|
| Table 1 (worked example) | `tools/showcase_table.py` | `results/rev/grid_np3/eval_final/grid_long.csv` |
| Table 2, panel on all reported claims | `tools/r6_backtest_np_panel.py` | `grid_np3/eval_final/grid_long.csv` |
| Table 3 and Table S15 (83 windows) | `tools/grid_table.py` | `grid_np3/eval_final/` |
| Table 4 (population check) | `tools/rev_extra_tables.py` | `grid`, `grid_np2`, `grid_np3`, `grid_np4` |
| Figures 1 and 2 (83 windows; nine dates) | `tools/fig_main_results.py` | the generated `table_backtest.tex` and `table_grid.tex` (run after the table scripts; writes `paper/eaj/figures/`) |
| Tables S18, S18b, S20 (paired intervals), S19 (populations), S17 (mechanism), S9 (French book) | `tools/rev_extra_tables.py` | `grid_np3/inference/`, `grid*/`, `freclaim2/` |
| Table S25 (structures × calibration rules × populations) | `tools/r6_structure_table.py` | `grid*/eval_final/grid_long.csv` |
| Tables W1–W83 (one per window) | `tools/window_tables.py` | `grid_np3/eval_final/grid_long.csv` |

`results/rev/grid*/eval_final/grid_long.csv` holds, for every window, claim-type subset, horizon and method, the
signed error in per cent, the type-level error, the true reserve (in the artificial currency unit of the data, in
millions) and the number of cells; `grid` is the population of the claims with a payment, `grid_np2` the type as
recorded, `grid_np3` the main analysis, `grid_np4` the never-paid claims calibrated with the Material claims.
`results/rev/gabrielli/` holds the simulated-portfolio results (Supplementary Material S13), `results/rev/ibnr_sev/`
the IBNR decomposition (S22).

**Back-tests at the first five valuation dates** (original data):

```bash
# back-test at valuation year V (6..9; unset for 10); all eight configurations, all calibration rules
RESERVING_VALUATION_YEAR=8 uv run python main.py --objectives mse_raw mse_log1p --no-plots --results-dir results_bt/val8
# horizon-specific forests
RESERVING_VALUATION_YEAR=8 uv run python main.py --objectives mse_log1p --structures multi_step --zero-handling two_stage \
    --no-plots --results-dir results_bt_ms/val8
# summaries: one-year / by-horizon / total errors for every valuation year x configuration x rule
uv run python tools/backtest_summary.py results_bt results_bt_ms --out results_bt_summary
```

Switches: `RESERVING_KEEP_PREREPORT=1` retains the cells before a claim's reporting year (the training panel of the
first version; the default excludes them); `RESERVING_DUMP_CALIB_RECORD=1` saves the cross-fitted calibration
record; `RESERVING_CALIB_GROUP=claim` groups the calibration folds by claim instead of accident year;
`RESERVING_EXCLUDE_AY_FEATURES=1` removes the accident-year features.

Further scripts under `tools/`: `ms_eval.py` (per-DY against horizon-specific forests, with and without annuity
claims), `h1_benchmarks_noannuity.py` and `analysis_h152/a4_benchmarks.py` (chain ladder with recent factors,
Bornhuetter–Ferguson, Cape Cod), `glm_benchmark.py` (two-part, Poisson and Tweedie GLMs), `trend_calibration.py`
(calibration rules that follow recent accident years, evolutionary credibility), `selection_rule.py`,
`ibnr_type_mean_severity.py`, `rev_descriptives.py` (payments beyond development year 10; calibration by development
year), `gabrielli_structures.py` (simulated portfolio), `rev_figures.py`, `cohort_cl.py`, `cohort_cl_by_h.py` and
`cohort_cl_by_type.py` (standard and report-cohort-consistent chain ladders, in total, by horizon and by claim type).

## First version (release v1.0)

The scripts and deposits of the first version are kept. Table and figure numbers below are those of the **first
version**; where the item is still in the revised paper, its new place is given in brackets.

| File | Used for |
|---|---|
| `results/model_comparison.csv`, `results/chain_ladder_results.csv` | Table 5 (forest configurations, standard chain ladder) [Table S21] |
| `results/chain_ladder_cohort*.csv`, `results/chain_ladder_by_h.csv` | Tables 5–6: cohort-consistent chain ladder in total, by horizon, by development year, stratified by type (`_min500`, `_min100`) |
| `results/v1_decomposition_by_dy.csv`, `results/v1_decomposition_by_h.csv` | Table 6 (decomposition of the leading forest) [Table S22] |
| `results/v1_calibration_factors.csv` | Table 4 (realised calibration factors) |
| `results/ibnr_reserves_by_ay.csv`, `results/combined_rbns_ibnr_reserves.csv`, `results/ibnr_severity_distribution.csv`, `results/v1_ibnr_restated.csv` | Tables 8–9 (IBNR and combined reserves; `_joint`, `_settled`, `_eventual` are sensitivity runs) [Tables S24 and S12] |
| `results/violin_aggregate_summary.csv` | Figure 3 (ensemble-dispersion ranges) [Figure S1, now with the cohort-consistent chain ladder as reference] |
| `results/correction_comparison.csv`, `results/cvz/correction_comparison.csv` | Table S1 (correction arms and objectives of the reproduction run) |
| `results/full25/record_diagnostics.csv` | balance of the shrunk factors on the cross-fitted record (Section 4.3) |
| `results/ablation_flagship_tuned.csv` | gate-threshold, interaction and depth sensitivities on the tuned hyperparameters (`tools/ablation_tuned.py`) |

Scripts: `tools/v1_decomposition.py`, `tools/v1_calibration_factors.py`, `tools/v1_ibnr_restate.py`,
`tools/v1_figures.py` (decomposition, realised factors, IBNR tables and figures); `tools/v2_arms_table.py` (correction
arms); `tools/rebuild_summaries.py` (summary CSVs of a run from its per-configuration partials).

**Provenance.**  The main run of the first version kept the observed cells of a claim that precede its reporting year
in the training panel (5.6% of observed cells). The reproduction run (Supplementary Material S4) excludes them, so that
the risk set at development year *k* holds only the claims reported by *k*; `RESERVING_KEEP_PREREPORT=1` restores the
main run's panel and reproduces its total of +3.9% exactly.

## License

[MIT](LICENSE).
