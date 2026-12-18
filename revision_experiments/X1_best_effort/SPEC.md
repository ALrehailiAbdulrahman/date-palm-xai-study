# X1 best-effort tuned arm for Study 1: specification (frozen 2026-12-18, before the arm was run on any of the 39 panels)

Status: POST HOC and EXPLORATORY with respect to the paper (the 39 external panels and their test errors for the frozen
specification were already known). What this file fixes is that nothing in the tuned arm is chosen by looking at test errors
of the tuned arm. Any change after the first run on the 39 panels goes into DEVIATIONS below with the reason.

Question: is the paper's headline (the frozen model does not beat yield history) a property of the frozen, untuned
specification, or does a tuned model that is allowed to choose its anchor, learner and correction size on training
seasons beat yield history?

## Information and folds (identical to the frozen runs)
- Same 39 panels, same folds, same test rows as `run_external.py` (`ext.load_panel`, `ext.make_folds`, `ext.inclusion`).
- Same inputs as the frozen full model: season year, county z-anomalies of the 30 weather statistics, soil, NDVI and soil
  moisture block means. Nothing outside the CY-Bench tables already built (`external20261007/features`).
- NOT included, because the daily CY-Bench archive is not on this machine: heat-day counts, VPD extremes, calendar windows
  rebuilt from planting dates. They are listed as step X1b in the plan.

## What the arm may choose (per panel and per test season, on training seasons only)
Inner validation: the last 3 label seasons of the training history, each predicted by models fitted on the seasons before it
(rolling origin). Same rule as the training-selected baseline of R1-06 (`training_selected`). A validation season counts if it has
at least 10 rows whose region has an earlier season. Selection criterion: pooled squared error over all validation rows
(identical rows for every candidate). Ties: first candidate in the order below.

Candidates (39 in total):
- Anchor A in {hist3, linear_trend, persistence}. hist3 = mean of long-run mean, recent-five mean and linear trend. Persistence = last
  year's yield of the region, hist3 where it is missing.
- No correction: prediction = anchor (3 candidates, so the arm can fall back on a baseline).
- With correction (36 candidates): learner L in {hgb_frozen, hgb_reg, ridge} x lag features in {no, yes} x multiplier k in {0.5, 1}.
  - hgb_frozen: HistGradientBoosting, max_iter 200, max_leaf_nodes 15, learning_rate 0.05, min_samples_leaf 20, l2 10 (the frozen settings).
  - hgb_reg: max_iter 200, max_leaf_nodes 7, learning_rate 0.05, min_samples_leaf 50, l2 20.
  - ridge: StandardScaler then Ridge with alpha 100.
  - lag features: yield one and two seasons earlier minus the region's training mean (0 where missing).
  - The learner is fitted to yield minus anchor. Prediction = anchor + k * learner.
- Seed 42 everywhere. No other tuning.

The selected candidate is refitted on the whole training history and applied to the test season once.

## Evaluation (written before the run)
Primary comparison: tuned arm vs the baseline chosen on training seasons among history baselines and persistence (`trainsel4`), pooled over
39 panels with country-clustered random effects (R1-05 estimators), 95% interval, plus the equivalence verdict of X2 at +-5% and +-3%.
Secondary: vs hindsight best baseline (H2), vs persistence, vs the frozen full model, vs the time-only control. By crop. Share of
test region-years in which each anchor, learner and lag option was chosen. Mean error (bias).

## Debugging rule
The code is debugged only on wheat_DE (the development country, not one of the 39 panels) and on timing. The 39 panels are run once.

## DEVIATIONS
(none to the tuned arm itself.)

## ADDENDUM 2026-12-18 01:30 (written after the tuned arm's 39-panel test errors were seen, before the control arm was run)
Seen: the tuned arm beat the baseline chosen on training seasons by 3.5% (95% CI -6.0 to -1.0) and was level with the hindsight baseline.
That cannot be read as weather skill, because the arm may choose the persistence anchor and lag features. Check 2 of the paper asks for a
control without weather. The tuned control arm is therefore added, as a necessary part of the interpretation and not as a way to change the result:
- Same folds, same 39 candidates, same selection rule, same seeds. Inputs restricted to the season year and the two lag features
  (no weather, no soil, no NDVI, no soil moisture). Run with the environment variable X1_ARM=control; output in preds_control/.
- Primary comparison for weather skill: tuned arm vs tuned control arm, pooled as above, with the equivalence verdict at +-5% and +-3%.
- Whatever it shows is reported.
