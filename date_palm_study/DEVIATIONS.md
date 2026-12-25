# Deviations from ANALYSIS_PLAN.md

## 14 December 2026: plan not registered

- **Change:** the plan was not registered on OSF or any other public service. The check in `models.py` that required a registration link was removed, and one usage line in its header was updated.
- **Reason:** the author decided to skip registration.
- **When:** decided before any model was fitted to real date palm yields.
- **Effect on the analysis:** none. Data, predictors, models, settings, tests and rules are unchanged.
- **Hash:** `models.py` is now `17acb69f5103c4e40829b83394c9276b8b0e67c6e28948b29732cc1a267b2eca`. The other nine files matched the plan's hashes just before the run.
- **First run on real yields:** 14 December 2026, 10:25 (UTC+3).
- **Evidence for the date of the plan:** local git commit `2f54383` (14 December 2026, 01:42). It was not publicly archived.
- **Wording for the thesis and paper:** "The analysis plan was fixed before model fitting but was not registered." Do not call the study preregistered.

## 14 December 2026: details of the three remaining checks

Written after the main test and the two year-shift checks had been seen, and before any of these three checks was run on real yields. The plan names the checks but leaves these details open. The code is in `checks.py` and was tested on made-up yields first.

- **Data jumps, main version:** the rows for Al-Jouf 1999 and 2000 and Tabuk 2005 are removed completely, also from the yield histories. Al-Jouf 2001 and 2002 then have fewer than two earlier yields and are not used for training.
- **Data jumps, second version (not in the plan, exploratory):** the three years still count as earlier yields but are never a training target. Tabuk's yield stayed high after 2005, so full removal only moves the jump to 2006. The Al-Jouf years were never training targets, so this version changes one training row.
- **Leave-one-out:** the 121 rows from 2001 to 2011 are each predicted from all other rows, with settings tuned inside those rows. The held-out yield is also removed from the histories of later training rows. The history value of the predicted row uses earlier years only. No skill rule is applied, as the plan says.
- **Nitrogen:** FAOSTAT agricultural use of nitrogen in tonnes, calendar year equal to harvest year, added to the full predictor set. Values from 2002 on are flagged as imputed.
- **Code:** `evaluate` in `models.py` now accepts ready-made histories. The main test is unaffected. Hash of `models.py`: `894e589106ef3fb32bf194a8ce5223243fec76f711c80255241cf23c18d2fe0a`. Hash of `checks.py`: `1f2799286df56d061887175eb05ad27d77dfee9f39e54daec16f846c27f3c255`.

## 14 December 2026: details of the explanation code

Written before any explanation was computed on real yields. The results of the main test and the year-shift checks were already known. The plan sets the rules but leaves these details open. The code is in `explain.py`.

- **SHAP:** exact values against all training rows of each test year as background, the same background for every refit. SHAP 0.46 cuts the background to 100 rows by default, which gave errors of up to 0.002 t/ha, so the limit is lifted. The code stops if the values do not add up to the prediction within 0.00001 t/ha.
- **LIME:** straight-line slopes without binning, multiplied by the distance from the training mean, so that LIME and SHAP are on the same scale. The main ranking averages three seeds. The refits use one seed to limit computing time.
- **Refits:** the 11 regions are drawn with replacement. Settings are tuned once for each data set and kept for its 30 refits, so the spread comes from the data and not from tuning.
- **Importance:** mean absolute value over the 55 test rows, after the size correction of the model.
- **Direction:** whether values above the training mean raise or lower the prediction, over the 55 test rows.
- **Rule for a stable factor:** applied to the ranking that includes the year, for each main model and for SHAP and LIME separately. The ranking without the year is reported beside it.
- **Made-up yields with known drivers:** six sets, three with 60% and three with 90% of the yearly variation caused by climate.
- **Known limit of the rule:** in a quick test with made-up yields (3 refits, 2 shuffles), the rule also called a factor stable that was not a planted driver but moves with one (vapour pressure deficit with maximum temperature, July to August). A stable factor can stand in for a related one.
- **Hash of `explain.py`:** `369f020c7bcac2ca0751567f4abc1dc0240fdfad69a8c29d5cab9a6b7e74cde7`.

## 14 December 2026: correction in the explanation code, before any explanation on real yields

- **Problem:** the first full test on made-up yields stopped at the additivity check. SHAP 0.46 rounds the split points of trees to float32, which sent a row down the wrong branch in one of 150 test fits (error 0.000015 t/ha). The first study met the same fault.
- **Correction:** Random Forest split points and inputs are replaced by their ranks for the SHAP step only, as in the first study. The fitted models and their predictions do not change. The largest error over 1,200 made-up fits is now 0.00000002 t/ha. The check itself was not loosened.
- **Hash of `explain.py`:** `494e8e8200917f4ee2cd51bf77280a9a17288771e9b518d4dae8fa3711518bfd`.
- **Recheck of the main test:** a second run after the edit of `models.py` gave the saved metrics again (largest difference 0.00003, from rounding in the file).

## 14 December 2026: what the made-up test must show before SHAP and LIME are run on real yields

Written before the output of the full made-up test was read. The made-up data set has 90% of its yearly variation caused by two planted drivers (`dv_tmax` and `fl_rain`).

1. The run ends without an error. This includes the check that SHAP values add up to the prediction in every fit.
2. Both planted drivers are labelled stable, with the planted direction (higher values lower the yield), in both main models and with both methods.
3. The planted drivers are in the top five more often in the made-up set than on average in its 19 shuffled sets.

Other factors labelled stable do not fail the test, because related weather variables can stand in for a driver. They are counted and reported as a limit of the rule.

## 14 December 2026: the made-up test passed

- All three criteria were met. Both planted drivers were in the top five in all 30 refits and labelled stable with the planted direction in all eight cases (two drivers, two models, two methods).
- One other factor was labelled stable: `dv_vpd`, by LIME on the Random Forest only. It moves with the planted driver `dv_tmax`.
- With shuffled yields a planted factor was still in the top five in up to 93% of refits in one of the 19 sets. A high top-five frequency alone is therefore weak evidence, and the comparison with shuffled yields is needed.
- Output: `results_synthetic/`. The run on real yields was started after this entry was committed.

## 14 December 2026: details of the thresholds, interactions and growth-stage code

Written before any result of SHAP or LIME on real yields was read, and before this code was run on real yields. The code is in `thresholds.py`.

- **Model:** Random Forest only for thresholds and interactions. Ridge is a straight-line model and can have neither.
- **Threshold:** the break of a continuous two-segment line fitted to the SHAP values of the 55 test rows, searched between the 10th and 90th percentile of the variable. The year is left out because it has only five values. The observed range is the range over the 55 test rows.
- **Stable factor:** taken from the SHAP ranking of the Random Forest.
- **Interactions:** SHAP interaction values that use the forest's own row counts, because SHAP offers them only in this form. The plain SHAP values use the training rows as background, so the two are not added together.
- **Growth stages:** median and 5th to 95th percentile over the 30 refits, for both main models and both methods.
- **Extra columns (description only):** share of the straight line's squared error that the break removes, and share of refits with the break at the edge of the search range.
- **Extra made-up data set:** yields with one planted threshold at `dv_tmax` = 0.5, to see whether the method finds it.
- **Known weakness, seen in a short test with 3 refits:** made-up yields with straight-line effects only also gave an established threshold (`dv_tmax` near 1.4). A likely reason is that a forest flattens at the ends of the data. The rule of the plan is kept, but an established threshold alone is not evidence of a real one.
- **Full made-up test, before the real run:** it must end without an error, its refits must equal those of `explain.py`, and the planted threshold must lie within its 5th to 95th percentile range. Thresholds established on straight-line effects are counted and reported.
- **Hash of `thresholds.py`:** `18b0bbe8da3822397957a56af0b3b6f76956d463371dc1870bb6434dd2376de5`.

## 14 December 2026: the made-up test of the thresholds code

Written before any result of SHAP or LIME on real yields was read.

- **The three criteria were met:** no error, refits equal to those of `explain.py`, and the planted threshold (0.5) inside its range (best estimate 0.47, 5th to 95th percentile 0.41 to 1.66).
- **The criteria were lenient.** The range covers 41% of the observed range, so the rule of the plan (less than one third) does **not** establish the planted threshold. In this set `dv_tmax` was taken as stable without testing it.
- **False threshold:** on yields with straight-line effects only, the rule established a threshold at `dv_tmax` = 1.44 (range 1.32 to 1.46). It was the only one among the two weather variables labelled stable.
- **Meaning:** in these two made-up sets the rule missed the real threshold and accepted a false one. It is kept because it was fixed in the plan, but its result is reported as a description of the Random Forest. No threshold is presented as a property of date palm, whether established or not. Two sets are too few to give error rates.
- **Interaction:** the strongest pair on straight-line effects was the two planted drivers (`fl_rain` x `dv_tmax`, 3.5% of the total), although no interaction was planted. Small interactions are therefore not evidence either.

## 14 December 2026: exploratory additions for the checklist and the comparison with the 39 panels

Written before this code was run, and after all results of the plan had been seen. Nothing here can change a conclusion. The code is in `panel_comparison.py`.

- **Why:** the 39-panel study measures overlap with the Jaccard index and leaves the year out. The date palm results used the share of common factors and kept the year, so the two cannot be compared directly. The same refits are repeated here for SHAP only and measured the same way. They must first reproduce the saved overlaps.
- **Second set of yields without signal:** each region's straight-line trend is kept, and the departures from it are moved between years for all regions together. Trend and effects shared by regions stay, while the link to the weather of the year is broken. Checklist item 6 of the 39-panel paper asks for this. 19 sets.
- **More seasons:** the models of the five test years all explain the 2011 rows (item 5).
- **Split halves:** 200 random halves of the 55 explained rows (item 5).
- **Between test seasons:** each model explains its own test year (11 rows).
- **Direction kept:** for the five leading factors of the model fitted to all regions, the share of refits with the same direction.
- **Prediction:** mean error of every model, and the average of the four history baselines as a fifth baseline (item 1).
- **Differences that remain:** 15 inputs instead of 69, other models, 30 refits instead of 10, and refits that explain the rows of five test years instead of one.

## 14 December 2026: results of the exploratory additions

- The repeated refits reproduced the saved SHAP overlaps (difference below 0.00001).
- Jaccard overlap without the year: 0.35 for both main models. Of the 19 shuffled sets, 16 (Random Forest) and 12 (ridge) were at least as high. Of the 19 sets that keep trends and shared years, 11 and 15 were.
- Soil organic carbon was in the top five more often than in any shuffled set, but not more often than the median of the sets that keep regional trends (Random Forest 20% against 47%, ridge 50% against 57%).
- Ten-item checklist: nine items met, item 4 (year label) in part. No conclusion changed.

## 14 December 2026: exploratory checks after the simulated review

Written before this code was run, and after all earlier results had been seen. The planned results stay the main results. The code is in `common_anchor.py`.

- **Why:** a simulated review (`paper/peer-review.md`) found that all four full models chose last year's yield as anchor in every test year, while the shuffled yields mostly chose a longer mean. The earlier comparison therefore mixed the effect of the signal with the effect of the anchor. A short look at 8 shuffled and 4 known-driver sets showed the anchors only, not the stability.
- **A. Common anchor:** the SHAP refits of `panel_comparison.py` are repeated with the anchor fixed to last year's yield for all sets, and again with the mean of all earlier years for all sets. The correction size and model settings are still tuned. The version with last year's yield is the main one here, because the real yields chose it. The result is reported for both, whichever way it comes out: overlap of the real yields, medians, and the number of shuffled and shared-year sets that are at least as high.
- **More known-driver sets:** 19 instead of 3, at a share of 60%. The first three are the old ones.
- **B. Weather differences:** with last year's yield as anchor the models predict a yearly change. All four learners are run with the change in weather from the year before as input in place of the weather itself, with that anchor. The rules for skill stay the same. The rule is also tested on 24 generated data sets at shares of 0, 60 and 90%, with weather and with weather differences.
- **C. Influence:** errors are recomputed from the saved predictions without each region and without each test year.
- **D. Settings:** the chosen anchors and correction sizes are counted for all sets of the earlier comparison.
- **E. Detectable effect (added after parts B and C had been read, before its own code was run):** part B showed that the rule with last year's yield as anchor and the weather itself as input found climate skill in none of the 24 runs, even at a share of 90%, while the version with weather differences found it in 21 of 24 runs at 60%. The generated yields have simpler noise than the real ones. A known effect is therefore added to the real yields: two climate variables drawn at random, random signs, equal weights, with a standard deviation of 0.25, 0.5, 1 or 1.5 t/ha over the 143 rows, 24 draws each. The rule is applied with the planned design (free anchor, weather) and with the weather differences (last year's yield). Reported: share of draws in which at least one main model has climate skill. The code is in `detectable_effect.py`.

## 14 December 2026: results of the exploratory checks after the simulated review

- The free version repeated the earlier comparison (difference below 0.00001).
- **A. Last year's yield as anchor for all sets (main version):** overlap 0.35 in both main models. At least as high: 18 of 19 shuffled sets in each model, and 19 (Random Forest) and 16 (ridge) of 19 sets with shared years. Known drivers: median 0.56 and 0.52, all 19 sets above the real value.
- **A. Mean of all earlier years for all sets:** the result differs. Random Forest overlap 0.49, above all 19 shuffled sets and 17 of 19 sets with shared years. Ridge 0.40 (6 and 12 sets at least as high). The first factor becomes soil organic carbon in both models. No climate factor leads. A regional trend is a likely reason.
- **B. Weather differences:** no skill for any learner (RMSE 0.658 to 0.685 against 0.632). The rule found climate skill in 88% of the generated sets at 60% and in none with weather itself and the same anchor.
- **C. Influence:** Tabuk gives 44% and 2010 gives 59% of the squared error of last year's yield. Random Forest and ridge stay behind it in every leave-out.
- **D. Settings:** all four models chose last year's yield in all test years. Shuffled sets chose it in 4 of 95 (Random Forest) and 3 of 95 (ridge) cases.
- **E. Detectable effect:** the planned design found nothing up to 1 t/ha and 21% of the effects of 1.5 t/ha. The version with weather differences found 8, 33, 100 and 100% at 0.25, 0.5, 1 and 1.5 t/ha. Only effects larger than the usual yearly change (0.63 t/ha) are excluded with some confidence.
- **Meaning:** no planned conclusion changed. The earlier statement on shuffled yields now holds for a common anchor of last year's yield, and the dependence on the anchor is reported.

## 25 December 2026: corrections to two entries above

Written after all results were known. No code, result or planned conclusion changed.

- **Ten-item checklist:** the entry above says nine items met. The paper counts eight as met and two in part: item 4 (year label), and also item 3 (wrong-season check), because neither the following nor the previous year is a clean wrong season here.
- **E. Detectable effect:** the entry above says that effects larger than the usual yearly change (0.63 t/ha) are excluded with some confidence. That is too strong. Only the version with weather differences, chosen after the results were known, found effects of 1 t/ha in all runs. The planned design found an effect of 1.5 t/ha in 21% of runs. The paper therefore says that no climate effect can be ruled out.
