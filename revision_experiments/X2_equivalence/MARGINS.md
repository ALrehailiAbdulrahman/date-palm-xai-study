# X2 equivalence margins (written 2026-12-18, before any equivalence statistic was computed)

Status of this analysis: POST HOC. The pooled estimates and their intervals were already known from R1-05/R1-06
(Table SS21 to SS24). Only the margins and the decision rule below were fixed before running `equivalence.py`.

Effect scale: pooled log RMSE ratio, model over reference (as in R1-05/s1_lib.py). Positive = model worse.

Margins (symmetric in log scale, delta = relative RMSE difference):
- Primary: delta = 5%  -> [ln(1/1.05), ln(1.05)] = [-4.88%, +5.00%] in percent change of RMSE
- Strict:  delta = 3%

Test: TOST at alpha = 0.05 each side, i.e. the 90% interval of the pooled effect lies inside the margin.
Also reported, one sided: non-inferiority = the upper 90% bound is below ln(1+delta) (model not worse than the
reference by more than delta).

Primary estimator: random effects with country-clustered robust variance (R1-05 `est_country_rve`), because wheat and
maize panels of one country are not independent. Reported beside it: DerSimonian-Laird, three-level (panel in
country), country bootstrap (5th and 95th percentiles).

Verdict per comparison and margin:
- equivalent: 90% interval inside the margin
- inferior: whole 90% interval above +delta (model worse by more than delta)
- superior: whole 90% interval below -delta
- inconclusive: otherwise

Why 5% and 3%: the pooled effects of interest are of the order of 1 to 6% (H3 -1.2%, H2 +5.6%), so a margin much
wider than 5% would make "equivalent" meaningless, and the paper's own confirmed effect (H3) is 1 to 2%. These
choices are judgment calls, not derived from agronomic cost. State them as such in the paper.

Addendum (2026-12-18, written before the result was computed): the abstract and Table 2 also compare the full model with the
time-and-soil control (+1.1%, 95% CI -1.5 to +3.7). That comparison is added with the same margins and rule. Its panel effects
come from rerun_39_panels/research/robustness20261008/results/checks/e8_panel_log_ratios.csv ('enriched vs time_soil',
39 panels, year-jackknife SE), which reproduces +1.1 (-1.5 to +3.7) with the DerSimonian-Laird estimator.

Correction (2026-12-25, after the results were known): the lower primary margin above is misprinted. ln(1/1.05) is -4.76% in percent
change, not -4.88%. `equivalence.py` always used ln(1/1.05), so no result or verdict changes. The strict margin is [-2.91%, +3.00%].
