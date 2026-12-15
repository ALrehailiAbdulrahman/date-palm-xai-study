#!/bin/bash
# Phase 2: rerun the 39-panel study in the copy rerun_39_panels/. The original package is not touched.
# Run again to resume: finished steps are skipped. Steps that need the 6.2 GB CY-Bench archive are left out
# (feature building, calendar_windows, run_alignment diagnostic and check), and so is everything on German inputs.
cd "$(dirname "$0")/rerun_39_panels" || exit 1
PY="$PWD/../.venv/Scripts/python.exe"; [ -x "$PY" ] || PY=python  # fall back to the active Python
export PYTHONIOENCODING=utf-8
mkdir -p rerun_log
touch -a rerun_log/started  # results newer than this file were regenerated
X=research.external20261007 R=research.robustness20261008 F=research.reference20261013 V=research.verification20261201
failed=0
step() {  # step NAME MODULE ARGS...
  local n=$1; shift
  [ -e "rerun_log/$n.ok" ] && return
  echo "$(date '+%F %T') start $n"
  if "$PY" -m "$@" > "rerun_log/$n.log" 2>&1; then touch "rerun_log/$n.ok"; echo "$(date '+%F %T') ok    $n"
  else failed=$((failed+1)); echo "$(date '+%F %T') FAIL  $n: $(tail -n 1 "rerun_log/$n.log" | cut -c1-200)"; fi
}
step 01_bridge $X.run_external --panels wheat:DE
[ -e rerun_log/02_external.ok ] || rm -f research/external20261007/results/external_evaluation_started.json
step 02_external $X.run_external --all --jobs 4
step 03_summarize $X.summarize
step 04_reanalysis $R.reanalysis
step 05_recombination $R.recombination_control
step 06_learners $R.run_learners --all --jobs 4
step 07_learners_sum $R.summarize_learners
step 08_lime $R.run_lime --all --jobs 4
step 09_lime_sum $R.summarize_lime
step 10_lime_kernel $R.lime_kernel_check
step 11_samplesize $R.run_samplesize --all --jobs 4
step 12_samplesize_sum $R.summarize_samplesize
step 13_adaptive_fit $R.run_adaptive fit --all
step 14_adaptive_select $R.run_adaptive select
step 15_decomposition $R.run_decomposition --all
step 16_decomposition_sum $R.summarize_decomposition
step 17_last_model $R.season_only_last_model --jobs 4
step 18_decomposition_sum2 $R.summarize_decomposition
step 19_uncertainty $R.uncertainty_checks
step 20_controls $R.run_controls --all
step 21_noise_floor $R.run_noise_floor --all
step 22_e8 $R.e8_summary
step 23_coverage $R.coverage_simulation
step 24_residual $R.run_residual_targets --all --jobs 4
step 25_refit $R.run_refit_explanations --all --jobs 4
step 26_post_review $R.post_review
step 27_alignment $R.run_alignment evaluate --all --jobs 4
step 28_alignment_sub $R.run_alignment subsample --panels maize:BR:-1 wheat:IN:1
step 29_alignment_sum $R.alignment_summary
export OMP_NUM_THREADS=1  # asked for by the package README from here on
step 30_ablation $F.run_ablation --all --jobs 6
step 31_reference $F.run_reference --all --jobs 6
step 32_recovery $F.recovery_detail --jobs 6
step 33_amendment $F.run_amendment --all --jobs 6
step 34_realised $F.realised_share
step 35_reference_sum $F.summarize
unset OMP_NUM_THREADS
step 36_panel_counts research.manuscript20261008.panel_counts
step 37_report research.manuscript20261008.build --no-pdf
step 38_paper research.manuscript20261010.build --no-pdf
step 39_shap_check $V.shap_crosscheck wheat:NL maize:IT wheat:US
step 40_recompute $V.recompute
echo "$(date '+%F %T') end, $failed step(s) failed"
"$PY" ../compare_rerun.py
exit $((failed > 0))
