#!/usr/bin/env bash
# Remaining Random Forest experiments, run one after another (4-CPU server).
# Usage: PY=/path/to/python bash models/run_rf_experiments.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p results/rf/logs

$PY models/rf_regularization_curve.py --params-from results/rf/main 2>&1 | tee results/rf/logs/regularization.log

# Ablations reuse the main run's hyperparameters; out-of-fold predictions for models/evaluate.py.
for spec in "ctx --with-ctx" "no_borderline --drop-borderline" "target4 --target target_4class"; do
  set -- $spec; run=$1; shift
  $PY models/random_forest.py --run "$run" "$@" --params-from results/rf/main --perm-repeats 0 \
      2>&1 | tee "results/rf/logs/$run.log"
  $PY models/rf_cv_predictions.py --run "$run" 2>&1 | tee -a "results/rf/logs/$run.log"
done
echo ALL DONE
