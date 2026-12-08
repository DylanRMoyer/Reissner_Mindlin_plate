#!/usr/bin/env bash
# Overnight queue 2026-12-07/08 (agreed with Dylan): A1 low-eta precompute (eta 0.005, 1581 frequencies, 97 drive
# points, 5 parallel chunk processes) with A2 validation in parallel -> A2 preflight -> A3 study, analysis, single
# point, difficulty -> B fair-budget comparison (low eta, then the eta = 0.04 reference) -> A3 rectified -> C line
# load (precompute, gate, study).
# Gate rule: if the low-eta validation or preflight fails, every low-eta step is skipped and only the eta = 0.04
# reference of B runs. A failing later step is recorded and the chain continues with the independent steps.
# Usage (from refactored/): nohup ./run_overnight_low_eta.sh > results/reward_landscape_low_eta/chain.log 2>&1 &
set -u
cd "$(dirname "$0")"
PYTHON=~/miniconda3/envs/fenicsx-env-complex/bin/python
OUT=results/reward_landscape_low_eta
STATUS=$OUT/STATUS
mkdir -p "$OUT"
export MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true
FAILED=""
LOW_ETA_OK=1

stage() { echo "$(date '+%F %T') $1" | tee "$STATUS"; }
run_step() {   # name, log file, command...
  local name=$1 logfile=$2; shift 2
  stage "$name running"
  if "$@" > "$logfile" 2>&1; then echo "$(date '+%F %T') $name done"; else
    echo "$(date '+%F %T') $name FAILED (see $logfile)"; FAILED="$FAILED; $name"; return 1; fi
}

# A1 + A2 validation in parallel
stage "A1 precompute (5 processes) + A2 validation running"
OMP_NUM_THREADS=1 $PYTHON -u validate_multi_excitation_reward.py --gamma-plate 0.005 --skip-mesh-check \
  --output-dir $OUT/validation > $OUT/validation.log 2>&1 &
VALIDATION_PID=$!
PIDS=()
for worker in 0 1 2 3 4; do
  LANDSCAPE_VARIANT=low_eta OMP_NUM_THREADS=2 $PYTHON -u reward_landscape_study.py --phase precompute \
    --chunk-worker $worker --chunk-workers 5 > $OUT/precompute_$worker.log 2>&1 &
  PIDS+=($!)
done
for pid in "${PIDS[@]}"; do wait $pid || { LOW_ETA_OK=0; FAILED="$FAILED; A1 precompute worker"; }; done
echo "$(date '+%F %T') A1 precompute finished"
wait $VALIDATION_PID || { LOW_ETA_OK=0; FAILED="$FAILED; A2 validation gates"; }
echo "$(date '+%F %T') A2 validation finished (ok = $LOW_ETA_OK)"

if [ $LOW_ETA_OK = 1 ]; then
  run_step "A2 preflight" $OUT/preflight.log env LANDSCAPE_VARIANT=low_eta OMP_NUM_THREADS=1 \
    $PYTHON -u overnight_low_eta.py --phase preflight || LOW_ETA_OK=0
fi

if [ $LOW_ETA_OK = 1 ]; then
  export LANDSCAPE_VARIANT=low_eta OMP_NUM_THREADS=1
  run_step "A3 study" $OUT/study.log $PYTHON -u reward_landscape_study.py --phase study \
    && run_step "A3 analysis" $OUT/analysis.log $PYTHON -u reward_landscape_study.py --phase analysis
  run_step "A3 single point" $OUT/single_point.log $PYTHON -u reward_landscape_single_point.py \
    && run_step "A3 difficulty" $OUT/difficulty.log $PYTHON -u reward_landscape_difficulty.py \
    && run_step "B fair-budget low eta" $OUT/fair_budget.log $PYTHON -u overnight_low_eta.py --phase fair
  unset LANDSCAPE_VARIANT
fi

run_step "B fair-budget reference (eta 0.04)" $OUT/fair_budget_reference.log env OMP_NUM_THREADS=1 \
  $PYTHON -u overnight_low_eta.py --phase fair

if [ $LOW_ETA_OK = 1 ]; then
  export LANDSCAPE_VARIANT=low_eta OMP_NUM_THREADS=1
  run_step "A3 rectified" $OUT/rectified.log $PYTHON -u reward_landscape_rectified.py
  stage "C line precompute (5 processes) running"
  PIDS=()
  LINE_OK=1
  for worker in 0 1 2 3 4; do
    OMP_NUM_THREADS=2 $PYTHON -u overnight_low_eta.py --phase line-precompute --chunk-worker $worker \
      --chunk-workers 5 > $OUT/line_precompute_$worker.log 2>&1 &
    PIDS+=($!)
  done
  for pid in "${PIDS[@]}"; do wait $pid || { LINE_OK=0; FAILED="$FAILED; C line precompute worker"; }; done
  if [ $LINE_OK = 1 ]; then
    run_step "C line validation" $OUT/line_validation.log $PYTHON -u overnight_low_eta.py --phase line-validate \
      && run_step "C line study" $OUT/line_study.log $PYTHON -u overnight_low_eta.py --phase line-study
  fi
  unset LANDSCAPE_VARIANT
fi

if [ -z "$FAILED" ]; then stage "DONE"; else stage "DONE with failures:$FAILED"; fi
