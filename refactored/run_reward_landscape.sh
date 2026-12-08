#!/usr/bin/env bash
# Gated chain of the reward landscape study: precompute -> (wait for validation) -> preflight -> study -> analysis.
# Every stage must succeed; on failure the chain stops and writes results/reward_landscape/STATUS.
# Usage (from refactored/): nohup ./run_reward_landscape.sh [validation_pid] > results/reward_landscape/chain.log 2>&1 &
set -u
cd "$(dirname "$0")"
PYTHON=~/miniconda3/envs/fenicsx-env-complex/bin/python
OUT=results/reward_landscape
STATUS=$OUT/STATUS
mkdir -p "$OUT"
export MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true

stage() { echo "$(date '+%F %T') $1" | tee "$STATUS"; }
fail() { stage "FAILED at $1 (see chain.log)"; exit 1; }

stage "precompute running"
$PYTHON -u reward_landscape_study.py --phase precompute || fail precompute

if [ -n "${1:-}" ]; then
  stage "waiting for the validation (pid $1)"
  while kill -0 "$1" 2>/dev/null; do sleep 30; done
fi
$PYTHON - <<'EOF' || fail "validation gates"
import json, sys
report = json.load(open("results/reward_landscape/validation/validation_summary.json"))
print("validation gates:", report["gates"])
sys.exit(0 if report["all_passed"] else 1)
EOF

stage "preflight running"
OMP_NUM_THREADS=1 $PYTHON -u reward_landscape_study.py --phase preflight || fail preflight
stage "study running"
OMP_NUM_THREADS=1 $PYTHON -u reward_landscape_study.py --phase study || fail study
stage "analysis running"
OMP_NUM_THREADS=1 $PYTHON -u reward_landscape_study.py --phase analysis || fail analysis
stage "DONE"
