#!/usr/bin/env bash
# Start or resume one night of optimizer_benchmark.py in the background, independent of the terminal.
# Usage (from anywhere): ./start_optimizer_queue.sh NIGHT [START_TIME, e.g. 17:00] [--dry-run]
set -eu
exec 2>&1
cd "$(dirname "$0")"
NIGHT=$1; START_TIME=now; EXTRA=""
shift
for argument in "$@"; do if [ "$argument" = --dry-run ]; then EXTRA=--dry-run; else START_TIME=$argument; fi; done
OUT=results/optimizer_benchmark
mkdir -p "$OUT"
OLD_PID=$(cat "$OUT/queue.pid" 2>/dev/null || echo none)
if tr '\0' ' ' 2>/dev/null < "/proc/$OLD_PID/cmdline" | grep -q optimizer_benchmark.py; then
  echo "a queue is already running or waiting (stop it with ./stop_optimizer_queue.sh)"; exit 1; fi
DELAY=$(( $(date -d "$START_TIME" +%s) - $(date +%s) ))
if [ "$DELAY" -lt 0 ]; then DELAY=0; fi
export LANDSCAPE_VARIANT=low_eta OMP_NUM_THREADS=1 MPLBACKEND=Agg PYVISTA_OFF_SCREEN=true
setsid nohup bash -c "echo \$\$ > $OUT/queue.pid; sleep $DELAY; exec $HOME/miniconda3/envs/fenicsx-env-complex/bin/python -u \
optimizer_benchmark.py --phase queue --night $NIGHT $EXTRA" >> "$OUT/queue_$NIGHT$EXTRA.log" 2>&1 < /dev/null &
echo "queue $NIGHT $EXTRA starts in $DELAY s; log: $PWD/$OUT/queue_$NIGHT$EXTRA.log"
