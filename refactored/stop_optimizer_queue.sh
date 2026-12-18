#!/usr/bin/env bash
# Stop the running (or waiting) queue and its workers. The run logs stay; start_optimizer_queue.sh resumes them.
set -eu
cd "$(dirname "$0")"
PID=$(cat results/optimizer_benchmark/queue.pid)
if ! tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null | grep -q optimizer_benchmark.py; then echo "no queue is running"; exit 0; fi
kill -TERM -- "-$PID"
for _ in $(seq 20); do pgrep -g "$PID" > /dev/null || { echo "queue stopped, progress is saved"; exit 0; }; sleep 0.5; done
kill -KILL -- "-$PID"; echo "queue stopped (forced), progress is saved"
