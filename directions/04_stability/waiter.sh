#!/bin/bash
# Keeps the container awake, relaunches the queue if it died (restart, crash),
# mirrors results to the project folder. Run in the background for <= 2 h.
cd "$(dirname "$0")"
JOBS=${1:-jobs/short.txt}; RUN=${2:-./run_short.sh}
MIRROR=/mnt/project-files/stability_2026-12
end=$(( $(date +%s) + ${DUR:-7000} ))
while [ $(date +%s) -lt $end ]; do
  if ! pgrep -f "stab.queue run $JOBS" >/dev/null; then
    left=$(python -m stab.queue status $JOBS | grep -o '[0-9]*/[0-9]*' | awk -F/ '{print $2-$1}')
    [ "$left" != "0" ] && { echo "$(date) relaunch ($left left)"; nohup $RUN >> logs/queue_$(basename $JOBS .txt).out 2>&1 & }
  fi
  mkdir -p $MIRROR && cp -ru results cache $MIRROR/ 2>/dev/null
  python -m stab.queue status $JOBS
  sleep 300
done
