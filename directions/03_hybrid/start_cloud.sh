#!/bin/bash
# (Re)start the direction-3 queue detached. Safe to run again after a container
# restart: finished jobs are skipped, the rest resume from their checkpoints.
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HERE/state"
if pgrep -f "queue_run.py -P" >/dev/null; then echo "queue already running"; exit 0; fi
cd "$HERE/../.."
setsid nohup python "$HERE/queue_run.py" -P "${P:-4}" --cap flappy=${FLAPPY_CAP:-2} --on-done "$HERE/cloud_sync.sh" \
  >> "$HERE/state/queue.log" 2>&1 < /dev/null &
echo "queue started, log: $HERE/state/queue.log"
