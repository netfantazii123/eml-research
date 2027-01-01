#!/bin/bash
# (Re)start the direction-3 queue detached. Safe to run again after a container
# restart: finished jobs are skipped, the rest resume from their checkpoints.
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$HERE/state"
if pgrep -f "queue_run.py -P" >/dev/null; then echo "queue already running"; exit 0; fi
cd "$HERE/../.."
# state/only (optional): comma list for --only, e.g. when other seeds run elsewhere.
ONLY=""; [ -f "$HERE/state/only" ] && ONLY="--only $(cat "$HERE/state/only")"
setsid nohup python "$HERE/queue_run.py" -P "${P:-4}" --cap flappy=${FLAPPY_CAP:-2} $ONLY --on-done "$HERE/cloud_sync.sh" \
  >> "$HERE/state/queue.log" 2>&1 < /dev/null &
echo "queue started, log: $HERE/state/queue.log"
