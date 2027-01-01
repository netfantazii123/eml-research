#!/bin/bash
# start the games queue once the medium chain has finished (resumable)
cd "$(dirname "$0")/../.."
while pgrep -f "chain.sh" >/dev/null; do sleep 30; done
python directions/01_eml_gap/queue_run.py directions/01_eml_gap/jobs/games_stage2.txt -P 4 >> directions/01_eml_gap/jobs/games_stage2.out 2>&1
