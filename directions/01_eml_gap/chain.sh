#!/bin/bash
# run job files one after another (each resumable); usage: chain.sh f1 f2 ...
cd "$(dirname "$0")/../.."
while pgrep -f "queue_run.py.*medium_stage1" >/dev/null; do sleep 30; done
for f in "$@"; do
  python directions/01_eml_gap/queue_run.py "$f" -P 4 >> "${f%.txt}.out" 2>&1
done
