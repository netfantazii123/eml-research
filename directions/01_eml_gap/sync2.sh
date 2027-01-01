#!/bin/bash
# keeps the container awake while the queue runs and copies results to the
# shared project folder every 10 min, commits+pushes them every 30 min
cd "$(dirname "$0")/../.."
D=directions/01_eml_gap
i=0
while pgrep -f "queue_run.py|chain.sh|after_medium.sh" >/dev/null; do
  sleep 600; i=$((i+1))
  mkdir -p /mnt/project-files/directions/01_eml_gap/
  cp -r $D/results $D/ckpt /mnt/project-files/directions/01_eml_gap/ 2>/dev/null
  if [ $((i % 3)) -eq 0 ]; then
    git add $D/results && git commit -qm "dir1: results sync $(date -u +%FT%TZ)" && \
    for k in 1 2 3 4; do git push -q -u origin claude/project-thread-w5s95q && break; sleep $((k*10)); done
  fi
done
