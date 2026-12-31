#!/bin/bash
# Keeps the container busy while queues run and pushes finished results.
# Usage: bash directions/02_no_oracle/autosave.sh <minutes>
cd "$(dirname "$0")/../.." || exit 1
BR=$(git rev-parse --abbrev-ref HEAD)
END=$(( $(date +%s) + ${1:-110}*60 ))
while [ "$(date +%s)" -lt "$END" ]; do
  sleep 600
  git add directions/02_no_oracle/results 2>/dev/null
  if ! git diff --cached --quiet -- directions/02_no_oracle/results; then
    n=$(git diff --cached --name-only | wc -l)
    git commit -q -m "02_no_oracle: autosave $n result files" -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -m "Claude-Session: https://claude.ai/code/session_01KKKrGCz1yYip8sH2sprieD" -- directions/02_no_oracle/results \
      && for i in 1 2 3 4; do git push -q -u origin "$BR" && break; sleep $((i*15)); done
  fi
  pgrep -f queue_runner.py >/dev/null || echo "$(date +%T) no queue running"
done
