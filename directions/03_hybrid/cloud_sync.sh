#!/bin/bash
# After each finished job (queue_run.py --on-done): copy results to the
# project's shared folder and push them to the branch. Cloud-only helper; on
# another machine just run the queue without --on-done.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DEST=/mnt/project-files/hybrid_2026-12
exec 9>"$HERE/state/sync.lock"
flock -n 9 || exit 0
mkdir -p "$DEST"
(cd "$HERE/results" && find . -path '*ckpt_*' -prune -o -type f -print | while read -r f; do
   mkdir -p "$DEST/results/$(dirname "$f")"; cp -u "$f" "$DEST/results/$f"; done) 2>/dev/null || true
cd "$ROOT"
git add directions/03_hybrid/results >/dev/null 2>&1
if ! git diff --cached --quiet; then
  git commit -q -m "Direction 3 (hybrid): results so far ($(ls directions/03_hybrid/results/*/seed_*.json directions/03_hybrid/results/medium/*/seed_*.done 2>/dev/null | wc -l) jobs)" \
    -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" \
    -m "Claude-Session: https://claude.ai/code/session_01KKKrGH2hpbcUwFUr4YTvwy" && \
  for i in 1 2 3 4; do git push -q -u origin claude/project-thread-4hqxss && break; sleep $((i*10)); done
fi
