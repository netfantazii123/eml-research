#!/bin/bash
# Commit and push finished results and the DATA-formula cache.
cd "$(dirname "$0")"
git add results results_* cache cache_* aggregate.py 2>/dev/null
git diff --cached --quiet && exit 0
git commit -qm "Stability study: results so far ($(find results -name 'seed_*.json' | wc -l) runs)" \
  -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01KKKrGFQXvU7Qg7WhRixaoT"
for i in 1 2 3 4; do git push -q origin claude/project-thread-x6jf4t && break; sleep $((i*10)); done
