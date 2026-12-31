#!/bin/bash
# Start or resume the short check (safe to run again after any crash/restart).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec python -m stab.queue run jobs/stage_a.txt -P ${P:-4}
