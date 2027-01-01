#!/bin/bash
# Start or resume the Tetris garbage queue (safe to run again after any crash/restart).
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 EML_TETRIS_ENV=garbage
exec python -m stab.queue run jobs/tetris.txt -P ${P:-2}
