#!/bin/bash
# Preregistered isl4 vs base_full series (PREREG_isl4.md). Start or resume.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 EML_TETRIS_ENV=garbage STAB_SITE=confirm
exec python -m stab.queue run jobs/confirm.txt -P ${P:-4}
