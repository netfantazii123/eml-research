"""
Tetris garbage series of the stability study on the user's PC (Windows/Linux).

    cd directions\\04_stability
    python run_pc_tetris.py            # start, or resume after a power cut
    python run_pc_tetris.py status

Everything goes to *_pc folders (results_pc, cache_pc, ckpt_pc, queue_pc,
logs_pc), separate from the cloud runs. A killed run loses at most one
generation (per-generation atomic checkpoint; the DATA phase has its own).
Workers: all logical cores minus 2 (override: set STAB_P=16).
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
env = dict(os.environ, STAB_SITE='pc', EML_TETRIS_ENV='garbage',
           OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
P = os.environ.get('STAB_P') or str(max(1, (os.cpu_count() or 4) - 2))
cmd = 'status' if sys.argv[1:] == ['status'] else 'run'
sys.exit(subprocess.call([sys.executable, '-m', 'stab.queue', cmd,
                          os.path.join('jobs', 'tetris.txt'), '-P', P],
                         cwd=HERE, env=env))
