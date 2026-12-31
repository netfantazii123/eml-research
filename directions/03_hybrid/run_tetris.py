"""
One full-budget Tetris run (profile garbage by default) for one GA seed and one
basis: seed_study/tetris_seed.py unchanged (same budget, dataset, TEST games as
the CONTROLS.md rows), with the hybrid bases registered and --resume always on,
so rerunning the same command after a kill continues from the GA checkpoint.

    python directions/03_hybrid/run_tetris.py --seed 20 --basis hybrid \
        --out directions/03_hybrid/results/tetris_garbage_hybrid
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
os.environ.setdefault('EML_TETRIS_ENV', 'garbage')
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'seed_study'))
sys.path.insert(0, ROOT)

import hybrid_basis  # noqa: E402,F401  registers 'hybrid', 'hybrid_eq'
import tetris_seed   # noqa: E402
import config        # noqa: E402  (the tetris config tetris_seed imported)

# Save every 2 generations instead of 10: a GAME generation is ~15-20 s, so a
# power cut costs at most ~40 s. Saving does not touch the RNG or the search.
config.EML_CHECKPOINT_EVERY = 2


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if '--dataset' not in argv:
        argv += ['--dataset', os.path.join(ROOT, 'seed_study', 'data',
                                           'tetris_garbage.npz')]
    if '--resume' not in argv:
        argv.append('--resume')
    # tetris_seed skips a seed whose result file exists; a file torn by a kill
    # mid-write must not count as a result.
    out, seed = argv[argv.index('--out') + 1], argv[argv.index('--seed') + 1]
    res = os.path.join(out, f'seed_{seed}.json')
    if os.path.exists(res):
        try:
            with open(res, encoding='utf-8') as f:
                json.load(f)
        except ValueError:
            os.remove(res)
    tetris_seed.main(argv)


if __name__ == '__main__':
    main()
