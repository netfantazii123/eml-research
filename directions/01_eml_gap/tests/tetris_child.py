"""Child process for test_tetris.py (the task modules are named like
Flappy's, so each game runs in its own interpreter).

    python tetris_child.py MODE CKPT_DIR [KILL_AFTER_GAMES]

MODE: 'orig'   unpatched evolve_ingame
      '<variant>' evolve_ingame with GameHooks for that variant installed
Prints one JSON line: best key, histories, hook state.
"""
import json
import os
import random
import sys

os.environ['EML_TETRIS_ENV'] = 'garbage'
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, 'tetris'), ROOT]

import numpy as np                       # noqa: E402

import config                            # noqa: E402
import eml_distiller as ED               # noqa: E402
from emlcore import search, checkpoint   # noqa: E402
from common import VARIANTS, group_fidelity_fn   # noqa: E402
from tetris_game import GameHooks        # noqa: E402

mode, ck = sys.argv[1], sys.argv[2]
kill_after = int(sys.argv[3]) if len(sys.argv) > 3 else 0

if kill_after:
    orig_fit = ED._ingame_fitness
    calls = [0]

    def dying(*a, **k):
        calls[0] += 1
        if calls[0] > kill_after:
            os._exit(137)                # a power cut, mid-generation
        return orig_fit(*a, **k)
    ED._ingame_fitness = dying

GENS = 6
KW = dict(generations=GENS, elitism=2, n_games=1, max_placements=40,
          val_games=2, patience=0, verbose=False)

basis = ED.make_basis('eml')
random.seed(1)
seed_tree = search.random_tree(basis, max_depth=3, force_op=True)

hooks = None
pop = 10
if mode != 'orig':
    spec = dict(VARIANTS[mode])
    if spec.get('const'):
        spec['const'] = {'m': 2, 'steps': 2, 'sigma': 0.3}
        pop = 10 - 4
    fid = norm = None
    if spec.get('mixed'):
        d = np.load(os.path.join(ROOT, 'seed_study', 'data',
                                 'tetris_garbage.npz'))
        fid = group_fidelity_fn(d['features'], d['logits'], d['groups'],
                                max_groups=150, seed=0)
        norm = (0.0, 2000.0)
    hooks = GameHooks(spec, fid=fid, norm=norm, generations=GENS).install()

res_from = ck if (ck != '-' and checkpoint.list_points(ck)) else None
random.seed(3)
r = ED.evolve_ingame(seed_tree, population_size=pop, basis=basis,
                     checkpoint_dir=None if ck == '-' else ck,
                     resume=res_from, **KW)
print(json.dumps({'key': r['best_tree'].key(), 'history': r['history'],
                  'val_history': r['val_history'],
                  'val': r['val_result']['fitness'],
                  'state': hooks.state if hooks else None,
                  'resumed': res_from is not None}))
