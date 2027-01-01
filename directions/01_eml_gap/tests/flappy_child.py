"""Child process for test_flappy.py.

    python flappy_child.py MODE CKPT [KILL_AFTER_GAMES]

MODE: 'orig' / 'orig_nooracle'  the original evolve_eml
      'ckpt' / 'ckpt_nooracle'  evolve_eml_ckpt, options off
      'const_mixed'             evolve_eml_ckpt with both options
Prints one JSON line.
"""
import json
import os
import random
import sys

os.environ['EML_FLAPPY_ENV'] = 'ramp'
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, os.path.join(ROOT, 'flappy_bird_with_ai'), ROOT]

import numpy as np                       # noqa: E402

import config                            # noqa: E402
import eml_distiller as ED               # noqa: E402
from common import binary_fidelity_fn    # noqa: E402
from flappy_evolve import evolve_eml_ckpt   # noqa: E402

mode, ck = sys.argv[1], sys.argv[2]
kill_after = int(sys.argv[3]) if len(sys.argv) > 3 else 0

config.EML_INGAME_GAMES = 1
config.EML_VAL_GAMES = 2
config.GA_MAX_FRAMES = 400
if kill_after:
    orig_fit = ED._ingame_fitness
    calls = [0]

    def dying(*a, **k):
        calls[0] += 1
        if calls[0] > kill_after:
            os._exit(137)                # a power cut, mid-generation
        return orig_fit(*a, **k)
    ED._ingame_fitness = dying

rs = np.random.default_rng(0)
states = rs.random((400, 4)).astype(np.float32)
targets = 1.0 / (1.0 + np.exp(-(states[:, 0] - states[:, 1]) * 6))
KW = dict(mode='sigmoid', depth_penalty_name='medium', generations=20,
          population_size=12, elitism=2, patience=6, verbose=False,
          data_fraction=0.0 if mode.endswith('nooracle') else None)

random.seed(8)
np.random.seed(8)
if mode.startswith('orig'):
    r = ED.evolve_eml(states, targets, **KW)
elif mode.startswith('ckpt'):
    r = evolve_eml_ckpt(states, targets, ckpt_path=ck, **KW)
else:
    fid = binary_fidelity_fn(states, targets, max_rows=200, seed=0)
    r = evolve_eml_ckpt(states, targets, ckpt_path=ck,
                        const_opt={'m': 2, 'steps': 2, 'sigma': 0.3},
                        mixed={'lam': 0.5, 'anneal': 0.5}, fid=fid,
                        norm=(0.0, 3000.0), **KW)
print(json.dumps({'key': r['best_tree'].key(), 'history': r['history'],
                  'val': r['val_result'], 'stop': r['stop_reason'],
                  'episodes': r.get('episodes'), 'accept': r.get('const_accept'),
                  'resumed_at': r.get('resumed_at')}))
