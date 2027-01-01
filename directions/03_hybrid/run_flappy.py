"""
One full-budget Flappy run (profile ramp by default) for one GA seed and one
basis, scored on TEST, with checkpoints. Same budget, oracle, dataset and TEST
layouts as seed_study/flappy_seed.py (the CONTROLS.md rows), but:

  * --basis takes eml, classic, hybrid, hybrid_eq;
  * the GA saves its state every 5 generations into <out>/ckpt_<seed>/ and a
    rerun of the same command resumes from it (no flag needed);
  * the result json also stores the operator counts of the formula.

    python directions/03_hybrid/run_flappy.py --seed 0 --basis hybrid \
        --out directions/03_hybrid/results/flappy_ramp_hybrid
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
os.environ.setdefault('EML_FLAPPY_ENV', 'ramp')
TASK = os.path.join(ROOT, 'flappy_bird_with_ai')
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'seed_study'))
sys.path.insert(0, ROOT)
sys.path.insert(0, TASK)

import numpy as np                                     # noqa: E402

import hybrid_basis as HB                              # noqa: E402  registers names
import config                                          # noqa: E402
import eml_distiller as ED                             # noqa: E402
from emlcore import make_basis as core_make_basis, static_metrics, pool_slice  # noqa: E402
from benchmark import test_agent_score                 # noqa: E402
import flappy_seed as FS                               # noqa: E402
from flappy_ckpt import evolve_eml_ckpt                # noqa: E402


def task_basis(name):
    def make(max_depth=None, max_nodes=None):
        return core_make_basis(
            name, config.STATE_SIZE, ED.VAR_NAMES,
            max_depth=config.EML_MAX_DEPTH if max_depth is None else max_depth,
            epsilon=config.EML_EPSILON, clamp=config.EML_CLAMP,
            max_nodes=max_nodes)
    return make


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--basis', required=True, choices=HB.ALL_BASES)
    p.add_argument('--oracle', default=os.path.join(TASK, 'models', 'ramp_ga.pt'))
    p.add_argument('--dataset', default=os.path.join(HERE, 'data', 'flappy_ramp.npz'))
    p.add_argument('--penalty', default='medium')
    p.add_argument('--test-games', type=int, default=config.EML_TEST_GAMES)
    p.add_argument('--no-oracle', action='store_true')
    a = p.parse_args(argv)
    a.out = os.path.abspath(a.out)
    a.dataset = os.path.abspath(a.dataset)
    os.makedirs(a.out, exist_ok=True)
    res_path = os.path.join(a.out, f'seed_{a.seed}.json')
    if os.path.exists(res_path):
        print(f'{res_path} exists, skipping')
        return
    config.EML_BASIS = a.basis
    make = task_basis(a.basis)
    ED.make_basis = make                 # anything in the task that rebuilds it
    os.chdir(TASK)
    states, targets = FS.get_dataset(a.oracle, a.dataset)

    random.seed(a.seed)
    np.random.seed(a.seed)
    t0 = time.time()
    res = evolve_eml_ckpt(states.astype(np.float32), targets, mode='sigmoid',
                          depth_penalty_name=a.penalty, verbose=True,
                          data_fraction=0.0 if a.no_oracle else None,
                          checkpoint_dir=os.path.join(a.out, f'ckpt_{a.seed}'),
                          signature={'seed': a.seed, 'profile': config.FLAPPY_ENV},
                          make_basis=make)
    tree = res['best_tree']
    seeds = pool_slice(config.EML_SEED_POOL_TEST, a.test_games)
    scores = test_agent_score(ED.EMLAgent(tree), seeds=seeds)
    val = res.get('val_result') or {}
    out = {
        'task': 'flappy', 'ga_seed': a.seed, 'penalty': a.penalty,
        'profile': config.FLAPPY_ENV, 'basis': a.basis,
        'p_eml_prior': HB.p_eml(tree.basis),
        'no_oracle': bool(a.no_oracle),
        'oracle': os.path.relpath(os.path.abspath(a.oracle), ROOT),
        'budget': {'population': config.EML_POPULATION,
                   'generations': config.EML_GENERATIONS,
                   'patience': config.EML_PATIENCE,
                   'dataset_episodes': config.EML_DATASET_EPISODES},
        'dataset_size': int(len(states)),
        'val_score': val.get('avg_score'),
        'test_score': float(np.mean(scores)),
        'test_std': float(np.std(scores, ddof=1)),
        'test_per_game': [int(s) for s in scores],
        'test_seeds': [int(s) for s in seeds],
        'size': tree.size(), 'depth': tree.depth(),
        'nvars': tree.n_unique_vars(), 'formula': tree.to_string(),
        'tree': tree.to_dict(), 'static': static_metrics(tree),
        'stop_reason': res.get('stop_reason'),
        'generations_run': len(res.get('history') or []),
        'resumed_from_gen': res['resumed_from_gen'],
        'fit_sec': res['elapsed'], 'wall_sec_this_process': time.time() - t0,
    }
    tmp = res_path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)
    os.replace(tmp, res_path)
    print(f'seed {a.seed} [{a.basis}]: VAL {out["val_score"]}  TEST '
          f'{out["test_score"]:.1f} ± {out["test_std"]:.1f}  size {out["size"]}  '
          f'{res["elapsed"]/60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
