"""
tetris_run.py — the full Tetris pipeline (DATA + GAME) with a GAME-phase variant.

    cd directions/04_stability
    EML_TETRIS_ENV=garbage python -m stab.tetris_run --seed 20 --variant isl4 \
        --dataset ../../seed_study/data/tetris_garbage.npz [--start nooracle]

The DATA phase is seed_study/tetris_seed.py's, unchanged (distill(), config 0,
random.seed(seed)). Its GAME phase call is intercepted: the DATA formula, its
VAL baseline and the state of both random generators at that moment are cached
in cache/tetris_<env>_<start>_s<seed>.json, and the GAME phase is run by
stab.ga with the chosen variant. Later variants of the same seed start from
the cache, so every variant continues from the identical DATA formula and
random state, and the DATA phase is paid once per seed. distill()'s rule "keep
the DATA formula if the GAME result is worse on VAL" is applied as in
distill(), so the pipeline is the one in CONTROLS.md.

Budget (Tetris config): 60 formulas x 3 games x 40 generations of TRAIN
games; VAL = 8 games per new champion. 'base' = 1 population, patience 12.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(HERE))
TASK = os.path.join(ROOT, 'tetris')
sys.path.insert(0, ROOT)
sys.path.insert(0, TASK)
sys.path.insert(0, HERE)

try:                    # the oracle is not used here; only its dataset is read
    import torch  # noqa: F401
except ImportError:     # cloud container without torch: load_dataset is numpy
    from unittest import mock
    for _m in ('torch', 'torch.nn', 'torch.nn.functional', 'torch.optim',
               'torch.distributions'):
        sys.modules[_m] = mock.MagicMock()

import config                                                       # noqa: E402
import eml_distiller as ED                                          # noqa: E402
from dataset_collector import load_dataset, compute_sample_weights  # noqa: E402
from emlcore import FitnessCache, Node                               # noqa: E402
from emlcore.checkpoint import (atomic_write_json, read_json,        # noqa: E402
                                python_rng_state, set_python_rng_state)
from stab import ga                                                  # noqa: E402
from stab.ga import _np_legacy_set, _np_legacy_state                 # noqa: E402

TEST500 = list(range(7000, 7500))          # disjoint from TRAIN/VAL/TEST pools


class TetrisProblem:
    seed_is_candidate = False
    breed_kw = dict(p_mutate=0.5, p_cross=0.85, p_cross_mutate=0.4,
                    tournament_k=4)

    def __init__(self, basis):
        self.basis = basis
        self.mp = config.EML_INGAME_MAX_PLACEMENTS
        self.val_games = config.EML_VAL_GAMES
        self.val_seeds = ED.pool_slice(config.EML_SEED_POOL_VAL, self.val_games)
        self.cache = FitnessCache()

    def score_population(self, trees, seeds):
        return np.asarray(ED._ingame_scores(trees, seeds, self.mp, self.basis,
                                            workers=1, cache=self.cache))

    def score_val(self, tree):
        return ED.score_episodes(tree, self.val_seeds, self.mp)['fitness']

    def train_seeds(self, gen, n):
        return ED.pool_slice(config.EML_SEED_POOL_TRAIN, n, offset=gen * n)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--variant', required=True, choices=sorted(ga.VARIANTS))
    p.add_argument('--start', default='eml', choices=('eml', 'classic', 'nooracle'))
    p.add_argument('--dataset', default=os.path.join(ROOT, 'seed_study', 'data',
                                                     'tetris_garbage.npz'))
    p.add_argument('--test-games', type=int, default=config.EML_TEST_GAMES)
    a = p.parse_args(argv)
    env = config.TETRIS_ENV
    name = f'seed_{a.seed}'
    rel = os.path.join(f'tetris_{env}', a.start, a.variant, name + '.json')
    out = os.path.join(HERE, 'results', rel)
    if os.path.exists(out):
        print('done already', out)
        return
    ckdir = os.path.join(HERE, 'ckpt', os.path.dirname(rel))
    os.makedirs(ckdir, exist_ok=True)
    cpath = os.path.join(HERE, 'cache', f'tetris_{env}_{a.start}_s{a.seed}.json')
    os.makedirs(os.path.dirname(cpath), exist_ok=True)
    basis_name = 'eml' if a.start == 'nooracle' else a.start
    basis = ED.make_basis(basis_name)
    V = ga.for_game(a.variant, config.EML_INGAME_GAMES, config.EML_JOINT_PATIENCE)
    t0 = time.time()

    import fcntl
    lk = open(cpath + '.lock', 'w')
    fcntl.flock(lk, fcntl.LOCK_EX)
    if not os.path.exists(cpath):
        random.seed(a.seed)
        if a.start == 'nooracle':
            atomic_write_json(cpath, {'tree': None, 'base_val': None,
                                      'py_rng': python_rng_state(),
                                      'np_rng': _np_legacy_state(),
                                      'data_sec': 0.0})
        else:
            class _Captured(Exception):
                pass

            def capture(data_tree, **kw):
                bv = ED.score_episodes(data_tree, ED.pool_slice(
                    config.EML_SEED_POOL_VAL, config.EML_VAL_GAMES),
                    config.EML_INGAME_MAX_PLACEMENTS)
                atomic_write_json(cpath, {
                    'tree': data_tree.to_dict(), 'formula': data_tree.to_string(),
                    'base_val': {k: bv[k] for k in ('avg_lines', 'std_lines',
                                                    'fitness')},
                    'py_rng': python_rng_state(), 'np_rng': _np_legacy_state(),
                    'data_sec': time.time() - t0})
                raise _Captured
            ED.evolve_ingame = capture
            features, logits, groups = load_dataset(a.dataset)
            weights = compute_sample_weights(logits, groups)
            dck = os.path.join(HERE, 'ckpt', f'tetris_{env}', a.start, f'data_s{a.seed}')
            try:
                ED.distill(features, logits, weights, groups=groups,
                           depth_penalty_name='medium',
                           data_generations=config.EML_GENERATIONS,
                           data_population=config.EML_POPULATION,
                           joint=True, basis_name=basis_name, verbose=True,
                           checkpoint_dir=dck,
                           resume=dck if os.path.isdir(dck) else None)
            except _Captured:
                pass
    lk.close()
    c = read_json(cpath)
    seed_tree = Node.from_dict(c['tree'], basis) if c['tree'] else None
    set_python_rng_state(c['py_rng'])
    _np_legacy_set(c['np_rng'])
    t1 = time.time()
    g = ga.run(TetrisProblem(basis), basis, seed_tree, V,
               ckpt_path=os.path.join(ckdir, name + '.ckpt.json'), verbose=True)
    game_sec = time.time() - t1
    mp = config.EML_INGAME_MAX_PLACEMENTS
    vs = ED.pool_slice(config.EML_SEED_POOL_VAL, config.EML_VAL_GAMES)
    tree, vr = g['best_tree'], None
    vr = ED.score_episodes(tree, vs, mp)
    kept_data = False
    if seed_tree is not None and vr['avg_lines'] < c['base_val']['avg_lines']:
        tree, vr, kept_data = seed_tree, c['base_val'], True     # as distill()
    test = ED.score_episodes(tree, ED.pool_slice(config.EML_SEED_POOL_TEST,
                                                 a.test_games), mp)
    t500 = ED.score_episodes(tree, TEST500, mp)
    m = ED.static_metrics(tree)
    row = {'task': f'tetris_{env}', 'start': a.start, 'variant': a.variant,
           'variant_params': dict(V), 'seed': a.seed,
           'test': test['avg_lines'], 'test_std': test['std_lines'],
           'test_per_episode': [int(x) for x in test['lines']],
           'test_n_capped': test.get('n_capped'),
           'test500': t500['avg_lines'], 'test500_std': t500['std_lines'],
           'test500_per_episode': [int(x) for x in t500['lines']],
           'val': vr['avg_lines'], 'kept_data_tree': kept_data,
           'generations_run': g['generations_run'],
           'train_episodes': g['train_episodes'], 'val_episodes': g['val_episodes'],
           'restarts': g['restarts'], 'history': g['history'],
           'size': tree.size(), 'transcendental': m['n_transcendental'],
           'data_sec': c['data_sec'], 'game_sec': game_sec,
           'total_sec': time.time() - t0, 'formula': tree.to_string()[:2000]}
    atomic_write_json(out, row)
    print(f"[tetris_{env}/{a.start}/{a.variant} {name}] test {row['test']:.1f} "
          f"test500 {row['test500']:.1f} val {row['val']:.1f} "
          f"ep {row['train_episodes']}+{row['val_episodes']} {game_sec/60:.0f} min",
          flush=True)


if __name__ == '__main__':
    main()
