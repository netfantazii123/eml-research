"""
medium.py — one (task, start, variant, seed) run of the stability study.

    python -m stab.medium --task forager --start eml --variant isl4 --seed 3

start:
  eml       full pipeline: DATA phase (EML GA on oracle demonstrations of this
            seed, exactly as medium_tasks/run.py) -> GAME phase
  classic   the same on the classical basis
  nooracle  GAME phase from random EML trees (control)

The DATA-phase formula of (task, basis, data seed) is computed once and cached
in cache/, so all variants of one seed continue from the same formula and
differ only in the GAME phase. --game-seed (default = --seed) sets the GA
random stream of the GAME phase alone, which lets the study separate the
DATA-seed and the GAME-seed parts of the spread.

Result: results/<task>/<start>/<variant>/seed_<s>[_g<g>].json, written
atomically; a run whose result exists is skipped. Checkpoint per generation
in ckpt/ (same name), resumed automatically.

Reported numbers: TEST (the same 50 episodes as CONTROLS.md, comparable) and
TEST500 (500 further episodes, seeds 60000.., never used anywhere else) to
measure how much of the spread is evaluation noise.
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
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from emlcore import Node, make_basis, static_metrics                # noqa: E402
from emlcore.checkpoint import atomic_write_json, read_json       # noqa: E402
from medium_tasks import oracle as O, pools                         # noqa: E402
from medium_tasks.game import _score_population, score_tree         # noqa: E402
from medium_tasks.run import DATA_EPISODES, MAX_GROUPS, subsample_groups  # noqa: E402
from medium_tasks.tasks import TASKS, play                          # noqa: E402
from stab import ga                                                 # noqa: E402

TEST500 = list(range(60_000, 60_500))
VAL_GAMES = 16


class MediumProblem:
    val_games = VAL_GAMES

    def __init__(self, task):
        self.task = task
        self.val_seeds = pools.VAL[:VAL_GAMES]

    def score_population(self, trees, seeds):
        return _score_population(self.task, trees, seeds)

    def score_val(self, tree):
        return float(score_tree(self.task, tree, self.val_seeds).mean())

    def train_seeds(self, gen, n):
        return pools.slice_(pools.TRAIN, n, gen * n)


def data_tree(task_name, basis_name, seed):
    """DATA-phase formula for this seed, as medium_tasks/run.py computes it."""
    path = os.path.join(HERE, 'cache', f'{task_name}_{basis_name}_s{seed}.json')
    F = len(TASKS[task_name].feature_names)
    basis = make_basis(basis_name, F, max_depth=6)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    import fcntl
    with open(path + '.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)      # one worker fits, the others wait
        if os.path.exists(path):
            d = read_json(path)
            return Node.from_dict(d['tree'], basis), d['fit_sec']
        return _fit_data_tree(task_name, basis_name, seed, basis, path)


def _fit_data_tree(task_name, basis_name, seed, basis, path):
    from distill_compare.students import make_student
    task = TASKS[task_name]()
    teacher = O.load(task_name).score_fn()
    rng = np.random.default_rng(seed)
    data_seeds = pools.slice_(pools.DATA, DATA_EPISODES, seed * DATA_EPISODES)
    _, data = play(task, teacher, data_seeds, collect=True, teacher_fn=teacher)
    data = subsample_groups(data, MAX_GROUPS, rng)
    name = 'eml_data' if basis_name == 'eml' else 'classic_gp'
    random.seed(seed)
    np.random.seed(seed)
    t0 = time.time()
    s = make_student(name, seed=seed).fit(data['X'], data['T'], kind='rank',
                                          groups=data['groups'])
    tree = s.regs[0].tree
    fit_sec = time.time() - t0
    atomic_write_json(path, {'tree': tree.to_dict(), 'fit_sec': fit_sec,
                             'formula': tree.to_string()})
    return Node.from_dict(tree.to_dict(), basis), fit_sec


def tag(seed, game_seed):
    return f'seed_{seed}' if game_seed == seed else f'seed_{seed}_g{game_seed}'


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True, choices=sorted(TASKS))
    p.add_argument('--start', required=True, choices=('eml', 'classic', 'nooracle'))
    p.add_argument('--variant', required=True, choices=sorted(ga.VARIANTS))
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--game-seed', type=int, default=None)
    p.add_argument('--stop-after', type=int, default=None)
    p.add_argument('--verbose', action='store_true')
    a = p.parse_args(argv)
    gs = a.seed if a.game_seed is None else a.game_seed
    name = tag(a.seed, gs)
    rel = os.path.join(a.task, a.start, a.variant, name + '.json')
    out = os.path.join(HERE, 'results', rel)
    if os.path.exists(out):
        print('done already', out)
        return
    ckpt = os.path.join(HERE, 'ckpt', rel)
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    task = TASKS[a.task]()
    F = len(task.feature_names)
    t0 = time.time()
    data_sec = 0.0
    if a.start == 'nooracle':
        basis = make_basis('eml', F, task.feature_names, max_depth=6)
        seed_tree = None
    else:
        seed_tree, data_sec = data_tree(a.task, a.start, a.seed)
        basis = seed_tree.basis
    random.seed(gs)
    np.random.seed(gs)
    t1 = time.time()
    g = ga.run(MediumProblem(task), basis, seed_tree, ga.VARIANTS[a.variant],
               ckpt_path=ckpt, verbose=a.verbose, stop_after=a.stop_after)
    game_sec = time.time() - t1
    tree = g['best_tree']
    test = score_tree(task, tree, pools.TEST)
    test500 = score_tree(task, tree, TEST500)
    teacher = O.load(a.task).score_fn()
    # oracle and random references (same as medium_tasks/run.py)
    t_test = play(task, teacher, pools.TEST)
    r_rng = np.random.default_rng(12345)
    r_test = play(task, lambda X: r_rng.random(len(X)), pools.TEST)
    t_mean, r_mean = float(t_test.mean()), float(r_test.mean())
    span = t_mean - r_mean if abs(t_mean - r_mean) > 1e-9 else 1.0
    m = static_metrics(tree)
    row = {'task': a.task, 'start': a.start, 'variant': a.variant,
           'variant_params': dict(ga.VARIANTS[a.variant]),
           'seed': a.seed, 'game_seed': gs,
           'test': float(test.mean()), 'test_std': float(test.std(ddof=1)),
           'test_per_episode': [float(x) for x in test],
           'test500': float(test500.mean()),
           'test500_std': float(test500.std(ddof=1)),
           'pct_of_teacher': 100.0 * (test.mean() - r_mean) / span,
           'pct500_of_teacher': 100.0 * (test500.mean() - r_mean) / span,
           'teacher_metric': t_mean, 'random_metric': r_mean,
           'val': g['best_val'], 'generations_run': g['generations_run'],
           'train_episodes': g['train_episodes'],
           'val_episodes': g['val_episodes'], 'restarts': g['restarts'],
           'history': g['history'], 'size': m['nodes'],
           'transcendental': m['n_transcendental'],
           'data_fit_sec': data_sec, 'game_sec': game_sec,
           'total_sec': time.time() - t0, 'formula': tree.to_string()[:2000]}
    atomic_write_json(out, row)
    print(f"[{a.task}/{a.start}/{a.variant} {name}] test {row['test']:.2f} "
          f"({row['pct_of_teacher']:.1f}%) test500 {row['test500']:.2f} "
          f"val {row['val']:.2f} ep {row['train_episodes']}+{row['val_episodes']} "
          f"{game_sec:.0f}s", flush=True)


if __name__ == '__main__':
    main()
