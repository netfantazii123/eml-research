"""
run_medium.py — one (variant, task, seed) of direction 1 on a medium task.

    python directions/01_eml_gap/run_medium.py --variant eml_const --task dock --seed 0

Pipeline = medium_tasks.run's eml_task / classic_task / nooracle_task: the same
DATA episodes, the same DATA-phase GA (distill_compare GAFormulaStudent), the
same GAME-phase budget, the same TEST pool. A variant only changes what its
spec below says. Writes results/medium/<variant>/<task>/seed_<s>.json
atomically; the GAME phase checkpoints every generation to
ckpt/medium/<variant>/<task>/seed_<s>.json, so re-running the same command
after a crash resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from emlcore import make_basis, static_metrics                     # noqa: E402
from emlcore.node import Node                                      # noqa: E402
from distill_compare.students import make_student                 # noqa: E402
from medium_tasks import oracle as O, pools                         # noqa: E402
from medium_tasks.run import (DATA_EPISODES, MAX_GROUPS, fidelity,   # noqa: E402
                              subsample_groups, _Tree)
from medium_tasks.tasks import TASKS, play                          # noqa: E402
from gap_game import game_phase_ext, atomic_write_json              # noqa: E402
import variants_ops                                                 # noqa: E402
from distill_compare.students import GAFormulaStudent               # noqa: E402
variants_ops.register()

RESULTS = os.path.join(HERE, 'results', 'medium')
CKPT = os.path.join(HERE, 'ckpt', 'medium')

# basis: formula language; oracle: DATA phase warm start or random trees;
# depth: max tree depth in both phases; const / mixed: gap_game options.
CONST = {'m': 4, 'steps': 6, 'sigma': 0.3}
VARIANTS = {
    'eml':               dict(basis='eml', oracle=True),
    'classic':           dict(basis='classic', oracle=True),
    'nooracle_eml':      dict(basis='eml', oracle=False),
    'nooracle_classic':  dict(basis='classic', oracle=False),
    'eml_d8':            dict(basis='eml', oracle=True, depth=8),
    'eml_const':         dict(basis='eml', oracle=True, const=CONST),
    'classic_const':     dict(basis='classic', oracle=True, const=CONST),
    'eml_mixed':         dict(basis='eml', oracle=True,
                              mixed={'lam': 0.5, 'anneal': 0.5}),
    'eml_mixed_fixed':   dict(basis='eml', oracle=True,
                              mixed={'lam': 0.5, 'anneal': None}),
    'classic_mixed':     dict(basis='classic', oracle=True,
                              mixed={'lam': 0.5, 'anneal': 0.5}),
    'eml_const_mixed':   dict(basis='eml', oracle=True, const=CONST,
                              mixed={'lam': 0.5, 'anneal': 0.5}),
    # stage 2: where does EML lose? (diagnostic operators, deeper trees)
    'emlodd':            dict(basis='eml_odd', oracle=True),
    'nooracle_emlodd':   dict(basis='eml_odd', oracle=False),
    'emlodd_const_mixed': dict(basis='eml_odd', oracle=True, const=CONST,
                               mixed={'lam': 0.5, 'anneal': 0.5}),
    'eml_d8_const_mixed': dict(basis='eml', oracle=True, depth=8, const=CONST,
                               mixed={'lam': 0.5, 'anneal': 0.5}),
    'nooracle_eml_d8':   dict(basis='eml', oracle=False, depth=8),
    'classic_const_mixed': dict(basis='classic', oracle=True, const=CONST,
                                mixed={'lam': 0.5, 'anneal': 0.5}),
}


def tree_diag(tree, X):
    """Static and numeric diagnostics of a formula on states X."""
    m = static_metrics(tree)
    nodes = []

    def walk(n):
        nodes.append(n)
        for c in n.children:
            walk(c)
    walk(tree)
    n_const = sum(1 for n in nodes if n.kind == 'const')
    sat = []
    with np.errstate(all='ignore'):
        for n in nodes:
            if n.kind == 'op' and n.op.name in ('eml', 'exp', 'eml_odd', 'eml_slog'):
                a = n.children[0].evaluate_batch(X)
                sat.append(float(np.mean(np.abs(a) >= 10.0)))
    with np.errstate(all='ignore'):
        out = tree.evaluate_batch(X)
    return {'nodes': m['nodes'], 'depth': m['depth'], 'n_const': n_const,
            'n_transcendental': m['n_transcendental'],
            'clamp_sat_mean': float(np.mean(sat)) if sat else 0.0,
            'clamp_sat_max': float(np.max(sat)) if sat else 0.0,
            'out_finite': float(np.mean(np.isfinite(out)))}


def run(variant, task_name, seed, verbose=False):
    spec = VARIANTS[variant]
    out_path = os.path.join(RESULTS, variant, task_name, f'seed_{seed}.json')
    if os.path.exists(out_path):
        return json.load(open(out_path))
    t0 = time.time()
    task = TASKS[task_name]()
    teacher = O.load(task_name).score_fn()
    rng = np.random.default_rng(seed)
    data_seeds = pools.slice_(pools.DATA, DATA_EPISODES, seed * DATA_EPISODES)
    _, data = play(task, teacher, data_seeds, collect=True, teacher_fn=teacher)
    data = subsample_groups(data, MAX_GROUPS, rng)
    _, held = play(task, teacher, pools.HELDOUT, collect=True, teacher_fn=teacher)
    t_test = float(play(task, teacher, pools.TEST).mean())
    r_rng = np.random.default_rng(12345)
    r_test = float(play(task, lambda X: r_rng.random(len(X)), pools.TEST).mean())
    span = t_test - r_test if abs(t_test - r_test) > 1e-9 else 1.0

    F = len(task.feature_names)
    depth = spec.get('depth', 6)
    seed_tree, data_sec = None, 0.0
    if spec['oracle']:
        name = {'eml': 'eml_data', 'classic': 'classic_gp'}.get(spec['basis'])
        random.seed(seed)
        np.random.seed(seed)
        td = time.time()
        st = (make_student(name, seed=seed, max_depth=depth) if name else
              GAFormulaStudent(spec['basis'], seed=seed, max_depth=depth))
        s = st.fit(
            data['X'], data['T'], kind='rank', groups=data['groups'])
        data_sec = time.time() - td
        seed_tree = s.regs[0].tree
        basis = seed_tree.basis
    else:
        basis = make_basis(spec['basis'], F, task.feature_names, max_depth=depth)

    norm = None
    if spec.get('mixed'):
        rv = np.random.default_rng(777)
        lo = float(play(task, lambda X: rv.random(len(X)),
                        pools.VAL[:16]).mean())
        hi = float(play(task, teacher, pools.VAL[:16]).mean())
        norm = (lo, hi if abs(hi - lo) > 1e-9 else lo + 1.0)

    random.seed(seed)
    np.random.seed(seed)
    ck = os.path.join(CKPT, variant, task_name, f'seed_{seed}.json')
    g = game_phase_ext(task, basis, seed_tree, const_opt=spec.get('const'),
                       mixed=spec.get('mixed'), data=data, norm=norm,
                       ckpt_path=ck, verbose=verbose)
    tree = g['best_tree']
    sc = _Tree(tree)
    ret = play(task, sc.scores, pools.TEST)
    row = {'variant': variant, 'task': task_name, 'level': task.level,
           'seed': seed, 'spec': spec, 'metric_name': task.metric_name,
           'metric': float(ret.mean()), 'metric_std': float(ret.std(ddof=1)),
           'per_episode': [float(x) for x in ret],
           'teacher_metric': t_test, 'random_metric': r_test,
           'pct_of_teacher': 100.0 * (ret.mean() - r_test) / span,
           'fidelity': fidelity(sc.scores, held), 'val': g['best_val'],
           'game_generations': g['generations_run'],
           'train_episodes': g['episodes'], 'const_accept': g['const_accept'],
           'history': g['history'],
           'data_tree': None if seed_tree is None else seed_tree.to_dict(),
           'tree': tree.to_dict(), 'formula': tree.to_string()[:2000],
           'diag': tree_diag(tree, held['X']),
           'data_sec': data_sec, 'fit_sec': time.time() - t0}
    atomic_write_json(out_path, row)
    print(f"[{variant} {task_name} s{seed}] {row['metric']:9.2f} "
          f"({row['pct_of_teacher']:6.1f}%) gens {row['game_generations']} "
          f"eps {row['train_episodes']} {row['fit_sec']:.0f}s", flush=True)
    return row


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--variant', required=True, choices=sorted(VARIANTS))
    p.add_argument('--task', required=True, choices=sorted(TASKS))
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--verbose', action='store_true')
    a = p.parse_args(argv)
    run(a.variant, a.task, a.seed, a.verbose)


if __name__ == '__main__':
    main()
