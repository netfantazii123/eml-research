"""
Medium tasks (Dock, SwingUp, Highway, Forager) for one seed with the hybrid
bases: the same data, budget, GAME phase and TEST episodes as
medium_tasks/run.py (the CONTROLS.md rows), only the basis changes.

Methods (one row each in <out>/<task>/seed_<s>.jsonl):
  <b>_gp     DATA phase only (GA regression on the oracle's ranking targets)
  <b>_task   full pipeline: DATA phase on basis b -> GAME phase
for b in eml, classic, hybrid, hybrid_eq. eml_task / classic_task here must
reproduce the stored medium_tasks/results rows exactly (tests check one).

    python directions/03_hybrid/run_medium.py --task forager --seed 0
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
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import hybrid_basis as HB                                          # noqa: E402
from distill_compare.students import GAFormulaStudent              # noqa: E402
from emlcore import static_metrics                                 # noqa: E402
from medium_tasks import oracle as O, pools                        # noqa: E402
from medium_tasks.game import game_phase                           # noqa: E402
from medium_tasks.run import (DATA_EPISODES, MAX_GROUPS, _Tree,    # noqa: E402
                              fidelity, subsample_groups)
from medium_tasks.tasks import TASKS, play                         # noqa: E402

OUT = os.path.join(HERE, 'results', 'medium')
DEFAULT_METHODS = ('hybrid_gp', 'hybrid_task', 'hybrid_eq_gp', 'hybrid_eq_task')


def read_done(path):
    """Methods already written. A torn last line (killed mid-write) is dropped."""
    if not os.path.exists(path):
        return set()
    good = []
    with open(path) as f:
        for line in f:
            try:
                good.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    with open(path + '.tmp', 'w') as f:
        for r in good:
            f.write(json.dumps(r) + '\n')
    os.replace(path + '.tmp', path)
    return {r['method'] for r in good}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True, choices=sorted(TASKS))
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--methods', default=','.join(DEFAULT_METHODS))
    p.add_argument('--out', default=OUT)
    a = p.parse_args(argv)
    methods = a.methods.split(',')
    for m in methods:
        b = m.rsplit('_', 1)[0]
        if b not in HB.ALL_BASES or m.rsplit('_', 1)[1] not in ('gp', 'task'):
            raise SystemExit(f'unknown method {m!r}')
    task = TASKS[a.task]()
    teacher = O.load(a.task).score_fn()
    out_dir = os.path.join(a.out, a.task)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f'seed_{a.seed}.jsonl')
    done = read_done(out_path)
    if all(m in done for m in methods):
        with open(out_path[:-len('.jsonl')] + '.done', 'w') as f:
            f.write(','.join(methods) + '\n')
        print(f'{out_path}: all methods done')
        return

    # Identical to medium_tasks/run.py: same data episodes, same subsample.
    rng = np.random.default_rng(a.seed)
    data_seeds = pools.slice_(pools.DATA, DATA_EPISODES, a.seed * DATA_EPISODES)
    _, data = play(task, teacher, data_seeds, collect=True, teacher_fn=teacher)
    data = subsample_groups(data, MAX_GROUPS, rng)
    _, held = play(task, teacher, pools.HELDOUT, collect=True, teacher_fn=teacher)
    t_test = play(task, teacher, pools.TEST)
    r_rng = np.random.default_rng(12345)
    r_test = play(task, lambda X: r_rng.random(len(X)), pools.TEST)
    t_mean, r_mean = float(t_test.mean()), float(r_test.mean())
    span = t_mean - r_mean if abs(t_mean - r_mean) > 1e-9 else 1.0

    def write(method, tree, fit_sec, extra=None, scorer=None):
        scorer = scorer or _Tree(tree)
        ret = play(task, scorer.scores, pools.TEST)
        row = {'task': a.task, 'level': task.level, 'method': method,
               'seed': a.seed, 'metric_name': task.metric_name,
               'metric': float(ret.mean()), 'metric_std': float(ret.std(ddof=1)),
               'per_episode': [float(x) for x in ret],
               'teacher_metric': t_mean, 'random_metric': r_mean,
               'pct_of_teacher': 100.0 * (ret.mean() - r_mean) / span,
               'fidelity': fidelity(scorer.scores, held),
               'n_test': len(pools.TEST), 'n_data_rows': int(len(data['X'])),
               'fit_sec': fit_sec, **scorer.complexity(),
               'formula': scorer.describe()[:2000],
               'tree': tree.to_dict(), 'ops': static_metrics(tree)['ops'],
               'p_eml_prior': HB.p_eml(tree.basis),
               **(extra or {})}
        with open(out_path, 'a') as f:
            f.write(json.dumps(row) + '\n')
            f.flush()
            os.fsync(f.fileno())
        print(f"[{a.task} s{a.seed}] {method:15s} {row['metric']:9.2f} "
              f"({row['pct_of_teacher']:6.1f}% of oracle {t_mean:.2f}) "
              f"size {row.get('size')} ops {row['ops']} {fit_sec:.0f}s", flush=True)

    data_trees = {}
    for m in methods:
        if m in done:
            continue
        b, kind = m.rsplit('_', 1)
        t0 = time.time()
        if b not in data_trees:
            random.seed(a.seed)
            np.random.seed(a.seed)
            s = GAFormulaStudent(b, seed=a.seed).fit(
                data['X'], data['T'], kind='rank', groups=data['groups'])
            data_trees[b] = (s, time.time() - t0)
        student, data_sec = data_trees[b]
        seed_tree = student.regs[0].tree
        if kind == 'gp':
            write(m, seed_tree, data_sec, scorer=student)
            continue
        random.seed(a.seed)
        np.random.seed(a.seed)
        g = game_phase(task, seed_tree.basis, seed_tree)
        write(m, g['best_tree'], time.time() - t0,
              {'basis': b, 'val': g['best_val'],
               'game_generations': g['generations_run']})
    if all(m in read_done(out_path) for m in methods):
        with open(out_path[:-len('.jsonl')] + '.done', 'w') as f:
            f.write(','.join(methods) + '\n')


if __name__ == '__main__':
    main()
