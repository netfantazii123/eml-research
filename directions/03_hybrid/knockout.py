"""
knockout.py — does an EML node in a hybrid formula carry weight?

For every final hybrid formula of the medium tasks (both priors, all seeds),
each LIVE operator node (after constant folding, so it depends on a variable)
is knocked out in turn: its subtree is replaced by the constant equal to its
mean over the oracle's held-out states. The formula is then played on the 32
VAL episodes (analysis only, nothing is selected on it) and the loss is
measured as a share of the formula's own margin over a random policy:

    loss = (score_full - score_knocked) / (score_full - score_random)

1 = the formula is as bad as random without this node, 0 = the node does not
matter (for a ranking policy, a subtree that only shifts all candidates by the
same amount is exactly such a node). Nodes are grouped by operator, and the
question is whether EML nodes matter more or less than classic ones.

    python directions/03_hybrid/knockout.py     # -> results/knockout.json, .md
"""
from __future__ import annotations

import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import hybrid_basis  # noqa: E402,F401
from emlcore import make_basis, Node  # noqa: E402
from emlcore.search import fold_constants, collect_nodes  # noqa: E402
from medium_tasks import oracle as O, pools  # noqa: E402
from medium_tasks.game import score_tree  # noqa: E402
from medium_tasks.tasks import TASKS, play  # noqa: E402

RES = os.path.join(HERE, 'results')


def main():
    rows_out = []
    for tname in ('dock', 'swingup', 'highway', 'forager'):
        task = TASKS[tname]()
        teacher = O.load(tname).score_fn()
        _, held = play(task, teacher, pools.HELDOUT, collect=True, teacher_fn=teacher)
        Xh = held['X']
        val = pools.VAL
        rr = np.random.default_rng(12345)
        rand = float(play(task, lambda X: rr.random(len(X)), val).mean())
        F = len(task.feature_names)
        for b in ('hybrid', 'hybrid_eq'):
            basis = make_basis(b, F, task.feature_names, max_depth=6)
            for s in range(10):
                p = os.path.join(RES, 'medium', tname, f'seed_{s}.jsonl')
                rows = [json.loads(l) for l in open(p)]
                r = next(x for x in rows if x['method'] == f'{b}_task')
                tree = fold_constants(Node.from_dict(r['tree'], basis))
                full = float(score_tree(task, tree, val).mean())
                margin = full - rand
                nodes = [n for n in collect_nodes(tree) if n.kind == 'op']
                for i, n in enumerate(nodes):
                    t2 = tree.clone()
                    target = [m for m in collect_nodes(t2) if m.kind == 'op'][i]
                    with np.errstate(all='ignore'):
                        v = n.evaluate_batch(Xh)
                    v = v[np.isfinite(v)]
                    c = float(np.clip(v.mean(), -1e6, 1e6)) if len(v) else 0.0
                    target.become(Node.const(basis, c))
                    ko = float(score_tree(task, t2, val).mean())
                    rows_out.append({'task': tname, 'basis': b, 'seed': s,
                                     'op': n.op.name, 'subtree_size': n.size(),
                                     'full': full, 'knocked': ko,
                                     'loss': (full - ko) / margin if abs(margin) > 1e-9
                                     else float('nan')})
                print(tname, b, s, 'nodes', len(nodes), flush=True)
    with open(os.path.join(RES, 'knockout.json'), 'w') as f:
        json.dump(rows_out, f)
    # Summary: mean loss per operator, EML vs classic, per basis and task.
    L = ['# Нокаут узлов в гибридных формулах (средние задачи, VAL 32 эпизода)\n',
         'Потеря = доля преимущества формулы над случайной политикой, которая '
         'пропадает, если поддерево узла заменить константой (его средним). '
         'Считаются только живые узлы (зависящие от переменных).\n',
         '| задача | базис | EML: узлов, средняя потеря, доля узлов с потерей > 0.1 | '
         'классика: узлов, средняя потеря, доля > 0.1 |', '|---|---|---|---|']
    g = collections.defaultdict(list)
    for r in rows_out:
        if np.isfinite(r['loss']):
            g[(r['task'], r['basis'], r['op'] == 'eml')].append(r['loss'])
    for t in ('dock', 'swingup', 'highway', 'forager', 'all'):
        for b in ('hybrid', 'hybrid_eq'):
            cells = []
            for is_eml in (True, False):
                v = (sum((g[(tt, b, is_eml)] for tt in ('dock', 'swingup', 'highway', 'forager')), [])
                     if t == 'all' else g[(t, b, is_eml)])
                v = np.array(v)
                cells.append(f'{len(v)}, {v.mean():.2f}, {(v > 0.1).mean():.0%}'
                             if len(v) else '0')
            L.append(f'| {t} | {b} | {cells[0]} | {cells[1]} |')
    with open(os.path.join(RES, 'KNOCKOUT.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
