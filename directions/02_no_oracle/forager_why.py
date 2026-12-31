"""
forager_why.py — where Forager policies lose: survival or foraging?

food = (steps survived) x (food per step). For each method's final policy of
every seed, the TEST episodes are replayed with the time of death recorded,
and the two factors are reported separately, next to the oracle's.

    python directions/02_no_oracle/forager_why.py > directions/02_no_oracle/FORAGER_WHY.md
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from adapters import make_adapter, ROOT                # noqa: E402
from engine import make_searcher                       # noqa: E402
from aggregate import LABEL                            # noqa: E402

sys.path.insert(0, ROOT)
from medium_tasks import pools                          # noqa: E402
from medium_tasks.tasks import Forager                  # noqa: E402


def replay(score_fn, seeds):
    task = Forager()
    st = task.reset(seeds)
    B = len(seeds)
    food = np.zeros(B)
    life = np.full(B, task.max_steps)
    live = np.ones(B, dtype=bool)
    for t in range(task.max_steps):
        feats, legal = task.candidates(st)
        with np.errstate(all='ignore'):
            s = np.asarray(score_fn(feats.reshape(-1, feats.shape[-1])), float).reshape(B, -1)
        s = np.where(np.isfinite(s), s, -np.inf)
        a = np.where(np.isfinite(s).any(1), s.argmax(1), 0)
        r, done = task.step(st, a)
        food += np.where(live, r, 0.0)
        newly = live & done & ~st['alive']
        life[newly] = t + 1
        live &= ~done
        if not live.any():
            break
    return food, life


def row(label, food, life):
    rate = food / np.maximum(life, 1) * 1000
    print(f'| {label} | {food.mean():.1f} | {life.mean():.0f} | '
          f'{(life >= 4000).mean() * 100:.0f}% | {rate.mean():.1f} |')


def main():
    ad = make_adapter('forager')
    seeds = pools.TEST
    print('# Forager: выживание против сбора еды\n')
    print('Среднее по TEST-эпизодам и сидам. «Еды за 1000 шагов» = еда / прожитые шаги.\n')
    print('| политика | еда | прожито шагов | дожили до 4000 | еды за 1000 шагов |')
    print('|---|---|---|---|---|')
    from medium_tasks import oracle as O
    f, l = replay(O.load('forager').score_fn(), seeds)
    row('оракул (нейросеть)', f, l)
    for var in sorted(os.listdir(os.path.join(HERE, 'results', 'forager'))):
        base = var.split('_p')[0]
        S = None
        F, L = [], []
        for p in sorted(glob.glob(os.path.join(HERE, 'results', 'forager', var, 'seed_*.json'))):
            r = json.load(open(p))
            S = S or make_searcher(base, ad, r['spec'])
            pol = S.load_pol(r['policy'])
            f, l = replay(lambda X: pol.evaluate_batch(X), seeds)
            F.append(f); L.append(l)
        if F:
            lab = LABEL.get(base, base) + ('' if var == base else ' [бюджет оракула]')
            row(f'{lab} (n={len(F)})', np.concatenate(F), np.concatenate(L))


if __name__ == '__main__':
    main()
