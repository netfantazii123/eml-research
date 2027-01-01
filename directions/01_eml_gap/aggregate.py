"""
aggregate.py — tables of direction 1 from results/medium (all seeds, none dropped).

    python directions/01_eml_gap/aggregate.py            # markdown to stdout
Paired comparisons use the same seed (same DATA episodes) for both variants;
the p-value is a two-sided sign-flip permutation test on the paired differences.
"""
from __future__ import annotations

import glob
import itertools
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ['dock', 'swingup', 'highway', 'forager']
ORDER = ['eml', 'classic', 'nooracle_eml', 'nooracle_classic', 'eml_d8',
         'eml_const', 'classic_const', 'eml_mixed', 'eml_mixed_fixed',
         'classic_mixed', 'eml_const_mixed', 'classic_const_mixed',
         'eml_d8_const_mixed', 'nooracle_eml_d8', 'emlodd', 'nooracle_emlodd',
         'emlodd_const_mixed']


def load(kind='medium'):
    rows = {}
    for f in glob.glob(os.path.join(HERE, 'results', kind, '*', '*', 'seed_*.json')):
        r = json.load(open(f))
        rows[(r['variant'], r['task'], r['seed'])] = r
    return rows


def perm_p(d, n=20000, rng=np.random.default_rng(0)):
    d = np.asarray(d, float)
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    obs = abs(d.mean())
    s = rng.choice([-1.0, 1.0], size=(n, len(d)))
    return float((np.abs((s * d).mean(1)) >= obs - 1e-12).mean())


def main():
    rows = load()
    print('## % от оракула на TEST (среднее ± SD по сидам, n = число сидов)\n')
    print('| вариант | ' + ' | '.join(TASKS) + ' | среднее по задачам |')
    print('|---|' + '---|' * (len(TASKS) + 1))
    for v in ORDER:
        cells, means = [], []
        for t in TASKS:
            x = [rows[(v, t, s)]['pct_of_teacher'] for s in range(10) if (v, t, s) in rows]
            if x:
                cells.append(f'{np.mean(x):.1f} ± {np.std(x, ddof=1) if len(x) > 1 else 0:.1f} (n={len(x)})')
                means.append(np.mean(x))
            else:
                cells.append('—')
        print(f'| {v} | ' + ' | '.join(cells) + f" | {np.mean(means):.1f} |" if means else f'| {v} | ' + ' | '.join(cells) + ' | — |')

    print('\n## Парные разности (тот же сид), п.п. от оракула, p — перестановочный тест\n')
    pairs = [('eml_const', 'eml'), ('classic_const', 'classic'),
             ('eml_mixed', 'eml'), ('eml_mixed_fixed', 'eml'),
             ('classic_mixed', 'classic'), ('eml_const_mixed', 'eml'),
             ('eml_d8', 'eml'), ('classic', 'eml'),
             ('nooracle_classic', 'nooracle_eml'), ('eml', 'nooracle_eml'),
             ('classic', 'nooracle_classic'), ('eml_const_mixed', 'classic'),
             ('classic_const_mixed', 'classic'), ('emlodd', 'eml'),
             ('nooracle_emlodd', 'nooracle_eml'), ('emlodd', 'classic'),
             ('emlodd_const_mixed', 'classic'), ('nooracle_eml_d8', 'nooracle_eml'),
             ('eml_d8_const_mixed', 'eml_const_mixed')]
    print('| A − B | ' + ' | '.join(TASKS) + ' |')
    print('|---|' + '---|' * len(TASKS))
    for a, b in pairs:
        cells = []
        for t in TASKS:
            d = [rows[(a, t, s)]['pct_of_teacher'] - rows[(b, t, s)]['pct_of_teacher']
                 for s in range(10) if (a, t, s) in rows and (b, t, s) in rows]
            cells.append(f'{np.mean(d):+.1f} (p={perm_p(d):.2f}, n={len(d)})' if d else '—')
        print(f'| {a} − {b} | ' + ' | '.join(cells) + ' |')

    print('\n## Диагностика финальных формул (среднее по сидам)\n')
    print('| вариант | задача | узлы | константы | трансц. | доля насыщ. clamp | поколений | эпизодов TRAIN | принято ES |')
    print('|---|---|---|---|---|---|---|---|---|')
    for v in ORDER:
        for t in TASKS:
            rr = [rows[(v, t, s)] for s in range(10) if (v, t, s) in rows]
            if not rr:
                continue
            dg = lambda k: np.mean([r['diag'][k] for r in rr])
            acc = [r['const_accept'] for r in rr]
            a = sum(x[0] for x in acc), sum(x[1] for x in acc)
            print(f"| {v} | {t} | {dg('nodes'):.0f} | {dg('n_const'):.1f} | "
                  f"{dg('n_transcendental'):.0f} | {dg('clamp_sat_mean'):.2f} | "
                  f"{np.mean([r['game_generations'] for r in rr]):.0f} | "
                  f"{np.mean([r['train_episodes'] for r in rr]):.0f} | "
                  f"{(a[0] / a[1] if a[1] else float('nan')):.2f} |")


if __name__ == '__main__':
    main()
