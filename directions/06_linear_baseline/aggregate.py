"""Table: linear baselines vs the formula controls of report/CONTROLS.md (Tetris garbage).

    python directions/06_linear_baseline/aggregate.py > directions/06_linear_baseline/TABLES.md
"""
import glob
import json
import os

import numpy as np
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def load(pattern):
    rows = [json.load(open(f)) for f in sorted(glob.glob(pattern))]
    return rows


groups = {
    'EML, полный пайплайн': load(f'{ROOT}/seed_study/results/tetris_garbage_eml/seed_*.json'),
    'классический базис, полный': load(f'{ROOT}/seed_study/results/tetris_garbage_classic/seed_*.json'),
    'EML без оракула': load(f'{ROOT}/seed_study/results/tetris_garbage_nooracle/seed_*.json'),
    'линейная, CE': load(f'{HERE}/results/ce_seed_*.json'),
    'линейная, CMA-ES': load(f'{HERE}/results/cma_seed_*.json'),
}
della = json.load(open(f'{HERE}/results/dellacherie.json'))

print('# Tetris garbage: линейная оценка против формул (TEST, 30 игр на сид)\n')
print('| вариант | сидов | линии, среднее ± σ по сидам | медиана | худший / лучший | время поиска, мин |')
print('|---|---|---|---|---|---|')
for name, rows in groups.items():
    if not rows:
        continue
    t = np.array([r['test_lines'] for r in rows])
    fs = np.array([r.get('fit_sec', np.nan) for r in rows]) / 60
    print(f'| {name} | {len(t)} | {t.mean():.1f} ± {t.std(ddof=1):.1f} | {np.median(t):.1f} '
          f'| {t.min():.1f} / {t.max():.1f} | {np.nanmean(fs):.0f} |')
print(f'| веса Dellacherie вручную, без поиска | — | {della["test_lines"]:.1f} '
      f'(σ по играм {della["test_std"]:.1f}) | — | — | 0 |')
print('| PPO-оракул (из CONTROLS.md) | — | 154.5 (σ по играм 49.5) | — | — | — |')

print('\n## Mann–Whitney U, двусторонний, по средним сидов\n')
print('| линейная | формулы | p |')
print('|---|---|---|')
for ln in ['линейная, CE', 'линейная, CMA-ES']:
    a = [r['test_lines'] for r in groups[ln]]
    if not a:
        continue
    for fn in ['EML, полный пайплайн', 'классический базис, полный', 'EML без оракула']:
        b = [r['test_lines'] for r in groups[fn]]
        print(f'| {ln} | {fn} | {mannwhitneyu(a, b).pvalue:.4f} |')

print('\n## По сидам\n')
print('| вариант | ' + ' | '.join(f's{s}' for s in range(20, 30)) + ' |')
print('|---|' + '---|' * 10)
for name, rows in groups.items():
    by = {r.get('ga_seed', r.get('opt_seed')): r['test_lines'] for r in rows}
    print(f'| {name} | ' + ' | '.join(f'{by[s]:.1f}' if s in by else '—'
                                       for s in range(20, 30)) + ' |')

print('\n## Веса линейной оценки (лучшая по VAL, нормированы на max |w|)\n')
names = list(della['weights'])
print('| вариант | ' + ' | '.join(names) + ' |')
print('|---|' + '---|' * len(names))
w = np.array([della['weights'][n] for n in names])
print('| Dellacherie | ' + ' | '.join(f'{x:+.2f}' for x in w / np.abs(w).max()) + ' |')
for ln in ['линейная, CE', 'линейная, CMA-ES']:
    for r in groups[ln]:
        w = np.array([r['weights'][n] for n in names])
        print(f'| {ln} s{r["opt_seed"]} | ' + ' | '.join(f'{x:+.2f}' for x in w / np.abs(w).max()) + ' |')
