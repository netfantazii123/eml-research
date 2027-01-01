"""
aggregate.py — tables of direction 2 from the raw result JSONs. Every seed
that finished is in the tables; nothing is filtered.

    python directions/02_no_oracle/aggregate.py > directions/02_no_oracle/TABLES.md

Reference rows (the oracle pipelines) come from the controls study:
  medium_tasks/results/<task>/seed_*.jsonl, seed_study/results/<game>_*/seed_*.json
"""
from __future__ import annotations

import collections
import glob
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MEDIUM = ('dock', 'swingup', 'highway', 'forager')
GAMES = ('tetris_garbage', 'flappy_ramp')
LABEL = {'sym_eml': 'символьный, EML', 'sym_classic': 'символьный, классика',
         'cem_linear': 'CEM, линейная', 'cem_mlp': 'CEM, MLP 16'}
CTRL_LABEL = {'eml': 'EML, полный пайплайн (с оракулом)',
              'classic': 'классика, полный пайплайн (с оракулом)',
              'nooracle': 'без оракула, EML (контроли)'}
MED_CTRL = {'eml_task': 'eml', 'classic_task': 'classic', 'nooracle_task': 'nooracle'}
# oracle training cost, from the model metadata files
ORACLE = {
    'tetris_garbage': ('PPO, 2.0 M размещений', 233.1, 154.5),
    'flappy_ramp': ('GA, 1000 x 204 пок. x 3 игры = 0.61 M эпизодов', 286.4 / 60, 58.3),
}


def load(task):
    rows = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(HERE, 'results', task, '*', 'seed_*.json')):
        r = json.load(open(f))
        rows[r['variant']][r['seed']] = r
    return rows


def controls(task):
    out = collections.defaultdict(dict)
    if task in MEDIUM:
        for f in glob.glob(f'{ROOT}/medium_tasks/results/{task}/seed_*.jsonl'):
            for l in open(f):
                r = json.loads(l)
                if r['method'] in MED_CTRL:
                    out[MED_CTRL[r['method']]][r['seed']] = {
                        'test_metric': r['metric'], 'pct': r['pct_of_teacher'],
                        'sec': r['fit_sec']}
    else:
        key = 'test_lines' if task.startswith('tetris') else 'test_score'
        for arm in CTRL_LABEL:
            for f in glob.glob(f'{ROOT}/seed_study/results/{task}_{arm}/seed_*.json'):
                r = json.load(open(f))
                out[arm][r['ga_seed']] = {'test_metric': r[key], 'sec': r['fit_sec']}
    return out


def ms(v, d=1):
    v = np.asarray(v, float)
    if len(v) == 0:
        return '—'
    return f'{v.mean():.{d}f} ± {v.std(ddof=1):.{d}f}' if len(v) > 1 else f'{v.mean():.{d}f}'


def sign_test(diff):
    """Two-sided exact sign test on paired differences (ties dropped)."""
    d = [x for x in diff if x != 0]
    n, k = len(d), sum(x > 0 for x in d)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def boot_ci(diff, B=10000, seed=0):
    d = np.asarray(diff, float)
    if len(d) < 2:
        return (float('nan'),) * 2
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def pct(task, r):
    return r.get('pct_of_oracle', r.get('pct'))


def table(task):
    rows, ctrl = load(task), controls(task)
    med = task in MEDIUM
    unit = {'tetris_garbage': 'линий', 'flappy_ramp': 'труб'}.get(task, 'метрика')
    print(f'\n### {task}\n')
    if med:
        any_r = next((s for v in rows.values() for s in v.values()), None)
        if any_r:
            print(f'Оракул (нейросеть, ES): {any_r["oracle_metric"]:.1f} '
                  f'{any_r["metric_name"]}, случайная политика {any_r["random_metric"]:.1f}.\n')
    else:
        o = ORACLE[task]
        print(f'Оракул: {o[2]} {unit} на TEST; обучение: {o[0]}, {o[1]:.0f} мин.\n')
    head = '| вариант | сидов | TEST, ' + ('% от оракула' if med else unit) + \
           ' | худший / лучший | ' + ('сырая метрика | ' if med else '') + \
           'шагов среды, млн | мин на сид | размер |'
    print(head)
    print('|---' * (head.count('|') - 1) + '|')
    for arm, lab in CTRL_LABEL.items():
        c = ctrl.get(arm)
        if not c:
            continue
        v = [pct(task, r) if med else r['test_metric'] for r in c.values()]
        raw = [r['test_metric'] for r in c.values()]
        print(f'| {lab} | {len(v)} | {ms(v)} | {min(v):.1f} / {max(v):.1f} | ' +
              (f'{ms(raw)} | ' if med else '') +
              f'— | {np.mean([r["sec"] for r in c.values()]) / 60:.1f} | — |')
    for var in sorted(rows, key=lambda s: (len(s), s)):
        rs = list(rows[var].values())
        base = var.split('_p')[0]
        lab = LABEL.get(base, base) + ('' if var == base else f' [{var[len(base) + 1:]}]')
        v = [pct(task, r) if med else r['test_metric'] for r in rs]
        raw = [r['test_metric'] for r in rs]
        print(f'| {lab} | {len(v)} | {ms(v)} | {min(v):.1f} / {max(v):.1f} | ' +
              (f'{ms(raw)} | ' if med else '') +
              f'{np.mean([r["env_steps_search"] for r in rs]) / 1e6:.2f} | '
              f'{np.mean([r["search_sec"] for r in rs]) / 60:.1f} | '
              f'{np.mean([r["size"] for r in rs]):.0f} |')

    # reproduction check: sym_eml here vs the controls' no-oracle run, per seed
    if 'sym_eml' in rows and ctrl.get('nooracle'):
        same = [s for s in rows['sym_eml'] if s in ctrl['nooracle']]
        eq = sum(abs(rows['sym_eml'][s]['test_metric'] - ctrl['nooracle'][s]['test_metric']) < 1e-6
                 for s in same)
        print(f'\nПроверка воспроизведения: sym_eml совпал с прогоном «без оракула» '
              f'из контролей на {eq} из {len(same)} сидов.')

    # paired comparisons on shared seeds
    pairs = []
    for sfx in ('', '_p3.3334g3.75k1.5'):
        pairs += [('sym_classic' + sfx, 'sym_eml' + sfx), ('cem_linear' + sfx, 'sym_classic' + sfx),
                  ('cem_mlp' + sfx, 'sym_classic' + sfx)]
    refs = {'eml': ctrl.get('eml', {}), 'classic': ctrl.get('classic', {})}
    lines = []
    for a, b in pairs:
        if a in rows and b in rows:
            lines.append((a, b, rows[a], rows[b]))
    for best in ('sym_classic', 'sym_eml'):
        for ref, rr in refs.items():
            if best in rows and rr:
                lines.append((best, f'{ref} (полный, с оракулом)', rows[best], rr))
    if lines:
        print('\nПарные сравнения по общим сидам (A − B, ' +
              ('п.п. от оракула' if med else unit) + '):\n')
        print('| A | B | сидов | A лучше | средняя разница | 95% бутстрэп | p (знаки) |')
        print('|---|---|---|---|---|---|---|')
        for a, b, ra, rb in lines:
            s = sorted(set(ra) & set(rb))
            if len(s) < 2:
                continue
            f = (lambda r: pct(task, r)) if med else (lambda r: r['test_metric'])
            d = [f(ra[k]) - f(rb[k]) for k in s]
            lo, hi = boot_ci(d)
            def lab(x):
                base = x.split('_p')[0]
                return LABEL.get(base, x) + (' [бюджет оракула]' if '_p' in x else '')
            print(f'| {lab(a)} | {lab(b)} | {len(s)} | '
                  f'{sum(x > 0 for x in d)} | {np.mean(d):+.1f} | [{lo:+.1f}, {hi:+.1f}] | '
                  f'{sign_test(d):.3f} |')

    # per seed
    vs = sorted(rows, key=lambda s: (len(s), s))
    seeds = sorted(set().union(*[set(rows[v]) for v in vs], *[set(c) for c in ctrl.values()]))
    cols = [(a, ctrl[a]) for a in CTRL_LABEL if ctrl.get(a)] + [(v, rows[v]) for v in vs]
    print('\nПо сидам (' + ('% от оракула' if med else unit) + '):\n')
    print('| сид | ' + ' | '.join(n for n, _ in cols) + ' |')
    print('|---' * (len(cols) + 1) + '|')
    for s in seeds:
        cells = []
        for _, d in cols:
            r = d.get(s)
            cells.append('—' if r is None else
                         f'{(pct(task, r) if med else r["test_metric"]):.1f}')
        print(f'| {s} | ' + ' | '.join(cells) + ' |')


def main():
    print('# Направление 2: поиск политики без оракула, таблицы\n')
    print('Сгенерировано `python directions/02_no_oracle/aggregate.py`. '
          'Все досчитанные сиды, ничего не исключено. TEST-сиды не участвуют '
          'ни в поиске, ни в отборе.')
    for t in GAMES + MEDIUM:
        table(t)


if __name__ == '__main__':
    main()
