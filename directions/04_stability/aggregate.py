"""
aggregate.py — tables of the stability study from results/ (every seed, no
filtering). python aggregate.py > TABLES.md

Per (task, start, variant): mean ± std over GA seeds of TEST (50 episodes,
comparable with CONTROLS.md) and TEST500 (500 fresh episodes), worst seed,
the share of the between-seed variance explained by evaluation noise
(mean squared standard error / variance), the ratio of the between-seed std to
that of 'base_full' (same budget, no islands/restarts) with a bootstrap 90% CI,
and the mean paired difference to 'base_full' (same DATA formula per seed).

Two-factor part: 'base_full' with game seeds s, s+100, s+200 for every data
seed s splits the variance into "which DATA formula" and "which GAME run".
"""
import collections
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ['base', 'base_full', 'isl2', 'isl4', 'isl4_iso', 'rst2', 'rst4',
         'rst_stale', 'g8', 'isl4_g8', 'isl4_iso_v']


def load():
    d = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(HERE, 'results*', '*', '*', '*', 'seed_*.json')):
        r = json.load(open(f))
        if r['task'].startswith('tetris'):
            r['task'] += ' (PC)' if r.get('site') == 'pc' else ' (облако, сверка)'
        d[(r['task'], r['start'], r['variant'])][(r['seed'], r.get('game_seed', r['seed']))] = r
    return d


def metric(r, key):
    if key == 'pct':
        return r.get('pct_of_teacher', r['test'])
    if key == 'pct500':
        return r.get('pct500_of_teacher', r['test500'])
    return r[key]


def boot_ratio(a, b, n=4000, rng=np.random.default_rng(0)):
    a, b = np.asarray(a), np.asarray(b)
    ra = rng.integers(0, len(a), (n, len(a)))
    rb = rng.integers(0, len(b), (n, len(b)))
    r = a[ra].std(1, ddof=1) / np.maximum(b[rb].std(1, ddof=1), 1e-12)
    return np.percentile(r, [5, 95])


def main():
    d = load()
    tasks = sorted({k[0] for k in d}, key=lambda t: ['dock', 'swingup', 'highway',
                                                     'forager'].index(t) if t in
                   ('dock', 'swingup', 'highway', 'forager') else 9)
    medium = {'dock', 'swingup', 'highway', 'forager'}
    for t in tasks:
        for st in ('eml', 'classic', 'nooracle'):
            vs = [v for v in ORDER if (t, st, v) in d]
            if not vs:
                continue
            unit = '% от оракула' if t in medium else 'линии'
            k50, k500 = ('pct', 'pct500') if t in medium else ('test', 'test500')
            print(f'\n### {t} / {st}\n')
            print(f'| вариант | сидов | TEST ({unit}) | TEST500 | худший (TEST500) | '
                  f'std / std(base_full), 90% CI | Δ к base_full, парно | шум оценки, % дисп. | эпизодов TRAIN+VAL |')
            print('|---|---|---|---|---|---|---|---|---|')
            ref = {k[0]: r for k, r in d.get((t, st, 'base_full'), {}).items() if k[0] == k[1]}
            for v in vs:
                rows = {k[0]: r for k, r in d[(t, st, v)].items() if k[0] == k[1]}
                s = sorted(rows)
                a50 = np.array([metric(rows[i], k50) for i in s])
                a500 = np.array([metric(rows[i], k500) for i in s])
                se2 = np.mean([rows[i]['test500_std'] ** 2 / 500 for i in s])
                scale = (a500.mean() / max(np.mean([rows[i]['test500'] for i in s]), 1e-9)) if t in medium else 1
                var = a500.var(ddof=1) if len(s) > 1 else np.nan
                noise = 100 * se2 * scale ** 2 / var if var and var > 0 else np.nan
                ratio = ci = dl = ''
                common = [i for i in s if i in ref]
                if v != 'base_full' and len(common) >= 3:
                    b500 = np.array([metric(ref[i], k500) for i in common])
                    x500 = np.array([metric(rows[i], k500) for i in common])
                    lo, hi = boot_ratio(x500, b500)
                    ratio = f'{x500.std(ddof=1) / max(b500.std(ddof=1), 1e-12):.2f} [{lo:.2f}, {hi:.2f}]'
                    diff = x500 - b500
                    dl = f'{diff.mean():+.1f} ± {diff.std(ddof=1) / np.sqrt(len(diff)):.1f}'
                ep = np.mean([rows[i]['train_episodes'] + rows[i]['val_episodes'] for i in s])
                sd = lambda x: f'{x.mean():.1f} ± {x.std(ddof=1):.1f}' if len(x) > 1 else f'{x.mean():.1f}'
                print(f'| {v} | {len(s)} | {sd(a50)} | {sd(a500)} | {a500.min():.1f} | '
                      f'{ratio or "—"} | {dl or "—"} | {noise:.1f} | {ep:.0f} |')
        # two-factor
        rows = d.get((t, 'eml', 'base_full'), {})
        by = collections.defaultdict(list)
        k500 = 'pct500' if t in medium else 'test500'
        for (s, g), r in rows.items():
            by[s].append(metric(r, k500))
        full = {s: v for s, v in by.items() if len(v) >= 2}
        if len(full) >= 3:
            within = np.mean([np.var(v, ddof=1) for v in full.values()])
            means = np.array([np.mean(v) for v in full.values()])
            n = np.mean([len(v) for v in full.values()])
            between = max(means.var(ddof=1) - within / n, 0.0)
            tot = within + between
            print(f'\n{t}: base_full, {len(full)} DATA-сидов × ~{n:.0f} GAME-сида: '
                  f'дисперсия от GAME-прогона {100 * within / tot:.0f}%, '
                  f'от DATA-формулы {100 * between / tot:.0f}% '
                  f'(std внутри {np.sqrt(within):.1f}, между {np.sqrt(between):.1f})')


if __name__ == '__main__':
    main()
