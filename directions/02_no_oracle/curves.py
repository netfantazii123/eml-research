"""
curves.py — anytime quality: TEST score of the best-by-VAL policy a run had
after B environment steps, for a grid of B. One long run gives the whole curve
(the snapshot at B is what the run would have returned had it stopped there;
the mutation schedule, though, is the long run's). TEST plays happen only here,
after the search; nothing is selected on them.

    python directions/02_no_oracle/curves.py --task forager --variant-suffix _p3.3334g3.75k1.5

Writes curves/<task><suffix>.json and curves/<task><suffix>.png (mean ± std
over seeds per method; the dashed line is the full oracle pipeline).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from adapters import make_adapter                     # noqa: E402
from engine import make_searcher                      # noqa: E402
from aggregate import controls, LABEL                 # noqa: E402

METHODS = ('sym_eml', 'sym_classic', 'cem_linear', 'cem_mlp')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True)
    p.add_argument('--variant-suffix', default='')
    p.add_argument('--points', type=int, default=12)
    a = p.parse_args()
    ad = make_adapter(a.task)
    med = a.task not in ('tetris_garbage', 'flappy_ramp')
    runs = {}
    for m in METHODS:
        fs = sorted(glob.glob(os.path.join(HERE, 'results', a.task,
                                           m + a.variant_suffix, 'seed_*.json')))
        if fs:
            runs[m] = [json.load(open(f)) for f in fs]
    if not runs:
        raise SystemExit('no results')
    smax = max(r['env_steps_search'] for rs in runs.values() for r in rs)
    grid = np.unique(np.geomspace(smax / 300, smax, a.points).astype(np.int64))
    out = {'task': a.task, 'suffix': a.variant_suffix, 'grid': grid.tolist(),
           'methods': {}}
    cache = {}
    for m, rs in runs.items():
        S = make_searcher(m, ad, rs[0]['spec'])
        per_seed = []
        for r in rs:
            ys = []
            for B in grid:
                snaps = [h for h in r['best_history'] if h['steps'] <= B]
                if not snaps:
                    ys.append(None)
                    continue
                pol = snaps[-1]['policy']
                k = json.dumps(pol, sort_keys=True)
                if k not in cache:
                    t = ad.test(S.load_pol(pol))
                    cache[k] = t['pct_of_oracle'] if med else t['test_metric']
                ys.append(cache[k])
            per_seed.append({'seed': r['seed'], 'y': ys,
                             'total_steps': r['env_steps_search']})
        out['methods'][m] = per_seed
        print(m, 'done', flush=True)
    os.makedirs(os.path.join(HERE, 'curves'), exist_ok=True)
    base = os.path.join(HERE, 'curves', a.task + a.variant_suffix)
    json.dump(out, open(base + '.json', 'w'), indent=1)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    for m, ps in out['methods'].items():
        Y = np.array([[np.nan if v is None else v for v in s['y']] for s in ps], float)
        mu = np.nanmean(Y, 0)
        sd = np.nanstd(Y, 0)
        ax.plot(grid, mu, marker='o', ms=3, label=f'{LABEL[m]} (n={len(ps)})')
        ax.fill_between(grid, mu - sd, mu + sd, alpha=0.15)
    ctrl = controls(a.task)
    for arm, ls in (('classic', '--'), ('eml', ':')):
        if ctrl.get(arm):
            v = [(r['pct'] if med else r['test_metric']) for r in ctrl[arm].values()]
            ax.axhline(np.mean(v), color='k', ls=ls, lw=1,
                       label=f'полный пайплайн с оракулом, {arm}')
    if med:
        ax.axhline(100, color='grey', lw=0.8)
    ax.set_xscale('log')
    ax.set_xlabel('шагов среды в поиске (без оракула)')
    ax.set_ylabel('% от оракула на TEST' if med else 'TEST')
    ax.set_title(f'{a.task}{a.variant_suffix}: среднее ± std по сидам')
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(base + '.png')
    print(base + '.png')


if __name__ == '__main__':
    main()
