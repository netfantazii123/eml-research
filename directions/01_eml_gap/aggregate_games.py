"""
aggregate_games.py — Tetris garbage / Flappy ramp tables of direction 1.

Controls (eml, classic, nooracle_eml) come from the controls study
(seed_study/results/*), the rest from results/<game>/<variant>/. All seeds that
finished are listed, none dropped; paired differences are by GA seed.
    python directions/01_eml_gap/aggregate_games.py
"""
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SS = os.path.join(ROOT, 'seed_study', 'results')
GAMES = {
    'tetris': dict(seeds=range(20, 30), key='test_lines', unit='линии',
                   ctrl={'eml': 'tetris_garbage_eml', 'classic': 'tetris_garbage_classic',
                         'nooracle_eml': 'tetris_garbage_nooracle'}),
    'flappy': dict(seeds=range(0, 10), key='test_score', unit='трубы',
                   ctrl={'eml': 'flappy_ramp_eml', 'classic': 'flappy_ramp_classic',
                         'nooracle_eml': 'flappy_ramp_nooracle'}),
}
ORDER = ['eml', 'classic', 'nooracle_eml', 'nooracle_classic', 'eml_const_mixed',
         'eml_mixed_fixed', 'eml_const', 'eml_mixed', 'classic_const_mixed']


def perm_p(d, n=20000):
    d = np.asarray(d, float)
    if len(d) == 0 or np.allclose(d, 0):
        return 1.0
    s = np.random.default_rng(0).choice([-1.0, 1.0], size=(n, len(d)))
    return float((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).mean())


def load(game):
    g = GAMES[game]
    out = {}
    for v in ORDER:
        d = os.path.join(SS, g['ctrl'][v]) if v in g['ctrl'] else \
            os.path.join(HERE, 'results', game, v)
        vals = {}
        for s in g['seeds']:
            f = os.path.join(d, f'seed_{s}.json')
            if os.path.exists(f):
                vals[s] = json.load(open(f))[g['key']]
        if vals:
            out[v] = vals
    return out


def main():
    for game, g in GAMES.items():
        r = load(game)
        print(f'\n## {game}: {g["unit"]} на TEST, все сиды\n')
        print('| вариант | n | среднее ± SD | худший / лучший | по сидам |')
        print('|---|---|---|---|---|')
        for v, vals in r.items():
            x = np.array(list(vals.values()))
            sd = x.std(ddof=1) if len(x) > 1 else 0.0
            print(f'| {v} | {len(x)} | {x.mean():.1f} ± {sd:.1f} | {x.min():.1f} / {x.max():.1f} | '
                  + ', '.join(f'{vals[s]:.0f}' for s in sorted(vals)) + ' |')
        print('\n| A − B (пары по сиду) | разность | p | n |')
        print('|---|---|---|---|')
        for a, b in [('eml_const_mixed', 'eml'), ('eml_mixed_fixed', 'eml'),
                     ('eml_const_mixed', 'classic'), ('eml_mixed_fixed', 'classic'),
                     ('nooracle_classic', 'nooracle_eml'), ('classic', 'nooracle_classic'),
                     ('classic', 'eml')]:
            if a in r and b in r:
                common = sorted(set(r[a]) & set(r[b]))
                d = [r[a][s] - r[b][s] for s in common]
                if d:
                    print(f'| {a} − {b} | {np.mean(d):+.1f} | {perm_p(d):.2f} | {len(d)} |')


if __name__ == '__main__':
    main()
