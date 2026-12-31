"""
diag_synth.py — can each basis even FIND simple functions at the DATA budget?

The same GA regressor as the DATA phase (distill_compare GARegressor, depth 6,
population 300, 120 generations), on targets that a policy score typically
needs: a weighted sum, a product, a square, a threshold, a max. Inputs
x, y ~ U(-2, 2), 4000 rows, NMSE on 4000 fresh rows. 5 GA seeds per cell,
all reported.

    python directions/01_eml_gap/diag_synth.py  -> results/synth.json
"""
import json
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from distill_compare.students import GARegressor   # noqa: E402
sys.path.insert(0, HERE)
import variants_ops  # noqa: E402
variants_ops.register()

TARGETS = {
    'x+y':      lambda x, y: x + y,
    '2x-0.5y':  lambda x, y: 2 * x - 0.5 * y,
    'x*y':      lambda x, y: x * y,
    'x^2+y':    lambda x, y: x ** 2 + y,
    '-x^2-y^2': lambda x, y: -(x ** 2) - y ** 2,
    'max(x,y)': lambda x, y: np.maximum(x, y),
    'step(x)':  lambda x, y: (x > 0.5).astype(float) + 0.1 * y,
}
BASES = ('eml', 'classic', 'eml_odd', 'eml_slog')
DOMAINS = {'signed': (-2.0, 2.0), 'positive': (0.1, 2.0)}


def main():
    out_path = os.path.join(HERE, 'results', 'synth.json')
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for dom, (lo, hi) in DOMAINS.items():
        rng = np.random.default_rng(0)
        X = rng.uniform(lo, hi, (4000, 2))
        Xt = rng.uniform(lo, hi, (4000, 2))
        for name, f in TARGETS.items():
            y, yt = f(X[:, 0], X[:, 1]), f(Xt[:, 0], Xt[:, 1])
            for basis in BASES:
                for seed in range(5):
                    key = f'{name}|{basis}|{seed}' + ('' if dom == 'signed' else '|pos')
                    if key in res:
                        continue
                    random.seed(seed)
                    np.random.seed(seed)
                    r = GARegressor(basis=basis, seed=seed).fit(X, y)
                    with np.errstate(all='ignore'):
                        p = r.predict(Xt)
                    nmse = float(np.mean((p - yt) ** 2) / np.var(yt)) if np.all(np.isfinite(p)) else float('inf')
                    res[key] = {'nmse': nmse, 'size': r.tree.size(),
                                'formula': r.tree.to_string()[:500]}
                    tmp = out_path + '.tmp'
                    json.dump(res, open(tmp, 'w'), indent=1)
                    os.replace(tmp, out_path)
                    print(key, f'{nmse:.4f}', r.tree.size(), flush=True)


if __name__ == '__main__':
    main()
