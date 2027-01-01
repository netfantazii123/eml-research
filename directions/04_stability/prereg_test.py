"""Analysis fixed in PREREG_isl4.md: one-sided exact sign-flip test on paired
TEST500 differences isl4 - base_full, seeds 30-49; std ratio with bootstrap 90% CI."""
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = {}
for f in glob.glob(f'{HERE}/results_confirm/tetris_garbage/eml/*/seed_*.json'):
    r = json.load(open(f))
    R.setdefault(r['variant'], {})[r['seed']] = r['test500']
S = sorted(set(R.get('isl4', {})) & set(R.get('base_full', {})))
print(f'сидов с обоими вариантами: {len(S)} из 20')
if len(S) >= 2:
    x = np.array([R['isl4'][s] for s in S]); b = np.array([R['base_full'][s] for s in S])
    d = x - b
    n = len(d)
    signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    null = (signs * d).mean(1)
    p = float(np.mean(null >= d.mean() - 1e-12))
    rng = np.random.default_rng(0)
    rr = x[rng.integers(0, n, (4000, n))].std(1, ddof=1) / b[rng.integers(0, n, (4000, n))].std(1, ddof=1)
    lo, hi = np.percentile(rr, [5, 95])
    print(f'isl4      {x.mean():.1f} ± {x.std(ddof=1):.1f}, худший {x.min():.1f}')
    print(f'base_full {b.mean():.1f} ± {b.std(ddof=1):.1f}, худший {b.min():.1f}')
    print(f'Δ = {d.mean():+.1f} ± {d.std(ddof=1) / np.sqrt(n):.1f} (SE), isl4 лучше в {int((d > 0).sum())}/{n}')
    print(f'H1: односторонний p = {p:.4f} -> {"подтверждена" if p < 0.05 else "не подтверждена"}')
    print(f'H2: std ratio {x.std(ddof=1) / b.std(ddof=1):.2f}, 90% CI [{lo:.2f}, {hi:.2f}] -> '
          f'{"поддержана" if hi < 1 else "не поддержана"}')
    for s in S:
        print(f'  сид {s}: base_full {R["base_full"][s]:.1f}  isl4 {R["isl4"][s]:.1f}')
